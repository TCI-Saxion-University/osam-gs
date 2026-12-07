""" Counter-test: how few SAM images does extraction need before it breaks?

Experiments (each run = one extract.py call, sequential, results in <out>/runs/<name>):
  A  orbit frames   : 144 (reference), 72 ... 9, 6, 4, 2      at 360 deg   (same discovered object)
  B  orbit arc      : 360, 270, 180, 90 deg                 at 5 deg/frame (below 270 = negative tests)
  C  discovery views: 4, 8, 12, 24 x seeds 0-2              discovery only

No ground truth for real scenes, so A/B are scored against the densest run (pseudo-GT):
  jaccard   = |keep ∩ ref| / |keep ∪ ref|                  over Gaussians
  w_jaccard = same, weighted by opacity                    (transparent splats count less)
  precision / recall vs ref                                (leaks vs. missing parts)
C is scored by whether discovery picks the same object as the reference run
(centre within one object radius). Swap in real GT masks (NVOS, SPIn-NeRF) when available.

  python sweep_images.py scene.splat --out ../output/sweep [--only A,B,C] [--dry-run] [extract.py options...]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import renderer as R

HERE = Path(__file__).parent


STAGES = ['discovery', 'render', 'tracking', 'lifting', 'export']


class Progress:
    """ Text progress bar over all runs, rewritten to <out>/progress.txt (watch -n2 cat it). """

    def __init__(self, out, plan):
        self.path, self.plan, self.t0 = out / 'progress.txt', plan, time.time()
        self.total = sum(w for _, w in plan)
        self.done_w, self.idx, self.last = 0.0, 0, ''

    def update(self, name, frac, stage=''):
        w = dict(self.plan)[name]
        p = min(1.0, (self.done_w + frac * w) / self.total)
        el = time.time() - self.t0
        eta = el / p - el if p > 0.01 else 0
        bar = '█' * int(40 * p) + '░' * (40 - int(40 * p))
        txt = (f'Image-count sweep  [{bar}] {100 * p:5.1f}%\n'
               f'run {self.idx + 1}/{len(self.plan)}: {name}   {stage}\n'
               f'elapsed {el / 60:5.1f} min   ETA ~{eta / 60:5.1f} min\n'
               f'last finished: {self.last or "-"}\n')
        self.path.write_text(txt)
        print(txt.replace('\n', ' | '), flush=True)

    def finish(self, name, secs):
        self.done_w += dict(self.plan)[name]
        self.idx += 1
        self.last = f'{name} ({secs / 60:.1f} min)'


def run(name, splat, out, extra, dry, prog=None):
    d = out / 'runs' / name
    cmd = [sys.executable, str(HERE / 'extract.py'), splat, '--out', str(d), *map(str, extra)]
    if dry:
        print(' '.join(cmd))
        return d
    t = time.time()
    if not (d / 'summary.json').exists():  # resumable
        d.mkdir(parents=True, exist_ok=True)
        reused = '--discovery-from' in cmd or '--prompt' in cmd
        stages = [s for s in STAGES if not (reused and s == 'discovery')]
        if '--discovery-only' in cmd:
            stages = ['discovery']
        with open(d / 'run.log', 'w') as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True,
                                    env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            for line in proc.stdout:
                log.write(line)
                if line.startswith('PROGRESS') and prog:
                    _, stage, k, n = line.split()
                    if stage in stages:
                        frac = (stages.index(stage) + int(k) / int(n)) / len(stages)
                        prog.update(name, frac, f'{stage} {k}/{n}')
            if proc.wait():   # a failure is a result in a counter-test: record it and go on
                print(f'{name} failed, see {d / "run.log"}', flush=True)
                if prog:
                    prog.finish(name, time.time() - t)
                return None
    if prog:
        prog.finish(name, time.time() - t)
    return d


def compare(run_dir, ref_dir, opacity):
    k = np.load(run_dir / 'persistent_map.npz')['keep']
    r = np.load(ref_dir / 'persistent_map.npz')['keep']
    inter, union = k & r, k | r
    s = json.loads((run_dir / 'summary.json').read_text())
    return dict(gaussians=int(k.sum()), jaccard=inter.sum() / max(union.sum(), 1),
                w_jaccard=opacity[inter].sum() / max(opacity[union].sum(), 1e-9),
                precision=inter.sum() / max(k.sum(), 1), recall=inter.sum() / max(r.sum(), 1),
                frames_kept=s.get('visibility', {}).get('frames_kept'),
                track_s=s['timings'].get('tracking_s'), total_s=s['timings'].get('total_s'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('splat')
    ap.add_argument('--out', default='../output/sweep')
    ap.add_argument('--only', default='A,B,C')
    ap.add_argument('--dry-run', action='store_true')
    a, extra = ap.parse_known_args()   # unknown options are passed to every extract.py call
    out, only = Path(a.out), set(a.only.split(','))
    out.mkdir(parents=True, exist_ok=True)

    # plan: (name, args, weight); weight ~ work: orbit frame = 1, discovery view = 4
    jobs = [('ref', 'ref_360deg_144f', ['--frames', 144], 144 + 4 * 12)]
    if 'A' in only:
        jobs += [('A', f'A_360deg_{f}f', ['--frames', f], f) for f in (72, 36, 18, 9, 6, 4, 2)]
    if 'B' in only:
        for arc in (360, 270, 180, 90):
            f = int(arc / 5) + (0 if arc == 360 else 1)   # constant 5 deg step
            jobs.append(('B', f'B_{arc}deg_{f}f', ['--arc', arc, '--frames', f, '--allow-short-arc'], f))
    if 'C' in only:
        jobs += [('C', f'C_{v}views_seed{s}', ['--views', v, '--seed', s, '--discovery-only'], 4 * v)
                 for v in (4, 8, 12, 24) for s in (0, 1, 2)]
    prog = None if a.dry_run else Progress(out, [(n, w) for _, n, _, w in jobs])

    ref = None
    rows, disc = [], []
    for exp, name, args, _ in jobs:
        # every A/B run reuses the reference discovery, so only the image count changes
        reuse = ['--discovery-from', ref] if exp in 'AB' else []
        d = run(name, a.splat, out, [*args, *reuse, *extra], a.dry_run, prog)
        if exp == 'ref':
            ref = d
        elif exp in 'AB':
            rows.append((exp, ' '.join(map(str, args[:4])), d))
        else:
            disc.append((args[1], args[3], d))
    if a.dry_run:
        return

    opacity = R.read_splat(a.splat)[1][2][:, 3].astype(np.float64) / 255
    table = [dict(exp='ref', setting='360deg/144f', **compare(ref, ref, opacity))]
    table += [dict(exp=e, setting=s, **compare(d, ref, opacity)) if d else dict(exp=e, setting=s, failed=True)
              for e, s, d in rows]
    ref_c = np.load(ref / 'discovery.npz')
    disc = [x for x in disc if x[2]]   # failed discovery runs have no pick
    for v, seed, d in disc:
        c = np.load(d / 'discovery.npz')
        same = np.linalg.norm(c['center'] - ref_c['center']) <= float(ref_c['radius'])
        s = json.loads((d / 'summary.json').read_text())
        table.append(dict(exp='C', setting=f'views={v} seed={seed}', same_object=bool(same),
                          picked_views=int(c['n_views']), total_s=s['timings'].get('discovery_s')))

    # discovery stability: agreement with the most common C pick (independent of the reference)
    cs = [r for r in table if r['exp'] == 'C']
    cen = [np.load(d / 'discovery.npz')['center'] for _, _, d in disc]
    rad = [float(np.load(d / 'discovery.npz')['radius']) for _, _, d in disc]
    near = lambda i, j: np.linalg.norm(cen[i] - cen[j]) <= max(rad[i], rad[j])
    mode = max(range(len(cen)), key=lambda i: sum(near(i, j) for j in range(len(cen)))) if cen else 0
    for i, r in enumerate(cs):
        r['agrees_consensus'] = bool(near(i, mode))

    keys = sorted({k for r in table for k in r}, key=lambda k: list(table[0]).index(k) if k in table[0] else 99)
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    fmt = lambda x: f'{x:.3f}' if isinstance(x, float) else str(x)
    md = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    md += ['| ' + ' | '.join(fmt(r.get(k, '')) for k in keys) + ' |' for r in table]
    (out / 'results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
