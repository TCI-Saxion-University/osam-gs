""" OSAM-GS benchmark: every annotated scene x every variant, scored against the hand ground truth.

  python benchmark.py [--scenes kitchen,bonsai] [--groups base,sam,frames,arc,gates,auto] [--dry-run]

Scenes = every ../data/gt/<scene>/gt.json with 4 annotated views (made with annotate.py).
Variants change one factor from the base configuration
(SAM 2.1-L tracking, 36 frames, 360 deg, gates geometric+sam; the object is prompted by the hand mask
of GT view 0, NVOS-style reference view; every run is scored on GT views 1-3 only):
  sam     tracking model  sam2.1-t / -s / -b+                 (same discovery as base)
  frames  orbit frames    4 / 9 / 18 / 72
  arc     orbit arc       270 / 180 / 90 deg at 10 deg/frame
  gates   visibility      none / geometric / sam
  prompt  SAM 2 prompt    box instead of the projected seed mask (ablation)
  combo   18 frames + sam2.1-t together (the recommended cheap configuration)
  auto    fully automatic: no target, discovery cameras aimed at the object region,
          discovery with sam2.1-l or sam2.1-t
Resumable; progress bar in ../output/benchmark/progress.txt. Results: results.csv / results.md.
"""
import argparse
import csv
import json
from pathlib import Path

import evaluate as E
from sweep_images import Progress, run

HERE = Path(__file__).parent
GT = HERE / '../data/gt'
BASE = ['--track-model', 'sam2.1-l', '--frames', 36, '--arc', 360, '--visibility', 'geometric,sam']


def variants():
    """ (group, name, extra args overriding BASE, reuse base discovery?, progress weight) """
    v = [('base', 'base', [], False, 36 + 48)]
    v += [('sam', m, ['--track-model', m], True, 36) for m in ('sam2.1-t', 'sam2.1-s', 'sam2.1-b+')]
    v += [('frames', f'{f}f', ['--frames', f], True, f) for f in (4, 9, 18, 72)]
    v += [('arc', f'{a}deg', ['--arc', a, '--frames', a // 10 + 1, '--allow-short-arc'], True, a // 10)
          for a in (270, 180, 90)]
    v += [('gates', f'gate-{g}', ['--visibility', g], True, 36) for g in ('none', 'geometric', 'sam')]
    v += [('prompt', 'prompt-box', ['--prompt-type', 'box'], False, 36)]   # ablation: box vs mask prompt
    v += [('combo', '18f-sam2.1-t', ['--frames', 18, '--track-model', 'sam2.1-t'], True, 18)]  # cheapest settings together
    v += [('auto', f'auto-{m}', ['--discovery-model', m], False, 36 + 48) for m in ('sam2.1-l', 'sam2.1-t')]
    return v


def override(base, extra):
    """ BASE with any option in `extra` replaced. """
    out, i = [], 0
    keys = {extra[j] for j in range(0, len(extra)) if str(extra[j]).startswith('--')}
    while i < len(base):
        if base[i] in keys:
            i += 2
            continue
        out.append(base[i])
        i += 1
    return out + extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenes')
    ap.add_argument('--groups')
    ap.add_argument('--out', default=str(HERE / '../output/benchmark'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    scenes = {}
    for g in sorted(GT.glob('*/gt.json')):
        gt = json.loads(g.read_text())
        if gt.get('annotated', 0) == len(gt['views']) and (not a.scenes or g.parent.name in a.scenes.split(',')):
            scenes[g.parent.name] = gt
    if not scenes:
        raise SystemExit(f'no fully annotated scenes in {GT}; run annotate.py first')
    vs = [v for v in variants() if not a.groups or v[0] in a.groups.split(',')]
    if not any(v[0] == 'base' for v in vs) and any(v[3] for v in vs):
        vs.insert(0, variants()[0])   # reused discovery needs the base run
    jobs = [(s, *v) for s in scenes for v in vs]
    prog = None if a.dry_run else Progress(out, [(f'{s}__{n}', w) for s, _, n, _, _, w in jobs])

    rows = []
    for scene, group, name, extra, reuse, _ in jobs:
        gt = scenes[scene]
        t = [str(x) for x in gt['target']]
        where = ['--center', *t, '--disc-radius', 1.6 * gt['dist'], '--up', *map(str, gt['up'])]
        args = override(BASE, extra) + where + ([] if group == 'auto' else ['--prompt', GT / scene])
        if reuse:
            args += ['--discovery-from', out / 'runs' / f'{scene}__base']
        d = run(f'{scene}__{name}', gt['splat'], out, args, a.dry_run, prog)
        if a.dry_run:
            continue
        row = dict(scene=scene, group=group, variant=name)
        if d is None:
            rows.append({**row, 'failed': True})
            continue
        ev = json.loads((d / 'eval.json').read_text()) if (d / 'eval.json').exists() else E.evaluate(d, GT / scene)
        s = json.loads((d / 'summary.json').read_text())
        rows.append({**row, **{k: round(ev[k], 4) for k in ('iou', 'acc', 'precision', 'recall')},
                     'gaussians': s['n_extracted'], 'frames_kept': s['visibility']['frames_kept'],
                     'track_s': s['timings'].get('tracking_s'), 'total_s': s['timings'].get('total_s')})
        print(f'{scene:8s} {group:7s} {name:10s} IoU {rows[-1]["iou"]:.3f}', flush=True)
    if a.dry_run:
        return

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    md += ['| ' + ' | '.join(str(r.get(k, '')) for k in keys) + ' |' for r in rows]
    (out / 'results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    assert override(['--frames', 36, '--arc', 360], ['--frames', 4]) == ['--arc', 360, '--frames', 4]
    main()
