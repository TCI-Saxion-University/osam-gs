""" CPU-only additions to the OSAM-GS benchmark (no SAM, no GPU), from each scene's base run.

Baselines (same prompt as OSAM-GS: hand mask of GT view 0; same scoring on GT views 1-3):
  bl-single   single-view lifting: alpha*T weights of the prompt mask in the prompt view only (no orbit)
  bl-sphere   3D crop: every Gaussian within the object radius of the object centre
  bl-bbox     3D crop: axis-aligned box of the seed Gaussians (2-98 percentile per axis)
Variant:
  fs-gG       FlashSplat (Shen et al., ECCV 2024) binary assignment on the SAME orbit masks: weighted majority
              vote P_i = argmax(A0, A1) with A1 = w_in, A0 = w_all - w_in (their Eq. 7); with background bias
              gamma on the L1-normalised scores (their Sec. 3.2). No visibility or distance filter. Unseen
              Gaussians (A0 = A1 = 0) have no evidence and are not kept (argmax tie -> background, gamma >= 0).
  pmin-X      keep threshold on the in-mask weight fraction (base uses 0.5), from the base persistent map

  python posthoc.py          -> ../output/benchmark/runs/<scene>__<name>/, posthoc.csv, summary.md
summary.md = mean over scenes per variant, from results.csv (benchmark.py) + posthoc.csv.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import evaluate as E
import renderer as R
from extract import FOV, H, select, seed_from_prompt

HERE = Path(__file__).parent
OUT = HERE / '../output/benchmark'
GT = HERE / '../data/gt'
P_MIN = (0.3, 0.4, 0.6, 0.7, 0.8, 0.9)
FS_GAMMA = (0.0, 0.4)          # 0 = unregularised rule (their NVOS setting); 0.4 = their best on truck


def save_run(name, keep, splats, gt_dir):
    d = OUT / 'runs' / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / 'persistent_map.npz', keep=keep)
    (d / 'summary.json').write_text(json.dumps(dict(n_extracted=int(keep.sum()), posthoc=True)))
    return E.evaluate(d, gt_dir, splats)


def flashsplat(w_in, w_all, gamma):
    a1, a0 = w_in, w_all - w_in
    tot = a0 + a1
    seen = tot > 0
    keep = np.zeros(len(w_in), bool)
    keep[seen] = a1[seen] / tot[seen] > a0[seen] / tot[seen] + gamma
    return keep


def scene_rows(scene, only_fs=False):
    base = OUT / 'runs' / f'{scene}__base'
    gt = json.loads((GT / scene / 'gt.json').read_text())
    splats = R.read_splat(gt['splat'])[1]
    pos = splats[0]
    pm = np.load(base / 'persistent_map.npz')
    center, radius = pm['center'], float(pm['radius'])
    prompt_view = np.asarray(gt['views'][0])
    prompt = np.asarray(Image.open(GT / scene / 'mask_0.png')) > 127
    rows = []

    def add(group, name, keep):
        ev = save_run(f'{scene}__{name}', keep, splats, GT / scene)
        rows.append(dict(scene=scene, group=group, variant=name, gaussians=int(keep.sum()),
                         **{k: round(ev[k], 4) for k in ('iou', 'acc', 'precision', 'recall')}))
        print(f'{scene:8s} {group:9s} {name:10s} IoU {ev["iou"]:.3f}', flush=True)

    for gm in FS_GAMMA:
        add('flashsplat', f'fs-g{gm}', flashsplat(pm['w_in'], pm['w_all'], gm))
    if only_fs:
        return rows
    g, a, b = R.mask_weights(splats, prompt_view, R.focal_px(FOV, H), prompt)
    w_in, w_all = np.zeros(len(pos)), np.zeros(len(pos))
    w_in[g], w_all[g] = a, b
    add('baseline', 'bl-single', select(w_in, w_all, pos, center, radius)[0])
    add('baseline', 'bl-sphere', np.linalg.norm(pos - center, axis=1) <= radius)
    obj, _ = seed_from_prompt(splats, prompt_view, prompt, gt['up'])
    lo, hi = np.percentile(pos[obj['seed']], 2, axis=0), np.percentile(pos[obj['seed']], 98, axis=0)
    add('baseline', 'bl-bbox', np.all((pos >= lo) & (pos <= hi), axis=1))
    for p in P_MIN:
        add('pmin', f'pmin-{p}', select(pm['w_in'], pm['w_all'], pos, center, radius, p)[0])
    return rows


def write(path_csv, path_md, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    md += ['| ' + ' | '.join(str(r.get(k, '')) for k in keys) + ' |' for r in rows]
    path_md.write_text('\n'.join(md) + '\n')


def summary():
    """ Mean over scenes per (group, variant), from every result table that exists. """
    rows = []
    for f in (OUT / 'results.csv', OUT / 'posthoc.csv'):
        if f.exists():
            rows += [r for r in csv.DictReader(open(f)) if r.get('iou')]
    agg = defaultdict(list)
    for r in rows:
        agg[(r['group'], r['variant'])].append(r)
    out = []
    for (grp, var), rs in agg.items():
        m = lambda k: round(float(np.mean([float(r[k]) for r in rs])), 3)
        out.append(dict(group=grp, variant=var, scenes=len(rs), iou=m('iou'), precision=m('precision'),
                        recall=m('recall'), **({'total_s': m('total_s')} if rs[0].get('total_s') else {})))
    write(OUT / 'summary.csv', OUT / 'summary.md', out)
    print((OUT / 'summary.md').read_text())


def main():
    scenes = sorted(p.name.split('__')[0] for p in (OUT / 'runs').glob('*__base') if (p / 'eval.json').exists())
    import sys
    if '--flashsplat' in sys.argv:          # add/refresh only the FlashSplat rows, keep the rest of posthoc.csv
        old = [r for r in csv.DictReader(open(OUT / 'posthoc.csv')) if r['group'] != 'flashsplat']
        rows = old + [r for s in scenes for r in scene_rows(s, only_fs=True)]
    else:
        rows = [r for s in scenes for r in scene_rows(s)]
    write(OUT / 'posthoc.csv', OUT / 'posthoc.md', rows)
    summary()


if __name__ == '__main__':
    main()
