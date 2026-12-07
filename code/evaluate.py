""" Score an OSAM-GS run against hand ground truth (annotate.py), NVOS / SPIn-NeRF style.

Predicted mask per eval view = pixels where the extracted Gaussians make up >= 50% of the
rendered colour of the *full* scene (object white, everything else black), i.e. the visible
part of the object, which is what the hand masks contain.

  python evaluate.py <run_dir> <gt_dir>      -> prints and writes <run_dir>/eval.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import renderer as R


def predicted_masks(splats, keep, gt, views):
    p, s, c, r = splats
    c = c.copy()
    c[:, :3] = np.where(keep[:, None], 255, 0).astype(c.dtype)
    focal = R.focal_px(gt['fov'], gt['height'])
    return [R.render((p, s, c, r), np.asarray(v), focal, gt['width'], gt['height'], background=0.0)[..., 0] >= 0.5
            for v in (gt['views'][k] for k in views)]


def scores(pred, gt_mask):
    inter, union = (pred & gt_mask).sum(), (pred | gt_mask).sum()
    return dict(iou=float(inter / max(union, 1)), acc=float((pred == gt_mask).mean()),
                precision=float(inter / max(pred.sum(), 1)), recall=float(inter / max(gt_mask.sum(), 1)))


def evaluate(run_dir, gt_dir, splats=None, views=(1, 2, 3)):
    """ Scored on held-out views only; view 0 is the reference-view prompt. """
    run_dir, gt_dir = Path(run_dir), Path(gt_dir)
    gt = json.loads((gt_dir / 'gt.json').read_text())
    splats = splats or R.read_splat(gt['splat'])[1]
    keep = np.load(run_dir / 'persistent_map.npz')['keep']
    preds = predicted_masks(splats, keep, gt, views)
    per_view = [dict(view=k, **scores(pm, np.asarray(Image.open(gt_dir / f'mask_{k}.png')) > 127))
                for k, pm in zip(views, preds)]
    res = {k: float(np.mean([v[k] for v in per_view])) for k in ('iou', 'acc', 'precision', 'recall')}
    res['per_view'] = per_view
    for k, pm in zip(views, preds):
        Image.fromarray(pm.astype(np.uint8) * 255).save(run_dir / f'eval_pred_{k}.png')
    (run_dir / 'eval.json').write_text(json.dumps(res, indent=1))
    return res


def _self_check():
    a = np.zeros((10, 10), bool); a[2:6, 2:6] = True
    b = np.zeros((10, 10), bool); b[4:8, 2:6] = True
    s = scores(a, b)
    assert abs(s['iou'] - 8 / 24) < 1e-9 and s['precision'] == 0.5 and s['recall'] == 0.5, s
    assert scores(a, a)['iou'] == 1.0


if __name__ == '__main__':
    _self_check()
    if len(sys.argv) == 3:
        r = evaluate(*sys.argv[1:])
        print(json.dumps({k: round(v, 4) for k, v in r.items() if k != 'per_view'}))
