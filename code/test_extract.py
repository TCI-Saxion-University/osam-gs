""" SAM-free self-check: two Gaussian blobs (red, blue); colour masks stand in for SAM.
Run: python test_extract.py """
import numpy as np
import renderer as R
from extract import orbit_views, lift, select, cluster_masks, geometric_scores, W, H, FOV

rng = np.random.default_rng(0)


def blob(center, rgb, n=400):
    pos = (center + rng.normal(0, 0.25, (n, 3))).astype(np.float32)
    return pos, np.full((n, 3), 0.04, np.float32), np.tile([*rgb, 230], (n, 1)).astype(np.uint8)


(p1, s1, c1), (p2, s2, c2) = blob([0, 0, 0], (220, 30, 30)), blob([2.5, 0, 0], (30, 30, 220))
rot = np.tile([1, 0, 0, 0], (800, 1)).astype(np.float32)
splats = (np.vstack([p1, p2]), np.vstack([s1, s2]), np.vstack([c1, c2]), rot)
is_red = np.arange(800) < 400
up, focal = (0, -1, 0), R.focal_px(FOV, H)


def red_mask(view, near=0.2):
    img = R.render(splats, view, focal, W, H, near=near, supersample=1)
    return (img[..., 0] > 0.5) & (img[..., 2] < 0.4)


# orbit of >= 270 deg around the red blob; lifting must keep red, drop blue
views, dist = orbit_views(np.zeros(3), 0.5, up, 24, 360, 25, 0.0)
w_in, w_all = lift(splats, views, [red_mask(v) for v in views], near=0.2)
keep, p = select(w_in, w_all, splats[0], np.zeros(3), 0.5)
assert keep[is_red].mean() > 0.9, f'red recall {keep[is_red].mean():.2f}'
assert keep[~is_red].sum() == 0, f'{keep[~is_red].sum()} blue Gaussians leaked'

# cross-view linking: the red mask from two different views must end up in one component
masks, vis = [], []
for i, az in enumerate((0.3, 1.2)):
    from extract import orbit_position
    view = R.look_at(orbit_position(np.zeros(3), up, az, 0.3, 6.0), [1.25, 0, 0], up)
    ids = R.top_ids(splats, view, focal, W, H)
    vis.append(np.unique(ids[ids >= 0]))
    for sel in (red_mask(view), (ids >= 400)):   # red mask, blue mask
        masks.append(dict(view=i, gids=np.unique(ids[sel & (ids >= 0)])))
comps, iou = cluster_masks(masks, vis, 800, min_common=10)
assert any(set(c) == {0, 2} for c in comps), (comps, iou)
assert any(set(c) == {1, 3} for c in comps), (comps, iou)
# geometric visibility gate: right mask passes, drifted mask (blue blob) and lost track fail
v = views[:3]
good = [red_mask(x) for x in v]
drift = [(R.top_ids(splats, x, focal, W, H) >= 400) for x in v]
lost = [np.zeros((H, W), bool) for _ in v]
geo = lambda ms: geometric_scores(splats, v, ms, np.zeros(3), 0.5, 0.2)
assert (geo(good) > 0.9).all(), geo(good)
assert (geo(drift) < 0.1).all(), geo(drift)
assert (geo(lost) == 0).all(), geo(lost)
print('ok')

# object pick: a huge room-sized component seen everywhere loses to a compact object near the centre
from extract import pick_object
pos = np.vstack([rng.normal(0, 5, (300, 3)), rng.normal(0.2, 0.1, (100, 3)), rng.normal(3, 0.1, (100, 3))])
mk = lambda v, g: dict(view=v, gids=g, area=0.1)
room, obj, far = np.arange(300), np.arange(300, 400), np.arange(400, 500)
ms = [mk(v, room) for v in range(4)] + [mk(v, obj) for v in range(3)] + [mk(v, far) for v in range(4)]
comps = [list(range(0, 4)), list(range(4, 7)), list(range(7, 11))]
best, _ = pick_object(comps, ms, pos, 100000, 4, np.zeros(3), max_radius=1.0)
assert set(best['seed']) <= set(obj), best['center']
print('pick ok')
