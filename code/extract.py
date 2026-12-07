""" Object extraction from a 3D Gaussian Splatting scene using SAM 2.

Pipeline
  1. Discovery: render random views aimed at the scene centre, run SAM 2 automatic
     segmentation, lift every mask to a set of Gaussians, and link masks across views
     by their co-visible Gaussian overlap (IoU). The object seen consistently in the
     most views is selected.
  2. Orbit: place a camera orbit (>= 270 deg) around the selected object.
  3. Tracking: SAM 2 video predictor segments the object through the orbit, prompted
     once on the first frame with the mask of the object's seed Gaussians.
  4. Persistent map: every orbit mask is lifted back onto the Gaussians by their
     exact blending weights (alpha * T); weights accumulate over all frames.
  5. Extraction: Gaussians whose accumulated in-mask weight fraction >= threshold are
     written to a new .splat file (byte-exact copies of the input rows).

Usage:  python extract.py scene.splat --out ../output/scene
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import renderer as R

W, H, FOV = 800, 600, 70.0


def progress(stage, k, n):
    """ Machine-readable progress line, parsed by sweep_images.py for its progress bar. """
    print(f'PROGRESS {stage} {k} {n}', flush=True)


# ---------------------------------------------------------------- geometry helpers

def basis(up):
    up = np.asarray(up, float) / np.linalg.norm(up)
    a = np.array([1., 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1., 0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    return up, e1, np.cross(up, e1)


def orbit_position(center, up, azim, elev, dist):
    """ Camera position at azimuth/elevation (radians) around center; elevation is towards `up`. """
    u, e1, e2 = basis(up)
    d = np.cos(elev) * (np.cos(azim) * e1 + np.sin(azim) * e2) + np.sin(elev) * u
    return np.asarray(center, float) + dist * d


def scene_center(splats):
    p, _, c, _ = splats
    return np.median(p[c[:, 3] >= 128], axis=0)


# ---------------------------------------------------------------- SAM 2 (imported lazily)

def _autocast():
    import torch
    return torch.autocast('cuda', dtype=torch.bfloat16) if torch.cuda.is_available() else torch.autocast('cpu', enabled=False)


# Short aliases for the SAM 2.1 family (all share the sam2 API). Any HF model id also works.
# ponytail: SAM 3 / EdgeTAM / EfficientTAM need their own packages; add loaders when benchmarked.
SAM_MODELS = {
    'sam2.1-t': 'facebook/sam2.1-hiera-tiny',
    'sam2.1-s': 'facebook/sam2.1-hiera-small',
    'sam2.1-b+': 'facebook/sam2.1-hiera-base-plus',
    'sam2.1-l': 'facebook/sam2.1-hiera-large',
}


def load_auto_masker(model):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    return SAM2AutomaticMaskGenerator.from_pretrained(
        SAM_MODELS.get(model, model), points_per_side=32, points_per_batch=16,
        pred_iou_thresh=0.8, stability_score_thresh=0.9)


def track_video(frames_dir, mask, model, n_frames, box=None):
    """ -> (masks, presence): presence = sigmoid(max mask logit), SAM 2's own is-the-object-here signal
    (logits are pushed far negative when its occlusion head says the object is absent). """
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    predictor = SAM2VideoPredictor.from_pretrained(SAM_MODELS.get(model, model))
    masks, presence = [np.zeros((H, W), bool)] * n_frames, np.zeros(n_frames)
    with torch.inference_mode(), _autocast():
        state = predictor.init_state(video_path=str(frames_dir))
        if box is None:
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=mask)
        else:   # ablation: the original box prompt (ambiguous for multi-part objects)
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=np.asarray(box, np.float32))
        for f, _, logits in predictor.propagate_in_video(state):
            masks[f] = (logits[0, 0] > 0).cpu().numpy()
            presence[f] = torch.sigmoid(logits[0, 0].float().max()).item()
    del predictor
    torch.cuda.empty_cache()
    return masks, presence


# ---------------------------------------------------------------- visibility gates

def geometric_scores(splats, views, masks, center, radius, near, min_px=200):
    """ Per frame: fraction of mask pixels whose dominant Gaussian lies within 1.5 radii of the object.
    Low = the mask drifted onto something else. An empty mask scores 1 only if the object's
    Gaussians are (almost) not visible anyway, else 0 (tracking lost). """
    positions, focal = splats[0], R.focal_px(FOV, H)
    scores = np.zeros(len(views))
    for k, (view, m) in enumerate(zip(views, masks)):
        ids = R.top_ids(splats, view, focal, W, H, near)
        near_obj = np.zeros(ids.shape, bool)
        valid = ids >= 0
        near_obj[valid] = np.linalg.norm(positions[ids[valid]] - center, axis=1) <= 1.5 * radius
        if m.sum() == 0:
            scores[k] = float(near_obj.sum() < min_px)
        else:
            scores[k] = near_obj[m].mean()
    return scores


def _crop(img, mask, pad=0.1):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    px, py = int((x1 - x0) * pad) + 2, int((y1 - y0) * pad) + 2
    return Image.fromarray(img[max(0, y0 - py):y1 + py, max(0, x0 - px):x1 + px])


def clip_scores(frames, masks, pos_crops, neg_crops, model_id='openai/clip-vit-base-patch32'):
    """ Few-shot CLIP: P(frame crop shows the object) from mean cosine similarity to positive
    reference crops (the object in discovery views) vs negatives (other discovered masks). """
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, proc = CLIPModel.from_pretrained(model_id).to(dev).eval(), CLIPProcessor.from_pretrained(model_id)

    @torch.inference_mode()
    def embed(images):
        e = model.get_image_features(**proc(images=images, return_tensors='pt').to(dev))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    pos, neg = embed(pos_crops), embed(neg_crops)
    scores = np.zeros(len(frames))
    for k, (img, m) in enumerate(zip(frames, masks)):
        crop = _crop(img, m)
        if crop is None:
            continue
        e = embed([crop])
        logits = 100 * torch.stack([(e @ pos.T).mean(), (e @ neg.T).mean()])
        scores[k] = torch.softmax(logits, 0)[0].item()
    del model
    torch.cuda.empty_cache()
    return scores


# ---------------------------------------------------------------- stage 1: discovery

def discover(splats, center, up, n_views, radius, rng, masker, out, min_area=0.002, max_area=0.25):
    """ Random views aimed at the centre -> SAM masks, each lifted to a set of Gaussian ids. """
    focal = R.focal_px(FOV, H)
    views, vis, masks = [], [], []
    for v in range(n_views):
        az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(10, 35))
        view = R.look_at(orbit_position(center, up, az, el, radius), center, up)
        img = R.to_uint8(R.render(splats, view, focal, W, H))
        ids = R.top_ids(splats, view, focal, W, H)
        Image.fromarray(img).save(out / f'discovery_{v:02d}.jpg', quality=95)
        with _autocast():
            sam = masker.generate(img)
        views.append(dict(view=view, az=az, el=el, image=img))
        vis.append(np.unique(ids[ids >= 0]))
        for m in sam:
            seg = m['segmentation']
            if not min_area <= seg.mean() <= max_area:
                continue
            g = np.unique(ids[seg & (ids >= 0)])
            if len(g) >= 20:
                masks.append(dict(view=v, gids=g, area=float(seg.mean()), seg=np.packbits(seg)))
        print(f'  discovery view {v + 1}/{n_views}: {len(sam)} SAM masks')
        progress('discovery', v + 1, n_views)
    return views, vis, masks


def cluster_masks(masks, vis, n_gauss, min_iou=0.5, min_common=30):
    """ Link masks from different views whose co-visible Gaussian sets overlap.
    IoU(A, B) = |A ∩ B| / (|A ∩ V_j| + |B ∩ V_i| - |A ∩ B|), A from view i, B from view j.
    Returns connected components as lists of mask indices. """
    n = len(masks)
    view_of = np.array([m['view'] for m in masks])
    M = sparse.csr_matrix((np.ones(sum(len(m['gids']) for m in masks)),
                           np.concatenate([m['gids'] for m in masks]),
                           np.cumsum([0] + [len(m['gids']) for m in masks])), shape=(n, n_gauss))
    V = sparse.csr_matrix((np.ones(sum(len(v) for v in vis)), np.concatenate(vis),
                           np.cumsum([0] + [len(v) for v in vis])), shape=(len(vis), n_gauss))
    iou = np.zeros((n, n), np.float32)
    for i in range(len(vis)):
        for j in range(i + 1, len(vis)):
            a, b = np.flatnonzero(view_of == i), np.flatnonzero(view_of == j)
            if not len(a) or not len(b):
                continue
            inter = (M[a] @ M[b].T).toarray()
            sa = (M[a] @ V[j].T).toarray()        # |A ∩ V_j|
            sb = (M[b] @ V[i].T).toarray().T      # |B ∩ V_i|
            union = sa + sb - inter
            ok = (sa >= min_common) & (sb >= min_common) & (union > 0)
            iou[np.ix_(a, b)] = np.where(ok, inter / np.maximum(union, 1), 0)
    adj = sparse.csr_matrix(np.maximum(iou, iou.T) >= min_iou)
    _, labels = connected_components(adj, directed=False)
    return [np.flatnonzero(labels == c) for c in np.unique(labels)], iou


def pick_object(comps, masks, positions, n_gauss, n_views_total, scene_c, max_radius,
                target=None, max_frac=0.1):
    """ Pick the discovered object.

    Consistency is a requirement, not the score: a candidate must be seen in >= half the views
    (min 2). Room structure (walls, floor) is also seen in every view, so candidates larger than
    `max_radius` are dropped. Among the rest, the one closest to the scene centre wins
    (the discovery cameras all aim there), with more views as the tie-break.
    """
    cands = []
    need = max(2, int(np.ceil(0.5 * n_views_total)))
    for c in comps:
        n_views = len({masks[k]['view'] for k in c})
        gids, counts = np.unique(np.concatenate([masks[k]['gids'] for k in c]), return_counts=True)
        if n_views < need or len(gids) > max_frac * n_gauss:
            continue
        seed = gids[counts >= 2] if (counts >= 2).sum() >= 50 else gids
        center = np.median(positions[seed], axis=0)
        radius = object_extent(positions, seed, center)
        if radius > max_radius:
            continue
        cands.append(dict(members=c, n_views=n_views, seed=seed, center=center, radius=radius,
                          dist=float(np.linalg.norm(center - scene_c)),
                          area=float(np.mean([masks[k]['area'] for k in c]))))
    if not cands:
        raise SystemExit(f'No object seen in >= {need} views with radius <= {max_radius:.2f}; '
                         'try more --views, --max-obj-radius or --target.')
    if target is not None:
        return min(cands, key=lambda d: np.linalg.norm(d['center'] - target)), cands
    return min(cands, key=lambda d: (d['dist'], -d['n_views'])), cands


def seed_from_prompt(splats, view, mask, up, near=0.2):
    """ User prompt (as NVOS's reference-view scribble): one camera + a 2D mask of the object.
    Seed = Gaussians that dominate a mask pixel; the orbit starts at the reference camera's azimuth. """
    ids = R.top_ids(splats, view, R.focal_px(FOV, H), W, H, near)[mask]
    seed = np.unique(ids[ids >= 0])
    if len(seed) < 20:
        raise SystemExit('Prompt mask covers too few Gaussians.')
    center = np.median(splats[0][seed], axis=0)
    cam = -view[:3, :3].T @ view[:3, 3]
    _, e1, e2 = basis(up)
    az0 = float(np.arctan2((cam - center) @ e2, (cam - center) @ e1))
    return dict(center=center, seed=seed, n_views=1, members=[]), az0


def object_extent(positions, seed, center):
    d = np.linalg.norm(positions[seed] - center, axis=1)
    return float(np.percentile(d, 90))


# ---------------------------------------------------------------- stage 2-4: orbit, tracking, lifting

def orbit_views(center, radius, up, n_frames, arc_deg, elev_deg, az0):
    dist = radius / np.sin(np.radians(FOV) / 2 * 0.6)  # object fills ~60% of the vertical FOV
    step = np.radians(arc_deg) / (n_frames if arc_deg >= 360 else n_frames - 1)
    views = [R.look_at(orbit_position(center, up, az0 + k * step, np.radians(elev_deg), dist), center, up)
             for k in range(n_frames)]
    return views, dist


def prompt_mask(splats, view, seed, near):
    """ Mask prompt for SAM 2: pixels whose dominant Gaussian belongs to the object seed (small holes closed).
    A box prompt is ambiguous (SAM 2 picked the stand inside the bonsai's box); a mask is not. """
    from scipy.ndimage import binary_closing
    mask = np.isin(R.top_ids(splats, view, R.focal_px(FOV, H), W, H, near), seed)
    if mask.sum() < 20:
        raise SystemExit('Object seed is not visible in the first orbit frame.')
    return binary_closing(mask, iterations=3)


def lift(splats, views, masks, near):
    """ Persistent map: per-Gaussian blending weight inside the object mask vs. in total, over all views. """
    n = len(splats[0])
    w_in, w_all = np.zeros(n), np.zeros(n)
    focal = R.focal_px(FOV, H)
    for k, (view, m) in enumerate(zip(views, masks)):
        g, a, b = R.mask_weights(splats, view, focal, m, near)
        w_in[g] += a
        w_all[g] += b
        progress('lifting', k + 1, len(views))
    return w_in, w_all


def select(w_in, w_all, positions, center, radius, p_min=0.5, w_min=0.05, guard=3.0):
    p = np.divide(w_in, w_all, out=np.zeros_like(w_in), where=w_all > 0)
    near_obj = np.linalg.norm(positions - center, axis=1) <= guard * radius
    return (w_all >= w_min) & (p >= p_min) & near_obj, p


# ---------------------------------------------------------------- figures

def overlay(img, mask, color=(255, 40, 40)):
    out = img.astype(np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * np.array(color)
    return out.astype(np.uint8)


def sheet(images, cols, path, scale=0.5):
    tiles = [Image.fromarray(i).resize((int(W * scale), int(H * scale))) for i in images]
    rows = (len(tiles) + cols - 1) // cols
    s = Image.new('RGB', (cols * tiles[0].width, rows * tiles[0].height), 'white')
    for k, t in enumerate(tiles):
        s.paste(t, ((k % cols) * t.width, (k // cols) * t.height))
    s.save(path, quality=92)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('splat')
    ap.add_argument('--out', default='../output/run')
    ap.add_argument('--up', type=float, nargs=3, default=(0, -1, 0), help='scene up vector (COLMAP: 0 -1 0)')
    ap.add_argument('--center', type=float, nargs=3, help='discovery look-at point (default: median of opaque Gaussians)')
    ap.add_argument('--target', type=float, nargs=3, help='pick the discovered object nearest to this point')
    ap.add_argument('--views', type=int, default=12, help='random discovery views')
    ap.add_argument('--disc-radius', type=float, default=4.0, help='discovery camera distance from centre')
    ap.add_argument('--max-obj-radius', type=float, default=None,
                    help='drop discovered candidates larger than this (default 0.3 x --disc-radius)')
    ap.add_argument('--frames', type=int, default=72, help='orbit frames')
    ap.add_argument('--arc', type=float, default=360, help='orbit arc in degrees (>= 270)')
    ap.add_argument('--elev', type=float, default=25, help='orbit elevation in degrees')
    ap.add_argument('--near-margin', type=float, default=1.5,
                    help='orbit near plane = distance - margin * object radius (clips occluders)')
    ap.add_argument('--p-min', type=float, default=0.5, help='min in-mask weight fraction to keep a Gaussian')
    ap.add_argument('--discovery-model', default='sam2.1-l', help=f'SAM for discovery: {", ".join(SAM_MODELS)} or HF id')
    ap.add_argument('--track-model', default='sam2.1-l', help='SAM 2 video model for orbit tracking')
    ap.add_argument('--visibility', default='geometric,sam',
                    help='comma list of per-frame gates, all must pass: geometric, sam, clip ("none" = keep all)')
    ap.add_argument('--vis-thr', type=float, default=0.5, help='threshold for every visibility gate')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--discovery-only', action='store_true', help='stop after discovery (for view-count sweeps)')
    ap.add_argument('--allow-short-arc', action='store_true', help='permit --arc < 270 (ablation only)')
    ap.add_argument('--prompt', help='annotate.py folder: use view 0 + mask_0.png as the user prompt '
                    '(reference-view protocol; skips discovery)')
    ap.add_argument('--prompt-type', choices=('mask', 'box'), default='mask',
                    help='how SAM 2 is prompted on the first orbit frame (box = ablation)')
    ap.add_argument('--discovery-from', help='reuse discovery.npz from an earlier run dir (skips stage 1; '
                                              'keeps the object fixed for image-count sweeps)')
    args = ap.parse_args()
    if args.arc < 270 and not args.allow_short_arc:
        ap.error('--arc must be >= 270 degrees')

    out = Path(args.out)
    (out / 'orbit_frames').mkdir(parents=True, exist_ok=True)
    timings, t0 = {}, time.perf_counter()
    rng = np.random.default_rng(args.seed)

    raw, splats = R.read_splat(args.splat)
    positions, n = splats[0], len(raw)
    center = np.asarray(args.center) if args.center else scene_center(splats)
    print(f'{n} Gaussians, discovery centre {np.round(center, 3)}')

    if args.prompt:
        g = json.loads((Path(args.prompt) / 'gt.json').read_text())
        mask = np.asarray(Image.open(Path(args.prompt) / 'mask_0.png')) > 127
        obj, az0 = seed_from_prompt(splats, np.asarray(g['views'][0]), mask, args.up)
        radius, masks, cands, views = object_extent(positions, obj['seed'], obj['center']), [], [], []
        print(f'  prompt from {args.prompt} view 0: {len(obj["seed"])} seed Gaussians, '
              f'centre {np.round(obj["center"], 3)}, radius {radius:.3f}')
    elif args.discovery_from:
        d = np.load(Path(args.discovery_from) / 'discovery.npz')
        obj = dict(center=d['center'], seed=d['seed'], n_views=int(d['n_views']), members=[])
        radius, az0, masks, cands, views = float(d['radius']), float(d['az0']), [], [], []
        if 'clip' in args.visibility:
            raise SystemExit('--visibility clip needs the discovery crops; run without --discovery-from')
        print(f'  reusing discovery from {args.discovery_from}: centre {np.round(obj["center"], 3)}')
    else:
        # 1. discovery
        t = time.perf_counter()
        masker = load_auto_masker(args.discovery_model)
        views, vis, masks = discover(splats, center, args.up, args.views, args.disc_radius, rng, masker, out)
        del masker
        import torch
        torch.cuda.empty_cache()  # free the image model before the video predictor loads
        comps, _ = cluster_masks(masks, vis, n)
        max_r = args.max_obj_radius or 0.3 * args.disc_radius
        obj, cands = pick_object(comps, masks, positions, n, args.views, center, max_r,
                                 np.asarray(args.target) if args.target else None)
        radius = obj['radius']
        timings['discovery_s'] = time.perf_counter() - t
        print(f'  {len(masks)} masks -> {len(cands)} multi-view objects; picked one seen in {obj["n_views"]} views, '
              f'centre {np.round(obj["center"], 3)}, radius {radius:.3f}')
        member_view = {masks[k]['view']: k for k in obj['members']}
        sheet([overlay(v['image'], np.unpackbits(masks[member_view[i]]['seg'])[:H * W].reshape(H, W).astype(bool))
               if i in member_view else v['image'] for i, v in enumerate(views)], 4, out / 'fig_discovery.jpg')

        best = max(obj['members'], key=lambda k: masks[k]['area'])
        az0 = views[masks[best]['view']]['az']
    np.savez(out / 'discovery.npz', center=obj['center'], seed=obj['seed'], radius=radius, az0=az0,
             n_views=obj['n_views'])
    if args.discovery_only:
        (out / 'summary.json').write_text(json.dumps(dict(
            discovery=dict(views=args.views, masks=len(masks), candidates=len(cands), picked_views=obj['n_views']),
            object=dict(center=obj['center'].round(4).tolist(), radius=round(radius, 4)),
            timings={k: round(v, 2) for k, v in timings.items()}), indent=2))
        return

    # 2. orbit, starting from the discovery view that saw the object largest
    t = time.perf_counter()
    orbit, dist = orbit_views(obj['center'], radius, args.up, args.frames, args.arc, args.elev, az0)
    near = max(0.2, dist - args.near_margin * radius)
    focal = R.focal_px(FOV, H)
    frames = []
    for k, view in enumerate(orbit):
        img = R.to_uint8(R.render(splats, view, focal, W, H, near=near))
        Image.fromarray(img).save(out / 'orbit_frames' / f'{k:05d}.jpg', quality=95)
        frames.append(img)
        progress('render', k + 1, len(orbit))
    timings['orbit_render_s'] = time.perf_counter() - t

    # 3. tracking
    t = time.perf_counter()
    pmask = prompt_mask(splats, orbit[0], obj['seed'], near)
    ys, xs = np.nonzero(pmask)
    box = [int(np.percentile(xs, 2)), int(np.percentile(ys, 2)), int(np.percentile(xs, 98)), int(np.percentile(ys, 98))]
    progress('tracking', 0, 1)
    track, presence = track_video(out / 'orbit_frames', pmask, args.track_model, len(orbit),
                                  box if args.prompt_type == 'box' else None)
    progress('tracking', 1, 1)
    timings['tracking_s'] = time.perf_counter() - t

    # 3b. visibility gates: drop frames where the mask is unreliable before they vote
    t = time.perf_counter()
    gates = [g for g in args.visibility.split(',') if g and g != 'none']
    vis_scores = {}
    if 'geometric' in gates:
        vis_scores['geometric'] = geometric_scores(splats, orbit, track, obj['center'], radius, near)
    if 'sam' in gates:
        vis_scores['sam'] = presence
    if 'clip' in gates:
        seg = lambda k: np.unpackbits(masks[k]['seg'])[:H * W].reshape(H, W).astype(bool)
        others = [k for k in range(len(masks)) if k not in set(obj['members'])]
        neg_idx = rng.choice(others, min(20, len(others)), replace=False) if others else []
        vis_scores['clip'] = clip_scores(
            frames, track,
            [_crop(views[masks[k]['view']]['image'], seg(k)) for k in obj['members']],
            [_crop(views[masks[k]['view']]['image'], seg(k)) for k in neg_idx] or
            [Image.fromarray(views[0]['image'])])
    unknown = set(gates) - set(vis_scores)
    if unknown:
        raise SystemExit(f'unknown visibility gate(s): {unknown}')
    frame_ok = np.all([s >= args.vis_thr for s in vis_scores.values()], axis=0) if vis_scores \
        else np.ones(len(orbit), bool)
    timings['visibility_s'] = time.perf_counter() - t
    print(f'  visibility gates {gates or "none"}: kept {frame_ok.sum()}/{len(orbit)} frames')
    sheet([overlay(frames[k], track[k]) for k in range(0, len(orbit), max(1, len(orbit) // 12))][:12], 4,
          out / 'fig_orbit_masks.jpg')

    # 4. persistent map + 5. extraction
    t = time.perf_counter()
    kept = np.flatnonzero(frame_ok)
    w_in, w_all = lift(splats, [orbit[k] for k in kept], [track[k] for k in kept], near)
    keep, p = select(w_in, w_all, positions, obj['center'], radius, args.p_min)
    timings['lifting_s'] = time.perf_counter() - t
    np.savez_compressed(out / 'persistent_map.npz', w_in=w_in, w_all=w_all, p=p, keep=keep,
                        center=obj['center'], radius=radius, orbit_views=np.array(orbit),
                        frame_ok=frame_ok, sam_presence=presence,
                        **{f'vis_{g}': s for g, s in vis_scores.items()})
    R.write_splat(out / 'object.splat', raw[keep])

    progress('export', 0, 1)
    obj_splats = R.subset(splats, keep)
    previews = [R.to_uint8(R.render(obj_splats, orbit[k], focal, W, H)) for k in range(0, len(orbit), max(1, len(orbit) // 4))][:4]
    sheet(previews, 4, out / 'fig_object.jpg')
    gif = [Image.fromarray(R.to_uint8(R.render(obj_splats, v, focal, W, H, supersample=1))).resize((W // 2, H // 2))
           for v in orbit[::2]]
    gif[0].save(out / 'object_orbit.gif', save_all=True, append_images=gif[1:], duration=80, loop=0)

    timings['total_s'] = time.perf_counter() - t0
    summary = dict(input=str(args.splat), n_gaussians=int(n), n_extracted=int(keep.sum()),
                   discovery=dict(views=args.views, masks=len(masks), candidates=len(cands),
                                  picked_views=obj['n_views'], seed_gaussians=int(len(obj['seed']))),
                   object=dict(center=obj['center'].round(4).tolist(), radius=round(radius, 4)),
                   orbit=dict(frames=args.frames, arc_deg=args.arc, elev_deg=args.elev,
                              distance=round(float(dist), 4), near=round(float(near), 4), prompt_box=[int(v) for v in box], prompt_mask_px=int(pmask.sum())),
                   visibility=dict(gates=gates, threshold=args.vis_thr, frames_kept=int(frame_ok.sum()),
                                   mean_scores={g: round(float(s.mean()), 3) for g, s in vis_scores.items()}),
                   params=dict(p_min=args.p_min, discovery_model=args.discovery_model,
                               track_model=args.track_model, seed=args.seed),
                   timings={k: round(v, 2) for k, v in timings.items()})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    progress('export', 1, 1)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
