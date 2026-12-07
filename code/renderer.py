""" CPU 3D Gaussian Splatting renderer (EWA projection + front-to-back alpha compositing).

Derived from splat-thumbnailer/main.py. Adds what extraction needs: global Gaussian
indices from projection, and per-Gaussian contribution weights inside a 2D mask.
"""
import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id

BAND = 8  # rows per parallel band


# ---------------------------------------------------------------- I/O

# tau: Gaussians below this opacity are skipped by every render (0.05 default; env override for the tau ablation)
MIN_OPACITY = float(__import__('os').environ.get('OSAM_MIN_OPACITY', 0.05))

def read_splat(path):
    """ antimatter15 .splat -> (raw uint8 [N,32], (positions, scales, colors, rotations)).
    raw is kept so extracted subsets can be written back byte-exact. """
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 32)
    positions = raw[:, :12].copy().view(np.float32)
    scales = raw[:, 12:24].copy().view(np.float32)
    colors = raw[:, 24:28]
    rotations = (raw[:, 28:].astype(np.float32) - 128) / 128  # wxyz
    return raw, (positions, scales, colors, rotations)


def write_splat(path, raw_rows):
    np.ascontiguousarray(raw_rows, dtype=np.uint8).tofile(path)


def subset(splats, keep):
    return tuple(a[keep] for a in splats)


# ---------------------------------------------------------------- camera

def look_at(position, target, up):
    """ World->camera 4x4 (camera looks down -z). """
    position, target, up = (np.asarray(v, float) for v in (position, target, up))
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
    view[:3, 3] = -view[:3, :3] @ position
    return view


def focal_px(fov_deg, image_height):
    return 0.5 * image_height / np.tan(np.radians(fov_deg) / 2)


# ---------------------------------------------------------------- projection

def quat_to_matrix(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y),
        2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y),
    ], axis=1).reshape(-1, 3, 3)


def project(splats, view, focal, w, h, near=0.2, min_opacity=MIN_OPACITY):
    """ EWA-project to 2D, sorted front-to-back.
    Returns (gidx, xs, ys, conics, radii, rgb, opacity); gidx = index into the input splats. """
    positions, scales, colors, rotations = splats
    R, t = view[:3, :3], view[:3, 3]

    cam = positions @ R.T + t
    depth = -cam[:, 2]
    idx = np.flatnonzero((depth > near) & (colors[:, 3] >= min_opacity * 255))
    cam, depth = cam[idx], depth[idx]

    M = quat_to_matrix(rotations[idx]) * scales[idx][:, None, :]
    cov_cam = R @ (M @ M.transpose(0, 2, 1)) @ R.T
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = focal / depth
    J[:, 0, 2] = focal * cam[:, 0] / depth**2
    J[:, 1, 1] = -focal / depth
    J[:, 1, 2] = -focal * cam[:, 1] / depth**2
    cov2d = J @ cov_cam @ J.transpose(0, 2, 1)
    cov2d[:, 0, 0] += 0.3
    cov2d[:, 1, 1] += 0.3

    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    with np.errstate(divide='ignore', invalid='ignore'):
        conics = np.stack([c / det, -b / det, a / det], axis=1)
    radii = 3 * np.sqrt(0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c)**2 + b * b, 0)))

    xs = w / 2 + focal * cam[:, 0] / depth
    ys = h / 2 - focal * cam[:, 1] / depth

    # centre within 1.2x frustum (as web viewers do)
    ok = (det > 0) & (np.abs(xs - w / 2) < 0.6 * w) & (np.abs(ys - h / 2) < 0.6 * h)
    sel = np.flatnonzero(ok)[np.argsort(depth[ok], kind='stable')]
    g = idx[sel]
    return (g, xs[sel], ys[sel], conics[sel], radii[sel],
            colors[g, :3].astype(np.float32) / 255, colors[g, 3].astype(np.float32) / 255)


# ---------------------------------------------------------------- rasterisation

@njit(fastmath=True, cache=True)
def _splat_bounds(x, y, r, band_lo, band_hi, w):
    return (max(0, int(x - r)), min(w - 1, int(x + r)),
            max(band_lo, int(y - r)), min(band_hi, int(y + r)))


@njit(fastmath=True, cache=True, parallel=True)
def _rasterize(xs, ys, conics, radii, rgb, opacity, w, h, background):
    image = np.zeros((h, w, 3), dtype=np.float32)
    T = np.ones((h, w), dtype=np.float32)
    for b in prange((h + BAND - 1) // BAND):
        lo = b * BAND
        hi = min(h - 1, lo + BAND - 1)
        for k in range(xs.shape[0]):
            x0, x1, y0, y1 = _splat_bounds(xs[k], ys[k], radii[k], lo, hi, w)
            if y0 > y1:
                continue
            ca, cb, cc = conics[k, 0], conics[k, 1], conics[k, 2]
            for j in range(y0, y1 + 1):
                dy = j + 0.5 - ys[k]
                for i in range(x0, x1 + 1):
                    if T[j, i] < 1e-4:
                        continue
                    dx = i + 0.5 - xs[k]
                    power = -0.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                    if power > 0:
                        continue
                    alpha = min(0.99, opacity[k] * np.exp(power))
                    if alpha < 1 / 255:
                        continue
                    wt = alpha * T[j, i]
                    for ch in range(3):
                        image[j, i, ch] += wt * rgb[k, ch]
                    T[j, i] *= 1 - alpha
    for j in range(h):
        for i in range(w):
            for ch in range(3):
                image[j, i, ch] += T[j, i] * background
    return image


@njit(fastmath=True, cache=True, parallel=True)
def _contributions(xs, ys, conics, radii, opacity, mask, w, h, n_threads):
    """ Per-Gaussian blending weight (alpha * T) summed inside the mask and over all pixels.
    Same compositing order as _rasterize, so weights match what the renderer shows. """
    acc_in = np.zeros((n_threads, xs.shape[0]))
    acc_all = np.zeros((n_threads, xs.shape[0]))
    T = np.ones((h, w), dtype=np.float32)
    for b in prange((h + BAND - 1) // BAND):
        tid = get_thread_id()
        lo = b * BAND
        hi = min(h - 1, lo + BAND - 1)
        for k in range(xs.shape[0]):
            x0, x1, y0, y1 = _splat_bounds(xs[k], ys[k], radii[k], lo, hi, w)
            if y0 > y1:
                continue
            ca, cb, cc = conics[k, 0], conics[k, 1], conics[k, 2]
            for j in range(y0, y1 + 1):
                dy = j + 0.5 - ys[k]
                for i in range(x0, x1 + 1):
                    if T[j, i] < 1e-4:
                        continue
                    dx = i + 0.5 - xs[k]
                    power = -0.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                    if power > 0:
                        continue
                    alpha = min(0.99, opacity[k] * np.exp(power))
                    if alpha < 1 / 255:
                        continue
                    wt = alpha * T[j, i]
                    acc_all[tid, k] += wt
                    if mask[j, i]:
                        acc_in[tid, k] += wt
                    T[j, i] *= 1 - alpha
    return acc_in.sum(axis=0), acc_all.sum(axis=0)


@njit(fastmath=True, cache=True, parallel=True)
def _top_contributor(xs, ys, conics, radii, opacity, w, h):
    """ Per pixel: index (into the projected list) of the Gaussian with the largest
    blending weight, -1 where nothing contributes. """
    ids = np.full((h, w), -1, dtype=np.int64)
    best = np.zeros((h, w), dtype=np.float32)
    T = np.ones((h, w), dtype=np.float32)
    for b in prange((h + BAND - 1) // BAND):
        lo = b * BAND
        hi = min(h - 1, lo + BAND - 1)
        for k in range(xs.shape[0]):
            x0, x1, y0, y1 = _splat_bounds(xs[k], ys[k], radii[k], lo, hi, w)
            if y0 > y1:
                continue
            ca, cb, cc = conics[k, 0], conics[k, 1], conics[k, 2]
            for j in range(y0, y1 + 1):
                dy = j + 0.5 - ys[k]
                for i in range(x0, x1 + 1):
                    if T[j, i] < 1e-4:
                        continue
                    dx = i + 0.5 - xs[k]
                    power = -0.5 * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                    if power > 0:
                        continue
                    alpha = min(0.99, opacity[k] * np.exp(power))
                    if alpha < 1 / 255:
                        continue
                    wt = alpha * T[j, i]
                    if wt > best[j, i]:
                        best[j, i] = wt
                        ids[j, i] = k
                    T[j, i] *= 1 - alpha
    return ids


# ---------------------------------------------------------------- public API

def top_ids(splats, view, focal, w, h, near=0.2, min_opacity=MIN_OPACITY):
    """ int64 [h, w] global Gaussian index of each pixel's dominant contributor (-1 = none). """
    g, xs, ys, conics, radii, _, opacity = project(splats, view, focal, w, h, near, min_opacity)
    ids = _top_contributor(xs, ys, conics, radii, opacity, w, h)
    return np.where(ids >= 0, g[np.maximum(ids, 0)], -1)



def render(splats, view, focal, w=800, h=600, near=0.2, supersample=2, min_opacity=MIN_OPACITY, background=1.0):
    """ float32 [h, w, 3] in [0, 1]. focal is for the output resolution. """
    s = supersample
    g, *p = project(splats, view, focal * s, w * s, h * s, near, min_opacity)
    img = _rasterize(*p, w * s, h * s, background)
    return np.clip(img.reshape(h, s, w, s, 3).mean(axis=(1, 3)), 0, 1)


def mask_weights(splats, view, focal, mask, near=0.2, min_opacity=MIN_OPACITY):
    """ For a boolean mask [h, w]: (gidx, w_in, w_all) per visible Gaussian. """
    h, w = mask.shape
    g, xs, ys, conics, radii, _, opacity = project(splats, view, focal, w, h, near, min_opacity)
    w_in, w_all = _contributions(xs, ys, conics, radii, opacity, mask, w, h, get_num_threads())
    return g, w_in, w_all


def to_uint8(img):
    return np.round(img * 255).astype(np.uint8)
