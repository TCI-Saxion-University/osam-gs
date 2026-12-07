""" OSAM-GS hand ground truth, all scenes in one browser session.

  python annotate.py            -> http://127.0.0.1:8765   (all scenes in SCENES)
  python annotate.py kitchen    -> only some scenes

Per scene: in the overview, select the object (sets the 3D target), then mask it in 4 held-out
views around it (40 deg elevation, never used by the orbit). SAM 2.1-L proposes masks from clicks.
  left click / drag  = object      right click / drag = not object   (a drag lays a point every 20 px)
  u undo stroke   r reset view   Enter accept   <- / -> previous / next view
Click a scene in the top bar or a thumbnail to jump. Saved work is reloaded, so you can revisit.

Writes ../data/gt/<scene>/gt.json (target, cameras, clicks), view_k.jpg, mask_k.png.
Masks are the *visible* object in the full scene, as in NVOS / SPIn-NeRF.
Browser UI (stdlib http.server, localhost only): Tk/X11 aborts under Wayland + numba threads.
"""
import argparse
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

import renderer as R
from extract import FOV, H, W, orbit_position, scene_center

HERE = Path(__file__).parent
GT = HERE / '../data/gt'
EVAL_AZ = (45, 135, 225, 315)   # degrees; orbit frames start elsewhere and use 25 deg elevation
EVAL_ELEV = 40
UP = (0, -1, 0)
SCENES = {   # name: (splat, eval camera distance, what to click[, overview distance, default 1.6 x eval])
    'kitchen': ('../data/kitchen.splat', 2.5, 'the yellow Lego bulldozer'),
    'bonsai': ('../data/bonsai.splat', 3, 'the bonsai tree (with its pot)'),
    'counter': ('../data/counter.splat', 2.5, 'the potted plant'),
    'garden': ('../data/garden.splat', 4, 'the round table (without the vase on it)'),
    'truck': ('../data/truck.splat', 6, 'the truck', 6),   # large outdoor scene: far cameras end up in floaters
}

PAGE = """<!doctype html><title>OSAM-GS annotate</title>
<style>body{font-family:sans-serif;background:#222;color:#eee;margin:10px}
button{margin:2px;padding:4px 9px} .sc{background:#444;color:#eee;border:1px solid #666}
.cur{outline:2px solid #9cf} .ok{border-color:#3c3} .th{width:150px;margin:3px;cursor:pointer;border:3px solid #555}
.th.saved{border-color:#3c3} .th.here{outline:3px solid #9cf}</style>
<div id=scenes></div>
<div id=step style="font-size:14px;color:#9cf;margin-top:6px">loading ...</div>
<div id=msg style="font-size:19px;margin:4px 0 8px">loading ...</div>
<div>
 <button onclick="call('/key?k=prev')">&#9664; Prev view</button>
 <button onclick="call('/key?k=next')">Next view &#9654;</button>
 <button onclick="call('/key?k=u')">Undo (u)</button> <button onclick="call('/key?k=r')">Reset (r)</button>
 <button onclick="call('/key?k=enter')" style="font-weight:bold">Accept (Enter)</button>
 <button onclick="if(confirm('Pick a different object? Accepting a new one clears this scene\\'s masks.'))call('/key?k=overview')">Re-pick object</button>
 <span style="color:#aaa;margin-left:10px"><span style="color:#0f0">&#9632;</span> object
 <span style="color:#f33">&#9632;</span> not object <span style="color:#0ff">&#9632;</span> mask</span></div>
<div style="position:relative;display:inline-block;margin-top:6px">
<img id=im style="display:block;user-select:none" draggable=false>
<canvas id=cv width=800 height=600 style="position:absolute;left:0;top:0;cursor:crosshair"></canvas></div>
<div id=thumbs></div>
<script>
const $ = id => document.getElementById(id), im = $('im'), cv = $('cv'), ctx = cv.getContext('2d');
let busy = false;
async function call(url) {
  if (busy) return; busy = true; $('msg').textContent = 'working ...';
  const s = await (await fetch(url)).json(), t = Date.now();
  $('msg').textContent = s.msg; $('step').textContent = s.step;
  $('scenes').innerHTML = s.scenes.map(c => `<button class="sc ${c.done == c.total ? 'ok' : ''} ${c.name == s.scene ? 'cur' : ''}"
     onclick="call('/scene?name=${c.name}')">${c.name} ${c.done}/${c.total}${c.done == c.total ? ' &#10003;' : ''}</button>`).join('');
  $('thumbs').innerHTML = s.thumbs.map(th => `<img class="th ${th.saved ? 'saved' : ''} ${th.k == s.k ? 'here' : ''}"
     title="${th.k < 0 ? 'overview' : 'view ' + (th.k + 1)}" src="/thumb?k=${th.k}&t=${t}" onclick="call('/go?k=${th.k}')">`).join('');
  im.onload = () => ctx.clearRect(0, 0, 800, 600); im.src = '/img?' + t; busy = false;
}
// press and drag = a stroke of points (one every 20 px), sent to SAM once on release
let stroke = null;
const pos = e => { const r = cv.getBoundingClientRect(); return [Math.round(e.clientX - r.left), Math.round(e.clientY - r.top)]; };
function dot([x, y], b) { ctx.fillStyle = b ? '#0f0' : '#f33'; ctx.fillRect(x - 4, y - 4, 9, 9); }
cv.addEventListener('mousedown', e => {
  e.preventDefault(); if (busy) return;
  stroke = {b: e.button == 2 ? 0 : 1, pts: [pos(e)]}; dot(stroke.pts[0], stroke.b);
});
cv.addEventListener('mousemove', e => {
  if (!stroke) return;
  const p = pos(e), q = stroke.pts[stroke.pts.length - 1];
  if (Math.hypot(p[0] - q[0], p[1] - q[1]) >= 20) { stroke.pts.push(p); dot(p, stroke.b); }
});
document.addEventListener('mouseup', () => {
  if (!stroke) return;
  const s = stroke; stroke = null;
  call(`/click?b=${s.b}&p=` + s.pts.map(p => p.join(',')).join(';'));
});
cv.addEventListener('contextmenu', e => e.preventDefault());
document.addEventListener('keydown', e => {
  const k = {Enter: 'enter', ' ': 'enter', ArrowLeft: 'prev', ArrowRight: 'next', u: 'u', r: 'r'}[e.key];
  if (k) { e.preventDefault(); call('/key?k=' + k); }
});
call('/state');
</script>"""


def eval_views(target, up, dist):
    return [R.look_at(orbit_position(target, up, np.radians(a), np.radians(EVAL_ELEV), dist), target, up)
            for a in EVAL_AZ]


def overlay(img, mask, pts):
    out = img.astype(np.float32)
    out[mask] = 0.5 * out[mask] + 0.5 * np.array([0, 255, 255])
    out = out.astype(np.uint8)
    for (x, y), lab in pts:
        out[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = (0, 220, 0) if lab else (230, 0, 0)
    return out


def jpeg(img, size=None):
    im = Image.fromarray(img)
    if size:
        im = im.resize(size)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=90)
    return buf.getvalue()


_predictor = None


def predictor():
    global _predictor
    if _predictor is None:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _predictor = SAM2ImagePredictor.from_pretrained('facebook/sam2.1-hiera-large')
    return _predictor


def scene_status(name):
    g = GT / name / 'gt.json'
    d = json.loads(g.read_text()) if g.exists() else {}
    return dict(name=name, done=len(d.get('done', range(d.get('annotated', 0)))), total=len(EVAL_AZ))


class Scene:
    """ One scene: k = -1 is the overview (object pick), 0..3 the held-out views. """

    def __init__(self, name):
        self.name = name
        path, self.dist, self.hint, *ov = SCENES[name]
        self.splat = (HERE / path).resolve()
        self.splats = R.read_splat(self.splat)[1]
        self.focal = R.focal_px(FOV, H)
        self.out = GT / name
        self.out.mkdir(parents=True, exist_ok=True)
        c = scene_center(self.splats)
        self.overview = R.look_at(orbit_position(c, UP, 0.3, np.radians(30), ov[0] if ov else 1.6 * self.dist), c, UP)
        self.imgs, self.masks, self.pts, self.strokes, self._cache = {}, {}, {}, {}, (None, None)
        self.target, self.views, self.done = None, None, set()
        g = self.out / 'gt.json'
        if g.exists():   # reload saved work
            d = json.loads(g.read_text())
            self.target, self.views = np.asarray(d['target']), [np.asarray(v) for v in d['views']]
            self.done = set(d.get('done', range(d.get('annotated', 0))))
            for k in self.done:
                self.masks[k] = np.asarray(Image.open(self.out / f'mask_{k}.png')) > 127
            self.pts = {int(k): [((x, y), l) for x, y, l in v] for k, v in d.get('clicks', {}).items()}
        self.go(min(set(range(len(EVAL_AZ))) - self.done, default=0) if self.views else -1)

    # ---- view handling
    def view(self, k):
        return self.overview if k < 0 else self.views[k]

    def img(self, k):
        if k not in self.imgs:
            self.imgs[k] = R.to_uint8(R.render(self.splats, self.view(k), self.focal, W, H))
            if k >= 0:
                Image.fromarray(self.imgs[k]).save(self.out / f'view_{k}.jpg', quality=95)
        return self.imgs[k]

    def go(self, k):
        if k >= 0 and self.views is None:
            k = -1
        self.k = k
        predictor().set_image(self.img(k))
        self.strokes.setdefault(k, [])

    def cur_mask(self):
        """ Mask from the current clicks; a saved mask is shown until the view gets new clicks. """
        pts = self.pts.get(self.k, [])
        if not pts:
            return self.masks.get(self.k, np.zeros((H, W), bool))
        if self._cache[0] != (self.k, tuple(pts)):
            import torch
            with torch.inference_mode():
                m, _, _ = predictor().predict(point_coords=np.array([p for p, _ in pts], np.float32),
                                              point_labels=np.array([l for _, l in pts]), multimask_output=False)
            self._cache = ((self.k, tuple(pts)), m[0] > 0)
        return self._cache[1]

    # ---- actions
    def click(self, pts, lab):
        self.strokes[self.k].append(len(pts))
        self.pts[self.k] = self.pts.get(self.k, []) + [(p, lab) for p in pts]

    def key(self, k):
        n = len(EVAL_AZ)
        if k == 'u' and self.strokes[self.k]:
            self.pts[self.k] = self.pts[self.k][:-self.strokes[self.k].pop()]
        elif k == 'r':
            self.pts[self.k], self.strokes[self.k] = [], []
        elif k in ('prev', 'next') and self.views is not None:
            self.go(max(-1, self.k - 1) if k == 'prev' else min(n - 1, self.k + 1))
        elif k == 'overview':
            self.go(-1)
        elif k == 'enter':
            self.accept()

    def accept(self):
        if not self.pts.get(self.k):
            if self.k in self.masks or (self.k < 0 and self.views is not None):   # unchanged: move on
                self.go(min(self.k + 1, len(EVAL_AZ) - 1))
            return
        mask = self.cur_mask()
        if self.k < 0:   # 3D target = median position of the Gaussians under the overview mask
            ids = R.top_ids(self.splats, self.overview, self.focal, W, H)[mask]
            ids = ids[ids >= 0]
            if not len(ids):
                return
            self.target = np.median(self.splats[0][ids], axis=0)
            self.views = eval_views(self.target, UP, self.dist)
            self.imgs = {-1: self.imgs[-1]}
            self.masks, self.done = {}, set()
            self.pts, self.strokes = {-1: self.pts[-1]}, {-1: self.strokes[-1]}
            for f in self.out.glob('mask_*.png'):
                f.unlink()
            for k in range(len(EVAL_AZ)):   # render all views now so the thumbnails are ready
                self.img(k)
            self.save()
            self.go(0)
            return
        self.masks[self.k] = mask
        self.done.add(self.k)
        Image.fromarray(mask.astype(np.uint8) * 255).save(self.out / f'mask_{self.k}.png')
        self.save()
        todo = sorted(set(range(len(EVAL_AZ))) - self.done)
        if todo:
            self.go(todo[0])

    def save(self):
        (self.out / 'gt.json').write_text(json.dumps(dict(
            splat=str(self.splat), target=self.target.tolist(), up=list(UP), dist=self.dist, fov=FOV,
            width=W, height=H, eval_az=EVAL_AZ, eval_elev=EVAL_ELEV, views=[v.tolist() for v in self.views],
            done=sorted(self.done), annotated=len(self.done),
            clicks={str(k): [[x, y, l] for (x, y), l in v] for k, v in self.pts.items() if k >= 0}), indent=1))

    # ---- display
    def msg(self):
        if self.k < 0:
            if self.pts.get(-1):
                return 'Cyan = what you selected. Enter if right; otherwise add clicks (right click removes) or r.'
            return f'Click {self.hint}' + (' (or Next to keep the current object)' if self.views else '')
        if self.k in self.done:
            if len(self.done) == len(EVAL_AZ):
                return (f'{self.name} is complete (green thumbnails). To redo a view: r, new clicks, Enter. '
                        'Or pick the next scene above.')
            return 'Saved. To redo: r, new clicks, Enter. Or Next.'
        if not self.pts.get(self.k):
            return f'Click {self.hint} in this view'
        return 'Fix the cyan mask (right click / drag removes), then Enter to save.'

    def step(self):
        where = 'overview: pick the object' if self.k < 0 else f'view {self.k + 1}/{len(EVAL_AZ)}'
        return f'{self.name}: {where}   ({len(self.done)}/{len(EVAL_AZ)} views saved)'

    def state(self, names):
        ks = [-1] + (list(range(len(EVAL_AZ))) if self.views is not None else [])
        return dict(msg=self.msg(), step=self.step(), scene=self.name, k=self.k,
                    scenes=[scene_status(n) for n in names],
                    thumbs=[dict(k=k, saved=k in self.done or (k < 0 and self.views is not None)) for k in ks])

    def image(self):
        return jpeg(overlay(self.img(self.k), self.cur_mask(), self.pts.get(self.k, [])))

    def thumb(self, k):
        if k >= 0 and self.views is None:
            k = -1
        return jpeg(overlay(self.img(k), self.masks.get(k, np.zeros((H, W), bool)), []), (200, 150))


def serve(names, port):
    first = next((n for n in names if scene_status(n)['done'] < len(EVAL_AZ)), names[0])
    print(f'loading {first} ...', flush=True)
    cur = {'scene': Scene(first)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            s = cur['scene']
            if u.path == '/':
                return self.send(PAGE.encode(), 'text/html')
            if u.path == '/img':
                return self.send(s.image(), 'image/jpeg')
            if u.path == '/thumb':
                return self.send(s.thumb(int(q['k'])), 'image/jpeg')
            if u.path == '/click':
                pts = [tuple(map(int, p.split(','))) for p in q['p'].split(';')]
                s.click([(min(W - 1, max(0, x)), min(H - 1, max(0, y))) for x, y in pts], int(q['b']))
            elif u.path == '/key':
                s.key(q['k'])
            elif u.path == '/go':
                s.go(int(q['k']))
            elif u.path == '/scene' and q['name'] in names and q['name'] != s.name:
                cur['scene'] = Scene(q['name'])
            self.send(json.dumps(cur['scene'].state(names)).encode(), 'application/json')

    srv = HTTPServer(('127.0.0.1', port), Handler)   # localhost only
    print(f'Annotate at http://127.0.0.1:{port}  (Ctrl+C when finished; everything is saved as you go)', flush=True)
    webbrowser.open(f'http://127.0.0.1:{port}')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenes', nargs='*', help=f'subset of: {", ".join(SCENES)}')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--gt', type=Path, default=GT, help='output folder (use a throwaway dir for demos)')
    a = ap.parse_args()
    globals()['GT'] = a.gt
    bad = set(a.scenes) - set(SCENES)
    if bad:
        raise SystemExit(f'unknown scene(s) {bad}; known: {", ".join(SCENES)}')
    serve(a.scenes or list(SCENES), a.port)


if __name__ == '__main__':
    main()
