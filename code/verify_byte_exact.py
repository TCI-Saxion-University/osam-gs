""" Evidence for the byte-exact claim: every extracted object.splat is a verbatim subset of its source file.

Two independent checks per scene (base run):
  1. ordered: object bytes == source rows[keep] bytes (the selection the method made);
  2. membership: every 32-byte object row occurs in the source file, found by hashing source rows,
     without using the selection (an outsider with only the two files can repeat this).
Plus SHA-256 of both files, for the record.

  python verify_byte_exact.py     -> ../output/byte_exact.json (+ table printed)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import renderer as R

HERE = Path(__file__).parent
RUNS = HERE / '../output/benchmark/runs'
GT = HERE / '../data/gt'
SCENES = ('bonsai', 'counter', 'garden', 'kitchen', 'truck')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(source, obj, keep):
    raw = R.read_splat(source)[0]
    o = np.fromfile(obj, dtype=np.uint8)
    ordered = o.size == 32 * int(keep.sum()) and np.array_equal(o.reshape(-1, 32), raw[keep])
    rows = o.reshape(-1, 32)
    src = {bytes(r) for r in raw}
    members = sum(bytes(r) in src for r in rows)
    return dict(source_rows=len(raw), object_rows=len(rows), ordered_equal=bool(ordered),
                rows_found_in_source=members, all_rows_found=members == len(rows),
                source_sha256=sha256(source), object_sha256=sha256(obj))


def main():
    out = {}
    for s in SCENES:
        if not (RUNS / f'{s}__base').exists():
            continue
        src = json.loads((GT / s / 'gt.json').read_text())['splat']
        keep = np.load(RUNS / f'{s}__base/persistent_map.npz')['keep']
        out[s] = r = check(src, RUNS / f'{s}__base/object.splat', keep)
        print(f"{s:8s} {r['object_rows']:>7} of {r['source_rows']:>8} rows | ordered equal: {r['ordered_equal']} | "
              f"rows found in source: {r['rows_found_in_source']}/{r['object_rows']}", flush=True)
    (HERE / '../output/byte_exact.json').write_text(json.dumps(out, indent=1))


def _self_check():
    import tempfile
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, (50, 32), dtype=np.uint8)
    keep = rng.random(50) < 0.4
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / 'a.splat', Path(d) / 'b.splat'
        R.write_splat(a, raw)
        R.write_splat(b, raw[keep])
        assert check(a, b, keep)['ordered_equal'] and check(a, b, keep)['all_rows_found']
        bad = raw[keep].copy()
        bad[0, 0] ^= 1                                   # one flipped bit must be caught
        R.write_splat(b, bad)
        r = check(a, b, keep)
        assert not r['ordered_equal'] and not r['all_rows_found'], r


if __name__ == '__main__':
    _self_check()
    main()
