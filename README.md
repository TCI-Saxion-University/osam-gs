# OSAM-GS: Orbital SAM for Gaussian Splatting

Extract one object from a published 3D Gaussian Splatting file (`.splat`) with a
single 2D prompt. The output is a byte-exact subset of the input rows, so anyone
holding both files can verify it. No capture images, camera poses, metadata or
retraining are needed.

Code and annotations for the paper *Training-free object extraction from
published Gaussian Splatting files by orbital SAM 2 tracking, with byte-exact,
verifiable output* (Genchev et al., submitted to Array).

## Setup

```bash
python -m venv env && env/bin/pip install -r requirements.txt
```

SAM 2.1 weights are downloaded from Hugging Face on first use. A CUDA GPU is
recommended for SAM 2. Rendering runs on the CPU (Numba).

## Data

`data/gt/<scene>/` holds the hand-annotated ground truth for the five public
scenes: four evaluation views per scene (`view_*.jpg`), the hand masks
(`mask_0.png` is the prompt view, `mask_1..3.png` are scored) and the camera
setup (`gt.json`).

Put the scene splats in `data/` with these names. The SHA-256 digests identify
the exact files used in the paper:

| File | SHA-256 |
|---|---|
| `bonsai.splat`  | `42b687ad9d4ab9f7332cb0df84b1b4552a64cb0619c2b8e19817fdb3acd5fbfc` |
| `counter.splat` | `77ee354a5519fbe4a68f6254ce57dfd7c916b9c5858c8d3bc472749756a9ae8d` |
| `garden.splat`  | `f85efae49d16cf17756290a4f6d9dea71c324639b7f53119920630389f2b59aa` |
| `kitchen.splat` | `8454b92d1a5cd452ff98e86e732d8487fe01d85af5fc35e062c632cd53ea1e3f` |
| `truck.splat`   | `62b11293256ce7d08d591fef4544de2c93189f8e80888ecae07737e4b959b212` |

Download them from Hugging Face (`pip install huggingface_hub`), from `data/`:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download as d
import shutil
for repo, typ, f, name in [('dylanebert/3dgs', 'dataset', 'bonsai/bonsai-7k.splat', 'bonsai.splat'),
                           ('dylanebert/3dgs', 'dataset', 'counter/counter-7k.splat', 'counter.splat'),
                           ('dylanebert/3dgs', 'dataset', 'kitchen/kitchen-7k.splat', 'kitchen.splat'),
                           ('cakewalk/splat-data', 'model', 'garden.splat', 'garden.splat'),
                           ('cakewalk/splat-data', 'model', 'truck.splat', 'truck.splat')]:
    shutil.copy(d(repo, f, repo_type=typ), name)
PY
sha256sum *.splat      # compare with the table above
```

## Run

All commands run from `code/`.

```bash
cd code
python test_extract.py                                   # SAM-free self-check
python extract.py ../data/kitchen.splat --prompt ../data/gt/kitchen --frames 36 --out ../output/kitchen
python benchmark.py                                      # all scenes x all variants -> output/benchmark/
python evaluate.py ../output/kitchen ../data/gt/kitchen  # score one run against the hand masks
python posthoc.py --flashsplat                           # re-score the keep rule (incl. FlashSplat rule)
python verify_byte_exact.py                              # byte-exact check of the benchmark's base runs
```

`--prompt` takes an annotation folder and uses its view 0 and `mask_0.png` as
the 2D prompt, which is the setting in the paper. Without `--prompt`, the object is
found by automatic discovery. `python extract.py --help` lists all options (orbit frames, arc, elevation,
`--p-min`, SAM model size, visibility gates). The opacity filter tau defaults to
0.05 and can be changed with the environment variable `OSAM_MIN_OPACITY`.

To redo the annotations: `python annotate.py bonsai` opens a browser tool (left
click = object, right click = not object). New scenes are added to the `SCENES`
table at the top of `annotate.py`.

## Outputs

| File | Contents |
|---|---|
| `object.splat` | The extracted object, verbatim rows of the input |
| `persistent_map.npz` | Per-Gaussian weights `w_in`, `w_all`, `p`, `keep`, object centre and radius, orbit cameras |
| `summary.json` | Counts, parameters and per-stage timings |
| `fig_*.jpg`, `object_orbit.gif` | Discovery, tracking and result renders |

## License

MIT for the code and the annotations (see `LICENSE`). The scene splats are
third-party files under their own terms. SAM 2 is Apache-2.0.
