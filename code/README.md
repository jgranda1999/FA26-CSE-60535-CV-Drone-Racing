# Part 3–4 code — monocular gate perception

```
preprocessing  ->  HSV color segmentation + morphology      (dronevision/preprocessing.py)
detector       ->  contour/hierarchy + outer-frame fallback (dronevision/detector.py)
corner_cnn     ->  learned corner refinement (Part 4)       (dronevision/corner_cnn.py)
raceline       ->  cyan look-ahead direction                 (dronevision/raceline.py)
pose           ->  PnP on the 1.5 m inner square             (dronevision/pose.py)
visualize      ->  overlays + report figures                 (dronevision/visualize.py)
run_part3.py   ->  classical-only offline demo
run_part4.py   ->  classical vs CNN offline demo (Adam entry)
```

## Install

```bash
cd code
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

Needs Python 3.10+. PyTorch CPU wheels are fine for the demo.

## Part 4 — zero-edit demo (for Adam)

A sample validation run ships at `../sample-data/run_20260731_004531.zip`.
From `code/`:

```bash
python run_part4.py
```

Defaults: that sample zip, writes under `out/`. Optional flags:

```bash
python run_part4.py --show                  # OpenCV window
python run_part4.py --outdir out --gallery 8
```

If `weights/corner_cnn.pt` is missing, the script exports pseudo-labels and
trains a quick model automatically (or downloads from `CORNER_CNN_DRIVE_URL`
when that Google Drive link is configured — see the root README).

### Outputs (`out/`)

| File | Contents |
|------|----------|
| `part4_results.csv` | per-frame classical + CNN PnP metrics |
| `fig_classical_vs_cnn.jpg` | side-by-side overlay on a representative frame |
| `fig_part4_gallery.jpg` | comparison gallery across the run |

## Multi-run dataset (manifest → split → train → eval)

Place the recordings archive locally (not committed; ~21 GB), then from the **repo root**:

```bash
# 1) Profile + frozen split (seed 60535)
python code/scripts/build_runs_manifest.py --input data/raw/runs_150.zip --out data/runs_manifest.csv
python code/scripts/make_splits.py --manifest data/runs_manifest.csv --outdir data/splits

# 2) Extract train+val only (never extract test until Part 5)
python code/scripts/extract_split_runs.py --zip data/raw/runs_150.zip --outdir data/recordings --splits train,val

# 3) Pseudo-labels + CNN
python code/scripts/export_multi_run_labels.py --recordings data/recordings --out data/labels_multi.csv --train-stride 4
python code/scripts/train_corner_cnn.py --recordings data/recordings --labels data/labels_multi_train.csv --outdir code/weights --epochs 12
python code/scripts/eval_multi_run.py --recordings data/recordings --labels data/labels_multi_train.csv --weights code/weights/corner_cnn.pt
```

Committed artifacts: `data/runs_manifest.csv`, `data/splits/`, `data/labels_multi_train.csv`.

## Single-run retrain (legacy / quick)

```bash
python scripts/export_corner_labels.py --input ../sample-data/run_20260731_004531.zip --out data/labels.csv
python scripts/train_corner_cnn.py --input ../sample-data/run_20260731_004531.zip --labels data/labels.csv --outdir weights --epochs 25
python scripts/eval_part4.py --input ../sample-data/run_20260731_004531.zip --labels data/labels.csv --weights weights/corner_cnn.pt
```

## Part 3 — classical only

```bash
python run_part3.py --input ../sample-data/run_20260731_004531.zip --outdir out
```

## Part 5 — sequestered test + heatmap corner head

See the root README, Part 5, for results. Pipeline (from the repo root):

```bash
python code/scripts/train_corner_heatmap.py                     # heatmap head, tau fixed on val
python code/scripts/part5_detect_all.py --split test --i-understand-this-is-test
python code/scripts/eval_part5.py                               # Part 4 metrics on val + test
python code/scripts/make_annotation_set.py                      # blind hand-label sample + HTML tool
python code/scripts/eval_gt.py                                  # metrics vs hand labels
python code/scripts/part5_figures.py
```

Course memory + EKF (P5.5): `dronevision/memory.py`, `dronevision/gate_ekf.py`, scripts `memory_build_dataset.py`, `memory_embed.py`, `memory_tune.py`, `memory_eval.py`.

New module: `dronevision/corner_heatmap.py` (U-Net heatmaps, soft-argmax corners, sigma confidence, gate).

## Closed-loop flight (Part 5, P5.6)

The pilot, Gazebo course generator, AI-GP-protocol bridge/referee and run scripts live in
[`../sim/`](../sim/); see the root README, P5.6 and P5.7, for results and commands.

## Use as a library (Part 5-ready: single BGR frame)

```python
from dronevision import load_run, detect_gates, estimate_gate_pose, CameraModel
from dronevision.corner_cnn import load_corner_cnn, predict_corners

run = load_run("../sample-data/run_20260731_004531.zip")
cam = CameraModel()
model, device = load_corner_cnn("weights/corner_cnn.pt")
row = run.frames.iloc[100]
bgr = run.read_frame(row)
dets, mask = detect_gates(bgr)
if dets:
    cnn_corners = predict_corners(model, bgr, dets[0].corners, device=device)
    pose = estimate_gate_pose(cnn_corners, cam)
    print(pose.range_m, pose.bearing_rad)
```
