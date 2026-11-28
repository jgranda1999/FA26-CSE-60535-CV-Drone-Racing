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

## Retrain / evaluate manually

```bash
python scripts/export_corner_labels.py --input ../sample-data/run_20260731_004531.zip --out data/labels.csv
python scripts/train_corner_cnn.py --input ../sample-data/run_20260731_004531.zip --labels data/labels.csv --outdir weights --epochs 25
python scripts/eval_part4.py --input ../sample-data/run_20260731_004531.zip --labels data/labels.csv --weights weights/corner_cnn.pt
```

## Part 3 — classical only

```bash
python run_part3.py --input ../sample-data/run_20260731_004531.zip --outdir out
```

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
