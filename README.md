# Multi-Camera Rig Calibration & Synchronization

## Project Overview

This project investigates the spatial calibration and temporal synchronization of multi-camera rigs.

Given observations of a calibration target, the objective is to estimate the intrinsic parameters and lens distortion of individual cameras, determine their relative extrinsic transformations, represent the cameras within a common rig coordinate system, and validate the estimated parameters on independent observations.

The initial baseline uses two real cameras from the OpenCV stereo dataset. Multi-camera transformation composition will subsequently be validated using three simulated cameras, with extensions to real multi-camera datasets when suitable data is available.

Temporal synchronization and joint bundle adjustment are advanced extensions rather than requirements for the initial stereo baseline.

## Pipeline Status

Stages 00–03 are complete. Stages 04–10 are planned.

| Stage | Description |
|---|---|
| 00 | Environment & Dataset Setup |
| 01 | Camera Projection Model |
| 02 | Calibration Target Detection |
| 03 | Single-Camera Intrinsic Calibration |
| 04 | Lens Distortion Estimation & Correction |
| 05 | Stereo Extrinsic Calibration |
| 06 | Multi-camera Rig Coordinate System |
| 07 | Calibration Validation & Error Analysis |
| 08 | Pipeline Integration & Export |
| 09 | Temporal Synchronization — Extension |
| 10 | Joint Bundle Adjustment — Extension |

The single-camera calibration milestone is complete. The next milestone is a validated and integrated stereo calibration baseline.

## Dataset

Use the [pinned OpenCV 4.12.0 sample directory](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data) and its [stereo image list](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data/stereo_calib.xml). If the dataset is absent, place the listed `leftNN.jpg` and `rightNN.jpg` files in `data/raw/opencv_stereo/left/` and `data/raw/opencv_stereo/right/`, respectively. The list contains IDs 01–09 and 11–14. The local baseline matched the upstream Git blobs and validated as 13 stereo pairs of 640 × 480 images. The numeric suffix identifies each capture.

The checkerboard has 9 × 6 inner corners. Its physical square size is unknown, so calibration translations use square units. Timestamp, synchronization, and pose or session grouping information is unverified. The seed-42 capture split reserves 9 fit, 2 validation, and 2 test pairs. This supports exploratory calibration, with too few holdout captures for strong statistical conclusions.

Running Stage 00 generates these local artifacts under `data/processed/opencv_stereo/`:

- `manifest.csv` contains valid pairs, camera IDs, repository-relative image paths, dimensions, and split assignments. Read `capture_id` as a string to preserve leading zeroes.
- `splits.json` records the frozen capture IDs for each split. Export rejects a changed assignment in the same processed directory.
- `metadata.json` records provenance, inventory, validation findings, conventions, and limitations.

Stage 02 adds `stage02_observations.npz` with valid checkerboard correspondences and `stage02_observations.json` with detector settings and provenance. Stage 03 reads the saved classic-detector observations.

## Intrinsic Calibration Baseline

Stage 03 calibrates the two 640 × 480 cameras independently with OpenCV's planar calibration. Each fit jointly estimates a zero-skew pinhole matrix and five distortion coefficients in `[k1, k2, p1, p2, k3]` order.

| Camera | fx (px) | fy (px) | cx (px) | cy (px) | Fit RMS (px) | Validation RMS (px) |
|---|---:|---:|---:|---:|---:|---:|
| Left (0) | 532.829 | 532.945 | 341.772 | 232.596 | 0.188508 | 0.188488 |
| Right (1) | 537.787 | 537.384 | 326.725 | 249.238 | 0.209620 | 0.196949 |

Each fit uses nine views. For each of the two held-out validation views, `solvePnP` estimates a board pose with the fitted intrinsics and distortion fixed. The same validation corners estimate the pose and score reprojection, so these RMS values provide a preliminary check on new board poses. The test split remains reserved.

Stages 04 and 05 can load the two baseline files with `rig_calibration.intrinsic.load_intrinsic_calibration`:

- `outputs/calibration/left/baseline/intrinsics.json`
- `outputs/calibration/right/baseline/intrinsics.json`

The files contain intrinsics, distortion, per-capture board poses in square units, local uncertainty estimates, fit and validation metrics, and provenance. Experimental calibrations are saved separately under `outputs/calibration/`. The real-data and synthetic experiment tables are under `outputs/metrics/stage03/`, and the figures are under `outputs/figures/stage03/`.

## Project Structure

```text
multi-camera-rig-calibration/
├── configs/
│   └── opencv_stereo.yaml
├── data/                         # Local datasets (not tracked)
│   ├── raw/opencv_stereo/
│   │   ├── left/
│   │   └── right/
│   └── processed/opencv_stereo/
│       ├── manifest.csv
│       ├── splits.json
│       ├── metadata.json
│       ├── stage02_observations.npz
│       └── stage02_observations.json
├── notebooks/
│   └── research.ipynb
├── outputs/                      # Generated results (not tracked)
├── src/rig_calibration/
│   ├── __init__.py
│   ├── board_detection.py
│   ├── camera_model.py
│   ├── dataset.py
│   ├── intrinsic.py
│   └── visualization.py
├── tests/
│   ├── test_board_detection.py
│   ├── test_camera_model.py
│   ├── test_dataset.py
│   └── test_intrinsic.py
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

- `src/rig_calibration/`: reusable dataset, projection, detection, calibration, and plotting code.
- `notebooks/`: research, experiments, visualization, and analysis.
- `configs/`: dataset and experiment configuration.
- `data/`: local datasets.
- `tests/`: unit tests using temporary fixtures and synthetic observations.
- `outputs/`: generated calibration results, metrics, and figures.

## Installation and Usage

Clone the repository, then install its dependencies with `uv`:

```bash
git clone https://github.com/ltphat2204/multi-camera-rig-calibration.git
cd multi-camera-rig-calibration
uv sync
```

Prepare the raw files as described above. Run the unit tests with the project environment. The tests use temporary images and can run before the OpenCV sample is installed.

```bash
uv run pytest
```

Launch JupyterLab with the project environment:

```bash
uv run jupyter lab
```

Open `notebooks/research.ipynb`, select the project's `.venv` Python kernel, then restart the kernel. On a fresh checkout with the raw images in place, run Stages 00–03 in order to generate the manifest, checkerboard observations, calibration results, and experiments. If the Stage 00 artifacts and Stage 02 observations already exist, run just the Stage 03 cells from a clean kernel.

Raw and generated data, notebook checkpoints, and the virtual environment are ignored by Git.
