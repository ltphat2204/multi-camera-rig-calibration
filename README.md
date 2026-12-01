# Multi-Camera Rig Calibration & Synchronization

## Project Overview

This project investigates the spatial calibration and temporal synchronization of multi-camera rigs.

Given observations of a calibration target, the objective is to estimate the intrinsic parameters and lens distortion of individual cameras, determine their relative extrinsic transformations, represent the cameras within a common rig coordinate system, and validate the estimated parameters on independent observations.

The initial baseline uses two real cameras from the OpenCV stereo dataset. Multi-camera transformation composition will subsequently be validated using three simulated cameras, with extensions to real multi-camera datasets when suitable data is available.

Temporal synchronization and joint bundle adjustment are advanced extensions rather than requirements for the initial stereo baseline.

## Planned Pipeline

Stage 00 is complete. Stages 01–10 are planned.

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

The first functional milestone is single-camera calibration. The second milestone is a validated and integrated stereo calibration baseline. Multi-camera rig calibration and advanced extensions follow these milestones.

## Dataset

Use the [pinned OpenCV 4.12.0 sample directory](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data) and its [stereo image list](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data/stereo_calib.xml). If the dataset is absent, place the listed `leftNN.jpg` and `rightNN.jpg` files in `data/raw/opencv_stereo/left/` and `data/raw/opencv_stereo/right/`, respectively. The list contains IDs 01–09 and 11–14. The local baseline matched the upstream Git blobs and validated as 13 stereo pairs of 640 × 480 images. The numeric suffix identifies each capture.

The expected checkerboard has 9 × 6 inner corners. Its physical square size is unknown, so future translations use square units. Timestamp, synchronization, and pose or session grouping information is unverified. The seed-42 capture split reserves 9 fit, 2 validation, and 2 test pairs. This supports exploratory calibration, with too few holdout captures for strong statistical conclusions.

Running Stage 00 generates these local artifacts under `data/processed/opencv_stereo/`:

- `manifest.csv` contains valid pairs, camera IDs, repository-relative image paths, dimensions, and split assignments. Read `capture_id` as a string to preserve leading zeroes.
- `splits.json` records the frozen capture IDs for each split. Export rejects a changed assignment in the same processed directory.
- `metadata.json` records provenance, inventory, validation findings, conventions, and limitations.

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
│       └── metadata.json
├── notebooks/
│   └── research.ipynb
├── outputs/                      # Generated results (not tracked)
├── src/rig_calibration/
│   ├── __init__.py
│   └── dataset.py                # Stage 00 dataset preparation
├── tests/
│   ├── .gitkeep
│   └── test_dataset.py
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

- `src/rig_calibration/`: reusable Python implementations; algorithm modules will be added as planned work is implemented.
- `notebooks/`: research, experiments, visualization, and analysis.
- `configs/`: dataset and experiment configuration.
- `data/`: local datasets.
- `tests/`: dataset unit tests with temporary fixtures.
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

Open `notebooks/research.ipynb`, select the project's `.venv` Python kernel, then restart the kernel and run all Stage 00 cells. The notebook displays the inventory, split counts, and fit-only image previews, and exports the three dataset artifacts. Raw and generated data, notebook checkpoints, and the virtual environment are ignored by Git.
