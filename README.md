# Multi-Camera Rig Calibration & Synchronization

## Project Overview

This project investigates the spatial calibration and temporal synchronization of multi-camera rigs.

Given observations of a calibration target, the objective is to estimate the intrinsic parameters and lens distortion of individual cameras, determine their relative extrinsic transformations, represent the cameras within a common rig coordinate system, and validate the estimated parameters on independent observations.

The initial baseline uses two real cameras from the OpenCV stereo dataset. Multi-camera transformation composition will subsequently be validated using three simulated cameras, with extensions to real multi-camera datasets when suitable data is available.

Temporal synchronization and joint bundle adjustment are advanced extensions rather than requirements for the initial stereo baseline.

## Planned Pipeline

All stages below are planned; no algorithmic stage has been implemented.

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

[OpenCV Stereo Samples](https://github.com/opencv/opencv/tree/4.x/samples/data) are the initial dataset source. The [OpenCV stereo calibration reference implementation](https://github.com/opencv/opencv/blob/4.x/samples/cpp/stereo_calib.cpp) is provided for reference.

Place left images in `data/raw/opencv_stereo/left/` and right images in `data/raw/opencv_stereo/right/`. The expected checkerboard has 9 × 6 inner corners. Its physical square size and any temporal metadata remain unverified; the configured square size uses square units and does not assert a metric scale. Raw data is managed locally and is not included in the Git repository.

## Project Structure

```text
multi-camera-rig-calibration/
├── configs/
│   └── opencv_stereo.yaml
├── data/                         # Local datasets (not tracked)
│   └── raw/opencv_stereo/
│       ├── left/
│       └── right/
├── notebooks/
│   └── research.ipynb
├── outputs/                      # Generated results (not tracked)
├── src/rig_calibration/
│   ├── __init__.py
│   └── dataset.py                # Empty placeholder; no loader implemented
├── tests/
│   └── .gitkeep
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

- `src/rig_calibration/`: reusable Python implementations; algorithm modules will be added as planned work is implemented.
- `notebooks/`: research, experiments, visualization, and analysis.
- `configs/`: dataset and experiment configuration.
- `data/`: local datasets.
- `tests/`: future unit tests.
- `outputs/`: generated calibration results, metrics, and figures.

## Installation and Usage

Clone the repository, then install its dependencies with `uv`:

```bash
git clone https://github.com/ltphat2204/multi-camera-rig-calibration.git
cd multi-camera-rig-calibration
uv sync
```

Prepare the local dataset directories shown above and place the corresponding left and right images in them. Dataset files remain local and are ignored by Git.

Launch JupyterLab with the project environment:

```bash
uv run jupyter lab
```

Open `notebooks/research.ipynb` and select the project's `.venv` Python kernel. Calibration algorithms and executable calibration pipelines have not yet been implemented.

## References

- [Notion Implementation Guide — Multi-Camera Rig Calibration & Synchronization](https://app.notion.com/p/428a52b2151381a38414cb679d701d9a)
- [OpenCV Stereo Samples](https://github.com/opencv/opencv/tree/4.x/samples/data)
- [OpenCV Camera Calibration documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
