# Multi-Camera Rig Calibration & Synchronization

## Project Overview

This project investigates the spatial calibration and temporal synchronization of multi-camera rigs.

Given observations of a calibration target, the objective is to estimate the intrinsic parameters and lens distortion of individual cameras, determine their relative extrinsic transformations, represent the cameras within a common rig coordinate system, and validate the estimated parameters on independent observations.

The initial baseline uses two real cameras from the OpenCV stereo dataset. Stage 06 validates multi-camera transformation composition on three synthetic cameras and evaluates a separate three-camera MathWorks ChArUco subset.

Temporal synchronization and joint bundle adjustment are advanced extensions rather than requirements for the initial stereo baseline.

## Pipeline Status

Stages 00–06 are complete. Stages 07–10 are planned.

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

The two-camera baseline now includes fixed-intrinsic stereo calibration and rectification.

## Datasets

### OpenCV stereo samples (Stages 00–05)

Use the [pinned OpenCV 4.12.0 sample directory](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data) and its [stereo image list](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data/stereo_calib.xml). If the dataset is absent, place the listed `leftNN.jpg` and `rightNN.jpg` files in `data/raw/opencv_stereo/left/` and `data/raw/opencv_stereo/right/`, respectively. The list contains IDs 01–09 and 11–14. The local baseline matched the upstream Git blobs and validated as 13 stereo pairs of 640 × 480 images. The numeric suffix identifies each capture.

The checkerboard has 9 × 6 inner corners. Its physical square size is unknown, so calibration translations use square units. Timestamp, synchronization, and pose or session grouping information is unverified. The seed-42 capture split reserves 9 fit, 2 validation, and 2 test pairs. This supports exploratory calibration, with too few holdout captures for strong statistical conclusions.

Running Stage 00 generates these local artifacts under `data/processed/opencv_stereo/`:

- `manifest.csv` contains valid pairs, camera IDs, repository-relative image paths, dimensions, and split assignments. Read `capture_id` as a string to preserve leading zeroes.
- `splits.json` records the frozen capture IDs for each split. Export rejects a changed assignment in the same processed directory.
- `metadata.json` records provenance, inventory, validation findings, conventions, and limitations.

Stage 02 adds `stage02_observations.npz` with valid checkerboard correspondences and `stage02_observations.json` with detector settings and provenance. Stage 03 reads the saved classic-detector observations.

### MathWorks Overlapping Cameras (ChArUco)

Stage 06 Experiment F uses `Cam001`–`Cam003` from the [official MathWorks example](https://www.mathworks.com/help/vision/ref/estimatemulticameraparameters.html). The archive includes an MIT `LICENSE` (© 2021 Francois Rameau) and 20 indexed captures per camera. The selected images are 1280 × 720 and are paired by the publisher’s image index; no hardware timestamps are supplied.

The target is a 5 × 5 ChArUco board with 91.5 mm squares, 68 mm markers, and `DICT_6X6_1000` marker IDs 144–155. Captures `Image001`–`Image016` are for fitting, `Image017`–`Image018` for model selection, and `Image019`–`Image020` for held-out checks. Intrinsics are refit from the fit images; neither the vendor MATLAB intrinsics nor the OpenCV stereo sample intrinsics are used.

To run Experiment F, download the ~52 MB archive from the repository root and leave it zipped:

```bash
mkdir -p data/raw/mathworks_charuco
curl -fL https://www.mathworks.com/supportfiles/vision/data/overlapping-cameras-charuco-with-intrinsics.zip \
  -o data/raw/mathworks_charuco/overlapping-cameras-charuco-with-intrinsics.zip
```

The loader verifies the pinned SHA-256 and bundled license. The notebook never downloads the archive automatically and skips Experiment F if it is absent. Real-data artifacts are written separately under `outputs/{calibration,metrics,figures}/stage06/mathworks_charuco/`.

## Intrinsic Calibration Baseline

Stage 03 calibrates the two 640 × 480 cameras independently with OpenCV's planar calibration. Each fit jointly estimates a zero-skew pinhole matrix and five distortion coefficients in `[k1, k2, p1, p2, k3]` order.

| Camera | fx (px) | fy (px) | cx (px) | cy (px) | Fit RMS (px) | Validation RMS (px) |
|---|---:|---:|---:|---:|---:|---:|
| Left (0) | 532.829 | 532.945 | 341.772 | 232.596 | 0.188508 | 0.188488 |
| Right (1) | 537.787 | 537.384 | 326.725 | 249.238 | 0.209620 | 0.196949 |

Each fit uses nine views. For each of the two held-out validation views, `solvePnP` estimates a board pose with the fitted intrinsics and distortion fixed. The same validation corners estimate the pose and score reprojection, so these RMS values provide a preliminary check on new board poses. The test split remains reserved.

Load the two Stage 03 baseline files with `rig_calibration.intrinsic.load_intrinsic_calibration`:

- `outputs/calibration/left/baseline/intrinsics.json`
- `outputs/calibration/right/baseline/intrinsics.json`

The files contain intrinsics, distortion, per-capture board poses in square units, local uncertainty estimates, fit and validation metrics, and provenance. Experimental calibrations are saved separately under `outputs/calibration/`. The real-data and synthetic experiment tables are under `outputs/metrics/stage03/`, and the figures are under `outputs/figures/stage03/`.

## Lens Distortion and Correction

Stage 04 refits each camera with three configurations: pinhole with no distortion, radial with k1 and k2, and Brown–Conrady with k1, k2, p1, p2, and k3. All candidates reuse the same nine fit and two validation views per camera. Model selection uses validation reprojection RMS with fixed intrinsics, with the Stage 03 subsets used to check fit sensitivity.

| Camera | Pinhole validation RMS (px) | Radial validation RMS (px) | Brown–Conrady validation RMS (px) | Selected model |
|---|---:|---:|---:|---|
| Left (0) | 1.7203 | 0.2092 | 0.1885 | Brown–Conrady |
| Right (1) | 1.9005 | 0.1839 | 0.1969 | Radial |

Brown–Conrady gave the left camera lower validation RMS on the full fit and at the median of the seven Stage 03 subsets. The extra coefficients varied across subsets. For the right camera, radial gave lower validation RMS and less variation across subsets. The two validation views cover few outer-image corners, so boundary accuracy remains uncertain. The final test split remains reserved.

Stage 04 writes these generated artifacts:

- `outputs/calibration/stage04/{left,right}/intrinsics.json` contains the selected original-image K and D, the coefficient order, metrics, and provenance. Use these files with the raw classic-detector pixels from `data/processed/opencv_stereo/stage02_observations.npz` for Stage 05.
- `outputs/calibration/stage04/maps/{left,right}/` contains uncropped 640 × 480 monocular maps for alpha 0, 0.5, and 1. Each NPZ records the original K and D, the corrected K, valid ROI, and crop offset. Use the corrected K for pixel points displayed on the corrected image.
- `outputs/metrics/stage04/` and `outputs/figures/stage04/` hold the model comparison, spatial residuals, alpha comparison, and subset stability results.

## Stereo Extrinsic Calibration

Stage 05 fits a rigid transform with OpenCV `stereoCalibrate` and `CALIB_FIX_INTRINSIC`. It uses the selected Stage 04 original-image K and D and the raw Stage 02 corners, paired by capture ID and certified corner order. With camera 0 on the left and camera 1 on the right, the transform is `P1 = R10 @ P0 + t10`. Independent PnP poses check consistency; they do not replace the stereo fit.

The baseline used 9 fit pairs and 2 held-out validation pairs, with 54 corners per pair and no rejections. The stereo fit RMS was **0.208 px**, and the baseline was **3.324 checkerboard square units**. On validation, horizontal rectification gave a median vertical mismatch of **0.107 px** (P95 **0.430 px**). Estimating the board pose from the left image alone and predicting the right image gave **0.273 px RMS** over 108 corners.

These results do not verify synchronization or physical scale. The two validation captures were held out from the stereo fit but informed Stage 04 model selection. The final test split was not evaluated.

Stage 05 writes local artifacts:

- `outputs/calibration/stage05/`: forward and inverse transforms, E and F, camera and input provenance, rectification matrices and ROIs, and reusable stereo maps.
- `outputs/metrics/stage05/`: per-view fit errors, PnP consistency, epipolar and rectification residuals, and cross-camera validation scores.
- `outputs/figures/stage05/`: camera geometry, pose dispersion, epipolar lines, rectification comparisons, and reprojection overlays.

## Multi-Camera Rig Coordinate System

Stage 06 follows the [personal project's Implementation Guide](https://www.notion.so/428a52b2151381a38414cb679d701d9a). Its baseline uses three synthetic cameras with known intrinsics and ground-truth poses, independently fits pairwise transforms, constructs the observation graph, and compares a reference-camera star with a quality-ranked spanning tree. The fixed seed is 42; controlled pixel noise and edge perturbation demonstrate path-error propagation and independent cycle consistency. The linked C1 practical is supplementary reading, not an additional Stage 06 deliverable.

Camera 0 fixes the rig coordinate system. `T_b_from_a` maps column vectors from camera a into camera b; a chained path composes transforms in application order, and reverse traversal uses the inverse. Disconnected components cannot share an inferred global pose. An independently fitted edge closes a cycle against the composed path; edges derived from the same global poses would close algebraically and would not provide an independent check.

Rotation errors use a stable SO(3) `atan2` calculation in radians, with a compatible degree wrapper. Translation errors remain separate in the experiment's length units; degrees and metres are never combined into one score.

| Synthetic condition | Camera-2 star error | Camera-2 tree error | Independent cycle error |
|---|---|---|---|
| Ideal | 8.63e-7° / 2.19e-8 m | 3.45e-7° / 8.06e-9 m | 6.14e-7° / 1.43e-8 m |
| Pixel noise | 0.00612° / 0.0864 mm | 0.01061° / 0.158 mm | 0.00621° / 0.172 mm |
| Perturbed edge | Unchanged from noisy star | 1.498° / 14.61 mm | 1.498° / 14.69 mm |

The optional MathWorks extension remains separate from synthetic ground truth. It uses 10 complete fit pairs per edge and selects pinhole intrinsics for all three cameras under the fixed validation rule. Aggregate held-out cross-camera RMS is **0.132 / 0.446 / 0.418 px** for edges 0→1 / 0→2 / 1→2; direct-versus-chained closure is **0.00786° / 0.137 mm**. These measure image prediction and internal agreement, not absolute pose accuracy. Only two test captures per edge are available, shared observations can correlate edge errors, and no independent real extrinsic ground truth or verified hardware timestamps are supplied.

Stage 06 writes synthetic artifacts under `outputs/{calibration,metrics,figures}/stage06/` and real artifacts under its `mathworks_charuco/` subdirectories. Outputs include rig and inverse transforms, camera graph, pairwise/global/path/cycle metrics, and graph/3D visualizations. The real extension retains observation records, intrinsic model metrics, held-out cross-camera reprojection, and epipolar/rectification metrics.

The Stage 06 baseline does not require repeated-seed experiments or additional camera-coverage diagnostics. Temporal synchronization, pose graph optimization, joint bundle adjustment, and Stage 07 are not implemented.

## Project Structure

```text
multi-camera-rig-calibration/
├── configs/
│   ├── opencv_stereo.yaml
│   └── synthetic_rig.yaml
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
│   ├── distortion.py
│   ├── intrinsic.py
│   ├── calibration_io.py
│   ├── evaluation.py
│   ├── mathworks_charuco.py
│   ├── rig.py
│   ├── stereo.py
│   ├── stereo_dataset.py
│   ├── synthetic_rig.py
│   └── visualization.py
├── tests/
│   ├── test_board_detection.py
│   ├── test_camera_model.py
│   ├── test_dataset.py
│   ├── test_distortion.py
│   ├── test_intrinsic.py
│   ├── test_mathworks_charuco.py
│   ├── test_rig.py
│   └── test_stereo.py
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

- `src/rig_calibration/`: modules are named by responsibility. `stereo.py` fits pairs, `rig.py` composes camera transforms, and `evaluation.py` aggregates held-out metrics. `stereo_dataset.py`, `synthetic_rig.py`, and `mathworks_charuco.py` prepare their respective inputs and experiments; `calibration_io.py` and `visualization.py` write artifacts and build figures.
- `notebooks/`: research stages, experiment setup, and analysis.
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
uv run pytest -q

# Targeted Stage 05–06 checks
uv run pytest tests/test_rig.py tests/test_stereo.py tests/test_mathworks_charuco.py -v
```

Launch JupyterLab with the project environment:

```bash
uv run jupyter lab
```

Open `notebooks/research.ipynb`, select the project's `.venv` Python kernel, then restart the kernel. On a fresh checkout with the raw images in place, run Stages 00–06 in order. If the Stage 00 manifest and frozen splits, Stage 02 observations, and matching Stage 04 selected intrinsics and selection record already exist, run only the Stage 05 cells in a clean kernel to regenerate the stereo outputs. Stage 05 reports missing prerequisites rather than substituting intrinsics.

Stage 06 can run in a clean kernel without running earlier stages. The synthetic experiment needs no downloads; to run Experiment F, first prepare the [MathWorks archive](#mathworks-overlapping-cameras-charuco).

Raw and generated data, notebook checkpoints, and the virtual environment are ignored by Git.
