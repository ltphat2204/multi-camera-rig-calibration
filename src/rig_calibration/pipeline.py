"""Configuration-driven Stage 08 integration of the pinned OpenCV stereo baseline."""

import csv
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .board_detection import collect_monocular_observations, collect_stereo_observations
from .calibration_artifact import export_calibration_artifact, load_calibration_artifact
from .dataset import PROJECT_ROOT, load_config
from .evaluation import evaluate_direction
from .intrinsic import BoardGeometry, CalibrationView
from .rig import CameraGraph, RigEdge, build_rig, compare_transforms, invert_transform, relative_transform
from .stereo import StereoPair, calibrate_stereo, error_summary, homogeneous_transform, validate_stereo_pairs
from .stereo_dataset import load_opencv_stereo_inputs
from .visualization import plot_residual_overlay, plot_rig_poses


def load_pipeline_config(path="configs/stage08.yaml", *, project_root=PROJECT_ROOT):
    """Validate the supported OpenCV-only integration and safe Stage 08 destinations."""
    root = Path(project_root).resolve()
    try:
        path = Path(path)
        if path.is_absolute() or not (root / path).resolve().is_relative_to(root):
            raise ValueError("configuration must be repository-relative")
        settings = yaml.safe_load((root / path).read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("expected a mapping")
        if (settings["dataset_adapter"] != "opencv_stereo" or settings["camera_ids"] != [0, 1]
                or settings["camera_model"] != "pinhole" or settings["board_type"] != "checkerboard"
                or settings["export_format"] != "json"
                or settings["splits"] != {name: name for name in ("fit", "validation", "test")}):
            raise ValueError("only the frozen OpenCV pinhole checkerboard split is supported")
        baseline = Path(settings["baseline_config"])
        if baseline.as_posix() != "configs/opencv_stereo.yaml":
            raise ValueError("only the frozen configs/opencv_stereo.yaml baseline is supported")
        config = load_config(baseline, project_root=root)
        if (settings["detector"] != config["board_detection"]["method"]
                or config["calibration"]["camera_model"] != settings["camera_model"]):
            raise ValueError("Stage 08 detector/model must match the frozen baseline")
        expected = {"calibration": "outputs/calibration/stage08/calibration.json",
                    "metrics": "outputs/metrics/stage08", "figures": "outputs/figures/stage08"}
        if settings["outputs"] != expected:
            raise ValueError("Stage 08 outputs must remain isolated from accepted results")
        depth = settings["visualization"]["frustum_depth"]
        capture = settings["visualization"]["overlay_test_capture"]
        if type(depth) not in (int, float) or not np.isfinite(depth) or depth <= 0:
            raise ValueError("frustum_depth must be finite and positive")
        if not isinstance(capture, str) or not capture:
            raise ValueError("overlay_test_capture must be a nonempty frozen test capture ID")
        settings["project_root"] = root
        settings["config_path"] = path.as_posix()
        settings["baseline"] = config
        return settings
    except (KeyError, TypeError, OSError, yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"Invalid Stage 08 configuration {path}: {exc}") from exc


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _test_pairs(config, frozen, board, image_size):
    manifest = pd.read_csv(config["dataset"]["processed_dir"] / "manifest.csv", dtype={"capture_id": str})
    if dict(zip(manifest.capture_id, manifest.split)) != {
            capture: split for split, ids in frozen.items() for capture in ids}:
        raise ValueError("manifest does not match frozen splits")
    test = manifest.loc[manifest.split == "test"]
    if test.empty:
        raise ValueError("no frozen test captures")
    observations = collect_monocular_observations(test, config, splits=("test",),
                                                   method=config["board_detection"]["method"])
    accepted, excluded = collect_stereo_observations((*observations[0], *observations[1]),
                                                     config["dataset"]["camera_ids"])
    if excluded or len(accepted) != len(test):
        raise ValueError(f"held-out test detections failed: {excluded}")
    ids = np.arange(board.columns * board.rows)
    pairs = [StereoPair(p.capture_id, "test", *(
        CalibrationView(p.capture_id, view.camera_id, view.detection.image_size,
                        view.object_points, view.detection.points)
        for view in (p.left, p.right)), ids, ids) for p in accepted]
    checked = validate_stereo_pairs(pairs, board, image_size)
    if checked.excluded:
        raise ValueError(f"held-out pair certification failed: {checked.excluded}")
    return checked.included, manifest.set_index("capture_id")


def _rows(pairs, models, rig):
    result = []
    for pair in pairs:
        for source, target, source_ids, target_ids in (
                (pair.left, pair.right, pair.corner_ids_left, pair.corner_ids_right),
                (pair.right, pair.left, pair.corner_ids_right, pair.corner_ids_left)):
            T = relative_transform(rig.T_camera_from_rig[target.camera_id],
                                   rig.T_camera_from_rig[source.camera_id])
            rows, failures = evaluate_direction(source, source_ids, target, target_ids,
                                               models[source.camera_id], models[target.camera_id], T,
                                               dataset="opencv_stereo", split=pair.split)
            if failures:
                raise ValueError(f"cross-camera projection failed: {failures}")
            result.extend(rows)
    return result


def run_pipeline(config_path="configs/stage08.yaml"):
    """Refit only the existing fixed-intrinsic stereo baseline; export and verify test geometry."""
    settings = load_pipeline_config(config_path)
    config = settings["baseline"]
    root = settings["project_root"]
    _, _, intrinsics, certified, _, provenance = load_opencv_stereo_inputs(settings["baseline_config"])
    board = BoardGeometry(**config["calibration"]["inner_corners"],
                          square_size=config["calibration"]["square_size"],
                          length_unit=config["calibration"]["length_unit"])
    fit = tuple(p for p in certified if p.split == "fit")
    stereo = calibrate_stereo(fit, board, intrinsics[0].image_size, intrinsics[0].K,
                              intrinsics[0].D, intrinsics[1].K, intrinsics[1].D,
                              criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                                        *config["stereo_calibration"]["termination"]))
    rig = build_rig(CameraGraph((0, 1), (RigEdge.from_stereo(0, 1, stereo),)))
    frozen = json.loads((config["dataset"]["processed_dir"] / "splits.json").read_text())
    test_pairs, manifest = _test_pairs(config, frozen, board, stereo.image_size)
    models = {i: (camera.K, camera.D) for i, camera in enumerate(intrinsics)}
    original_rows = _rows(test_pairs, models, rig)
    validation_rows = _rows(tuple(p for p in certified if p.split == "validation"), models, rig)
    paths = {key: root / value for key, value in settings["outputs"].items()}
    for path in paths.values():
        (path.parent if path.suffix else path).mkdir(parents=True, exist_ok=True)
    cameras = {i: dict(K=cam.K, D=cam.D, image_size=cam.image_size,
                       camera_model=cam.camera_model, distortion_model=cam.distortion_model,
                       distortion_order=cam.distortion_order)
               for i, cam in enumerate(intrinsics)}
    metadata = dict(dataset=dict(name=config["dataset"]["name"], source=config["dataset"]["source"],
                                 revision=config["dataset"]["source_revision"]),
                    board=dict(type="checkerboard", **asdict(board),
                               coordinate_convention="row-major inner corners (column*s, row*s, 0)"),
                    splits=frozen, calibration_method="OpenCV stereoCalibrate CALIB_FIX_INTRINSIC; Stage 04 fixed K,D",
                    fit_capture_ids=list(stereo.capture_ids), detector=settings["detector"],
                    software=dict(python=sys.version.split()[0], opencv=cv2.__version__, numpy=np.__version__),
                    calibration_generation_version="stage08-v1",
                    configuration=dict(stage08=settings["config_path"],
                        stage08_sha256=sha256((root / settings["config_path"]).read_bytes()).hexdigest(),
                        baseline=settings["baseline_config"],
                        baseline_sha256=sha256((root / settings["baseline_config"]).read_bytes()).hexdigest()),
                    evaluation=dict(fit=dict(stereo_fit_rms_px=stereo.rms),
                                    validation=dict(cross_camera_reprojection_rms_px=error_summary(
                                        [row["residual_px"] for row in validation_rows])["rms"]),
                                    test=dict(cross_camera_reprojection_rms_px=error_summary(
                                        [row["residual_px"] for row in original_rows])["rms"])),
                    upstream=provenance["inputs"])
    export_calibration_artifact(paths["calibration"], rig, cameras, length_unit=board.length_unit,
                                metadata=metadata)
    loaded = load_calibration_artifact(paths["calibration"])
    loaded_models = {i: (loaded.cameras[i].K, loaded.cameras[i].D) for i in (0, 1)}
    loaded_rows = _rows(test_pairs, loaded_models, loaded.rig)
    if len(original_rows) != len(loaded_rows):
        raise ValueError("export changed the number of evaluated test points")
    comparisons = []
    for before, after in zip(original_rows, loaded_rows, strict=True):
        key = ("capture_id", "camera_id", "source_camera_id", "corner_id", "method", "split")
        if any(before[k] != after[k] for k in key):
            raise ValueError("export changed test observation ordering")
        difference = float(np.linalg.norm([before["predicted_x"] - after["predicted_x"],
                                           before["predicted_y"] - after["predicted_y"]]))
        comparisons.append(dict(capture_id=before["capture_id"], source_camera_id=before["source_camera_id"],
                                camera_id=before["camera_id"], corner_id=before["corner_id"],
                                predicted_before_x_px=before["predicted_x"], predicted_before_y_px=before["predicted_y"],
                                predicted_after_x_px=after["predicted_x"], predicted_after_y_px=after["predicted_y"],
                                prediction_difference_px=difference,
                                residual_before_px=before["residual_px"], residual_after_px=after["residual_px"]))
    transforms = []
    for i in (0, 1):
        a, b = rig.T_camera_from_rig[i], loaded.rig.T_camera_from_rig[i]
        error = compare_transforms(b, a)
        transforms.append(dict(camera_id=i, max_matrix_difference=float(np.max(np.abs(a - b))),
                               rotation_difference_deg=error.rotation_deg,
                               translation_difference=error.translation,
                               camera_center_difference=float(np.linalg.norm(invert_transform(a)[:3, 3] -
                                                                            invert_transform(b)[:3, 3])),
                               inverse_error=float(np.max(np.abs(b @ invert_transform(b) - np.eye(4))))))
    max_projection = max(row["prediction_difference_px"] for row in comparisons)
    max_transform = max(row["max_matrix_difference"] for row in transforms)
    if max_projection > 1e-8 or max_transform > 1e-10:
        raise ValueError("serialized calibration exceeded round-trip tolerances")
    metrics = paths["metrics"]
    _write_csv(metrics / "transformation_roundtrip.csv", transforms)
    _write_csv(metrics / "projection_roundtrip.csv", comparisons)
    _write_csv(metrics / "reprojection_comparison.csv", [dict(capture_id=r["capture_id"],
        camera_id=r["camera_id"], source_camera_id=r["source_camera_id"], corner_id=r["corner_id"],
        observed_x_px=r["observed_x"], observed_y_px=r["observed_y"],
        predicted_before_x_px=r["predicted_x"], predicted_before_y_px=r["predicted_y"],
        predicted_after_x_px=s["predicted_x"], predicted_after_y_px=s["predicted_y"])
        for r, s in zip(original_rows, loaded_rows, strict=True)])
    validation = dict(status="passed", transform_tolerance=1e-10, projection_tolerance_px=1e-8,
                      max_transform_difference=max_transform, max_projection_difference_px=max_projection,
                      test_points=len(comparisons), test_capture_ids=frozen["test"],
                      protocol="Stage 07 cross_camera: source test corners estimate board pose; target corners score only",
                      test_reprojection_before=error_summary([r["residual_px"] for r in original_rows]),
                      test_reprojection_after=error_summary([r["residual_px"] for r in loaded_rows]))
    figures = paths["figures"]
    fig = plot_rig_poses({"loaded calibration": loaded.rig.T_camera_from_rig},
                         {i: loaded.cameras[i].K for i in (0, 1)}, stereo.image_size,
                         board.length_unit, depth=settings["visualization"]["frustum_depth"])
    fig.savefig(figures / "final_rig_geometry.png", dpi=150)
    plt.close(fig)
    capture = settings["visualization"]["overlay_test_capture"]
    if capture not in frozen["test"]:
        raise ValueError("overlay_test_capture must be a frozen test capture")
    camera_id = 1
    image_path = root / manifest.loc[capture, "right_image_path"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2][::-1] != stereo.image_size:
        raise ValueError(f"invalid test overlay image {image_path}")
    for label, rows in (("before_export", original_rows), ("after_export", loaded_rows)):
        selected = [r for r in rows if r["capture_id"] == capture and r["camera_id"] == camera_id]
        fig = plot_residual_overlay(image, selected)
        fig.savefig(figures / f"reprojection_overlay_{label}.png", dpi=150)
        plt.close(fig)
    before_overlay = cv2.imread(str(figures / "reprojection_overlay_before_export.png"), cv2.IMREAD_UNCHANGED)
    after_overlay = cv2.imread(str(figures / "reprojection_overlay_after_export.png"), cv2.IMREAD_UNCHANGED)
    if before_overlay is None or after_overlay is None or not np.array_equal(before_overlay, after_overlay):
        raise ValueError("before/after reprojection overlays differ after export")
    validation["overlay_max_channel_difference"] = 0
    (metrics / "export_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    summary = dict(status="passed", config=settings["config_path"], calibration=settings["outputs"]["calibration"],
                   metrics=settings["outputs"]["metrics"], figures=settings["outputs"]["figures"],
                   dataset_revision=config["dataset"]["source_revision"], camera_ids=[0, 1],
                   fit_capture_ids=list(stereo.capture_ids), test_capture_ids=frozen["test"],
                   max_transform_difference=max_transform, max_projection_difference_px=max_projection,
                   test_reprojection_rms_px=validation["test_reprojection_after"]["rms"])
    (metrics / "pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
