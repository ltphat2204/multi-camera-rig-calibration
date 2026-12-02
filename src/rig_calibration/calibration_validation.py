"""Evaluate saved calibration artifacts against pinned local Stage 07 inputs.

No calibration, detection cache, download, figure, or output artifact is written.
"""

import json
from dataclasses import asdict
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from .board_detection import collect_monocular_observations, collect_stereo_observations
from .dataset import PROJECT_ROOT, SPLIT_NAMES, load_config
from .evaluation import (
    evaluate_direction, evaluate_pair_geometry, evaluate_view, failure_case, synthetic_pose_errors,
)
from .intrinsic import BoardGeometry, CalibrationView, load_intrinsic_calibration, load_stage02_views
from .mathworks_charuco import (
    ARCHIVE_NAME, BOARD as CHARUCO_BOARD, CAMERAS as CHARUCO_CAMERAS, IMAGE_SIZE as CHARUCO_SIZE,
    load_mathworks_image, load_mathworks_views,
)
from .rig import (
    TRANSFORM_CONVENTION as RIG_CONVENTION, invert_transform, relative_transform, validate_transform,
)
from .stereo import (
    TRANSFORM_CONVENTION as STEREO_CONVENTION, StereoPair, StereoRectification,
    epipolar_matrices, homogeneous_transform, rectify_stereo, validate_epipolar_matrices, validate_stereo_pairs,
)
from .stereo_dataset import load_certified_stereo_pairs

OPENCV = "opencv_stereo"
MATHWORKS = "mathworks_charuco"
SYNTHETIC = "synthetic_rig"
DISJOINT = "disjoint_corners"
FULL = "full_corners"
SAVED_FIT = "fit"
FIT_REFERENCE = "fit_pose_refit"


class _DatasetRun:
    def __init__(self, result, root, dataset, **metadata):
        self.result, self.root, self.dataset = result, root, dataset
        self.provenance = dict(files={}, **metadata)
        result["provenance"][dataset] = self.provenance

    def note(self, prerequisite, reason, path=None):
        row = dict(dataset=self.dataset, prerequisite=prerequisite, reason=reason)
        if path is not None:
            row["path"] = path.relative_to(self.root).as_posix()
        self.result["prerequisite_notes"].append(row)

    def file(self, path, prerequisite, *, verified_sha256=None):
        relative = path.relative_to(self.root).as_posix()
        files = self.provenance["files"]
        if relative not in files:
            if not path.is_file():
                self.note(prerequisite, "Local prerequisite file is missing.", path)
                return None
            if verified_sha256 is None:
                with path.open("rb") as stream:
                    verified_sha256 = file_digest(stream, "sha256").hexdigest()
            files[relative] = {"sha256": verified_sha256}
        return path

    def read_json(self, path, prerequisite):
        return json.loads(path.read_text(encoding="utf-8")) if self.file(path, prerequisite) else None

    def extend(self, key, rows):
        self.result[key].extend(rows)

    def failure(self, split, capture, method, reason, ids=(), **context):
        width, height = self.provenance["image_size"]
        keys = dict(dataset=self.dataset, split=split, capture_id=capture, method=method,
                    width=width, height=height, unit="px", **context)
        ids = tuple(map(int, ids))
        self.extend("failure_rows", [failure_case(keys, reason, len(ids), corner_ids=ids)])

    def view(self, view, ids, model, split, method, pose=None):
        points, failures = evaluate_view(view, ids, *model, dataset=self.dataset, split=split,
                                         method=method, pose=pose, disjoint=method == DISJOINT)
        self.extend("reprojection_rows", points)
        self.extend("failure_rows", failures)

    def pair(self, pair, stereo, transform, rectification=None):
        left = pair.left, pair.corner_ids_left, (stereo.K0, stereo.D0)
        right = pair.right, pair.corner_ids_right, (stereo.K1, stereo.D1)
        if pair.split != "fit":
            for (source, source_ids, source_model), (target, target_ids, target_model), T in (
                (left, right, transform), (right, left, invert_transform(transform)),
            ):
                points, failures = evaluate_direction(
                    source, source_ids, target, target_ids, source_model, target_model, T,
                    dataset=self.dataset, split=pair.split,
                )
                self.extend("reprojection_rows", points)
                self.extend("failure_rows", failures)
        epipolar, rectified, failures = evaluate_pair_geometry(pair, stereo, rectification,
                                                               dataset=self.dataset)
        self.extend("epipolar_rows", epipolar)
        self.extend("rectification_rows", rectified)
        self.extend("failure_rows", failures)

    def excluded_pair(self, split, capture, camera0, camera1, reason, ids0, ids1, *, rectification):
        pair = f"{camera0}-{camera1}"
        if split != "fit":
            for source, target, target_ids in ((camera0, camera1, ids1), (camera1, camera0, ids0)):
                self.failure(split, capture, "cross_camera", reason, target_ids, source_camera_id=source,
                             camera_id=target, camera_pair=pair, direction=f"{source}->{target}")
        common = np.intersect1d(ids0, ids1)
        methods = ("epipolar", "rectification") if rectification else ("epipolar",)
        for method in methods:
            self.failure(split, capture, method, reason, common, source_camera_id=camera0,
                         camera_id=camera1, camera_pair=pair)


def _expected_splits(frozen):
    expected = {}
    for split in SPLIT_NAMES:
        captures = frozen[split]
        if (not isinstance(captures, list) or any(not isinstance(c, str) or not c for c in captures)
                or len(set(captures)) != len(captures) or expected.keys() & set(captures)):
            raise ValueError("invalid or overlapping frozen capture IDs")
        expected.update(dict.fromkeys(captures, split))
    return expected


def _stereo_model(camera0, camera1, F):
    K0, D0 = camera0
    K1, D1 = camera1
    return SimpleNamespace(K0=K0, D0=D0, K1=K1, D1=D1, F=np.asarray(F, dtype=float))


def _read_opencv_stereo(run, directory, image_size, board, inputs, intrinsics):
    saved = run.read_json(directory / "stereo_calibration.json", "Stage 05 stereo calibration")
    rect = run.read_json(directory / "rectification.json", "Stage 05 rectification")
    if saved is None:
        return None, None, None
    if (saved["schema_version"] != 1 or saved["transform_convention"] != STEREO_CONVENTION
            or saved["camera_order"] != {"0": "left", "1": "right"}
            or saved["board"] != asdict(board) or tuple(saved["image_size"]) != image_size):
        raise ValueError("Stage 05 stereo artifact does not match the frozen OpenCV geometry")
    for side, camera_id in (("left", 0), ("right", 1)):
        parent = saved["intrinsics_provenance"][side]
        camera = intrinsics.get(camera_id)
        if camera is not None:
            path = run.provenance["intrinsics"][side]["path"]
            if (parent["path"] != path or parent["sha256"] != run.provenance["files"][path]["sha256"]
                    or any(not np.array_equal(saved[f"{key}{camera_id}"], getattr(camera, key)) for key in ("K", "D"))):
                raise ValueError(f"Stage 05 stereo artifact does not match Stage 04 for {side}")
    # The Stage 05 metadata binds the pair calibration to the same frozen observations.
    metadata = run.read_json(directory / "metadata.json", "Stage 05 input provenance")
    if metadata is None:
        return None, None, None
    if any(metadata["inputs"][name]["sha256"] != run.provenance["files"][path]["sha256"]
           for name, path in inputs.items()):
        raise ValueError("Stage 05 stereo inputs disagree with the frozen OpenCV observations")
    stereo = _stereo_model(*(tuple(np.asarray(saved[f"{key}{i}"], dtype=float) for key in ("K", "D"))
                             for i in (0, 1)), saved["F"])
    T = validate_transform(saved["T_1_from_0"])
    if (not np.allclose(T, homogeneous_transform(saved["R10"], saved["t10"]))
            or not np.allclose(invert_transform(T), saved["T_0_from_1"])):
        raise ValueError("Stage 05 stereo transform disagrees with saved rotation, translation, or inverse")
    validate_epipolar_matrices(saved["E"], stereo.F, T[:3, :3], T[:3, 3], stereo.K0, stereo.K1)
    if rect is not None:
        if (rect["schema_version"] != 1 or rect["camera_order"] != saved["camera_order"]
                or tuple(rect["original_size"]) != image_size):
            raise ValueError("Stage 05 rectification geometry does not match the stereo calibration")
        rect = StereoRectification(
            *(np.asarray(rect[key], dtype=float) for key in ("R0_rect", "R1_rect", "P0", "P1", "Q")),
            *(tuple(rect[key]) for key in ("ROI0", "ROI1", "output_size")),
            rect["axis"], rect["alpha"], rect["zero_disparity"],
        )
    run.provenance["stereo_fit_capture_ids"] = saved["capture_ids"]
    return stereo, T, rect


def _detect_opencv_test(run, manifest, config, detector, board, size, ids):
    """Run the same Stage 02 detector and stereo checks on the reserved test images."""
    test = manifest.loc[manifest["split"] == "test"]
    for row in test.itertuples(index=False):
        for side in ("left", "right"):
            path = (run.root / getattr(row, f"{side}_image_path")).resolve()
            if not path.is_relative_to(config["dataset"]["data_root"]):
                raise ValueError("OpenCV test image is outside the configured raw dataset")
            run.file(path, "Frozen OpenCV test image")
    valid, failed = collect_monocular_observations(manifest, config, splits=("test",), method=detector)
    views = {(obs.camera_id, obs.capture_id): CalibrationView(
        obs.capture_id, obs.camera_id, obs.detection.image_size, obs.object_points, obs.image_points,
    ) for obs in valid}
    failures = {(obs.camera_id, obs.capture_id): obs.detection.failure_reason for obs in failed}
    accepted, excluded = collect_stereo_observations((*valid, *failed), config["dataset"]["camera_ids"])
    checked = validate_stereo_pairs((StereoPair(
        pair.capture_id, "test", views[0, pair.capture_id], views[1, pair.capture_id], ids, ids,
    ) for pair in accepted), board, size)
    return views, failures, checked.included, {**excluded, **checked.excluded}


def _opencv(run):
    root = run.root
    if run.file(root / "configs/opencv_stereo.yaml", "OpenCV dataset configuration") is None:
        return
    config = load_config(project_root=root)
    dataset, options, geometry = (config[key] for key in ("dataset", "stereo_calibration", "calibration"))
    board = BoardGeometry(**geometry["inner_corners"], square_size=geometry["square_size"],
                          length_unit=geometry["length_unit"])
    size = tuple(dataset["image_resolution"][key] for key in ("width", "height"))
    processed = dataset["processed_dir"]
    paths = {name: processed / name for name in ("splits.json", "manifest.csv", "stage02_observations.json",
                                                 "stage02_observations.npz")}
    verified = {name: run.file(path, "Frozen OpenCV dataset/Stage 02 observations") for name, path in paths.items()}
    if not all(verified.values()):
        return
    names = {name: path.relative_to(root).as_posix() for name, path in paths.items()}
    hashes = {name: run.provenance["files"][path]["sha256"] for name, path in names.items()}
    frozen = run.read_json(paths["splits.json"], "Frozen OpenCV split membership")
    expected = _expected_splits(frozen)
    stage02 = run.read_json(paths["stage02_observations.json"], "Stage 02 observation metadata")
    detector = config["board_detection"]["method"]
    if (stage02["source_revision"] != dataset["source_revision"] or stage02["calibration"] != geometry
            or stage02["camera_ids"] != dataset["camera_ids"]
            or stage02["detector_config"] != config["board_detection"]):
        raise ValueError("Stage 02 observations disagree with the OpenCV dataset configuration")
    run.provenance.update(source=dataset["source"], source_revision=dataset["source_revision"],
                          frozen_splits=frozen, stage02_included_splits=stage02["included_splits"],
                          image_size=size, detector=detector, ordering=stage02["ordering"], intrinsics={})
    manifest = pd.read_csv(paths["manifest.csv"], dtype={"capture_id": str})
    if (manifest["capture_id"].duplicated().any()
            or dict(zip(manifest["capture_id"], manifest["split"])) != expected):
        raise ValueError("OpenCV manifest disagrees with frozen split membership")
    npz = paths["stage02_observations.npz"]
    with np.load(npz, allow_pickle=False) as stored:
        ids = stored["corner_indices"]
    fresh_tests = bool(frozen["test"]) and "test" not in stage02["included_splits"]
    test_views, test_failures, test_pairs, test_excluded = {}, {}, (), {}
    if fresh_tests:
        test_views, test_failures, test_pairs, test_excluded = _detect_opencv_test(
            run, manifest, config, detector, board, size, ids,
        )
        run.provenance["test_observations"] = dict(
            source="frozen raw images; no test observations in persisted Stage 02 artifact",
            detector_config=config["board_detection"], detector_opencv=cv2.__version__,
            pair_certification="Stage 02 same-face and canonical ordering checks; evaluated in memory only",
            certified_pair_count=len(test_pairs),
        )
    output = config["output_dir"]
    views, intrinsics = {}, {}
    for side, camera_id in dataset["camera_ids"].items():
        path = output / options["selected_intrinsics"][side]
        camera = None
        if run.file(path, f"Stage 04 selected {side} intrinsics"):
            camera = load_intrinsic_calibration(path)
            if (camera.camera_id != camera_id or camera.image_size != size or camera.board != board
                    or camera.metadata["sha256"] != hashes or camera.metadata["detector"] != detector
                    or not set(camera.capture_ids) <= set(frozen["fit"])):
                raise ValueError(f"Stage 04 selected {side} intrinsics disagree with the frozen inputs")
            intrinsics[camera_id] = camera
            run.provenance["intrinsics"][side] = dict(
                path=path.relative_to(root).as_posix(), model=camera.distortion_model,
                fit_capture_ids=camera.capture_ids, rationale=camera.metadata["model_selection_rationale"],
            )
            poses = {capture: (cv2.Rodrigues(rvec)[0], tvec) for capture, rvec, tvec in
                     zip(camera.capture_ids, camera.rvecs, camera.tvecs, strict=True)}
        for split in SPLIT_NAMES:
            grouped = {}
            if split == "test" and fresh_tests:
                grouped = {capture: (view,) for (cid, capture), view in test_views.items() if cid == camera_id}
            else:
                for view in load_stage02_views(npz, method=detector, camera_id=camera_id, split=split):
                    if expected.get(view.capture_id) != split:
                        raise ValueError(f"Stage 02 view {view.capture_id} disagrees with the frozen split")
                    grouped.setdefault(view.capture_id, []).append(view)
            methods = (SAVED_FIT,) if split == "fit" else (FULL, DISJOINT)
            for capture in frozen[split]:
                candidates = grouped.get(capture, ())
                if len(candidates) == 1:
                    views[camera_id, capture] = candidates[0]
                if camera is None:
                    continue
                for method in methods:
                    if len(candidates) != 1:
                        reason = test_failures.get((camera_id, capture),
                                                   "Missing or duplicate Stage 02 monocular observation")
                        run.failure(split, capture, method, reason, camera_id=camera_id)
                    elif split == "fit" and capture not in poses:
                        run.failure(split, capture, method, "No saved Stage 04 fit pose for this observation",
                                    ids, camera_id=camera_id)
                    else:
                        run.view(candidates[0], ids, (camera.K, camera.D), split, method, poses.get(capture))

    pairs = load_certified_stereo_pairs(npz, detector, expected, board, size)
    stereo, transform, rect = _read_opencv_stereo(
        run, output / options["outputs"]["calibration"], size, board, names, intrinsics,
    )
    included, excluded = pairs.included, pairs.excluded
    run.provenance["stage02_certified_pair_count"] = len(included)
    if fresh_tests:
        included = tuple(pair for pair in included if pair.split != "test") + test_pairs
        excluded = {capture: reason for capture, reason in excluded.items() if expected[capture] != "test"}
        excluded.update(test_excluded)
    run.provenance["certified_pair_count"] = len(included)
    run.provenance["excluded_pairs"] = excluded
    for capture, reason in sorted(excluded.items()):
        ids0, ids1 = (ids if (camera, capture) in views else () for camera in (0, 1))
        run.excluded_pair(expected[capture], capture, 0, 1, reason, ids0, ids1,
                          rectification=rect is not None)
    if stereo is not None:
        fit_ids = {pair.capture_id for pair in included if pair.split == "fit"}
        if set(run.provenance["stereo_fit_capture_ids"]) != fit_ids:
            raise ValueError("Stage 05 fit captures disagree with the frozen certified fit pairs")
        for pair in included:
            run.pair(pair, stereo, transform, rect)


def _mathworks(run):
    root = run.root
    directory = root / "outputs/calibration/stage06/mathworks_charuco"
    rig = run.read_json(directory / "rig_calibration.json", "Stage 06 MathWorks rig calibration")
    metadata = run.read_json(directory / "metadata.json", "Stage 06 MathWorks input provenance")
    run.note("saved fit board poses", "Stage 06 did not save per-view fit poses. Fit reprojection uses a fixed-K,D pose reference, not saved calibration-fit residuals.")
    path = root / "data/raw/mathworks_charuco" / ARCHIVE_NAME
    if not path.is_file():
        run.note("Pinned MathWorks archive", "Local prerequisite file is missing.", path)
        return
    if rig is None or metadata is None:
        return
    views, records, archive, _ = load_mathworks_views(path)
    run.file(path, "Pinned MathWorks archive", verified_sha256=archive["sha256"])
    cameras = {str(camera): vendor for camera, vendor in CHARUCO_CAMERAS.items()}
    if (any(metadata.get(key) != archive[key] for key in ("sha256", "license"))
            or rig["convention"] != RIG_CONVENTION or rig["camera_ids"] != cameras
            or metadata["cameras"] != cameras or tuple(metadata["image_size"]) != CHARUCO_SIZE):
        raise ValueError("Stage 06 MathWorks artifact disagrees with the verified local archive")
    run.provenance.update(**archive, capture_alignment=metadata["capture_alignment"],
                          model_selection=metadata["model_selection"], detector_opencv=cv2.__version__,
                          artifact_opencv=metadata["opencv"], splits=metadata["splits"], image_size=CHARUCO_SIZE,
                          cross_camera_transform="relative transform from saved global rig poses",
                          fundamental_matrix="derived from the same fixed global rig relative transform",
                          intrinsics={key: {name: record[name] for name in ("model", "fit_capture_ids")}
                                      for key, record in rig["intrinsics"].items()})
    models, transforms = {}, {}
    for camera in CHARUCO_CAMERAS:
        record = rig["intrinsics"][str(camera)]
        if set(record["fit_capture_ids"]) != views["fit"][camera].keys():
            raise ValueError(f"MathWorks camera {camera}: detections differ from Stage 06 fit membership")
        models[camera] = tuple(np.asarray(record[key], dtype=float) for key in ("K", "D"))
        pose = rig["rig"]["T_camera_from_rig"].get(str(camera))
        if pose is None:
            run.note(f"camera {camera} global transform", "Camera is not reachable in the saved MathWorks rig.")
        else:
            transforms[camera] = validate_transform(pose)
    ids = np.arange(CHARUCO_BOARD.columns * CHARUCO_BOARD.rows)
    by_capture = {}
    for record in records:
        split, camera, capture = (record[key] for key in ("split", "camera", "capture_id"))
        by_capture.setdefault((split, capture), {})[camera] = record
        methods = (FIT_REFERENCE,) if split == "fit" else (FULL, DISJOINT)
        for method in methods:
            if record["used"]:
                run.view(views[split][camera][capture], ids, models[camera], split, method)
            else:
                run.failure(split, capture, method, record["reason"], record["corner_ids"], camera_id=camera)

    for camera0, camera1 in combinations(CHARUCO_CAMERAS, 2):
        if camera0 not in transforms or camera1 not in transforms:
            continue
        T = relative_transform(transforms[camera1], transforms[camera0])
        _, F = epipolar_matrices(T[:3, :3], T[:3, 3], models[camera0][0], models[camera1][0])
        stereo = _stereo_model(models[camera0], models[camera1], F)
        stereo.image_size, stereo.R10, stereo.t10 = CHARUCO_SIZE, T[:3, :3], T[:3, 3]
        rect = rectify_stereo(stereo, alpha=0.0, zero_disparity=True)
        if rect.axis != "horizontal":
            raise ValueError(f"MathWorks {camera0}-{camera1}: fixed geometry has no vertical residual")
        calibration_path = (directory / "rig_calibration.json").relative_to(root).as_posix()
        run.result["derived_rectification"].append(dict(
            dataset=run.dataset, camera_order=[camera0, camera1],
            transform="T_target_from_source from saved global rig poses",
            calibration_path=calibration_path,
            calibration_sha256=run.provenance["files"][calibration_path]["sha256"],
            image_size=list(rect.output_size), alpha=rect.alpha, zero_disparity=rect.zero_disparity,
            axis=rect.axis, ROI0=rect.ROI0, ROI1=rect.ROI1,
            **{key: getattr(rect, key).tolist() for key in ("R0_rect", "R1_rect", "P0", "P1", "Q")},
        ))
        for (split, capture), detections in by_capture.items():
            d0, d1 = detections[camera0], detections[camera1]
            left, right = (views[split][camera].get(capture) for camera in (camera0, camera1))
            if left is None or right is None:
                run.excluded_pair(split, capture, camera0, camera1,
                                  "Missing complete canonical ChArUco observation in at least one camera",
                                  d0["corner_ids"], d1["corner_ids"], rectification=True)
            else:
                run.pair(StereoPair(capture, split, left, right, ids, ids), stereo, T, rect)


def _synthetic(run):
    directory = run.root / "outputs/calibration/stage06"
    rig = run.read_json(directory / "rig_calibration.json", "Stage 06 synthetic rig calibration")
    graph = run.read_json(directory / "camera_graph.json", "Stage 06 synthetic camera graph")
    if rig is None:
        return
    if rig["convention"] != RIG_CONVENTION:
        raise ValueError("unexpected Stage 06 synthetic transform convention")
    truth = {int(camera): validate_transform(T) for camera, T in rig["T_camera_from_rig_ground_truth"].items()}
    run.provenance.update(convention=RIG_CONVENTION, reference_camera=rig["reference_camera"],
                          truth="saved T_camera_from_rig_ground_truth", length_unit="m")
    rows = run.result["synthetic_pose_rows"]
    for condition, selections in rig["conditions"].items():
        for selection, estimate in selections.items():
            for camera, T in estimate["T_camera_from_rig"].items():
                rows.append(dict(dataset=run.dataset, kind="global_pose", condition=condition,
                                 selection=selection, topology=estimate["topology"], camera=int(camera),
                                 path=estimate["paths"][camera], length_unit="m",
                                 **synthetic_pose_errors(T, truth[int(camera)])))
            if estimate["unreachable"]:
                run.note("synthetic global poses", f"{condition}/{selection}: no saved pose for cameras {estimate['unreachable']}.")
    if graph is None:
        return
    if graph.keys() != rig["conditions"].keys():
        raise ValueError("saved synthetic graph and rig conditions differ")
    for condition, record in graph.items():
        for edge in record["edges"]:
            src, dst = edge["source"], edge["destination"]
            reference = relative_transform(truth[dst], truth[src])
            if not np.allclose(reference, validate_transform(edge["T_ground_truth"])):
                raise ValueError(f"saved synthetic graph truth disagrees with rig truth for {src} → {dst}")
            rows.append(dict(dataset=run.dataset, kind="pairwise_edge", condition=condition,
                             source_camera=src, target_camera=dst, length_unit="m",
                             **synthetic_pose_errors(edge["T"], reference)))


def load_validation_overlay_image(dataset, camera_id, capture_id, project_root=PROJECT_ROOT):
    """Read one original BGR image by physical camera and frozen capture ID."""
    root = Path(project_root).resolve()
    if dataset == MATHWORKS:
        return load_mathworks_image(camera_id, capture_id, root / "data/raw/mathworks_charuco" / ARCHIVE_NAME)
    if dataset != OPENCV:
        raise ValueError(f"no original images for dataset {dataset!r}")
    config = load_config(project_root=root)["dataset"]
    side = next((side for side, camera in config["camera_ids"].items() if camera == camera_id), None)
    if side is None:
        raise ValueError(f"unknown OpenCV camera {camera_id!r}")
    manifest = pd.read_csv(config["processed_dir"] / "manifest.csv", dtype={"capture_id": str})
    selected = manifest.loc[manifest["capture_id"] == capture_id]
    if len(selected) != 1:
        raise ValueError(f"OpenCV capture {capture_id!r} is missing or ambiguous")
    row = selected.iloc[0]
    path = (root / row[f"{side}_image_path"]).resolve()
    if not path.is_relative_to(config[f"{side}_image_dir"]):
        raise ValueError(f"OpenCV image path does not belong to camera {camera_id}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2][::-1] != (row[f"{side}_width"], row[f"{side}_height"]):
        raise ValueError(f"{path}: missing image or original dimensions mismatch")
    return image


def run_calibration_validation(project_root=PROJECT_ROOT):
    """Return point rows, synthetic pose errors, exclusions, notes, and input provenance.

    Missing local inputs are reported without downloading, re-fitting calibration,
    or silently substituting new geometry. Conflicting saved provenance is an error.
    """
    root = Path(project_root).resolve()
    result = {key: [] for key in ("reprojection_rows", "epipolar_rows", "rectification_rows",
                                  "synthetic_pose_rows", "failure_rows", "prerequisite_notes",
                                  "derived_rectification")}
    result["provenance"] = {}
    roles = dict(fit="in-sample fit reference", validation="used in historical model selection; not independent",
                 test="reserved; not used in historical calibration or model selection")
    _opencv(_DatasetRun(result, root, OPENCV, split_roles=roles.copy()))
    _mathworks(_DatasetRun(result, root, MATHWORKS, split_roles=roles.copy()))
    _synthetic(_DatasetRun(result, root, SYNTHETIC))
    return result
