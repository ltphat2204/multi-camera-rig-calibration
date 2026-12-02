"""Load verified stereo observations and camera intrinsics for the OpenCV baseline."""

import json
from dataclasses import asdict
from hashlib import sha256

import cv2
import numpy as np
import pandas as pd

from .dataset import load_config
from .intrinsic import BoardGeometry, CalibrationView, load_intrinsic_calibration
from .stereo import TRANSFORM_CONVENTION, PairedObservations, StereoPair, validate_stereo_pairs


def load_certified_stereo_pairs(path, method, expected, board, image_size):
    """Join the certified Stage 02 stereo rows to expected {capture_id: split}.

    Monocular detections alone do not certify relative corner orientation. Stage 02
    saved stereo indices only for detections with resolved same-face ordering.
    """
    with np.load(path, allow_pickle=False) as arrays:
        objects, ids = arrays["object_points"], arrays["corner_indices"]
        images, captures, cameras, splits, sizes, indices = (
            arrays[f"{method}_{key}"] for key in ("image_points", "capture_ids", "camera_ids",
                                                 "splits", "image_sizes", "stereo_indices")
        )
    views = tuple(zip(images, captures, cameras, splits, sizes, strict=True))
    if (indices.ndim != 2 or indices.shape[1] != 2 or indices.dtype.kind not in "iu"
            or (indices < 0).any() or (indices >= len(views)).any()):
        raise ValueError("Stage 02 stereo indices are invalid")
    observed = {}
    for _, capture, camera, _, _ in views:
        if capture in expected:
            observed.setdefault(capture, []).append(camera)
    candidates, rejected, claimed = [], {}, set()
    for i, j in indices:
        img0, id0, cam0, split0, size0 = views[i]
        img1, id1, cam1, split1, size1 = views[j]
        if id0 != id1:
            for capture in {id0, id1} & expected.keys():
                rejected[str(capture)] = "stereo index rows disagree on capture ID"
            continue
        if id0 not in expected:
            continue
        capture = str(id0)
        if capture in claimed or sorted(observed[capture]) != [0, 1]:
            rejected[capture] = "duplicate stereo index or missing/duplicate camera observation"
        elif split0 != split1 or split0 != expected[capture]:
            rejected[capture] = "stored stereo views disagree with frozen split"
        else:
            candidates.append(StereoPair(
                capture, expected[capture], CalibrationView(capture, cam0, size0, objects, img0),
                CalibrationView(capture, cam1, size1, objects, img1), ids, ids,
            ))
        claimed.add(capture)
    checked = validate_stereo_pairs(candidates, board, image_size)
    included = tuple(pair for pair in checked.included if pair.capture_id not in rejected)
    valid_ids = {pair.capture_id for pair in included}
    rejected = {**checked.excluded, **rejected}
    for capture in expected.keys() - valid_ids - rejected.keys():
        rejected[capture] = ("no Stage 02 stereo certification (unresolved/invalid ordering)"
                             if sorted(observed.get(capture, [])) == [0, 1]
                             else "missing or duplicate Stage 02 camera observation")
    return PairedObservations(included, dict(sorted(rejected.items())))


def load_opencv_stereo_inputs(config_path="configs/opencv_stereo.yaml"):
    config = load_config(config_path)
    options = config["stereo_calibration"]
    root, output = config["project_root"], config["output_dir"]
    order = tuple(options["camera_order"])
    if order != ("left", "right") or options["flags"] != "CALIB_FIX_INTRINSIC":
        raise ValueError("Stage 05 requires left/right ordering and CALIB_FIX_INTRINSIC")
    fit, validation, test = (options[f"{name}_split"] for name in ("fit", "validation", "test"))
    if len({fit, validation, test}) != 3:
        raise ValueError("fit, validation and test must be distinct splits")
    paths = {key: (output / value).resolve() for key, value in options["outputs"].items()}
    if (set(paths) != {"calibration", "metrics", "figures"} or len(set(paths.values())) != 3
            or any(not path.is_relative_to(output) or path.name != "stage05" for path in paths.values())
            or any(path.is_relative_to(root / "data") or "stage04" in path.relative_to(output).parts
                   for path in paths.values())):
        raise ValueError("expected separate Stage 05 output directories under output_dir")
    geometry = config["calibration"]
    board = BoardGeometry(**geometry["inner_corners"], square_size=geometry["square_size"],
                          length_unit=geometry["length_unit"])
    selected_paths = {side: output / options["selected_intrinsics"][side] for side in order}
    selection_path = output / config["lens_distortion"]["outputs"]["metrics"] / "selection.json"
    for path in (*selected_paths.values(), selection_path):
        if not path.is_file():
            raise FileNotFoundError(f"Stage 04 selected intrinsic prerequisite missing: {path}")
    selections = {row["camera"]: row for row in json.loads(selection_path.read_text())}
    intrinsics = tuple(load_intrinsic_calibration(selected_paths[side]) for side in order)
    left, right = intrinsics
    image_size = left.image_size
    if image_size != right.image_size:
        raise ValueError("standard stereo calibration requires identical original camera resolutions")
    dataset = config["dataset"]
    processed = dataset["processed_dir"]
    inputs = {name: processed / name for name in ("manifest.csv", "splits.json",
                                                   "stage02_observations.npz", "stage02_observations.json")}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(f"Stage 05 paired observation prerequisite missing: {path}")
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    frozen = json.loads(inputs["splits.json"].read_text())
    expected = {capture: split for split in (fit, validation) for capture in frozen[split]}
    if len(expected) != len(frozen[fit]) + len(frozen[validation]) or expected.keys() & set(frozen[test]):
        raise ValueError("duplicate or overlapping captures in the frozen splits")
    stage02 = json.loads(inputs["stage02_observations.json"].read_text())
    detector = config["board_detection"]["method"]
    if (stage02["source_revision"] != dataset["source_revision"] or stage02["calibration"] != geometry
            or stage02["camera_ids"] != dataset["camera_ids"]):
        raise ValueError("Stage 02 source, board, or cameras do not match configuration")
    provenance = {}
    for side, camera in zip(order, intrinsics):
        selection = selections.get(side, {})
        if (camera.camera_id != dataset["camera_ids"][side] or selection.get("camera_id") != camera.camera_id
                or selection.get("model") != camera.distortion_model or camera.board != board
                or not camera.capture_ids or not set(camera.capture_ids) <= set(frozen[fit])
                or camera.metadata.get("detector") != detector or camera.metadata.get("sha256") != hashes
                or camera.metadata.get("fit_split") != fit or camera.metadata.get("validation_split") != validation
                or not selection.get("rationale")
                or camera.metadata.get("model_selection_rationale") != selection["rationale"]):
            raise ValueError(f"Stage 04 selected intrinsic provenance mismatch for {side}")
        path = selected_paths[side]
        provenance[side] = dict(path=str(path.relative_to(root)), sha256=sha256(path.read_bytes()).hexdigest(),
                                camera_id=camera.camera_id, model=camera.distortion_model,
                                distortion_order=camera.distortion_order, fit_capture_ids=camera.capture_ids,
                                rationale=selection["rationale"])
    manifest = pd.read_csv(inputs["manifest.csv"], dtype={"capture_id": str})
    manifest = manifest.loc[manifest["split"].isin((fit, validation))]
    if (manifest["capture_id"].duplicated().any()
            or dict(zip(manifest["capture_id"], manifest["split"])) != expected):
        raise ValueError("manifest disagrees with frozen fit/validation capture membership")
    manifest = manifest.set_index("capture_id")
    checked = load_certified_stereo_pairs(inputs["stage02_observations.npz"], detector, expected, board, image_size)
    rejected = dict(checked.excluded)
    included = []
    for pair in checked.included:
        row = manifest.loc[pair.capture_id]
        if any(row[f"{side}_camera_id"] != camera_id or
               (row[f"{side}_width"], row[f"{side}_height"]) != image_size
               for camera_id, side in enumerate(order)):
            rejected[pair.capture_id] = "manifest camera ID or image size mismatch"
        else:
            included.append(pair)
    provenance.update(selection=dict(path=str(selection_path.relative_to(root)),
                                     sha256=sha256(selection_path.read_bytes()).hexdigest()))
    metadata = dict(camera_order=dict(enumerate(order)), intrinsics=provenance, dataset=dataset["name"],
                    source=dataset["source"], source_revision=dataset["source_revision"],
                    detector=detector, ordering=stage02["ordering"], opencv=cv2.__version__,
                    image_size=image_size, board=asdict(board), transform_convention=TRANSFORM_CONVENTION,
                    inputs={name: dict(path=str(path.relative_to(root)), sha256=hashes[name])
                            for name, path in inputs.items()},
                    included=[dict(capture_id=p.capture_id, split=p.split, corners=len(p.corner_ids_left))
                              for p in included],
                    excluded=[dict(capture_id=capture, split=expected[capture], reason=reason)
                              for capture, reason in sorted(rejected.items())],
                    reserved_test_split=test)
    return config, paths, intrinsics, tuple(included), manifest, metadata


def load_pair_images(config, manifest, capture_id, image_size):
    """Load original BGR images by manifest capture ID for experiment figures."""
    row = manifest.loc[capture_id]
    images = tuple(cv2.imread(str(config["project_root"] / row[f"{side}_image_path"]))
                   for side in ("left", "right"))
    if any(image is None or image.shape[:2][::-1] != image_size for image in images):
        raise ValueError(f"capture {capture_id}: missing image or original dimensions mismatch")
    return images
