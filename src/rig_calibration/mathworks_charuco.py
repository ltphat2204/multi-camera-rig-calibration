"""Load and calibrate a three-camera subset of the MathWorks ChArUco dataset."""

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .camera_model import create_checkerboard_points
from .dataset import PROJECT_ROOT
from .evaluation import evaluate_cross_camera, evaluate_epipolar_rectification
from .intrinsic import BoardGeometry, CalibrationView, calibrate_intrinsics, evaluate_intrinsics
from .rig import (TRANSFORM_CONVENTION, CameraGraph, RigEdge, build_rig, compose_path, cycle_error)
from .stereo import calibrate_stereo, matched_stereo_pairs, rectify_stereo

SOURCE_DOC = "https://www.mathworks.com/help/vision/ref/estimatemulticameraparameters.html"
ARCHIVE_NAME = "overlapping-cameras-charuco-with-intrinsics.zip"
ARCHIVE_URL = f"https://www.mathworks.com/supportfiles/vision/data/{ARCHIVE_NAME}"
ARCHIVE_SHA256 = "33d6f5e4fee1fcc74136d5c5ae8769cbe96efdd5ebf178d771c5d64a618ed3e4"
ARCHIVE_PATH = PROJECT_ROOT / "data/raw/mathworks_charuco" / ARCHIVE_NAME
CAMERAS = {0: "Cam001", 1: "Cam002", 2: "Cam003"}
IMAGE_SIZE = (1280, 720)
BOARD = BoardGeometry(4, 4, 0.0915, "m")  # 5×5 squares, 4×4 internal corners
MODEL_TOLERANCE_PX = 0.01


def _detect_views(archive):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
    board = cv2.aruco.CharucoBoard((5, 5), BOARD.square_size, 0.068, dictionary,
                                   np.arange(144, 156, dtype=np.int32))
    detector = cv2.aruco.CharucoDetector(board)
    objects = create_checkerboard_points(BOARD.columns, BOARD.rows, BOARD.square_size)
    # Shift the board origin to the first inner corner for the existing stereo API.
    native = board.getChessboardCorners()
    if not np.allclose(native - native[0], objects, atol=1e-7, rtol=0):
        raise ValueError("ChArUco corner IDs do not match the expected board geometry")
    views = {split: {camera: {} for camera in CAMERAS} for split in ("fit", "validation", "test")}
    records = []
    for camera, vendor in CAMERAS.items():
        for index in range(1, 21):
            capture = f"Image{index:03d}"
            split = "fit" if index <= 16 else "validation" if index <= 18 else "test"
            name = f"{vendor}/{capture}.png"
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape[::-1] != IMAGE_SIZE:
                raise ValueError(f"{name}: expected a decodable {IMAGE_SIZE} image")
            points, ids, _, _ = detector.detectBoard(image)
            ids = ids.ravel() if ids is not None else np.empty(0, dtype=int)
            order = np.argsort(ids)
            complete = np.array_equal(ids[order], np.arange(len(objects)))
            if complete:
                views[split][camera][capture] = CalibrationView(capture, camera, IMAGE_SIZE,
                                                                 objects, points[order])
            records.append(dict(camera=camera, vendor_camera=vendor, capture_id=capture, split=split,
                                image=name, corner_ids=ids[order].tolist(), used=complete,
                                reason=None if complete else "expected all 16 canonical ChArUco corner IDs"))
    return views, records


def _fit_intrinsics(views):
    selected, comparisons = {}, []
    for camera in CAMERAS:
        fit, validation, test = (tuple(views[split][camera].values())
                                 for split in ("fit", "validation", "test"))
        if len(fit) < 8 or min(len(validation), len(test)) < 2:
            raise ValueError(f"camera {camera}: insufficient complete ChArUco views across splits")
        candidates = []
        for model in ("pinhole", "radial", "brown_conrady"):
            calibration = calibrate_intrinsics(fit, BOARD, distortion_model=model)
            score = evaluate_intrinsics(calibration, validation).errors.rms
            candidates.append((calibration, score))
        best_score = min(score for _, score in candidates)
        winner = next(c for c, score in candidates if score <= best_score + MODEL_TOLERANCE_PX)
        selected[camera] = winner
        for calibration, score in candidates:
            chosen = calibration is winner
            comparisons.append(dict(camera=camera, model=calibration.distortion_model, selected=chosen,
                                    fit_count=len(fit), fit_rms_px=calibration.errors.rms,
                                    validation_rms_px=score,
                                    test_rms_px=evaluate_intrinsics(winner, test).errors.rms if chosen else None))
    return selected, comparisons


@contextmanager
def _open_verified_archive(path):
    with Path(path).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise ValueError("archive SHA-256 does not match the documented MathWorks dataset")
        stream.seek(0)
        with ZipFile(stream) as archive:
            license_text = archive.read("LICENSE").decode("utf-8")
            if not license_text.startswith("MIT License\n\nCopyright (c) 2021 Francois Rameau"):
                raise ValueError("MathWorks archive license does not match the expected MIT notice")
            yield archive, digest, license_text


def load_mathworks_views(path=ARCHIVE_PATH):
    """Read and detect the pinned local archive without fitting or writing anything.

    Return split-indexed views, all detection records, archive provenance, and
    the archive's license text. Partial detections stay in the records only.
    """
    with _open_verified_archive(path) as (archive, digest, license_text):
        views, records = _detect_views(archive)
    provenance = dict(source=SOURCE_DOC, archive=ARCHIVE_URL, sha256=digest,
                      license="MIT (archive LICENSE)")
    return views, records, provenance, license_text


def load_mathworks_image(camera_id, capture_id, path=ARCHIVE_PATH):
    """Read one original BGR image from the verified local dataset archive."""
    if camera_id not in CAMERAS or capture_id not in {f"Image{i:03d}" for i in range(1, 21)}:
        raise ValueError("unknown MathWorks camera or capture")
    name = f"{CAMERAS[camera_id]}/{capture_id}.png"
    with _open_verified_archive(path) as (archive, _, _license):
        image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2][::-1] != IMAGE_SIZE:
        raise ValueError(f"{name}: expected a decodable {IMAGE_SIZE} image")
    return image


def run_mathworks_rig(path=ARCHIVE_PATH):
    """Fit intrinsics on fit images only, then fit and evaluate three stereo edges."""
    views, records, provenance, license_text = load_mathworks_views(path)
    intrinsics, camera_metrics = _fit_intrinsics(views)
    edges, cross_rows, epipolar_rows = [], [], []
    for source, destination in combinations(CAMERAS, 2):
        fit = matched_stereo_pairs(BOARD, views["fit"], source, destination)
        test = matched_stereo_pairs(BOARD, views["test"], source, destination, split="test")
        if len(fit) < 3 or len(test) < 2:
            raise ValueError(f"edge {source} → {destination}: insufficient shared fit or test captures")
        left, right = intrinsics[source], intrinsics[destination]
        stereo = calibrate_stereo(fit, BOARD, IMAGE_SIZE, left.K, left.D, right.K, right.D)
        edges.append(RigEdge.from_stereo(source, destination, stereo))
        label = f"{source} → {destination}"
        cross, _ = evaluate_cross_camera(test, stereo)
        cross_rows.extend({**row, "edge": label, "split": "test"} for row in cross)
        epipolar = evaluate_epipolar_rectification(test, stereo, rectify_stereo(stereo))
        epipolar_rows.extend(dict(edge=label, **row) for row in epipolar)

    graph = CameraGraph(CAMERAS, edges)
    rig = build_rig(graph)
    if not rig.complete:
        raise ValueError(f"disconnected observation graph: {graph.components()}")
    direct, alternate = (0, 2), (0, 1, 2)
    closure = cycle_error(graph, alternate)
    calibration = dict(
        convention=TRANSFORM_CONVENTION, length_unit="m", camera_ids=CAMERAS,
        graph=dict(connected=graph.connected, components=graph.components(), reachable_from_camera_0=graph.reachable()),
        rig=asdict(rig), edges=[dict(**asdict(edge), capture_count=edge.observation_count,
                                   direction=f"T_{edge.destination}_from_{edge.source}") for edge in edges],
        intrinsics={camera: dict(K=c.K, D=c.D, distortion_order=c.distortion_order,
                                 model=c.distortion_model, fit_capture_ids=c.capture_ids,
                                 fit_rvec_span_rad=np.ptp(c.rvecs, axis=0), fit_t_span_m=np.ptp(c.tvecs, axis=0))
                    for camera, c in intrinsics.items()},
        cycle=dict(**asdict(closure), direct_path=direct, alternate_path=alternate,
                   T_direct=compose_path(graph, direct), T_alternate=compose_path(graph, alternate)))
    metadata = dict(dataset="MathWorks Overlapping Cameras — ChArUco (Cam001–Cam003)",
                    **provenance,
                    opencv=cv2.__version__, image_size=IMAGE_SIZE, cameras=CAMERAS,
                    board=dict(squares=[5, 5], square_m=BOARD.square_size, marker_m=0.068,
                               dictionary="DICT_6X6_1000", marker_ids=list(range(144, 156))),
                    capture_alignment="Publisher's aligned image indices; hardware timestamps not supplied.",
                    splits="Image001–016 fit, Image017–018 model selection, Image019–020 test.",
                    intrinsic_provenance="Refit on complete ChArUco views; no vendor MAT parameters or Stage 05 intrinsics used.",
                    model_selection=f"Simplest model within {MODEL_TOLERANCE_PX} px of best validation RMS.",
                    ground_truth_available=False, caveat="Shared observations can correlate separate edge fits.")
    tables = dict(observations=records, intrinsic_metrics=camera_metrics, cross_camera_reprojection=cross_rows,
                  epipolar_rectification=epipolar_rows)
    return graph, calibration, metadata, tables, license_text
