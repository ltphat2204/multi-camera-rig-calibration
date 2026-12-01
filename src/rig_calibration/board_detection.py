"""Checkerboard detection and calibration-ready correspondences."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Literal, Mapping

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .camera_model import create_checkerboard_points
from .dataset import CAMERAS

Method = Literal["classic", "sb"]
Pattern = tuple[int, int]
Points = NDArray[np.float32]


@dataclass(frozen=True)
class Detection:
    """Image points in original pixels (N, 1, 2), with image size (width, height)."""

    method: Method
    image_size: tuple[int, int] | None
    elapsed_ms: float
    points: Points | None
    failure_reason: str | None = None
    orientation: str | None = None
    orientation_failure: str | None = None

    @property
    def found(self) -> bool:
        return self.points is not None and self.failure_reason is None


@dataclass(frozen=True)
class Observation:
    """One camera view with matching planar (N, 3) points in length_unit."""

    capture_id: str
    camera_id: int
    split: str
    image_path: Path
    pattern: Pattern
    length_unit: str
    object_points: Points
    detection: Detection

    @property
    def image_points(self) -> Points | None:
        return self.detection.points


@dataclass(frozen=True)
class StereoObservation:
    """Two views whose point index refers to the same physical corner."""

    capture_id: str
    left: Observation
    right: Observation


def generate_object_points(columns: int, rows: int, square_size: float) -> Points:
    """Return float32 (N, 3) board points in square_size units, X varying fastest."""
    with np.errstate(over="ignore"):
        points = create_checkerboard_points(columns, rows, square_size).astype(np.float32)
    if not np.isfinite(points).all() or (len(points) > 1 and not points[1].any()):
        raise ValueError("board geometry cannot be represented as float32")
    return points


def _gray(image: NDArray[np.uint8] | None) -> NDArray[np.uint8]:
    if image is None or not isinstance(image, np.ndarray) or not image.size or image.dtype != np.uint8:
        raise ValueError("expected a nonempty uint8 image")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        conversion = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(image, conversion)
    raise ValueError("expected grayscale, BGR or BGRA image")


def _opencv_points(points: Points | None) -> Points | None:
    # OpenCV 4 returns (N, 1, 2); OpenCV 5 can return (N, 2).
    if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 2:
        return points[:, None, :]
    return points


def _valid_points(points: Points | None, pattern: Pattern, size: tuple[int, int] | None) -> bool:
    return (
        isinstance(points, np.ndarray)
        and points.shape == (pattern[0] * pattern[1], 1, 2)
        and points.dtype == np.float32
        and np.isfinite(points).all()
        and size is not None
        and (points >= 0).all()
        and (points < np.asarray(size)).all()
        and len(np.unique(points.reshape(-1, 2), axis=0)) == len(points)
    )


def _winding(grid: Points) -> Points:
    across = grid[:-1, 1:] - grid[:-1, :-1]
    down = grid[1:, :-1] - grid[:-1, :-1]
    across_bottom = grid[1:, 1:] - grid[1:, :-1]
    down_right = grid[1:, 1:] - grid[:-1, 1:]
    # All four turns must agree, rejecting crossed or folded cells.
    return np.stack([
        x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
        for x, y in ((across, down), (across, down_right),
                     (across_bottom, down), (across_bottom, down_right))
    ])


def _orient(gray: NDArray[np.uint8], grid: Points) -> tuple[Points | None, str]:
    """Use same-face winding and checker color to resolve rectangular grid flips."""
    rows, columns = grid.shape[:2]
    if rows % 2 == columns % 2:
        return None, "180-degree symmetry preserves checker color"
    name = "as_detected"
    if (_winding(grid) < 0).all():
        grid = grid[:, ::-1]
        name = "flip_columns"

    # Sample each interior square center and vote using local 2-by-2 cell blocks.
    centers = (grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]) / 4
    sample = cv2.remap(gray, centers, None, cv2.INTER_LINEAR).astype(np.float32)
    contrast = (sample[:-1, :-1] + sample[1:, 1:] - sample[:-1, 1:] - sample[1:, :-1]) / 2
    parity = (-1) ** np.indices(contrast.shape).sum(axis=0)
    votes = contrast * parity
    bright = np.mean(votes >= 12)
    dark = np.mean(votes <= -12)
    if max(bright, dark) < 0.8:
        return None, "checker color evidence is weak or inconsistent"
    if dark > bright:
        grid = grid[::-1, ::-1]
        name = "rotate_180" if name == "as_detected" else "flip_rows"
    return np.ascontiguousarray(grid.reshape(-1, 1, 2)), name


def detect_checkerboard(
    image: NDArray[np.uint8] | None,
    pattern: Pattern,
    method: Method = "classic",
    *,
    classic_flags: int = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    subpixel_window: tuple[int, int] = (5, 5),
    subpixel_criteria: tuple[int, float] = (30, 0.01),
    sb_flags: int = cv2.CALIB_CB_NORMALIZE_IMAGE,
) -> Detection:
    """Detect (columns, rows) on full-size pixels. Timing includes validation and ordering.

    Output uses row-major order. When orientation is resolved, X then Y have
    positive winding in the image and the first interior cell is the bright
    parity. Unresolved detections retain their local order for monocular use.
    """
    if method not in ("classic", "sb"):
        raise ValueError(f"unknown checkerboard detector: {method}")
    if len(pattern) != 2 or any(type(value) is not int or value < 3 for value in pattern):
        raise ValueError("pattern must contain columns and rows of at least 3")
    started = perf_counter()
    size = None
    points, orientation, orientation_failure, failure = None, None, None, None
    try:
        gray = _gray(image)
        size = gray.shape[1], gray.shape[0]
        if method == "classic":
            found, corners = cv2.findChessboardCorners(gray, pattern, flags=classic_flags)
        else:
            found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=sb_flags)
        if not found:
            raise ValueError("checkerboard not found")
        corners = _opencv_points(corners)
        if not _valid_points(corners, pattern, size):
            raise ValueError("invalid detector corner array")
        if method == "classic":
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, *subpixel_criteria)
            corners = _opencv_points(cv2.cornerSubPix(
                gray, corners.copy(), tuple(subpixel_window), (-1, -1), criteria
            ))
        if not _valid_points(corners, pattern, size):
            raise ValueError("invalid refined corner array")
        grid = corners.reshape(pattern[1], pattern[0], 2)
        winding = _winding(grid)
        if not ((winding > 0).all() or (winding < 0).all()):
            raise ValueError("inconsistent corner grid winding")
        ordered, evidence = _orient(gray, grid)
        if ordered is None:
            points = corners.copy()
            orientation_failure = evidence
        else:
            points = ordered.copy()
            orientation = evidence
        points.setflags(write=False)
    except (ValueError, cv2.error) as error:
        failure = str(error)
    return Detection(method, size, (perf_counter() - started) * 1000,
                     points, failure, orientation, orientation_failure)


def detect_checkerboard_classic(
    image: NDArray[np.uint8] | None, pattern: Pattern, *,
    flags: int = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    subpixel_window: tuple[int, int] = (5, 5),
    subpixel_criteria: tuple[int, float] = (30, 0.01),
) -> Detection:
    """Detect (columns, rows) and refine pixel locations with cornerSubPix."""
    return detect_checkerboard(image, pattern, classic_flags=flags,
                               subpixel_window=subpixel_window, subpixel_criteria=subpixel_criteria)


def detect_checkerboard_sb(
    image: NDArray[np.uint8] | None, pattern: Pattern, *,
    flags: int = cv2.CALIB_CB_NORMALIZE_IMAGE,
) -> Detection:
    """Detect (columns, rows) with the sector-based detector at subpixel precision."""
    return detect_checkerboard(image, pattern, "sb", sb_flags=flags)


def compute_corner_coverage(points: Points, image_size: tuple[int, int]) -> dict[str, float]:
    """Return convex-hull image area fraction and bounding-box width/height fractions."""
    width, height = image_size
    corners = np.asarray(points, dtype=np.float32)
    if corners.ndim == 3 and corners.shape[1:] == (1, 2):
        corners = corners[:, 0]
    if (corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3
            or not np.isfinite(corners).all() or min(width, height) <= 0
            or (corners < 0).any() or (corners >= image_size).any()):
        raise ValueError("expected at least three in-bounds (x, y) pixel points")
    extent = np.ptp(corners, axis=0)
    return {
        "hull_fraction": cv2.contourArea(cv2.convexHull(corners)) / (width * height),
        "width_fraction": float(extent[0] / width),
        "height_fraction": float(extent[1] / height),
    }


def collect_monocular_observations(
    manifest: pd.DataFrame, config: Mapping, *, splits: Iterable[str] = ("fit", "validation"),
    method: Method | None = None,
) -> tuple[list[Observation], list[Observation]]:
    """Read Stage 00 manifest images and return valid and failed observations."""
    board = config["calibration"]
    pattern = board["inner_corners"]["columns"], board["inner_corners"]["rows"]
    object_points = generate_object_points(*pattern, board["square_size"])
    object_points.setflags(write=False)
    options = dict(config.get("board_detection", {}))
    configured_method = options.pop("method", "classic")
    selected = manifest[manifest["split"].isin(tuple(splits))]
    if selected["capture_id"].duplicated().any():
        raise ValueError("manifest contains duplicate capture IDs in selected splits")
    valid, failed = [], []
    for row in selected.itertuples(index=False):
        for side in CAMERAS:
            camera_id = getattr(row, f"{side}_camera_id")
            if camera_id != config["dataset"]["camera_ids"][side]:
                raise ValueError(f"manifest camera ID mismatch for {side}")
            path = config["project_root"] / getattr(row, f"{side}_image_path")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            expected = getattr(row, f"{side}_width"), getattr(row, f"{side}_height")
            selected_method = configured_method if method is None else method
            if image is None:
                detection = Detection(selected_method, None, 0.0, None, "unreadable image")
            elif image.shape[:2][::-1] != expected:
                detection = Detection(selected_method, image.shape[:2][::-1], 0.0, None,
                                      "image size differs from manifest")
            else:
                detection = detect_checkerboard(image, pattern, selected_method, **options)
            observation = Observation(str(row.capture_id), camera_id, row.split, path, pattern,
                                      board["length_unit"], object_points, detection)
            (valid if detection.found else failed).append(observation)
    return valid, failed


def collect_stereo_observations(
    observations: Iterable[Observation], camera_ids: Mapping[str, int],
) -> tuple[list[StereoObservation], dict[str, str]]:
    """Pair one detector run by capture ID, requiring same-face, unmirrored views."""
    captures: dict[str, dict[int, list[Observation]]] = {}
    for view in observations:
        captures.setdefault(view.capture_id, {}).setdefault(view.camera_id, []).append(view)
    accepted, rejected = [], {}
    for capture_id, views in captures.items():
        if any(len(views.get(camera_ids[side], ())) != 1 for side in CAMERAS):
            rejected[capture_id] = "missing or duplicate camera observation"
            continue
        left, right = (views[camera_ids[side]][0] for side in CAMERAS)
        if left.split != right.split or left.pattern != right.pattern or (
            left.length_unit != right.length_unit or not np.array_equal(left.object_points, right.object_points)
        ):
            rejected[capture_id] = "inconsistent split or object geometry"
            continue
        for side, view in zip(CAMERAS, (left, right)):
            result = view.detection
            if not result.found:
                rejected[capture_id] = f"{side}: {result.failure_reason or 'missing corners'}"
                break
            if not _valid_points(result.points, view.pattern, result.image_size):
                rejected[capture_id] = f"{side}: invalid corner array"
                break
            grid = result.points.reshape(view.pattern[1], view.pattern[0], 2)
            if not result.orientation or not (_winding(grid) > 0).all():
                rejected[capture_id] = f"{side}: {result.orientation_failure or 'unresolved corner ordering'}"
                break
        else:
            accepted.append(StereoObservation(capture_id, left, right))
    return accepted, rejected
