"""Monocular planar calibration with OpenCV's five-coefficient pinhole model."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .board_detection import generate_object_points
from .distortion import (
    DISTORTION_ORDER, MODEL_COEFFICIENTS, get_distortion_model_flags,
    validate_camera_matrix, validate_distortion_coefficients,
)

SOLVER_FLAGS = cv2.CALIB_USE_LU | cv2.CALIB_USE_QR
PARAMETER_ORDER = ("fx", "fy", "cx", "cy", *DISTORTION_ORDER)
DEFAULT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BoardGeometry:
    """Row-major inner-corner grid. Translations use length_unit."""
    columns: int
    rows: int
    square_size: float
    length_unit: str

    def __post_init__(self) -> None:
        generate_object_points(self.columns, self.rows, self.square_size)
        if not self.length_unit:
            raise ValueError("board length_unit is required")


@dataclass(frozen=True)
class CalibrationView:
    """One matched view with (N, 3) board points and (N, 2) or (N, 1, 2) pixels."""
    capture_id: str
    camera_id: int
    image_size: tuple[int, int]
    object_points: ArrayLike
    image_points: ArrayLike


@dataclass(frozen=True)
class ReprojectionErrors:
    """Pixel statistics and per-view (N, 2) observed-minus-projected residuals."""
    rms: float
    per_view_rms: tuple[float, ...]
    view_count: int
    point_count: int
    mean: float
    median: float
    p95: float
    residuals: tuple[FloatArray, ...]

    def metrics(self) -> dict:
        """Return the JSON-compatible summary without individual residual vectors."""
        return {key: value for key, value in vars(self).items() if key != "residuals"}


@dataclass(frozen=True)
class PoseEvaluation:
    """Ordered board-to-camera poses, with (V, 3) Rodrigues vectors and translations."""
    capture_ids: tuple[str, ...]
    rvecs: FloatArray
    tvecs: FloatArray
    errors: ReprojectionErrors


@dataclass(frozen=True)
class IntrinsicCalibration(PoseEvaluation):
    """Fit result. Image size is (width, height), and camera axes are right/down/forward.

    Standard deviations are local estimates from OpenCV, not absolute errors.
    Each pose describes its capture's board, with translation in board units.
    """
    camera_id: int
    image_size: tuple[int, int]
    camera_model: str
    K: FloatArray
    D: FloatArray
    distortion_order: tuple[str, ...]
    intrinsic_std: dict[str, float] | None
    extrinsic_std: FloatArray | None  # (V, 6), Rodrigues components then translation
    flags: int
    criteria: tuple[int, int, float]
    board: BoardGeometry
    opencv_rms: float
    metadata: dict
    distortion_model: str = "brown_conrady"
    free_coefficients: tuple[str, ...] = DISTORTION_ORDER
    fixed_coefficients: tuple[str, ...] = ()


def prepare_calibration_observations(
    views: Iterable[CalibrationView], board: BoardGeometry, *, min_views: int = 1,
) -> tuple[CalibrationView, ...]:
    """Validate one camera's views and normalize point arrays for OpenCV."""
    views = tuple(views)
    if min_views < 1 or len(views) < min_views:
        raise ValueError(f"need at least {max(1, min_views)} observations, got {len(views)}")
    first = views[0]
    expected = generate_object_points(board.columns, board.rows, board.square_size)
    count = len(expected)
    prepared = []
    seen = set()
    for view in views:
        if not view.capture_id or view.capture_id in seen:
            raise ValueError(f"missing or duplicate capture ID {view.capture_id!r}")
        seen.add(view.capture_id)
        if view.camera_id != first.camera_id:
            raise ValueError("observations must belong to one camera")
        if len(view.image_size) != 2 or any(
            not isinstance(value, (int, np.integer)) or value <= 0 for value in view.image_size
        ):
            raise ValueError("image size must be positive integer (width, height)")
        if tuple(view.image_size) != tuple(first.image_size):
            raise ValueError("inconsistent image resolutions")
        obj = np.asarray(view.object_points, dtype=np.float32)
        img = np.asarray(view.image_points, dtype=np.float32)
        if obj.shape != (count, 3) or img.shape not in ((count, 2), (count, 1, 2)):
            raise ValueError(f"{view.capture_id}: expected {count} matched points with compatible shapes")
        if not np.isfinite(obj).all() or not np.isfinite(img).all():
            raise ValueError(f"{view.capture_id}: points must be finite")
        if not np.allclose(obj, expected, rtol=1e-6, atol=0):
            raise ValueError(f"{view.capture_id}: object points disagree with row-major board geometry")
        xy = img.reshape(-1, 2)
        if (np.any(xy < 0) or np.any(xy >= view.image_size)
                or len(np.unique(xy, axis=0)) != count
                or np.linalg.matrix_rank(xy - xy[0]) < 2):
            raise ValueError(f"{view.capture_id}: invalid image corners")
        prepared.append(CalibrationView(view.capture_id, int(view.camera_id),
                                        tuple(map(int, view.image_size)), np.ascontiguousarray(obj),
                                        np.ascontiguousarray(xy.reshape(-1, 1, 2))))
    return tuple(prepared)


def load_stage02_views(
    path: str | Path, *, method: str, camera_id: int, split: str,
) -> tuple[CalibrationView, ...]:
    """Read monocular correspondences from the saved Stage 02 NPZ schema."""
    with np.load(path, allow_pickle=False) as arrays:
        objects = arrays["object_points"]
        images, captures, cameras, splits, sizes = (
            arrays[f"{method}_{key}"] for key in
            ("image_points", "capture_ids", "camera_ids", "splits", "image_sizes")
        )
        return tuple(
            CalibrationView(str(capture), int(camera), tuple(size), objects, image)
            for image, capture, camera, label, size in zip(images, captures, cameras, splits, sizes, strict=True)
            if camera == camera_id and label == split
        )


def _validate_model(K: FloatArray, D: FloatArray) -> None:
    validate_camera_matrix(K)
    validate_distortion_coefficients(D)


def compute_reprojection_errors(
    views: Iterable[CalibrationView], K: ArrayLike, D: ArrayLike,
    rvecs: ArrayLike, tvecs: ArrayLike,
) -> ReprojectionErrors:
    """Compute point-weighted RMS and per-view RMS for matching ordered poses."""
    K, D = np.asarray(K, dtype=float), np.asarray(D, dtype=float).reshape(-1)
    _validate_model(K, D)
    residuals = []
    for view, rvec, tvec in zip(views, rvecs, tvecs, strict=True):
        objects = np.asarray(view.object_points, dtype=float)
        observed = np.asarray(view.image_points, dtype=float)
        if (objects.ndim != 2 or objects.shape[1] != 3 or not len(objects)
                or observed.shape not in ((len(objects), 2), (len(objects), 1, 2))):
            raise ValueError("incompatible reprojection point shapes or counts")
        projected, _ = cv2.projectPoints(objects, np.asarray(rvec, dtype=float),
                                         np.asarray(tvec, dtype=float), K, D)
        residual = observed.reshape(-1, 2) - projected.reshape(-1, 2)
        if not np.isfinite(residual).all():
            raise ValueError(f"{view.capture_id}: non-finite reprojection residuals")
        residuals.append(residual)
    if not residuals:
        raise ValueError("no views to reproject")
    squared = [np.sum(residual**2, axis=1) for residual in residuals]
    pooled = np.concatenate(squared)
    magnitude = np.sqrt(pooled)
    return ReprojectionErrors(
        float(np.sqrt(pooled.mean())), tuple(float(np.sqrt(values.mean())) for values in squared),
        len(residuals), len(pooled), float(magnitude.mean()), float(np.median(magnitude)),
        float(np.percentile(magnitude, 95)), tuple(residuals),
    )


def calibrate_intrinsics(
    views: Iterable[CalibrationView], board: BoardGeometry, *, flags: int = 0,
    criteria: tuple[int, int, float] = DEFAULT_CRITERIA, metadata: Mapping | None = None,
    distortion_model: str = "brown_conrady", initial_distortion: ArrayLike | None = None,
) -> IntrinsicCalibration:
    """Fit K, free distortion coefficients, and board poses from three or more views."""
    views = prepare_calibration_observations(views, board, min_views=3)
    model_flags = get_distortion_model_flags(distortion_model)
    if flags & ~(SOLVER_FLAGS | model_flags):
        raise ValueError("only solver flags and the selected model constraints are supported")
    flags |= model_flags
    initial_D = validate_distortion_coefficients(
        np.zeros(5) if initial_distortion is None else initial_distortion,
        model=distortion_model,
    ).copy()
    size = views[0].image_size
    objects = [view.object_points for view in views]
    images = [view.image_points for view in views]
    initial_K = None
    if np.any(initial_D):
        initial_K = cv2.initCameraMatrix2D(objects, images, size, aspectRatio=0)
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, D, rotations, translations, std_i, std_e, per_view = cv2.calibrateCameraExtended(
        objects, images, size, initial_K, initial_D, flags=flags, criteria=criteria,
    )
    D = validate_distortion_coefficients(D, model=distortion_model)
    free = MODEL_COEFFICIENTS[distortion_model]
    fixed = tuple(name for name in DISTORTION_ORDER if name not in free)
    rvecs, tvecs = np.asarray(rotations).reshape(-1, 3), np.asarray(translations).reshape(-1, 3)
    if not np.isfinite(rvecs).all() or not np.isfinite(tvecs).all():
        raise ValueError("OpenCV returned non-finite board poses")
    errors = compute_reprojection_errors(views, K, D, rvecs, tvecs)
    if not (np.isclose(errors.rms, rms, atol=1e-5, rtol=1e-5)
            and np.allclose(errors.per_view_rms, per_view.ravel(), atol=1e-5, rtol=1e-5)):
        raise ValueError("independent reprojection RMS disagrees with OpenCV")
    # Some poorly conditioned fits produce non-finite covariance estimates.
    std_i = std_i.ravel()[:len(PARAMETER_ORDER)]
    intrinsic_std = dict(zip(PARAMETER_ORDER, map(float, std_i))) if np.isfinite(std_i).all() else None
    extrinsic_std = std_e.reshape(-1, 6) if np.isfinite(std_e).all() else None
    return IntrinsicCalibration(
        tuple(view.capture_id for view in views), rvecs, tvecs, errors, views[0].camera_id,
        size, "pinhole", K, D, DISTORTION_ORDER, intrinsic_std, extrinsic_std, flags,
        criteria, board, float(rms), {**(metadata or {}), "opencv_version": cv2.__version__},
        distortion_model, free, fixed,
    )


def evaluate_intrinsics(
    calibration: IntrinsicCalibration, views: Iterable[CalibrationView],
) -> PoseEvaluation:
    """Fit held-out board poses with fixed K and D and score the same corners."""
    views = prepare_calibration_observations(views, calibration.board)
    if views[0].camera_id != calibration.camera_id or views[0].image_size != calibration.image_size:
        raise ValueError("evaluation camera ID and resolution must match calibration")
    rvecs, tvecs = [], []
    for view in views:
        ok, rvec, tvec = cv2.solvePnP(view.object_points, view.image_points,
                                      calibration.K, calibration.D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError(f"solvePnP failed for {view.capture_id}")
        rvecs.append(rvec.ravel())
        tvecs.append(tvec.ravel())
    errors = compute_reprojection_errors(views, calibration.K, calibration.D, rvecs, tvecs)
    return PoseEvaluation(tuple(view.capture_id for view in views), np.asarray(rvecs),
                          np.asarray(tvecs), errors)


def _json_default(value: object) -> list:
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def save_intrinsic_calibration(
    path: str | Path, calibration: IntrinsicCalibration, *, validation: PoseEvaluation | None = None,
) -> None:
    """Save a versioned JSON artifact. Optional held-out poses and errors travel with it."""
    payload = {"schema_version": 1, "calibration": asdict(calibration)}
    if validation is not None:
        payload["validation"] = asdict(validation)
    serialized = json.dumps(payload, default=_json_default, allow_nan=False, indent=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized + "\n", encoding="utf-8")


def load_intrinsic_calibration(path: str | Path) -> IntrinsicCalibration:
    """Load the fit calibration from a saved JSON artifact."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["schema_version"] != 1:
        raise ValueError("unsupported intrinsic calibration schema version")
    record = payload["calibration"]
    for key in ("capture_ids", "image_size", "distortion_order", "criteria"):
        record[key] = tuple(record[key])
    for key in ("K", "D", "rvecs", "tvecs", "extrinsic_std"):
        if record[key] is not None:
            record[key] = np.asarray(record[key], dtype=float)
    _validate_model(record["K"], record["D"])
    if record["camera_model"] != "pinhole" or record["distortion_order"] != DISTORTION_ORDER:
        raise ValueError("unsupported camera model or distortion order")
    model = record.get("distortion_model", "brown_conrady")
    validate_distortion_coefficients(record["D"], model=model)
    free = MODEL_COEFFICIENTS[model]
    fixed = tuple(name for name in DISTORTION_ORDER if name not in free)
    for key, names in (("free_coefficients", free), ("fixed_coefficients", fixed)):
        if tuple(record.get(key, names)) != names:
            raise ValueError(f"invalid {key} for {model}")
        record[key] = names
    record["board"] = BoardGeometry(**record["board"])
    errors = record["errors"]
    errors["per_view_rms"] = tuple(errors["per_view_rms"])
    errors["residuals"] = tuple(np.asarray(residual, dtype=float) for residual in errors["residuals"])
    record["errors"] = ReprojectionErrors(**errors)
    return IntrinsicCalibration(**record)
