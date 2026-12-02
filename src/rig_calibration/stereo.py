"""Fixed-intrinsic stereo geometry: left (camera 0) to right (camera 1)."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .camera_model import camera_center, project_points_opencv, transform_points
from .distortion import undistort_points, validate_camera_matrix, validate_distortion_coefficients
from .intrinsic import BoardGeometry, CalibrationView, DEFAULT_CRITERIA, prepare_calibration_observations

TRANSFORM_CONVENTION = "P1 = R10 @ P0 + t10 (column vectors; camera 0 left, camera 1 right)"


@dataclass(frozen=True)
class StereoPair:
    """Full checkerboard views in canonical object-point order, never sorted independently."""

    capture_id: str
    split: str
    left: CalibrationView | None
    right: CalibrationView | None
    corner_ids_left: np.ndarray
    corner_ids_right: np.ndarray


@dataclass(frozen=True)
class PairedObservations:
    included: tuple[StereoPair, ...]
    excluded: dict[str, str]


def matched_stereo_pairs(board, views, source, destination, *, split="fit"):
    """Match canonical views by capture ID and remap physical cameras to local (0, 1)."""
    ids = np.arange(board.columns * board.rows)
    return [StereoPair(cid, split, replace(views[source][cid], camera_id=0),
                       replace(views[destination][cid], camera_id=1), ids, ids)
            for cid in sorted(views[source].keys() & views[destination].keys())]


def _image_size(size):
    if len(size) != 2 or any(type(n) is bool or not isinstance(n, (int, np.integer)) or n <= 0 for n in size):
        raise ValueError("expected positive integer (width, height)")
    return tuple(map(int, size))


def validate_stereo_pairs(pairs, board: BoardGeometry, image_size) -> PairedObservations:
    """Check raw points, physical-corner IDs and dimensions, retaining rejection reasons.

    Capture identity and canonical detector ordering are required upstream; numeric
    arrays cannot by themselves establish simultaneity or physical corner identity.
    """
    pairs = tuple(pairs)
    size = _image_size(image_size)
    canonical_ids = np.arange(board.columns * board.rows)
    seen, duplicate = set(), set()
    for pair in pairs:
        if pair.capture_id in seen:
            duplicate.add(pair.capture_id)
        seen.add(pair.capture_id)
    included, excluded = [], {}
    for pair in pairs:
        capture_id = pair.capture_id
        try:
            if not capture_id or capture_id in duplicate:
                raise ValueError("missing or duplicate capture ID")
            if pair.left is None or pair.right is None:
                raise ValueError("missing camera observation")
            if not pair.split or pair.left.capture_id != capture_id or pair.right.capture_id != capture_id:
                raise ValueError("missing split or mismatched capture IDs")
            if (pair.left.camera_id, pair.right.camera_id) != (0, 1):
                raise ValueError("expected camera IDs (0 left, 1 right)")
            if _image_size(pair.left.image_size) != size or _image_size(pair.right.image_size) != size:
                raise ValueError("both camera image sizes must match the calibration size")
            prepared = []
            for side, view, ids in (("left", pair.left, pair.corner_ids_left),
                                    ("right", pair.right, pair.corner_ids_right)):
                ids = np.asarray(ids)
                if ids.dtype.kind not in "iu" or not np.array_equal(ids, canonical_ids):
                    raise ValueError(f"{side}: corner IDs must match canonical row-major order")
                if any(np.asarray(points).dtype.kind not in "fiu" for points in
                       (view.object_points, view.image_points)):
                    raise ValueError(f"{side}: expected real numeric point arrays")
                try:
                    prepared.extend(prepare_calibration_observations((view,), board))
                except ValueError as exc:
                    raise ValueError(f"{side}: {exc}") from exc
            if not np.array_equal(prepared[0].object_points, prepared[1].object_points):
                raise ValueError("camera object points differ")
            included.append(StereoPair(capture_id, pair.split, *prepared,
                                       canonical_ids.copy(), canonical_ids.copy()))
        except (ValueError, TypeError, OverflowError) as exc:
            excluded[capture_id] = str(exc)
    return PairedObservations(tuple(included), excluded)


def validate_rotation(R, *, atol=1e-7):
    R = np.asarray(R, dtype=float)
    if (R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=atol)
            or not np.isclose(np.linalg.det(R), 1, rtol=0, atol=atol)):
        raise ValueError("rotation must have orthonormal columns and determinant +1")
    return R


def _translation(t):
    t = np.asarray(t, dtype=float)
    if t.shape not in ((3,), (3, 1), (1, 3)) or not np.isfinite(t).all():
        raise ValueError("expected a finite length-three translation")
    return t.reshape(3)


def homogeneous_transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = validate_rotation(R), _translation(t)
    return T


def invert_transform(R, t):
    """Return the homogeneous transform in the reverse direction."""
    R, t = validate_rotation(R), _translation(t)
    return homogeneous_transform(R.T, -R.T @ t)


def stereo_camera_center(R10, t10):
    return camera_center(validate_rotation(R10), _translation(t10))


def stereo_baseline(R10, t10):
    return float(np.linalg.norm(stereo_camera_center(R10, t10)))


def relative_pose(R0_board, t0_board, R1_board, t1_board):
    """Compose the two board-to-camera poses to give R10, t10."""
    T10 = homogeneous_transform(R1_board, t1_board) @ invert_transform(R0_board, t0_board)
    return T10[:3, :3], T10[:3, 3]


def skew(t):
    x, y, z = _translation(t)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def epipolar_matrices(R10, t10, K0, K1):
    """E acts on normalized rays; F acts on ideal pixels in the original K grids."""
    E = skew(t10) @ validate_rotation(R10)
    inv0, inv1 = (np.linalg.inv(validate_camera_matrix(K)) for K in (K0, K1))
    return E, inv1.T @ E @ inv0


def validate_epipolar_matrices(E, F, R10, t10, K0, K1, *, rtol=1e-6):
    for name, actual, expected in zip(("E", "F"), (E, F), epipolar_matrices(R10, t10, K0, K1)):
        actual = np.asarray(actual, dtype=float)
        if actual.shape != (3, 3) or not np.isfinite(actual).all():
            raise ValueError(f"{name} must be a finite 3x3 matrix")
        s = np.linalg.svd(actual, compute_uv=False)
        if (s[0] == 0 or s[2] > rtol * s[1] or s[1] <= np.finfo(float).eps * s[0]
                or (name == "E" and not np.isclose(s[0], s[1], rtol=rtol, atol=0))):
            raise ValueError(f"{name} has invalid singular values")
        a, b = actual / np.linalg.norm(actual), expected / np.linalg.norm(expected)
        if min(np.linalg.norm(a - b), np.linalg.norm(a + b)) > rtol:
            raise ValueError(f"{name} disagrees with the fixed camera geometry up to scale")


@dataclass(frozen=True)
class StereoCalibration:
    capture_ids: tuple[str, ...]
    board: BoardGeometry
    image_size: tuple[int, int]
    K0: np.ndarray
    D0: np.ndarray
    K1: np.ndarray
    D1: np.ndarray
    R10: np.ndarray
    t10: np.ndarray
    E: np.ndarray
    F: np.ndarray
    rms: float
    per_view_rms: np.ndarray | None  # (views, 2), left then right
    flags: int
    criteria: tuple[int, int, float]


def calibrate_stereo(pairs, board, image_size, K0, D0, K1, D1, *, fit_split="fit",
                     flags=cv2.CALIB_FIX_INTRINSIC, criteria=DEFAULT_CRITERIA) -> StereoCalibration:
    """Run OpenCV stereoCalibrate (Extended if available) on raw fit points only.

    K and D are fixed in the original image grid. OpenCV's first camera is left;
    the returned R, T take coordinates from that camera into the second (right).
    """
    if flags != cv2.CALIB_FIX_INTRINSIC:
        raise ValueError("the primary solve requires CALIB_FIX_INTRINSIC alone")
    checked = validate_stereo_pairs(pairs, board, image_size)
    if checked.excluded:
        raise ValueError(f"invalid stereo pairs: {checked.excluded}")
    pairs = checked.included
    if len(pairs) < 3 or any(pair.split != fit_split for pair in pairs):
        raise ValueError("need at least three pairs from the fit split only")
    size = _image_size(image_size)
    inputs = (validate_camera_matrix(K0).copy(), validate_distortion_coefficients(D0).copy(),
              validate_camera_matrix(K1).copy(), validate_distortion_coefficients(D1).copy())
    args = ([pair.left.object_points for pair in pairs], [pair.left.image_points for pair in pairs],
            [pair.right.image_points for pair in pairs], *(a.copy() for a in inputs), size)
    extended = getattr(cv2, "stereoCalibrateExtended", None)
    if extended is not None:
        output = extended(*args, None, None, flags=flags, criteria=criteria)
        per_view = np.asarray(output[-1]).reshape(len(pairs), 2)
    else:
        output = cv2.stereoCalibrate(*args, flags=flags, criteria=criteria)
        per_view = None
    rms, actual_K0, actual_D0, actual_K1, actual_D1, R10, t10, E, F = output[:9]
    actual = actual_K0, actual_D0.ravel(), actual_K1, actual_D1.ravel()
    if any(a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=1e-12)
           for a, b in zip(actual, inputs)):
        raise ValueError("OpenCV changed fixed intrinsic parameters")
    t10 = _translation(t10)
    forward, reverse = homogeneous_transform(R10, t10), invert_transform(R10, t10)
    if not all(np.allclose(T, np.eye(4), atol=1e-7) for T in (forward @ reverse, reverse @ forward)):
        raise ValueError("inconsistent stereo transform and inverse")
    if stereo_baseline(R10, t10) <= 0:
        raise ValueError("stereo baseline must be nonzero")
    if E is None or F is None:
        expected_E, expected_F = epipolar_matrices(R10, t10, inputs[0], inputs[2])
        E, F = (expected_E if E is None else E), (expected_F if F is None else F)
    validate_epipolar_matrices(E, F, R10, t10, inputs[0], inputs[2])
    if not np.isfinite(rms) or rms < 0 or (per_view is not None and (
            not np.isfinite(per_view).all() or (per_view < 0).any())):
        raise ValueError("invalid OpenCV stereo RMS")
    return StereoCalibration(tuple(pair.capture_id for pair in pairs), board, size, *inputs,
                             R10, t10, E, F, float(rms), per_view, flags, tuple(criteria))


def error_summary(values):
    """Point-weighted statistics for nonnegative error magnitudes."""
    values = np.asarray(values, dtype=float).ravel()
    if not len(values):
        return dict(count=0, rms=None, mean=None, median=None, p95=None)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("error magnitudes must be finite and nonnegative")
    return dict(count=len(values), rms=float(np.sqrt(np.mean(values**2))), mean=float(values.mean()),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)))


@dataclass(frozen=True)
class BoardPose:
    R: np.ndarray | None
    t: np.ndarray | None
    rms_px: float | None
    positive_depth: bool
    valid: bool
    reason: str | None


def estimate_board_pose(view, K, D, *, method="ITERATIVE", max_rms_px=2.0):
    """Select a finite, positive-depth PnP pose; None disables RMS rejection."""
    if method not in ("ITERATIVE", "IPPE") or (max_rms_px is not None and
            (not np.isfinite(max_rms_px) or max_rms_px <= 0)):
        raise ValueError("use ITERATIVE or IPPE with a positive finite RMS threshold or None")
    xyz = np.ascontiguousarray(view.object_points, dtype=float)
    xy = np.ascontiguousarray(view.image_points, dtype=float).reshape(-1, 1, 2)
    try:
        if method == "IPPE":
            ok, rotations, translations, *_ = cv2.solvePnPGeneric(xyz, xy, K, D, flags=cv2.SOLVEPNP_IPPE)
        else:
            ok, rvec, tvec = cv2.solvePnP(xyz, xy, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            rotations, translations = (rvec,), (tvec,)
    except cv2.error as exc:
        return BoardPose(None, None, None, False, False, f"solvePnP: {exc.err}")
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                continue
            R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
            if np.any(transform_points(xyz, R, t)[:, 2] <= 0):
                continue
            try:
                projected = project_points_opencv(xyz, K, R, t, D)
            except (cv2.error, ValueError):
                continue
            error = np.linalg.norm(xy.reshape(-1, 2) - projected, axis=1)
            if np.isfinite(error).all():
                candidates.append((float(np.sqrt(np.mean(error**2))), R, t))
    if not candidates:
        return BoardPose(None, None, None, False, False, "no finite positive-depth PnP solution")
    rms, R, t = min(candidates, key=lambda item: item[0])
    valid = max_rms_px is None or rms <= max_rms_px
    return BoardPose(R, t, rms, True, valid, None if valid else "PnP RMS exceeds threshold")


def rotation_distance_deg(R, reference):
    """SO(3) geodesic angle, stable for small angles and rotations near pi."""
    delta = validate_rotation(R) @ validate_rotation(reference).T
    sine = np.linalg.norm([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
                           delta[1, 0] - delta[0, 1]]) / 2
    return float(np.degrees(np.arctan2(sine, (np.trace(delta) - 1) / 2)))


def pnp_relative_poses(pairs, stereo, *, method="ITERATIVE", max_rms_px=2.0):
    """Diagnose pairwise poses and report SO(3) medoid / componentwise translation median."""
    rows = []
    for pair in pairs:
        left = estimate_board_pose(pair.left, stereo.K0, stereo.D0, method=method, max_rms_px=max_rms_px)
        right = estimate_board_pose(pair.right, stereo.K1, stereo.D1, method=method, max_rms_px=max_rms_px)
        valid = left.valid and right.valid
        row = dict(capture_id=pair.capture_id, split=pair.split, valid=valid,
                   left_rms_px=left.rms_px, right_rms_px=right.rms_px,
                   left_positive_depth=left.positive_depth, right_positive_depth=right.positive_depth,
                   left_reason=left.reason, right_reason=right.reason)
        if left.R is not None and right.R is not None:
            R, t = relative_pose(left.R, left.t, right.R, right.t)
            row.update(R10=R, t10=t, rotation_from_stereo_deg=rotation_distance_deg(R, stereo.R10),
                       translation_from_stereo=float(np.linalg.norm(t - stereo.t10)))
        rows.append(row)
    valid = [row for row in rows if row["valid"]]
    summary = dict(valid_count=len(valid), invalid_count=len(rows) - len(valid))
    if valid:
        medoid = min(valid, key=lambda row: sum(rotation_distance_deg(row["R10"], other["R10"])
                                                 for other in valid))
        median = np.median([row["t10"] for row in valid], axis=0)
        for row in valid:
            row.update(rotation_from_medoid_deg=rotation_distance_deg(row["R10"], medoid["R10"]),
                       translation_from_median=float(np.linalg.norm(row["t10"] - median)))
        summary.update(medoid_capture_id=medoid["capture_id"], rotation_medoid=medoid["R10"],
                       translation_median=median)
        for key in ("rotation_from_medoid_deg", "translation_from_median",
                    "rotation_from_stereo_deg", "translation_from_stereo"):
            summary[key] = error_summary([row[key] for row in valid])
    return rows, summary


def _xy(points):
    xy = np.asarray(points, dtype=float)
    if xy.ndim not in (2, 3) or xy.shape[1:] not in ((2,), (1, 2)) or not np.isfinite(xy).all():
        raise ValueError("expected finite (N, 2) or (N, 1, 2) points")
    return xy.reshape(-1, 2)


def epipolar_distances(points0, points1, matrix, *, allow_degenerate=False):
    """Root Sampson distance; with allow_degenerate, invalid denominators yield NaN."""
    x0, x1 = _xy(points0), _xy(points1)
    matrix = np.asarray(matrix, dtype=float)
    if x0.shape != x1.shape or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("expected matched points and a finite 3x3 epipolar matrix")
    x0, x1 = (np.column_stack((x, np.ones(len(x)))) for x in (x0, x1))
    if allow_degenerate:
        # F is homogeneous; normalize before using a floating-point tolerance.
        max_abs = np.max(np.abs(matrix))
        if max_abs:
            matrix = matrix / max_abs
    l1, l0 = x0 @ matrix.T, x1 @ matrix
    scale = np.linalg.norm(np.column_stack((l1[:, :2], l0[:, :2])), axis=1)
    numerator = np.abs(np.einsum("ij,ij->i", x1, l1))
    if not allow_degenerate:
        if np.any(scale == 0):
            raise ValueError("undefined Sampson distance at epipole")
        return numerator / scale
    tolerance = (np.finfo(float).eps * np.linalg.norm(matrix)
                 * (np.linalg.norm(x0, axis=1) + np.linalg.norm(x1, axis=1)))
    valid = np.isfinite(scale) & (scale > tolerance)
    return np.divide(numerator, scale, out=np.full(len(scale), np.nan), where=valid)


def epipolar_errors(pair, stereo):
    points = (pair.left.image_points, pair.right.image_points)
    cameras = ((stereo.K0, stereo.D0), (stereo.K1, stereo.D1))
    normalized, pixels = (tuple(undistort_points(x, *camera, coordinates=coordinates)
                                for x, camera in zip(points, cameras))
                          for coordinates in ("normalized", "pixel"))
    return epipolar_distances(*normalized, stereo.E), epipolar_distances(*pixels, stereo.F)


@dataclass(frozen=True)
class StereoRectification:
    R0_rect: np.ndarray
    R1_rect: np.ndarray
    P0: np.ndarray
    P1: np.ndarray
    Q: np.ndarray
    ROI0: tuple[int, int, int, int]
    ROI1: tuple[int, int, int, int]
    output_size: tuple[int, int]
    axis: str
    alpha: float
    zero_disparity: bool


def rectify_stereo(stereo, *, alpha=0.0, zero_disparity=True, output_size=None):
    """Rectification rotates original camera rays and projects to a new pixel grid."""
    if not (alpha == -1 or 0 <= alpha <= 1) or type(zero_disparity) is not bool:
        raise ValueError("expected alpha=-1 or [0, 1], and a boolean zero_disparity")
    size = stereo.image_size if output_size is None else _image_size(output_size)
    R0, R1, P0, P1, Q, roi0, roi1 = cv2.stereoRectify(
        stereo.K0, stereo.D0, stereo.K1, stereo.D1, stereo.image_size, stereo.R10, stereo.t10.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY if zero_disparity else 0, alpha=alpha, newImageSize=size,
    )
    offset = P1[:2, 3] - P0[:2, 3]
    if not all(np.isfinite(a).all() for a in (P0, P1, Q)) or not np.any(offset):
        raise ValueError("invalid rectified projection geometry")
    axis = "horizontal" if np.argmax(np.abs(offset)) == 0 else "vertical"
    return StereoRectification(validate_rotation(R0), validate_rotation(R1), P0, P1, Q,
                               tuple(roi0), tuple(roi1), size, axis, alpha, zero_disparity)


def rectify_points(points, K, D, R_rect, P):
    """Map raw distorted points to rectified pixels; P[:, :3] acts on rotated rays."""
    xy = _xy(points)
    if not len(xy):
        return xy
    return _xy(cv2.undistortPoints(xy.reshape(-1, 1, 2), K, D, R=R_rect, P=P))


def rectified_pair_points(pair, stereo, rectification):
    r = rectification
    return (rectify_points(pair.left.image_points, stereo.K0, stereo.D0, r.R0_rect, r.P0),
            rectify_points(pair.right.image_points, stereo.K1, stereo.D1, r.R1_rect, r.P1))


def rectification_errors(points0, points1, axis):
    """Pixel mismatch perpendicular to the actual rectified epipolar lines."""
    x0, x1 = _xy(points0), _xy(points1)
    if x0.shape != x1.shape or axis not in ("horizontal", "vertical"):
        raise ValueError("expected matched points and a horizontal or vertical stereo axis")
    return np.abs((x0 - x1)[:, 1 if axis == "horizontal" else 0])


def build_rectification_maps(stereo, rectification, *, map_representation="float32"):
    """Two OpenCV map pairs for remapping original images into rectified images."""
    types = {"float32": cv2.CV_32FC1, "fixed16": cv2.CV_16SC2}
    if map_representation not in types:
        raise ValueError("map_representation must be float32 or fixed16")
    r = rectification
    return tuple(cv2.initUndistortRectifyMap(K, D, R, P, r.output_size, types[map_representation])
                 for K, D, R, P in ((stereo.K0, stereo.D0, r.R0_rect, r.P0),
                                    (stereo.K1, stereo.D1, r.R1_rect, r.P1)))


def remap_rectified_image(image, maps, image_size, *, interpolation="linear"):
    methods = {"linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC}
    if interpolation not in methods:
        raise ValueError("unsupported rectification interpolation")
    if image is None or image.shape[:2][::-1] != _image_size(image_size):
        raise ValueError("image dimensions do not match the original calibration")
    if interpolation == "nearest" and maps[0].dtype == np.int16:
        # Fixed-point maps here encode fractional offsets for interpolating, not nearest sampling.
        maps = cv2.convertMaps(*maps, cv2.CV_32FC1)
    return cv2.remap(image, *maps, methods[interpolation])


@dataclass(frozen=True)
class CrossCameraReprojection:
    capture_id: str
    predicted: np.ndarray | None
    residuals: np.ndarray | None  # observed minus predicted in distorted right pixels
    left_pose: BoardPose
    reason: str | None


def cross_camera_reprojection(pair, stereo, *, method="ITERATIVE", max_rms_px=2.0):
    """Estimate the board pose only in camera 0, then predict raw camera 1 pixels."""
    if pair.capture_id in stereo.capture_ids:
        raise ValueError("cross-camera validation requires a held-out capture")
    pose = estimate_board_pose(pair.left, stereo.K0, stereo.D0, method=method, max_rms_px=max_rms_px)
    if not pose.valid:
        return CrossCameraReprojection(pair.capture_id, None, None, pose, pose.reason)
    board_in_0 = transform_points(pair.left.object_points, pose.R, pose.t)
    if np.any(transform_points(board_in_0, stereo.R10, stereo.t10)[:, 2] <= 0):
        return CrossCameraReprojection(pair.capture_id, None, None, pose, "board behind camera 1")
    try:
        predicted = project_points_opencv(board_in_0, stereo.K1, stereo.R10, stereo.t10, stereo.D1)
    except (cv2.error, ValueError) as exc:
        return CrossCameraReprojection(pair.capture_id, None, None, pose, f"right projection failed: {exc}")
    return CrossCameraReprojection(pair.capture_id, predicted,
                                   _xy(pair.right.image_points) - predicted, pose, None)
