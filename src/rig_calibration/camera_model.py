"""Forward projection with OpenCV axes (x right, y down, z forward).

For column vectors the source-to-camera transform is Pc = R @ Pw + t.
Points are stored as rows in batches. Source and camera coordinates and t
share the caller's length unit. Intrinsics and output image coordinates use
pixels, with u to the right and v down.
"""

import cv2
import numpy as np


def _finite_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def create_intrinsic_matrix(fx, fy, cx, cy):
    """Return float64 zero-skew K (3, 3) from scalar pixel parameters."""
    values = _finite_array([fx, fy, cx, cy], "intrinsic parameters")
    if values.shape != (4,) or np.any(values[:2] <= 0):
        raise ValueError("intrinsics must be scalars with positive focal lengths")
    fx, fy, cx, cy = values
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def create_checkerboard_points(columns, rows, square_size):
    """Return (rows * columns, 3) board points in the square_size length unit.

    The first inner corner is the origin. X increases along columns, Y along
    rows, and Z is zero. Column indices vary fastest.
    """
    for count in (columns, rows):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("columns and rows must be positive integers")
    size = _finite_array(square_size, "square_size")
    if size.ndim != 0 or size <= 0:
        raise ValueError("square_size must be a positive scalar")
    y, x = np.indices((rows, columns))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) * size
    return _finite_array(points, "checkerboard points")


def _extrinsics(R, t):
    R = _finite_array(R, "R")
    t = _finite_array(t, "t")
    if R.shape != (3, 3) or t.shape not in ((3,), (3, 1)):
        raise ValueError("R must have shape (3, 3) and t must have shape (3,) or (3, 1)")
    if not (
        np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-7)
        and np.isclose(np.linalg.det(R), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("R must be a proper rotation matrix")
    return R, t.reshape(3)


def transform_points(points, R, t):
    """Map source points (N, 3) to camera points (N, 3) using R and t.

    R has shape (3, 3). t has shape (3,) or (3, 1) and is in point units.
    """
    points = _finite_array(points, "points")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    R, t = _extrinsics(R, t)
    return _finite_array(points @ R.T + t, "camera points")


def camera_center(R, t):
    """Return the camera origin in source coordinates as a (3,) vector.

    R and t use the same source-to-camera convention as transform_points.
    The center C = -R.T @ t has the same length unit as t.
    """
    R, t = _extrinsics(R, t)
    return -R.T @ t


def _projection_inputs(points, K, R, t):
    camera_points = transform_points(points, R, t)
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("all points must have positive camera-space depth")
    K = _finite_array(K, "K")
    if K.shape != (3, 3) or not np.array_equal(
        K, create_intrinsic_matrix(K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    ):
        raise ValueError("K must be a (3, 3) zero-skew intrinsic matrix")
    return camera_points, K


def project_points_numpy(points, K, R, t):
    """Return ideal (N, 2) pixels from source points (N, 3), K, R and t.

    A point at zero or negative camera depth raises ValueError for the batch.
    Positive-depth pixels may lie outside the image.
    """
    camera_points, K = _projection_inputs(points, K, R, t)
    normalized = camera_points[:, :2] / camera_points[:, 2:3]
    pixels = normalized @ K[:2, :2].T + K[:2, 2]
    return _finite_array(pixels, "projected pixels")


def project_points_opencv(points, K, R, t, dist_coeffs=None):
    """Return (N, 2) pixels from (N, 3) source points using cv2.projectPoints.

    Depth and image-boundary behavior match project_points_numpy. Supply None
    for ideal projection, or a flat, row or column vector of 4, 5, 8, 12 or 14
    OpenCV coefficients in order k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3,
    s4, tau_x, tau_y. The tau angles are in radians.
    """
    camera_points, K = _projection_inputs(points, K, R, t)
    if dist_coeffs is not None:
        dist_coeffs = _finite_array(dist_coeffs, "dist_coeffs")
        is_vector = dist_coeffs.ndim == 1 or (
            dist_coeffs.ndim == 2 and 1 in dist_coeffs.shape
        )
        if not is_vector or dist_coeffs.size not in (4, 5, 8, 12, 14):
            raise ValueError("dist_coeffs must be a vector of 4, 5, 8, 12 or 14 values")
        dist_coeffs = dist_coeffs.reshape(-1)
    if len(camera_points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    # Apply the supplied matrix once, then project from camera coordinates.
    zero_pose = np.zeros(3, dtype=np.float64)
    pixels, _ = cv2.projectPoints(camera_points, zero_pose, zero_pose, K, dist_coeffs)
    return _finite_array(pixels.reshape(-1, 2), "projected pixels")
