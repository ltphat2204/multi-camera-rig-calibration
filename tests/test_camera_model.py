import cv2
import numpy as np
import pytest

from rig_calibration.camera_model import (
    camera_center,
    create_checkerboard_points,
    create_intrinsic_matrix,
    project_points_numpy,
    project_points_opencv,
    transform_points,
)


def test_checkerboard_row_major_spacing():
    points = create_checkerboard_points(9, 6, 0.25)
    assert points.shape == (54, 3)
    assert points.dtype == np.float64
    np.testing.assert_array_equal(points[[0, 1, 8, 9, -1]], [
        [0, 0, 0], [0.25, 0, 0], [2, 0, 0], [0, 0.25, 0], [2, 1.25, 0],
    ])


def test_camera_center_and_transform_direction():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t = np.array([[1], [2], [3]])
    C = camera_center(R, t)
    np.testing.assert_array_equal(C, [-2, 1, -3])
    np.testing.assert_array_equal(transform_points([C, [1, 2, 3]], R, t), [
        [0, 0, 0], [-1, 3, 6],
    ])


def test_ideal_projection_agrees_with_opencv_and_homogeneous_matrix():
    K = create_intrinsic_matrix(560, 580, 320, 240)
    R, _ = cv2.Rodrigues(np.array([0.18, -0.14, 0.08]))
    t = np.array([-3.5, -2.7, 12.0])
    points = create_checkerboard_points(9, 6, 1.0)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ (K @ np.column_stack((R, t))).T
    expected = mapped[:, :2] / mapped[:, 2:3]
    np.testing.assert_allclose(project_points_numpy(points, K, R, t), expected, rtol=0, atol=1e-9)
    for distortion in (None, np.zeros((5, 1))):
        actual = project_points_opencv(points, K, R, t, distortion)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)

    # Compare nonzero distortion to OpenCV using the original Rodrigues pose.
    D = np.array([-0.22, 0.045, 0.008, -0.006, 0.0])
    raw, _ = cv2.projectPoints(points, np.array([0.18, -0.14, 0.08]), t, K, D)
    np.testing.assert_allclose(project_points_opencv(points, K, R, t, D),
                               raw.reshape(-1, 2), rtol=0, atol=1e-9)
    assert np.max(np.abs(raw.reshape(-1, 2) - expected)) > 1


@pytest.mark.parametrize("project", [project_points_numpy, project_points_opencv])
def test_depth_and_rays(project):
    K = create_intrinsic_matrix(100, 200, 320, 240)
    R = np.eye(3)
    t = [0, 0, 1]
    points = [[0, 0, 0], [10, -2, 0], [20, -4, 1]]
    np.testing.assert_array_equal(project(points, K, R, t), [
        [320, 240], [1320, -160], [1320, -160],
    ])
    for z in (-1, -2):
        with pytest.raises(ValueError, match="positive camera-space depth"):
            project([[0, 0, 0], [0, 0, z]], K, R, t)
    assert project(np.empty((0, 3)), K, R, t).shape == (0, 2)


def test_rejects_invalid_camera_parameters():
    with pytest.raises(ValueError):
        create_intrinsic_matrix(0, 300, 200, 100)
    with pytest.raises(ValueError):
        create_checkerboard_points(9, 6, np.nan)
    with pytest.raises(ValueError, match="shape"):
        transform_points([0, 0, 1], np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        transform_points([[0, np.inf, 1]], np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="proper rotation"):
        camera_center(np.diag([1, -1, 1]), np.zeros(3))
    K = create_intrinsic_matrix(500, 500, 320, 240)
    with pytest.raises(ValueError, match="dist_coeffs"):
        project_points_opencv([[0, 0, 1]], K, np.eye(3), np.zeros(3), np.zeros((2, 2)))
    K[0, 1] = 1
    with pytest.raises(ValueError, match="zero-skew"):
        project_points_numpy([[0, 0, 1]], K, np.eye(3), np.zeros(3))
