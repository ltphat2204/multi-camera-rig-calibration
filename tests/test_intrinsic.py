"""Deterministic monocular calibration tests with a known camera."""
from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from rig_calibration.camera_model import create_intrinsic_matrix, project_points_opencv
from rig_calibration.board_detection import generate_object_points
from rig_calibration.intrinsic import (
    BoardGeometry, CalibrationView, calibrate_intrinsics, compute_reprojection_errors,
    evaluate_intrinsics, load_intrinsic_calibration, load_stage02_views,
    prepare_calibration_observations, save_intrinsic_calibration,
)

BOARD = BoardGeometry(9, 6, 0.04, "m")
K = create_intrinsic_matrix(720, 705, 312, 244)
D = np.array([-0.13, 0.035, 0.002, -0.001, 0.004])


@pytest.fixture(scope="module")
def observations():
    rng = np.random.default_rng(53)
    objects = generate_object_points(BOARD.columns, BOARD.rows, BOARD.square_size)
    views, rotations, translations = [], [], []
    for capture in range(14):
        rvec = rng.uniform(-0.55, 0.55, 3)
        tvec = rng.uniform([-0.24, -0.15, 0.73], [-0.09, -0.015, 1.12])
        image = project_points_opencv(objects, K, cv2.Rodrigues(rvec)[0], tvec, D)
        views.append(CalibrationView(f"{90 - capture:03}", 1, (640, 480), objects, image))
        rotations.append(rvec)
        translations.append(tvec)
    return views, rotations, translations


@pytest.fixture(scope="module")
def fit(observations):
    return calibrate_intrinsics(observations[0][:-2], BOARD, metadata={"dataset": "synthetic"})


@pytest.mark.parametrize(("change", "message"), [
    (lambda view: replace(view, image_size=(800, 600)), "resolutions"),
    (lambda view: replace(view, image_size=(640.5, 480)), "positive integer"),
    (lambda view: replace(view, image_points=view.image_points[:-1]), "matched points"),
    (lambda view: replace(view, object_points=view.object_points[:-1]), "matched points"),
    (lambda view: replace(view, image_points=view.image_points.T), "compatible shapes"),
    (lambda view: replace(view, object_points=view.object_points[:, :2]), "compatible shapes"),
    (lambda view: replace(view, image_points=np.full((54, 2), np.nan)), "finite"),
    (lambda view: replace(view, object_points=view.object_points * 2), "board geometry"),
    (lambda view: replace(view, image_points=np.zeros((54, 2))), "invalid image corners"),
    (lambda view: replace(view, camera_id=0), "one camera"),
])
def test_invalid_view(observations, change, message):
    first, second = observations[0][:2]
    with pytest.raises(ValueError, match=message):
        prepare_calibration_observations([first, change(second)], BOARD)


def test_insufficient_or_duplicate_views(observations):
    views = observations[0]
    with pytest.raises(ValueError, match="at least 3"):
        calibrate_intrinsics(views[:2], BOARD)
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_intrinsics([views[0], *views[:2]], BOARD)
    with pytest.raises(ValueError, match="solver flags"):
        calibrate_intrinsics(views, BOARD, flags=cv2.CALIB_RATIONAL_MODEL)


def test_calibration_and_pose_order(observations, fit):
    views, rotations, translations = observations
    assert fit.capture_ids == tuple(view.capture_id for view in views[:-2])
    np.testing.assert_allclose(fit.K, K, atol=0.02)
    np.testing.assert_allclose(fit.D, D, atol=2e-4)
    np.testing.assert_allclose(fit.rvecs, rotations[:-2], atol=1e-4)
    np.testing.assert_allclose(fit.tvecs, translations[:-2], atol=1e-4)
    assert fit.errors.rms < 1e-4
    assert fit.errors.rms == pytest.approx(fit.opencv_rms, abs=1e-5)
    assert fit.errors.point_count == 12 * 54
    assert fit.intrinsic_std is not None
    assert fit.extrinsic_std.shape == (12, 6)


def test_point_weighted_rms(observations):
    views, rvecs, tvecs = observations
    a = replace(views[0], image_points=views[0].image_points + [3, 4])
    b = replace(views[1], object_points=views[1].object_points[:27],
                image_points=views[1].image_points[:27])
    result = compute_reprojection_errors([a, b], K, D, rvecs[:2], tvecs[:2])
    assert result.per_view_rms == pytest.approx((5, 0), abs=1e-10)
    assert result.rms == pytest.approx(np.sqrt(25 * 54 / 81))
    assert result.mean == pytest.approx(5 * 54 / 81)


def test_evaluation_keeps_intrinsics_fixed(observations, fit):
    views, rotations, translations = observations
    K_before, D_before = fit.K.copy(), fit.D.copy()
    evaluation = evaluate_intrinsics(fit, views[-2:])
    assert evaluation.capture_ids == tuple(view.capture_id for view in views[-2:])
    assert evaluation.errors.rms < 1e-4
    np.testing.assert_allclose(evaluation.rvecs, rotations[-2:], atol=1e-4)
    np.testing.assert_allclose(evaluation.tvecs, translations[-2:], atol=1e-4)
    np.testing.assert_array_equal(fit.K, K_before)
    np.testing.assert_array_equal(fit.D, D_before)
    with pytest.raises(ValueError, match="camera ID and resolution"):
        evaluate_intrinsics(fit, [replace(views[-1], camera_id=0)])


def test_saved_calibration_round_trip(tmp_path, observations, fit):
    path = tmp_path / "left" / "intrinsics.json"
    held_out = evaluate_intrinsics(fit, observations[0][-2:])
    save_intrinsic_calibration(path, fit, validation=held_out)
    loaded = load_intrinsic_calibration(path)
    for name in ("K", "D", "rvecs", "tvecs", "extrinsic_std"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(fit, name))
    np.testing.assert_array_equal(loaded.errors.residuals, fit.errors.residuals)
    assert loaded.errors.metrics() == fit.errors.metrics()
    for name in ("metadata", "board", "capture_ids", "flags", "criteria", "image_size",
                 "distortion_order", "intrinsic_std", "camera_id"):
        assert getattr(loaded, name) == getattr(fit, name)
    assert json.loads(path.read_text())["validation"]["capture_ids"] == list(held_out.capture_ids)


def test_load_saved_stage02_monocular_rows(tmp_path, observations):
    path = tmp_path / "observations.npz"
    a, b, c = observations[0][:3]
    np.savez(path, object_points=a.object_points,
             classic_image_points=np.array([view.image_points for view in (a, b, c)]).reshape(3, 54, 1, 2),
             classic_capture_ids=[a.capture_id, b.capture_id, c.capture_id],
             classic_camera_ids=[0, 1, 1], classic_splits=["fit", "fit", "validation"],
             classic_image_sizes=[a.image_size, b.image_size, c.image_size])
    selected, = load_stage02_views(path, method="classic", camera_id=1, split="fit")
    assert selected.capture_id == b.capture_id
    np.testing.assert_array_equal(selected.image_points.reshape(-1, 2), b.image_points)


@pytest.mark.parametrize(("model", "fixed"), [
    ("pinhole", (0, 1, 2, 3, 4)),
    ("radial", (2, 3, 4)),
])
def test_constrained_calibration_keeps_fixed_coefficients_zero(observations, model, fixed):
    from rig_calibration.distortion import DISTORTION_ORDER, get_distortion_model_flags

    result = calibrate_intrinsics(observations[0][:-2], BOARD, distortion_model=model,
                                  initial_distortion=np.zeros(5))
    assert result.distortion_model == model
    assert result.flags == get_distortion_model_flags(model)
    assert result.fixed_coefficients == tuple(DISTORTION_ORDER[i] for i in fixed)
    assert result.free_coefficients == tuple(name for name in DISTORTION_ORDER
                                             if name not in result.fixed_coefficients)
    np.testing.assert_array_equal(result.D[list(fixed)], 0)
    invalid = np.zeros(5)
    invalid[fixed[0]] = 0.01
    with pytest.raises(ValueError, match="fixed coefficients"):
        calibrate_intrinsics(observations[0][:-2], BOARD, distortion_model=model,
                             initial_distortion=invalid)
