"""Deterministic stereo checks with synthetic checkerboard observations."""

import re
from dataclasses import replace

import cv2
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from rig_calibration import stereo
from rig_calibration.board_detection import generate_object_points
from rig_calibration.intrinsic import DEFAULT_CRITERIA, BoardGeometry, CalibrationView
from rig_calibration.stereo_dataset import load_certified_stereo_pairs

BOARD = BoardGeometry(9, 6, 0.04, "m")
SIZE = (640, 480)
K0 = np.array([[720., 0., 312.], [0., 705., 244.], [0., 0., 1.]])
K1 = np.array([[745., 0., 328.], [0., 730., 230.], [0., 0., 1.]])
D0 = np.array([-0.035, 0.008, 0.001, -0.0007, 0.001])
D1 = np.array([0.027, -0.006, -0.0008, 0.0012, -0.001])
R10 = cv2.Rodrigues(np.array([0.021, -0.043, 0.015]))[0]
T10 = np.array([-0.135, 0.008, 0.012])
VERTICAL_T10 = np.array([0.006, -0.135, 0.012])
BOARD_POSES = (
    ((0.17, -0.28, 0.10), (-0.09, -0.11, 0.96)),
    ((-0.32, 0.15, -0.12), (-0.14, -0.05, 1.10)),
    ((0.29, 0.30, -0.06), (-0.07, -0.09, 0.91)),
    ((-0.16, -0.25, 0.18), (-0.12, -0.10, 1.03)),
    ((0.35, -0.10, 0.13), (-0.05, -0.03, 0.98)),
    ((-0.24, 0.23, 0.15), (-0.10, -0.12, 1.16)),
    ((0.22, 0.34, -0.17), (-0.08, -0.06, 1.02)),
)


def _scene(index=-1, translation=T10):
    """Return the board and its true coordinates in each camera."""
    objects = generate_object_points(BOARD.columns, BOARD.rows, BOARD.square_size).astype(float)
    rvec, tvec = BOARD_POSES[index]
    left = objects @ cv2.Rodrigues(np.array(rvec))[0].T + tvec
    return objects, left, left @ R10.T + translation


def _pixels(points, K, D):
    return cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def _pair(index=-1, *, translation=T10, split="validation"):
    objects, left, right = _scene(index, translation)
    capture = f"capture-{index % len(BOARD_POSES):02d}"
    ids = np.arange(len(objects))
    return stereo.StereoPair(
        capture, split,
        CalibrationView(capture, 0, SIZE, objects, _pixels(left, K0, D0)),
        CalibrationView(capture, 1, SIZE, objects, _pixels(right, K1, D1)),
        ids, ids.copy(),
    )


def _known_rig(translation=T10):
    # Compute ground-truth E and F without the implementation under test.
    E = np.cross(translation, R10.T).T
    F = np.linalg.inv(K1).T @ E @ np.linalg.inv(K0)
    return stereo.StereoCalibration(
        capture_ids=(), board=BOARD, image_size=SIZE, K0=K0, D0=D0, K1=K1, D1=D1,
        R10=R10, t10=translation, E=E, F=F, rms=0., per_view_rms=None,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=DEFAULT_CRITERIA,
    )


@pytest.fixture(scope="module")
def fit_pairs():
    # Intentionally non-sorted so the returned capture IDs also check input order.
    return tuple(_pair(i, split="fit") for i in (4, 1, 5, 0, 3, 2))


def test_homogeneous_composition_applies_board_then_stereo_transform():
    rvec, t0 = BOARD_POSES[-1]
    R0 = cv2.Rodrigues(np.array(rvec))[0]
    objects, _, right = _scene()
    T = stereo.homogeneous_transform(R10, T10[:, None]) @ stereo.homogeneous_transform(R0, t0)
    assert_allclose((T @ np.column_stack((objects, np.ones(len(objects)))).T).T,
                    np.column_stack((right, np.ones(len(right)))), rtol=0, atol=1e-12)


def test_inverse_maps_right_to_left():
    _, left, right = _scene()
    forward = stereo.homogeneous_transform(R10, T10)
    reverse = stereo.invert_transform(R10, T10)
    assert_allclose(forward @ reverse, np.eye(4), rtol=0, atol=1e-12)
    assert_allclose(reverse @ forward, np.eye(4), rtol=0, atol=1e-12)
    assert_allclose((reverse @ np.column_stack((right, np.ones(len(right)))).T).T[:, :3],
                    left, rtol=0, atol=1e-12)
    assert_allclose((forward @ np.column_stack((left, np.ones(len(left)))).T).T[:, :3],
                    right, rtol=0, atol=1e-12)


def test_camera_centers_and_baseline():
    assert_array_equal(stereo.stereo_camera_center(np.eye(3), np.zeros(3)), np.zeros(3))
    center1_in_0 = stereo.stereo_camera_center(R10, T10)
    assert_allclose(center1_in_0, -R10.T @ T10, rtol=0, atol=1e-12)
    assert_allclose(R10 @ center1_in_0 + T10, np.zeros(3), rtol=0, atol=1e-12)
    baseline = np.linalg.norm(T10)
    assert stereo.stereo_baseline(R10, T10) == pytest.approx(baseline)
    assert stereo.stereo_baseline(R10.T, -R10.T @ T10) == pytest.approx(baseline)


@pytest.mark.parametrize("rotation", [
    pytest.param(np.diag([1., 1., -1.]), id="reflection"),
    pytest.param(np.diag([2., 0.5, 1.]), id="unit-determinant-not-orthogonal"),
    pytest.param(np.eye(2), id="wrong-shape"),
    pytest.param(np.diag([1., np.nan, 1.]), id="non-finite"),
])
def test_invalid_rotations_are_rejected(rotation):
    with pytest.raises(ValueError, match="rotation"):
        stereo.homogeneous_transform(rotation, T10)
    with pytest.raises(ValueError, match="rotation"):
        stereo.invert_transform(rotation, T10)


@pytest.mark.parametrize("method", ["ITERATIVE", "IPPE"])
def test_relative_pose_from_board_to_each_camera(method):
    pair = _pair()
    left = stereo.estimate_board_pose(pair.left, K0, D0, method=method)
    right = stereo.estimate_board_pose(pair.right, K1, D1, method=method)
    rvec, t0 = BOARD_POSES[-1]
    R0 = cv2.Rodrigues(np.array(rvec))[0]
    for pose, expected_R, expected_t in ((left, R0, t0), (right, R10 @ R0, R10 @ t0 + T10)):
        assert pose.valid and pose.positive_depth
        assert pose.rms_px < 1e-5
        assert_allclose(pose.R, expected_R, rtol=0, atol=1e-7)
        assert_allclose(pose.t, expected_t, rtol=0, atol=1e-7)
    R, t = stereo.relative_pose(left.R, left.t, right.R, right.t)
    assert_allclose(R, R10, rtol=0, atol=1e-7)
    assert_allclose(t, T10, rtol=0, atol=1e-7)


def test_pnp_checks_depth_and_rms_not_only_success(monkeypatch):
    pair = _pair()
    for translation, reason in (([0., 0., -1.], "no finite positive-depth PnP solution"),
                                ([0., 0., 1.], "PnP RMS exceeds threshold")):
        monkeypatch.setattr(cv2, "solvePnP", lambda *args, **kw: (True, np.zeros(3), np.array(translation)))
        pose = stereo.estimate_board_pose(pair.left, K0, D0)
        assert not pose.valid and pose.reason == reason


def test_essential_and_fundamental_matrix_geometry():
    rig = _known_rig()
    E, F = stereo.epipolar_matrices(R10, T10, K0, K1)
    assert_allclose(E, rig.E, rtol=0, atol=1e-12)
    assert_allclose(F, rig.F, rtol=0, atol=1e-12)
    assert np.linalg.matrix_rank(E) == np.linalg.matrix_rank(F) == 2
    assert_allclose(np.linalg.svd(E, compute_uv=False), [np.linalg.norm(T10)] * 2 + [0.],
                    rtol=0, atol=1e-12)
    stereo.validate_epipolar_matrices(-2 * E, 3 * F, R10, T10, K0, K1)
    with pytest.raises(ValueError, match="E.*singular values"):
        stereo.validate_epipolar_matrices(np.eye(3), F, R10, T10, K0, K1)
    with pytest.raises(ValueError, match="F.*disagrees"):
        stereo.validate_epipolar_matrices(E, F.T, R10, T10, K0, K1)


def test_epipolar_errors_in_normalized_rays_and_ideal_pixels():
    rig = _known_rig()
    _, left, right = _scene()
    ideal0, ideal1 = _pixels(left, K0, np.zeros(5)), _pixels(right, K1, np.zeros(5))
    rays0, rays1 = left[:, :2] / left[:, 2:], right[:, :2] / right[:, 2:]
    assert_allclose(stereo.epipolar_distances(rays0, rays1, rig.E), 0, rtol=0, atol=1e-12)
    assert_allclose(stereo.epipolar_distances(ideal0, ideal1, rig.F), 0, rtol=0, atol=1e-9)

    pair = _pair()
    # Raw pixels do not satisfy the ideal-pixel F; the diagnostic must undistort them.
    assert np.max(stereo.epipolar_distances(pair.left.image_points, pair.right.image_points, rig.F)) > 0.01
    normalized, pixels = stereo.epipolar_errors(pair, rig)
    assert normalized.shape == pixels.shape == (len(ideal0),)
    assert_allclose(normalized, 0, rtol=0, atol=1e-9)
    assert_allclose(pixels, 0, rtol=0, atol=1e-6)
    assert np.min(stereo.epipolar_distances(ideal0, ideal1 + [0, 4], rig.F)) > 2


def test_pair_validation_preserves_capture_and_corner_order(fit_pairs):
    result = stereo.validate_stereo_pairs(fit_pairs, BOARD, SIZE)
    assert not result.excluded
    assert [pair.capture_id for pair in result.included] == [pair.capture_id for pair in fit_pairs]
    for prepared, original in zip(result.included, fit_pairs, strict=True):
        assert prepared.split == original.split
        assert_array_equal(prepared.corner_ids_left, original.corner_ids_left)
        assert_array_equal(prepared.corner_ids_right, original.corner_ids_right)
        for actual, source in ((prepared.left, original.left), (prepared.right, original.right)):
            assert actual.image_points.shape == (len(source.object_points), 1, 2)
            assert_array_equal(actual.image_points[:, 0, :], source.image_points.astype(np.float32))
            assert_array_equal(actual.object_points, source.object_points.astype(np.float32))


@pytest.mark.parametrize(("change", "reason"), [
    pytest.param(lambda p: (p, p), "duplicate capture ID", id="duplicate-capture"),
    pytest.param(lambda p: (replace(p, capture_id=""),), "missing.*capture ID", id="empty-capture"),
    pytest.param(lambda p: (replace(p, right=None),), "missing camera observation", id="missing-view"),
    pytest.param(lambda p: (replace(p, right=replace(p.right, capture_id="other")),),
                 "mismatched capture IDs", id="mismatched-capture"),
    pytest.param(lambda p: (replace(p, split=""),), "missing split", id="missing-split"),
    pytest.param(lambda p: (replace(p, left=p.right, right=p.left),), "camera IDs", id="swapped-cameras"),
    pytest.param(lambda p: (replace(p, right=replace(p.right, image_size=(800, 600))),),
                 "image sizes", id="wrong-resolution"),
    pytest.param(lambda p: (replace(p, corner_ids_left=p.corner_ids_left.astype(float)),),
                 "left: corner IDs", id="non-integer-ids"),
    pytest.param(lambda p: (replace(p, corner_ids_right=p.corner_ids_right[::-1],
                                    right=replace(p.right, image_points=p.right.image_points[::-1])),),
                 "right: corner IDs", id="reordered-right-corners"),
    pytest.param(lambda p: (replace(p, corner_ids_right=np.zeros_like(p.corner_ids_right)),),
                 "right: corner IDs", id="duplicate-corner-ids"),
    pytest.param(lambda p: (replace(p, corner_ids_left=p.corner_ids_left[:-1]),),
                 "left: corner IDs", id="missing-corner-id"),
    pytest.param(lambda p: (replace(p, left=replace(p.left, image_points=p.left.image_points[:-1])),),
                 "matched points", id="missing-image-corner"),
    pytest.param(lambda p: (replace(p, right=replace(p.right, image_points=p.right.image_points * np.nan)),),
                 "finite", id="non-finite-corner"),
    pytest.param(lambda p: (replace(p, right=replace(p.right, image_points=p.right.image_points + [640, 0])),),
                 "invalid image corners", id="out-of-image-corner"),
    pytest.param(lambda p: (replace(p, right=replace(p.right, object_points=p.right.object_points[::-1])),),
                 "row-major board geometry", id="reordered-object-points"),
])
def test_invalid_pairs_are_excluded_with_reason(fit_pairs, change, reason):
    bad = change(fit_pairs[0])
    good = fit_pairs[1]
    result = stereo.validate_stereo_pairs((*bad, good), BOARD, SIZE)
    assert [pair.capture_id for pair in result.included] == [good.capture_id]
    assert set(result.excluded) == {bad[0].capture_id}
    assert re.search(reason, result.excluded[bad[0].capture_id])


@pytest.mark.parametrize(("axis", "translation", "disparity_index"), [
    pytest.param("horizontal", T10, 0, id="horizontal"),
    pytest.param("vertical", VERTICAL_T10, 1, id="vertical"),
])
def test_rectification_aligns_the_correct_axis(axis, translation, disparity_index):
    rig = _known_rig(translation)
    rect = stereo.rectify_stereo(rig)
    assert rect.axis == axis
    x0, x1 = stereo.rectified_pair_points(_pair(translation=translation), rig, rect)
    assert_allclose(stereo.rectification_errors(x0, x1, axis), 0, rtol=0, atol=1e-6)
    disparity = (x0 - x1)[:, disparity_index]
    assert np.min(disparity) > 10  # The disparity axis must not be mistaken for an error.
    assert_allclose(stereo.rectification_errors(x0, x1 + [2., 3.], axis),
                    (2., 3.)[1 - disparity_index], rtol=0, atol=1e-6)

    # Q should reconstruct the true board in the rectified left-camera frame.
    _, left, _ = _scene(translation=translation)
    xyz_w = np.column_stack((x0, disparity, np.ones(len(x0)))) @ rect.Q.T
    assert_allclose(xyz_w[:, :3] / xyz_w[:, 3:], left @ rect.R0_rect.T, rtol=0, atol=1e-8)


@pytest.mark.parametrize("representation", ["float32", "fixed16"])
def test_rectification_maps_match_point_rectification_and_remap(representation):
    rig = _known_rig()
    width, height = output_size = (480, 360)
    rect = stereo.rectify_stereo(rig, output_size=output_size)
    assert rect.output_size == output_size
    maps = stereo.build_rectification_maps(rig, rect, map_representation=representation)
    assert len(maps) == 2
    image = np.indices(SIZE[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0)
    samples = np.array([[100, 120], [240, 180], [350, 250]])
    x, y = samples.T
    for (map1, map2), K, D, R, P in zip(
        maps, (K0, K1), (D0, D1), (rect.R0_rect, rect.R1_rect), (rect.P0, rect.P1), strict=True,
    ):
        assert map2.shape == (height, width)
        if representation == "float32":
            assert map1.shape == (height, width)
            assert map1.dtype == map2.dtype == np.float32
            src_x, src_y = map1, map2
        else:
            assert map1.shape == (height, width, 2)
            assert map1.dtype == np.int16 and map2.dtype == np.uint16
            src_x, src_y = cv2.convertMaps(map1, map2, cv2.CV_32FC1)
        source = np.column_stack((src_x[y, x], src_y[y, x]))
        assert_allclose(stereo.rectify_points(source, K, D, R, P), samples, rtol=0, atol=0.04)
        remapped = stereo.remap_rectified_image(image, (map1, map2), SIZE)
        assert remapped.shape == (height, width, 2)
        assert_allclose(remapped[y, x], source, rtol=0, atol=1 / 32)
        nearest = stereo.remap_rectified_image(image, (map1, map2), SIZE, interpolation="nearest")
        assert_array_equal(nearest[y, x], np.rint(source))


def test_cross_camera_projection_predicts_distorted_right_pixels():
    pair = _pair()
    result = stereo.cross_camera_reprojection(pair, _known_rig())
    assert result.capture_id == pair.capture_id
    assert result.left_pose.valid and result.reason is None
    assert_allclose(result.predicted, pair.right.image_points, rtol=0, atol=1e-5)
    assert_allclose(result.residuals, 0, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="held-out capture"):
        stereo.cross_camera_reprojection(pair, replace(_known_rig(), capture_ids=(pair.capture_id,)))


def test_cross_camera_prediction_does_not_refit_right_observations():
    rig, pair = _known_rig(), _pair()
    original = stereo.cross_camera_reprojection(pair, rig)
    # Supply an independently explainable right board pose. A right-side PnP
    # refit could absorb this change, but a fixed left-to-right prediction cannot.
    _, _, right = _scene()
    shifted_pixels = _pixels(right + [0.018, -0.011, 0.006], K1, D1)
    shifted = replace(pair, right=replace(pair.right, image_points=shifted_pixels))
    result = stereo.cross_camera_reprojection(shifted, rig)
    assert result.reason is None
    assert_allclose(result.predicted, original.predicted, rtol=0, atol=1e-10)
    delta = shifted_pixels - pair.right.image_points
    assert np.min(np.linalg.norm(delta, axis=1)) > 5
    assert_allclose(result.residuals - original.residuals, delta, rtol=0, atol=1e-10)


def test_fixed_intrinsic_calibration_recovers_left_to_right_pose(fit_pairs):
    inputs = [value.copy() for value in (K0, D0, K1, D1)]
    original = [value.copy() for value in inputs]
    fit = stereo.calibrate_stereo(fit_pairs, BOARD, SIZE, *inputs)
    assert fit.flags == cv2.CALIB_FIX_INTRINSIC
    assert fit.capture_ids == tuple(pair.capture_id for pair in fit_pairs)
    for before, after, saved in zip(original, inputs, (fit.K0, fit.D0, fit.K1, fit.D1), strict=True):
        assert_array_equal(after, before)
        assert_array_equal(saved, before)
    assert_allclose(fit.R10, R10, rtol=0, atol=2e-6)
    assert_allclose(fit.t10, T10, rtol=0, atol=2e-6)
    assert 0 <= fit.rms < 1e-4
    if hasattr(cv2, "stereoCalibrateExtended"):
        assert fit.per_view_rms.shape == (len(fit_pairs), 2)
        assert np.all((0 <= fit.per_view_rms) & (fit.per_view_rms < 1e-4))
    else:
        assert fit.per_view_rms is None
    with pytest.raises(ValueError, match="CALIB_FIX_INTRINSIC alone"):
        stereo.calibrate_stereo(fit_pairs, BOARD, SIZE, *inputs, flags=0)


def test_calibration_rejects_holdout_and_insufficient_fit_pairs(fit_pairs):
    holdout = _pair()
    assert holdout.capture_id not in {pair.capture_id for pair in fit_pairs}
    for pairs in ((*fit_pairs, holdout), fit_pairs[:2]):
        with pytest.raises(ValueError, match="at least three pairs from the fit split only"):
            stereo.calibrate_stereo(pairs, BOARD, SIZE, K0, D0, K1, D1)


def test_stage02_loader_pairs_shuffled_rows_only_when_certified(tmp_path):
    fit = _pair(0, split="fit")
    heldout, uncertified, missing = (_pair(i) for i in (1, 2, 3))
    reserved = _pair(4, split="test")
    rows = (
        (fit, fit.right), (uncertified, uncertified.left), (heldout, heldout.right),
        (reserved, reserved.right), (missing, missing.left), (fit, fit.left),
        (heldout, heldout.left), (reserved, reserved.left), (uncertified, uncertified.right),
    )
    path = tmp_path / "stage02_observations.npz"
    np.savez(
        path, object_points=fit.left.object_points, corner_indices=fit.corner_ids_left,
        classic_image_points=np.stack([view.image_points for _, view in rows]),
        classic_capture_ids=[view.capture_id for _, view in rows],
        classic_camera_ids=[view.camera_id for _, view in rows],
        classic_splits=[pair.split for pair, _ in rows],
        classic_image_sizes=[view.image_size for _, view in rows],
        classic_stereo_indices=np.array([[6, 2], [7, 3], [5, 0]]),
    )
    expected = {pair.capture_id: pair.split for pair in (fit, heldout, uncertified, missing)}
    result = load_certified_stereo_pairs(path, "classic", expected, BOARD, SIZE)
    assert [(pair.capture_id, pair.split) for pair in result.included] == [
        (heldout.capture_id, "validation"), (fit.capture_id, "fit"),
    ]
    for actual, source in zip(result.included, (heldout, fit), strict=True):
        assert_array_equal(actual.left.image_points[:, 0], source.left.image_points.astype(np.float32))
        assert_array_equal(actual.right.image_points[:, 0], source.right.image_points.astype(np.float32))
    assert set(result.excluded) == {missing.capture_id, uncertified.capture_id}
    assert "missing or duplicate Stage 02 camera observation" in result.excluded[missing.capture_id]
    assert "no Stage 02 stereo certification" in result.excluded[uncertified.capture_id]
