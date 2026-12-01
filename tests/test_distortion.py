import cv2
import numpy as np
import pytest

from rig_calibration.distortion import (
    DISTORTION_ORDER, build_undistortion_maps, compute_normalized_radius,
    crop_camera_matrix, get_distortion_model_flags, load_undistortion_maps, remap_image,
    save_undistortion_maps, undistort_image, undistort_points, validate_distortion_coefficients,
)

SIZE = (96, 72)
K = np.array([[90., 0., 47.], [0., 92., 35.], [0., 0., 1.]])
D = np.array([-0.12, 0.025, 0.002, -0.001, 0.004])
ZERO = np.zeros(5)


def test_model_flags():
    radial = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    assert get_distortion_model_flags("pinhole") == radial | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    assert get_distortion_model_flags("radial") == radial
    assert get_distortion_model_flags("brown_conrady") == 0
    with pytest.raises(ValueError):
        get_distortion_model_flags("fisheye")


def test_coefficients():
    assert DISTORTION_ORDER == ("k1", "k2", "p1", "p2", "k3")
    np.testing.assert_array_equal(validate_distortion_coefficients(D.reshape(5, 1)), D)
    for invalid in (np.zeros(4), np.zeros((1, 1, 5)), [np.nan] * 5):
        with pytest.raises(ValueError):
            validate_distortion_coefficients(invalid)
    with pytest.raises(ValueError):
        validate_distortion_coefficients(D, order=DISTORTION_ORDER[::-1])
    with pytest.raises(ValueError):
        validate_distortion_coefficients(D, model="radial")


def test_point_round_trip_and_coordinate_systems():
    rays = np.array([[-0.31, 0.15], [0, 0], [0.33, -0.24]])
    points, _ = cv2.projectPoints(np.column_stack((rays, np.ones(len(rays)))),
                                  np.zeros(3), np.zeros(3), K, D)
    normalized = undistort_points(points, K, D, coordinates="normalized")
    np.testing.assert_allclose(normalized, rays, atol=1e-7)
    np.testing.assert_allclose(compute_normalized_radius(points, K, D),
                               np.linalg.norm(rays, axis=1), atol=1e-7)
    new = K.copy()
    new[0, 0] *= 0.9
    new[1, 2] += 3
    pixels = undistort_points(points, K, D, coordinates="pixel", new_K=new)
    np.testing.assert_allclose(pixels, rays * new.diagonal()[:2] + new[:2, 2], atol=1e-5)


def test_zero_distortion_identity():
    image = np.arange(SIZE[0] * SIZE[1], dtype=np.uint8).reshape(SIZE[::-1])
    np.testing.assert_array_equal(undistort_image(image, K, ZERO), image)
    pixels = [[5, 20], [6, 71]]
    np.testing.assert_allclose(undistort_points(pixels, K, ZERO, coordinates="pixel"), pixels)


@pytest.mark.parametrize("representation", ["float32", "fixed16"])
def test_maps_and_direct_correction(representation, tmp_path):
    maps = build_undistortion_maps(K, D, SIZE, alpha=0.5, representation=representation)
    assert maps.map1.shape[:2] == maps.map2.shape[:2] == SIZE[::-1]
    assert build_undistortion_maps(K, D, SIZE, output_size=(80, 60)).map1.shape == (60, 80)
    image = np.indices(SIZE[::-1]).sum(axis=0).astype(np.uint8)
    direct = undistort_image(image, K, D, new_K=maps.K_new)
    # Map formats can round differently at interpolation boundaries near the black border.
    np.testing.assert_allclose(remap_image(image, maps), direct, atol=2)
    path = tmp_path / "maps.npz"
    save_undistortion_maps(path, maps)
    loaded = load_undistortion_maps(path)
    np.testing.assert_array_equal(loaded.effective_K, maps.effective_K)
    np.testing.assert_array_equal(remap_image(image, loaded), remap_image(image, maps))
    assert loaded.roi == maps.roi
    assert loaded.alpha == maps.alpha


def test_crop_geometry():
    full = build_undistortion_maps(K, D, SIZE, alpha=1)
    cropped = build_undistortion_maps(K, D, SIZE, alpha=1, crop=True)
    x, y, width, height = full.roi
    assert cropped.crop_offset == (x, y)
    assert cropped.output_size == (width, height)
    np.testing.assert_array_equal(cropped.effective_K, crop_camera_matrix(full.K_new, (x, y)))
    np.testing.assert_allclose(cropped.effective_K[:2, 2], full.K_new[:2, 2] - [x, y])
    np.testing.assert_allclose(cropped.map1, full.map1[y:y + height, x:x + width], atol=1e-5)


def test_invalid_shapes_and_settings():
    for points in ([0, 1], np.ones((2, 3)), [[np.inf, 0]]):
        with pytest.raises(ValueError):
            undistort_points(points, K, D, coordinates="pixel")
    with pytest.raises(ValueError):
        undistort_points([[0, 1]], K, D, coordinates="normalized", new_K=K)
    for settings in ({"alpha": -1}, {"output_size": (0, 10)}, {"representation": "int8"},
                     {"interpolation": "cubic"}):
        with pytest.raises(ValueError):
            build_undistortion_maps(K, D, SIZE, **settings)
    with pytest.raises(ValueError):
        remap_image(np.zeros((4, 4)), build_undistortion_maps(K, D, SIZE))
