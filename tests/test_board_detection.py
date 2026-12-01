from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import pytest

from rig_calibration.board_detection import (
    collect_monocular_observations,
    collect_stereo_observations,
    compute_corner_coverage,
    detect_checkerboard,
    detect_checkerboard_classic,
    detect_checkerboard_sb,
    generate_object_points,
)

PATTERN = (9, 6)


def checkerboard(pattern=PATTERN):
    columns, rows = pattern
    image = np.full(((rows + 3) * 30, (columns + 3) * 30), 235, np.uint8)
    for row in range(rows + 1):
        for column in range(columns + 1):
            if (row + column) % 2 == 0:
                y, x = (row + 1) * 30, (column + 1) * 30
                image[y:y + 30, x:x + 30] = 20
    return image


def test_object_points():
    points = generate_object_points(*PATTERN, 2.5)
    assert points.shape == (54, 3)
    assert points.dtype == np.float32
    np.testing.assert_array_equal(points[[0, 1, 8, 9, -1]],
                                  [[0, 0, 0], [2.5, 0, 0], [20, 0, 0],
                                   [0, 2.5, 0], [20, 12.5, 0]])
    assert (points[:, 2] == 0).all()
    with pytest.raises(ValueError):
        generate_object_points(*PATTERN, 0)


@pytest.mark.parametrize("detector", [detect_checkerboard_classic, detect_checkerboard_sb])
def test_detect_and_cover(detector):
    image = checkerboard()
    result = detector(image, PATTERN)
    assert result.found and result.orientation
    assert result.points.dtype == np.float32
    assert result.points.shape == (54, 1, 2)
    assert result.elapsed_ms >= 0
    assert result.image_size == image.shape[::-1]
    coverage = compute_corner_coverage(result.points, result.image_size)
    assert coverage["hull_fraction"] == pytest.approx(240 * 150 / image.size, abs=0.002)
    assert coverage["width_fraction"] == pytest.approx(240 / image.shape[1], abs=0.002)
    assert coverage["height_fraction"] == pytest.approx(150 / image.shape[0], abs=0.002)


@pytest.mark.parametrize("method", ["classic", "sb"])
@pytest.mark.parametrize("image", [None, np.full((240, 320), 128, np.uint8)])
def test_detection_failure(method, image):
    result = detect_checkerboard(image, PATTERN, method)
    assert not result.found and result.points is None and result.failure_reason


@pytest.mark.parametrize("flip", ["rotate_180", "flip_rows", "flip_columns"])
def test_detector_ordering(monkeypatch, flip):
    image = checkerboard()
    baseline = detect_checkerboard_classic(image, PATTERN)
    grid = baseline.points.reshape(6, 9, 2)
    permutations = {"rotate_180": grid[::-1, ::-1], "flip_rows": grid[::-1],
                    "flip_columns": grid[:, ::-1]}
    corners = permutations[flip].reshape(-1, 1, 2).copy()
    monkeypatch.setattr(cv2, "findChessboardCornersSB", lambda *args, **kwargs: (True, corners))
    detection = detect_checkerboard_sb(image, PATTERN)
    assert detection.orientation == flip
    np.testing.assert_array_equal(detection.points, baseline.points)


def test_symmetric_board_is_monocular_only():
    pattern = (7, 5)
    result = detect_checkerboard_classic(checkerboard(pattern), pattern)
    assert result.found and result.orientation is None
    assert "symmetry" in result.orientation_failure


@pytest.mark.parametrize("defect", ["count", "nonfinite", "ordering", "shape"])
def test_invalid_detector_output(monkeypatch, defect):
    image = checkerboard()
    points = detect_checkerboard_classic(image, PATTERN).points.copy()
    if defect == "count":
        points = points[:-1]
    elif defect == "nonfinite":
        points[0, 0, 0] = np.nan
    elif defect == "shape":
        points = points.reshape(6, 9, 2)
    else:
        points[[0, 10]] = points[[10, 0]]
    monkeypatch.setattr(cv2, "findChessboardCornersSB", lambda *args, **kwargs: (True, points))
    assert not detect_checkerboard_sb(image, PATTERN).found


def test_collect_observations(tmp_path):
    image = checkerboard()
    blank = np.full_like(image, 128)
    rows = []
    for capture, split in (("01", "fit"), ("02", "validation"), ("03", "test")):
        row = dict(capture_id=capture, split=split)
        for side, camera in (("left", 0), ("right", 1)):
            path = f"{side}{capture}.png"
            view = image if camera == 0 else image[::-1, ::-1]
            assert cv2.imwrite(str(tmp_path / path), blank if capture == "02" and camera else view)
            row.update({f"{side}_image_path": path, f"{side}_camera_id": camera,
                        f"{side}_width": image.shape[1], f"{side}_height": image.shape[0]})
        rows.append(row)
    camera_ids = {"left": 0, "right": 1}
    config = dict(project_root=tmp_path, dataset=dict(camera_ids=camera_ids),
                  calibration=dict(inner_corners=dict(columns=9, rows=6),
                                   square_size=1, length_unit="square unit"))
    valid, failed = collect_monocular_observations(pd.DataFrame(rows), config)
    assert len(valid) == 3 and len(failed) == 1
    pairs, rejected = collect_stereo_observations(valid + failed, camera_ids)
    assert [pair.capture_id for pair in pairs] == ["01"]
    assert rejected == {"02": "right: checkerboard not found"}
    assert pairs[0].left.camera_id == 0 and pairs[0].right.camera_id == 1
    np.testing.assert_allclose(pairs[0].left.image_points + pairs[0].right.image_points,
                               np.broadcast_to([image.shape[1]-1, image.shape[0]-1], (54, 1, 2)),
                               atol=0.01)
    left, right = pairs[0].left, pairs[0].right
    for invalid in (
        replace(right.detection, orientation=None),
        replace(right.detection, points=right.image_points[:-1]),
        replace(right.detection, points=right.image_points.reshape(6, 9, 2)[:, ::-1].reshape(54, 1, 2)),
    ):
        accepted, rejected = collect_stereo_observations(
            [left, replace(right, detection=invalid)], camera_ids)
        assert not accepted and "01" in rejected
