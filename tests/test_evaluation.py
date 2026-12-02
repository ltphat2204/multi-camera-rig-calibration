from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from rig_calibration.camera_model import create_checkerboard_points, project_points_opencv
from rig_calibration.evaluation import (
    evaluate_direction, evaluate_pair_geometry, evaluate_view, partition_corners,
    reprojection_residuals, summarize_pair_geometry, summarize_reprojection, synthetic_pose_errors,
)
from rig_calibration.intrinsic import CalibrationView
from rig_calibration.stereo import StereoPair, StereoRectification, epipolar_matrices, homogeneous_transform


@pytest.fixture
def scene():
    xyz = create_checkerboard_points(4, 4, 0.05)
    K = np.array([[400., 0, 320], [0, 400., 240], [0, 0, 1]])
    D = np.zeros(5)
    R, t = np.eye(3), np.array([0., 0, 1])
    xy = project_points_opencv(xyz, K, R, t, D)
    return CalibrationView('capture-A', 3, (640, 480), xyz, xy), np.arange(16), K, D, R, t


def test_residual_and_point_weighted_summaries(scene):
    view, ids, K, D, R, t = scene
    offsets = np.tile([[0., 0], [3, -4]], (8, 1))
    assert_allclose(reprojection_residuals(view.image_points + offsets, view.image_points), offsets)
    moved = replace(view, image_points=view.image_points + offsets)
    rows, rejected = evaluate_view(moved, ids, K, D, dataset='fixture', split='fit', method='fit', pose=(R, t))
    assert not rejected
    assert rows[1]['residual_y'] == -4
    assert rows[1]['corner_id'] == 1 and rows[1]['capture_id'] == 'capture-A'
    extra = dict(rows[1], capture_id='capture-B')
    cameras, images, regions = summarize_reprojection(rows + [extra], grid=(2, 2))
    assert images[0]['n'] == 16 and images[1]['n'] == 1
    assert cameras[0]['evaluated_images'] == 2
    assert_allclose([images[0][k] for k in ('rms', 'mean', 'median', 'p95')],
                    [np.sqrt(12.5), 2.5, 2.5, 5])
    assert cameras[0]['rms'] == pytest.approx(np.sqrt(225/17))
    assert sum(r['n'] for r in regions) == 17 and len(regions) == 4
    assert any(r['rms'] is None for r in regions)
    assert summarize_reprojection([]) == ([], [], [])


def test_disjoint_pose_is_unchanged_by_scored_corners(scene):
    view, ids, K, D, *_ = scene
    a, b = partition_corners(ids, view.object_points)
    perm = np.arange(len(ids))[::-1]
    assert_array_equal(partition_corners(ids[perm], view.object_points[perm])[0], a[perm])
    assert sum(a) == sum(b) == 8 and not (a & b).any()
    xy = view.image_points.copy()
    xy[b] += [10, -3]
    rows, failures = evaluate_view(replace(view, image_points=xy), ids, K, D, dataset='fixture',
                                   split='test', method='disjoint_corners', disjoint=True)
    assert not failures
    assert_array_equal([r['corner_id'] for r in rows], ids[b])
    assert rows[0]['pose_corner_ids'] == tuple(ids[a])
    assert_allclose([r['residual_px'] for r in rows], np.sqrt(109), atol=1e-7)


def test_failure_accounting_and_empty(scene):
    view, ids, K, D, R, t = scene
    xy = view.image_points.copy()
    xy[0] = np.nan
    rows, failures = evaluate_view(replace(view, image_points=xy), ids, K, D, dataset='fixture',
                                   split='fit', method='fit', pose=(R, -t))
    assert not rows
    assert [(r['available'], r['accepted']) for r in failures] == [(16, 15), (15, 0)]
    by_camera, by_image, _ = summarize_reprojection(rows, failures)
    assert by_camera[0]['rejected_observations'] == 16
    assert by_image[0]['failed_images'] == 1
    empty = replace(view, object_points=view.object_points[:0], image_points=xy[:0])
    assert evaluate_view(empty, ids[:0], K, D, dataset='fixture', split='test',
                         method='full_corners')[1][0]['reason'] == 'no observations'
    assert evaluate_view(view, np.zeros_like(ids), K, D, dataset='fixture', split='test',
                         method='full_corners')[1][0]['failed_image']


def test_cross_camera_joins_by_id_without_using_target_pose(scene):
    source, ids, K, D, R, t = scene
    baseline = np.array([-.1, 0, 0])
    T = homogeneous_transform(R, baseline)
    expected = project_points_opencv(source.object_points, K, R, t + baseline, D)
    target = replace(source, camera_id=5, object_points=source.object_points[::-1],
                     image_points=expected[::-1] + [2, -1])
    reverse_ids = ids[::-1].copy()
    reverse_ids[0] = 100
    rows, failures = evaluate_direction(source, ids, target, reverse_ids, (K, D), (K, D), T,
                                        dataset='fixture', split='test')
    assert_array_equal([r['corner_id'] for r in rows], reverse_ids[1:])
    assert_allclose([r['residual_px'] for r in rows], np.sqrt(5), atol=1e-7)
    assert rows[0]['direction'] == '3->5'
    assert failures[0]['corner_ids'] == [100] and failures[0]['accepted'] == 15


def test_sampson_squared_signed_rectification_and_roi(scene):
    source, ids, K, D, R, _ = scene
    target = replace(source, camera_id=5, image_points=source.image_points + [-40, 4])
    pair = StereoPair(source.capture_id, 'test', source, target, ids, ids)
    _, F = epipolar_matrices(R, [-.1, 0, 0], K, K)
    stereo = SimpleNamespace(K0=K, D0=D, K1=K, D1=D, F=F * 1e-25)
    P = np.column_stack((K, np.zeros(3)))
    rect = StereoRectification(R, R, P, P, np.eye(4), (0, 0, 640, 480), (0, 0, 300, 480),
                               (640, 480), 'horizontal', 0, True)
    epi, vertical, failed = evaluate_pair_geometry(pair, stereo, rect, dataset='fixture')
    assert_allclose([r['sampson_squared_px2'] for r in epi], 8)
    assert_allclose([r['value'] for r in vertical], -4)
    assert failed[0]['flagged'] == 12 and failed[0]['rejected'] == 0
    summary = summarize_pair_geometry(vertical, failed)[-1]
    assert summary['outside_roi'] == 12 and summary['rms'] == pytest.approx(4)
    assert summary['signed_mean'] == pytest.approx(-4)
    stereo.F = np.zeros((3, 3))
    epi, _, failed = evaluate_pair_geometry(pair, stereo, dataset='fixture')
    assert not epi and failed[0]['rejected'] == 16
    assert summarize_pair_geometry(epi, failed)[-1]['invalid'] == 16


def test_synthetic_pose_center_is_not_translation():
    R = cv2.Rodrigues(np.array([0., 0., np.pi/2]))[0]
    truth = homogeneous_transform(np.eye(3), [1, 0, 0])
    estimate = homogeneous_transform(R, [1, 0, 0])
    stats = synthetic_pose_errors(estimate, truth)
    assert stats == pytest.approx(dict(rotation_deg=90, translation_error=0, camera_center_error=np.sqrt(2)))
