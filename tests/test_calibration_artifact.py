"""Synthetic portable calibration roundtrip and rejection tests."""

import json

import cv2
import numpy as np
import pytest
from numpy.testing import assert_allclose

from rig_calibration.calibration_artifact import (
    CameraParameters, export_calibration_artifact, load_calibration_artifact,
)
from rig_calibration.camera_model import project_points_opencv
from rig_calibration.rig import CameraGraph, RigEdge, build_rig, relative_transform, TRANSFORM_CONVENTION
from rig_calibration.stereo import homogeneous_transform


def pose(rvec, t):
    return homogeneous_transform(cv2.Rodrigues(np.asarray(rvec, dtype=float))[0], t)


@pytest.fixture
def sample(tmp_path):
    T10 = pose((0.01, 0.02, -0.04), (-0.12, 0.01, 0.02))
    T21 = pose((0.03, 0.01, 0), (-0.08, 0.02, 0.01))
    graph = CameraGraph((0, 1, 2), (RigEdge(1, 0, np.linalg.inv(T10)), RigEdge(1, 2, T21)))
    rig = build_rig(graph)
    cameras = {i: CameraParameters(np.array([[520., 0., 320.], [0., 530., 240.], [0., 0., 1.]]),
                                    np.array([0.03, -0.01, 0., 0., 0.]), (640, 480)) for i in range(3)}
    path = tmp_path / 'portable.json'
    export_calibration_artifact(path, rig, cameras, length_unit='m', metadata={
        'dataset': {'name': 'synthetic', 'source': 'generated', 'revision': 'v1'},
        'board': {'type': 'checkerboard', 'columns': 9, 'rows': 6, 'square_size': 1.0,
                  'length_unit': 'm', 'coordinate_convention': 'row-major'},
        'splits': {'fit': ['a'], 'validation': ['b'], 'test': ['c']},
        'fit_capture_ids': ['a'], 'calibration_method': 'synthetic',
        'software': {'python': '3.12'}, 'calibration_generation_version': 'stage08-v1',
        'evaluation': {'fit': {}, 'validation': {}, 'test': {}}})
    return path, rig, cameras, T10, T21


def test_roundtrip_direction_metadata_and_projection(sample):
    path, rig, cameras, T10, T21 = sample
    artifact = load_calibration_artifact(path)
    payload = json.loads(path.read_text())
    assert payload['schema_version'] == 1
    assert payload['transform_convention'] == TRANSFORM_CONVENTION
    assert artifact.length_unit == 'm'
    assert artifact.metadata['dataset']['name'] == 'synthetic'
    assert payload['cameras']['1']['camera_model'] == 'pinhole'
    assert payload['cameras']['1']['distortion_order'] == ['k1', 'k2', 'p1', 'p2', 'k3']
    assert_allclose(payload['cameras']['1']['T_camera_from_rig'], T10)
    assert artifact.rig.selected_edges == rig.selected_edges
    assert artifact.rig.paths == rig.paths
    assert artifact.rig.topology == rig.topology
    assert_allclose(artifact.transform(0, 1), T10)
    assert_allclose(artifact.transform(1, 2), T21)
    assert_allclose(artifact.transform(2, 0), np.linalg.inv(T21 @ T10))
    assert_allclose(artifact.transform(0, 2), relative_transform(rig.T_camera_from_rig[2],
                                                                  rig.T_camera_from_rig[0]))
    points = np.array([[0., 0., 2.], [0.2, -0.1, 3.], [-0.1, 0.2, 4.]])
    assert_allclose(artifact.project(points, 0, 2), project_points_opencv(
        points, cameras[2].K, (T21 @ T10)[:3, :3], (T21 @ T10)[:3, 3], cameras[2].D))
    assert_allclose(artifact.cameras[1].K, cameras[1].K)
    assert_allclose(artifact.cameras[1].D, cameras[1].D)


@pytest.mark.parametrize('change', [
    lambda p: p.update(schema_version=2),
    lambda p: p.update(transform_convention='T_rig_from_camera'),
    lambda p: p.update(extra='unsupported'),
    lambda p: p.update(camera_ids=[0, 1]),
    lambda p: p.update(length_unit=''),
    lambda p: p['T_camera_from_rig']['0'][0].__setitem__(3, 0.1),
    lambda p: p['T_camera_from_rig']['1'][0].__setitem__(0, -1),
    lambda p: p['T_camera_from_rig']['2'][0].__setitem__(3, float('nan')),
    lambda p: p['cameras']['1']['K'][0].__setitem__(0, 0),
    lambda p: p['cameras']['1']['D'].__setitem__(0, float('inf')),
    lambda p: p['cameras']['1'].update(image_size=[640, True]),
    lambda p: p['cameras']['1'].update(distortion_model='invalid'),
    lambda p: p['cameras']['1'].update(distortion_order=['k2', 'k1', 'p1', 'p2', 'k3']),
    lambda p: p['cameras']['1'].update(camera_id=2),
    lambda p: p['cameras']['1']['R_camera_from_rig'][0].__setitem__(0, 0.5),
    lambda p: p['metadata']['board'].update(length_unit='mm'),
    lambda p: p['metadata']['splits']['test'].append('a'),
    lambda p: p['paths']['2'].__setitem__(1, 2),
    lambda p: p['unreachable'].append(2),
    lambda p: p['metadata'].update(value=float('nan')),
])
def test_reject_corrupt_artifact(sample, change):
    path = sample[0]
    payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload))
    with pytest.raises((ValueError, TypeError)):
        load_calibration_artifact(path)


def test_reject_duplicate_keys(sample):
    path = sample[0]
    path.write_text(path.read_text().replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
    with pytest.raises(ValueError, match='duplicate'):
        load_calibration_artifact(path)


def test_export_rejects_bad_input_without_writing(sample, tmp_path):
    _, rig, cameras, *_ = sample
    path = tmp_path / 'bad.json'
    with pytest.raises(ValueError, match='metadata'):
        export_calibration_artifact(path, rig, cameras, length_unit='m', metadata={'bad': np.nan})
    assert not path.exists()
    cameras[1] = CameraParameters(cameras[1].K, np.array([0., 0., np.nan, 0., 0.]), (640, 480))
    with pytest.raises(ValueError):
        export_calibration_artifact(path, rig, cameras, length_unit='m')
    assert not path.exists()


def test_partial_rig_is_preserved(tmp_path):
    graph = CameraGraph((0, 1, 2), (RigEdge(0, 1, pose((0, 0, 0), (0.1, 0, 0))),))
    rig = build_rig(graph)
    models = {i: CameraParameters(np.diag([500., 500., 1.]), np.zeros(5), (640, 480)) for i in graph.camera_ids}
    path = tmp_path / 'partial.json'
    with pytest.raises(ValueError, match='incomplete rig'):
        export_calibration_artifact(path, rig, models, length_unit='mm')
    assert not path.exists()
