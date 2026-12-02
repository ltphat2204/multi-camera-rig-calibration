"""Portable, versioned multi-camera calibration; no dataset or output-directory dependency.

Transforms map column vectors from rig (camera 0) to camera coordinates. Lengths
in poses and projected 3D points use ``length_unit``; K/pixels use pixels.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera_model import project_points_opencv
from .distortion import validate_camera_matrix, validate_distortion_coefficients
from .rig import RigCalibration, TRANSFORM_CONVENTION, relative_transform, validate_transform, invert_transform

SCHEMA_VERSION = 1
DISTORTION_ORDER = ('k1', 'k2', 'p1', 'p2', 'k3')
IMAGE_CONVENTION = 'raw pixels; origin at upper-left pixel center; u right, v down'


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name} must have exactly the keys {sorted(expected)}")


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _ids(value, name):
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} must be a list of camera IDs")
    ids = tuple(_integer(i, name) for i in value)
    if not ids or len(set(ids)) != len(ids) or tuple(sorted(ids)) != ids:
        raise ValueError(f"{name} must be sorted and unique")
    return ids


def _numeric(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _json_metadata(value):
    """Reject non-JSON, nonfinite and non-string-keyed metadata without changing it."""
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise ValueError("metadata keys must be strings")
        return {key: _json_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_metadata(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and np.isfinite(value):
        return value
    raise ValueError("metadata must contain only finite JSON values")


@dataclass(frozen=True)
class CameraParameters:
    K: np.ndarray
    D: np.ndarray
    image_size: tuple[int, int]
    distortion_model: str = "brown_conrady"
    camera_model: str = "pinhole"
    distortion_order: tuple[str, ...] = DISTORTION_ORDER


@dataclass(frozen=True)
class CalibrationArtifact:
    rig: RigCalibration
    cameras: dict[int, CameraParameters]
    length_unit: str
    metadata: dict

    def transform(self, source: int, destination: int) -> np.ndarray:
        """Return T_destination_from_source; unreachable cameras raise ValueError."""
        if source not in self.cameras or destination not in self.cameras:
            raise ValueError("unknown camera")
        poses = self.rig.T_camera_from_rig
        if source not in poses or destination not in poses:
            raise ValueError("camera is unreachable from the reference")
        return relative_transform(poses[destination], poses[source])

    def project(self, points, source: int, destination: int) -> np.ndarray:
        """Project source-frame 3D points into destination raw image pixels."""
        T = self.transform(source, destination)
        camera = self.cameras[destination]
        return project_points_opencv(points, camera.K, T[:3, :3], T[:3, 3], camera.D)


def _camera(record):
    if isinstance(record, CameraParameters):
        record = vars(record)
    _keys(record, ('K', 'D', 'image_size', 'distortion_model', 'camera_model',
                   'distortion_order', 'image_convention', 'camera_id',
                   'R_camera_from_rig', 't_camera_from_rig', 'T_camera_from_rig'), 'camera')
    if record['camera_model'] != 'pinhole' or record['image_convention'] != IMAGE_CONVENTION:
        raise ValueError('unsupported camera or image coordinate convention')
    if record['distortion_order'] != list(DISTORTION_ORDER):
        raise ValueError('distortion coefficients must be ordered k1,k2,p1,p2,k3')
    _integer(record['camera_id'], 'camera_id')
    T = validate_transform(_numeric(record['T_camera_from_rig'], 'camera transform'))
    R, t = _numeric(record['R_camera_from_rig'], 'rotation'), _numeric(record['t_camera_from_rig'], 'translation')
    if R.shape != (3, 3) or t.shape != (3,) or not np.allclose(R, T[:3, :3], atol=1e-9, rtol=0) or not np.allclose(t, T[:3, 3], atol=1e-9, rtol=0):
        raise ValueError('camera R/t disagree with T_camera_from_rig')
    _numeric(record['K'], 'K')
    _numeric(record['D'], 'D')
    K = validate_camera_matrix(record['K']).copy()
    if type(record['distortion_model']) is not str:
        raise ValueError('invalid distortion_model')
    D = validate_distortion_coefficients(record['D'], model=record['distortion_model']).copy()
    size = record['image_size']
    if not isinstance(size, (tuple, list)) or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError('image_size must be positive integer (width, height)')
    return CameraParameters(K, D, tuple(size), record['distortion_model'], record['camera_model'],
                            tuple(record['distortion_order']))


def _parse(payload):
    _keys(payload, ('schema_version', 'transform_convention', 'length_unit', 'reference_camera',
                    'topology', 'camera_ids', 'cameras', 'T_camera_from_rig',
                    'selected_edges', 'paths', 'unreachable', 'metadata'), 'artifact')
    if type(payload['schema_version']) is not int or payload['schema_version'] != SCHEMA_VERSION:
        raise ValueError('unsupported artifact schema_version')
    if payload['transform_convention'] != TRANSFORM_CONVENTION:
        raise ValueError('unsupported transform convention')
    unit = payload['length_unit']
    if type(unit) is not str or not unit.strip():
        raise ValueError('length_unit must be a nonempty string')
    ids = _ids(payload['camera_ids'], 'camera_ids')
    reference = _integer(payload['reference_camera'], 'reference_camera')
    if reference != 0 or reference not in ids:
        raise ValueError('camera 0 must fix the rig gauge')
    if payload['topology'] not in ('star', 'spanning_tree'):
        raise ValueError('unsupported rig topology')
    keys = {str(i) for i in ids}
    cameras = payload['cameras']
    _keys(cameras, keys, 'cameras')
    models = {i: _camera(cameras[str(i)]) for i in ids}
    if any(cameras[str(i)]['camera_id'] != i for i in ids):
        raise ValueError('camera ID disagrees with camera record')
    raw_poses = payload['T_camera_from_rig']
    if not isinstance(raw_poses, dict) or not set(raw_poses) <= keys:
        raise ValueError('unknown pose camera')
    poses = {i: validate_transform(_numeric(raw_poses[str(i)], 'pose')).copy()
             for i in ids if str(i) in raw_poses}
    if any(not np.allclose(cameras[str(i)]['T_camera_from_rig'], poses[i], atol=1e-9, rtol=0)
           for i in poses):
        raise ValueError('camera transform disagrees with rig pose')
    if 0 not in poses or not np.allclose(poses[0], np.eye(4), atol=1e-9, rtol=0):
        raise ValueError('reference pose must be identity')
    unreachable = _ids_or_empty(payload['unreachable'], 'unreachable')
    if unreachable:
        raise ValueError('incomplete rig: unreachable camera')
    if set(unreachable) != set(ids) - set(poses):
        raise ValueError('unreachable cameras disagree with poses')
    edges_raw = payload['selected_edges']
    if not isinstance(edges_raw, (list, tuple)):
        raise ValueError('selected_edges must be a list')
    edges = []
    for edge in edges_raw:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError('invalid selected edge')
        a, b = (_integer(x, 'edge endpoint') for x in edge)
        if a >= b or a not in poses or b not in poses or (a, b) in edges:
            raise ValueError('invalid selected edge')
        edges.append((a, b))
    paths_raw = payload['paths']
    _keys(paths_raw, {str(i) for i in poses}, 'paths')
    paths = {}
    for i in poses:
        path = paths_raw[str(i)]
        if not isinstance(path, (list, tuple)) or not path or path[0] != 0 or path[-1] != i or len(set(path)) != len(path):
            raise ValueError('invalid rig path')
        if any(type(n) is not int or n not in poses for n in path):
            raise ValueError('unknown camera in rig path')
        if any(tuple(sorted((a, b))) not in edges for a, b in zip(path, path[1:])):
            raise ValueError('rig path uses an unselected edge')
        paths[i] = tuple(path)
    if len(edges) != len(poses) - 1 or len({tuple(sorted(link)) for path in paths.values()
                                             for link in zip(path, path[1:])}) != len(edges):
        raise ValueError('selected edges must form the reference tree')
    if payload['topology'] == 'star' and any(0 not in edge for edge in edges):
        raise ValueError('star topology contains a non-reference edge')
    inverse = {i: invert_transform(T) for i, T in poses.items()}
    rig = RigCalibration(reference, payload['topology'], tuple(edges), poses, inverse, paths, unreachable)
    metadata = _json_metadata(payload['metadata'])
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be an object')
    required = {'dataset', 'board', 'splits', 'calibration_method', 'fit_capture_ids',
                'software', 'calibration_generation_version', 'evaluation'}
    if not required <= metadata.keys():
        raise ValueError(f'metadata missing required fields: {sorted(required - metadata.keys())}')
    board = metadata['board']
    if (not isinstance(board, dict) or board.get('type') != 'checkerboard' or
            type(board.get('columns')) is not int or board['columns'] < 2 or
            type(board.get('rows')) is not int or board['rows'] < 2 or
            type(board.get('square_size')) not in (int, float) or
            not np.isfinite(board['square_size']) or board['square_size'] <= 0 or
            board.get('length_unit') != unit or not board.get('coordinate_convention')):
        raise ValueError('invalid board geometry or unit')
    dataset = metadata['dataset']
    if not isinstance(dataset, dict) or any(not dataset.get(k) for k in ('name', 'source', 'revision')):
        raise ValueError('dataset name, source, and revision are required')
    splits = metadata['splits']
    if (not isinstance(splits, dict) or set(splits) != {'fit', 'validation', 'test'} or
            any(not isinstance(v, list) or len(set(v)) != len(v) or any(type(c) is not str or not c for c in v)
                for v in splits.values()) or
            sum(map(len, splits.values())) != len(set(sum(splits.values(), []))) or
            not set(metadata['fit_capture_ids']) <= set(splits['fit'])):
        raise ValueError('invalid or overlapping calibration splits')
    if (not all(isinstance(metadata[k], str) and metadata[k] for k in
                ('calibration_method', 'calibration_generation_version')) or
            not isinstance(metadata['software'], dict) or not metadata['software'] or
            not isinstance(metadata['evaluation'], dict) or
            set(metadata['evaluation']) != {'fit', 'validation', 'test'}):
        raise ValueError('invalid calibration method, software, version or split evaluation')
    return CalibrationArtifact(rig, models, unit, metadata)


def _ids_or_empty(value, name):
    if value == [] or value == ():
        return ()
    return _ids(value, name)


def export_calibration_artifact(path, rig: RigCalibration, cameras, *, length_unit, metadata=None):
    """Validate and write one portable JSON artifact; return its Path.

    ``cameras`` maps camera IDs to CameraParameters or dicts with K, D,
    image_size and distortion_model. Partial rigs retain unreachable IDs.
    """
    if not isinstance(rig, RigCalibration) or not isinstance(cameras, dict):
        raise ValueError('expected a RigCalibration and camera mapping')
    if not rig.complete:
        raise ValueError('cannot export an incomplete rig with unreachable cameras')
    ids = sorted(cameras)
    if any(type(i) is not int for i in ids):
        raise ValueError('camera IDs must be integers')
    if set(rig.T_camera_from_rig) != set(rig.T_rig_from_camera):
        raise ValueError('forward/inverse pose keys disagree')
    for i, T in rig.T_camera_from_rig.items():
        if not np.allclose(invert_transform(T), validate_transform(rig.T_rig_from_camera[i]), atol=1e-8, rtol=0):
            raise ValueError('forward/inverse poses disagree')
    payload = dict(schema_version=SCHEMA_VERSION, transform_convention=TRANSFORM_CONVENTION,
                   length_unit=length_unit, reference_camera=rig.reference, topology=rig.topology,
                   camera_ids=ids, cameras={str(i): _serialize_camera(cameras[i], i,
                       rig.T_camera_from_rig.get(i)) for i in ids},
                   T_camera_from_rig={str(i): np.asarray(T).tolist() for i, T in rig.T_camera_from_rig.items()},
                   selected_edges=[list(edge) for edge in rig.selected_edges],
                   paths={str(i): list(path) for i, path in rig.paths.items()},
                   unreachable=list(rig.unreachable), metadata={} if metadata is None else metadata)
    artifact = _parse(payload)
    # Canonicalize validated camera numbers and metadata before serialization.
    payload['cameras'] = {str(i): _serialize_camera(c, i, rig.T_camera_from_rig.get(i))
                          for i, c in artifact.cameras.items()}
    payload['metadata'] = artifact.metadata
    destination = Path(path)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return destination


def _serialize_camera(record, camera_id, pose):
    if isinstance(record, CameraParameters):
        record = vars(record)
    if not isinstance(record, dict) or set(record) != {'K', 'D', 'image_size', 'distortion_model',
                                                      'camera_model', 'distortion_order'}:
        raise ValueError('camera must have K, D, image_size, distortion_model, camera_model and distortion_order')
    T = np.asarray(pose) if pose is not None else np.eye(4)
    return dict(camera_id=camera_id, K=np.asarray(record['K']).tolist(), D=np.asarray(record['D']).tolist(),
                image_size=list(record['image_size']), distortion_model=record['distortion_model'],
                camera_model=record['camera_model'], distortion_order=list(record['distortion_order']),
                image_convention=IMAGE_CONVENTION, R_camera_from_rig=T[:3, :3].tolist(),
                t_camera_from_rig=T[:3, 3].tolist(), T_camera_from_rig=T.tolist())


def load_calibration_artifact(path):
    """Read and strictly validate a v1 portable JSON artifact."""
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key {key!r}')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f'nonfinite JSON constant {value}')

    payload = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_keys,
                         parse_constant=invalid_constant)
    return _parse(payload)
