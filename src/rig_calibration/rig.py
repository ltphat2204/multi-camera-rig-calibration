"""Multi-camera geometry: column vectors, OpenCV axes, camera 0 fixes the gauge."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .stereo import (homogeneous_transform, invert_transform as _invert_rt,
                     rotation_distance_rad, validate_rotation)

TRANSFORM_CONVENTION = "T_b_from_a maps frame a into frame b; column vectors; OpenCV x right, y down, z forward"


def validate_transform(T):
    """Validate a finite, proper 4×4 rigid transform without changing its direction."""
    T = np.asarray(T)
    if T.shape != (4, 4) or T.dtype.kind not in "iuf" or not np.isfinite(T).all():
        raise ValueError("expected a finite real 4x4 transform")
    T = T.astype(float)
    if not np.isfinite(T).all() or not np.allclose(T[3], (0, 0, 0, 1), rtol=0, atol=1e-9):
        raise ValueError("invalid homogeneous transform")
    validate_rotation(T[:3, :3])
    return T


def invert_transform(T):
    T = validate_transform(T)
    return _invert_rt(T[:3, :3], T[:3, 3])


def compose_transforms(T_k_from_j, T_j_from_i):
    """Apply the right-hand transform first, returning T_k_from_i."""
    return validate_transform(validate_transform(T_k_from_j) @ validate_transform(T_j_from_i))


def relative_transform(T_destination_from_rig, T_source_from_rig):
    """Convert two rig-relative poses to T_destination_from_source."""
    return compose_transforms(T_destination_from_rig, invert_transform(T_source_from_rig))


@dataclass(frozen=True)
class TransformError:
    residual: np.ndarray
    rotation_rad: float
    rotation_deg: float
    translation: float

    def metrics(self):
        return dict(rotation_rad=self.rotation_rad, rotation_deg=self.rotation_deg, translation=self.translation)


def compare_transforms(estimate, reference):
    """Compare same-direction transforms using inverse(reference) @ estimate.

    Translation errors remain in caller length units.
    """
    residual = compose_transforms(invert_transform(reference), estimate)
    radians = rotation_distance_rad(residual[:3, :3], np.eye(3))
    return TransformError(residual, radians, float(np.degrees(radians)),
                          float(np.linalg.norm(residual[:3, 3])))


@dataclass(frozen=True)
class RigEdge:
    """One pair measurement; T maps source into destination, never a rig pose."""

    source: int
    destination: int
    T: np.ndarray
    capture_ids: tuple[str, ...] = ()
    rms_px: float | None = None
    per_view_rms_px: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self):
        if self.source == self.destination:
            raise ValueError("pairwise edges require distinct cameras")
        T = validate_transform(self.T)
        T.setflags(write=False)
        object.__setattr__(self, "T", T)
        ids = tuple(self.capture_ids)
        if len(set(ids)) != len(ids) or any(not isinstance(cid, str) or not cid for cid in ids):
            raise ValueError("expected unique, nonempty capture IDs")
        object.__setattr__(self, "capture_ids", ids)
        if self.rms_px is not None and (not np.isfinite(self.rms_px) or self.rms_px < 0):
            raise ValueError("invalid calibration RMS")
        if self.per_view_rms_px is not None:
            rms = np.asarray(self.per_view_rms_px, dtype=float)
            if rms.shape != (len(ids), 2) or not np.isfinite(rms).all() or (rms < 0).any():
                raise ValueError("expected (source, destination) RMS for every capture")
            object.__setattr__(self, "per_view_rms_px", tuple(map(tuple, rms.tolist())))

    @classmethod
    def from_stereo(cls, source, destination, fit):
        """Attach physical camera IDs to a fitted local source-to-destination transform."""
        return cls(source, destination, homogeneous_transform(fit.R10, fit.t10),
                   fit.capture_ids, fit.rms, fit.per_view_rms)

    @property
    def observation_count(self):
        return len(self.capture_ids)

    def directed(self, source, destination):
        if (source, destination) == (self.source, self.destination):
            return self.T
        if (source, destination) == (self.destination, self.source):
            return invert_transform(self.T)
        raise ValueError("requested direction does not match edge endpoints")


def _paths(reference, neighbors):
    paths = {reference: (reference,)}
    queue = [reference]
    for source in queue:
        for destination in sorted(neighbors[source]):
            if destination not in paths:
                paths[destination] = (*paths[source], destination)
                queue.append(destination)
    return paths


def _neighbors(camera_ids, edges):
    neighbors = {camera: [] for camera in camera_ids}
    for edge in edges:
        neighbors[edge.source].append(edge.destination)
        neighbors[edge.destination].append(edge.source)
    return neighbors


class CameraGraph:
    """One independent measurement per unordered pair; isolated nodes are explicit."""

    def __init__(self, camera_ids, edges):
        cameras = tuple(camera_ids)
        if not cameras or any(type(camera) is not int or camera < 0 for camera in cameras):
            raise ValueError("expected nonnegative integer camera IDs")
        if len(set(cameras)) != len(cameras):
            raise ValueError("duplicate camera IDs")
        self.camera_ids = tuple(sorted(cameras))
        pairs = {}
        for edge in edges:
            key = tuple(sorted((edge.source, edge.destination)))
            if key in pairs or not set(key) <= set(cameras):
                raise ValueError("duplicate edge or unknown camera endpoint")
            pairs[key] = edge
        self.edges = MappingProxyType(pairs)

    def reachable(self, reference=0):
        if type(reference) is not int or reference not in self.camera_ids:
            raise ValueError("reference must be a known camera ID")
        return tuple(sorted(_paths(reference, _neighbors(self.camera_ids, self.edges.values()))))

    def components(self):
        neighbors = _neighbors(self.camera_ids, self.edges.values())
        remaining = set(self.camera_ids)
        components = []
        while remaining:
            reached = tuple(sorted(_paths(min(remaining), neighbors)))
            components.append(reached)
            remaining.difference_update(reached)
        return tuple(components)

    @property
    def connected(self):
        return len(self.components()) == 1

    def transform(self, source, destination):
        return self.edges[tuple(sorted((source, destination)))].directed(source, destination)


def compose_path(graph, path):
    """Return T_last_from_first. A singleton is identity; a missing link raises."""
    path = tuple(path)
    if not path or any(camera not in graph.camera_ids for camera in path):
        raise ValueError("expected a nonempty path of known cameras")
    result = np.eye(4)
    for source, destination in zip(path, path[1:]):
        result = compose_transforms(graph.transform(source, destination), result)
    return result


@dataclass(frozen=True)
class RigCalibration:
    reference: int
    topology: str
    selected_edges: tuple[tuple[int, int], ...]
    T_camera_from_rig: dict[int, np.ndarray]
    T_rig_from_camera: dict[int, np.ndarray]
    paths: dict[int, tuple[int, ...]]
    unreachable: tuple[int, ...]

    @property
    def complete(self):
        return not self.unreachable


def build_rig(graph, topology="auto"):
    """Build a reference star or quality-ranked tree (more captures, then lower fit RMS).

    Only poses reachable in the selected topology are returned. Auto chooses the
    quality-ranked tree and reports a star if all its edges touch camera 0.
    """
    reference = 0
    if reference not in graph.camera_ids:
        raise ValueError("camera 0 must be present")
    if topology not in ("auto", "star", "spanning_tree"):
        raise ValueError("unknown topology")
    if topology == "star":
        selected = [key for key in sorted(graph.edges) if reference in key]
    else:
        # Prim's algorithm with a deterministic quality ranking (not a covariance model).
        def rank(key):
            edge = graph.edges[key]
            return (-edge.observation_count, float("inf") if edge.rms_px is None else edge.rms_px, key)

        selected, reached = [], {reference}
        for _ in graph.camera_ids[1:]:
            key = min((key for key in graph.edges if len(reached.intersection(key)) == 1),
                      key=rank, default=None)
            if key is None:
                break
            selected.append(key)
            reached.update(key)
        if topology == "auto":
            topology = "star" if all(reference in key for key in selected) else "spanning_tree"
    paths = _paths(reference, _neighbors(graph.camera_ids, (graph.edges[key] for key in selected)))
    poses = {camera: compose_path(graph, path) for camera, path in paths.items()}
    return RigCalibration(reference, topology, tuple(selected), poses,
                          {camera: invert_transform(T) for camera, T in poses.items()}, paths,
                          tuple(camera for camera in graph.camera_ids if camera not in paths))


def cycle_error(graph, path):
    """Compare an alternate path with the independent direct edge between its ends."""
    path = tuple(path)
    if len(path) < 3 or len(set(path)) != len(path):
        raise ValueError("expected a simple alternate path with at least two links")
    return compare_transforms(compose_path(graph, path), graph.transform(path[0], path[-1]))


def independent_cycles(graph, rig):
    """One fundamental cycle per redundant edge in the selected reference component."""
    neighbors = _neighbors(graph.camera_ids, (graph.edges[key] for key in rig.selected_edges))
    for key, edge in sorted(graph.edges.items()):
        if key not in rig.selected_edges and all(camera in rig.paths for camera in key):
            path = _paths(edge.source, neighbors)[edge.destination]
            yield path, cycle_error(graph, path)
