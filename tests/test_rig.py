"""Deterministic multi-camera geometry and synthetic calibration checks."""

from dataclasses import replace

import cv2
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from rig_calibration import rig
from rig_calibration.calibration_io import save_synthetic_rig_outputs
from rig_calibration.stereo import homogeneous_transform
from rig_calibration.synthetic_rig import load_synthetic_rig_config, run_synthetic_rig


def pose(rvec, t):
    return homogeneous_transform(cv2.Rodrigues(np.array(rvec, dtype=float))[0], t)


T10 = pose((0, 0, 0.3), (-0.12, 0.02, 0.0))
T21 = pose((0, 0.2, 0), (-0.10, -0.04, 0.01))
T20 = T21 @ T10


@pytest.fixture
def triangle():
    return rig.CameraGraph((0, 1, 2), [
        rig.RigEdge(0, 1, T10, ("a", "b", "c"), 0.25, ((0.2, 0.3),) * 3),
        rig.RigEdge(1, 2, T21, ("a", "b", "d"), 0.24),
        rig.RigEdge(0, 2, T20, ("a", "b"), 0.12),
    ])


def test_validate_proper_transform():
    assert_array_equal(rig.validate_transform(T10), T10)


@pytest.mark.parametrize("T", [np.eye(3), np.eye(4) * np.nan, np.diag([1, 1, 1, 0]),
                              np.diag([1, 1, -1, 1]), np.diag([2, 0.5, 1, 1]),
                              np.eye(4, dtype=complex)])
def test_reject_invalid_transforms(T):
    with pytest.raises(ValueError):
        rig.validate_transform(T)


def test_inverse_and_order_of_composition():
    point = np.array([0.1, 0.2, 1.2, 1.0])
    assert_allclose(rig.invert_transform(T10) @ (T10 @ point), point)
    assert_allclose(rig.compose_transforms(T21, T10) @ point, T21 @ (T10 @ point))
    assert not np.allclose(T21 @ T10, T10 @ T21)
    assert_allclose(rig.relative_transform(T20, T10), T21, atol=1e-15)


def test_edge_direction_and_reverse_traversal(triangle):
    edge = triangle.edges[0, 1]
    assert_array_equal(edge.directed(0, 1), T10)
    with pytest.raises(ValueError, match="direction"):
        edge.directed(0, 2)
    assert_allclose(rig.compose_path(triangle, (2, 1, 0)), np.linalg.inv(T20), atol=1e-15)


def test_graph_rejects_duplicate_measurement(triangle):
    edge = rig.RigEdge(1, 0, rig.invert_transform(T10))
    with pytest.raises(ValueError, match="duplicate"):
        rig.CameraGraph(triangle.camera_ids, [triangle.edges[0, 1], edge])


def test_connected_graph_and_star(triangle):
    assert triangle.connected
    assert triangle.components() == ((0, 1, 2),)
    assert triangle.reachable() == (0, 1, 2)
    star = rig.build_rig(triangle, "star")
    assert star.complete and star.topology == "star"
    assert star.selected_edges == ((0, 1), (0, 2))
    assert star.paths[2] == (0, 2)


def test_quality_ranked_tree_composes_reference_poses(triangle):
    tree = rig.build_rig(triangle)
    assert tree.topology == "spanning_tree"
    assert tree.selected_edges == ((0, 1), (1, 2))
    assert tree.paths[2] == (0, 1, 2)
    assert_array_equal(tree.T_camera_from_rig[0], np.eye(4))
    assert_array_equal(tree.T_rig_from_camera[0], np.eye(4))
    assert_allclose(tree.T_camera_from_rig[2], T20)
    assert_allclose(tree.T_rig_from_camera[2] @ T20, np.eye(4), atol=1e-15)


def test_tree_with_reversed_measurement_and_no_cycle():
    graph = rig.CameraGraph(range(3), [rig.RigEdge(1, 0, rig.invert_transform(T10)),
                                       rig.RigEdge(1, 2, T21)])
    tree = rig.build_rig(graph, "spanning_tree")
    assert tree.complete and not list(rig.independent_cycles(graph, tree))
    assert_allclose(tree.T_camera_from_rig[2], T20)
    assert rig.build_rig(graph, "star").unreachable == (2,)
    with pytest.raises(KeyError):
        rig.compose_path(graph, (0, 2))


def test_disconnected_graph_only_returns_reference_component(triangle):
    graph = rig.CameraGraph(range(4), [triangle.edges[0, 1], rig.RigEdge(2, 3, T21)])
    assert not graph.connected
    assert graph.components() == ((0, 1), (2, 3))
    assert graph.reachable() == (0, 1)
    result = rig.build_rig(graph)
    assert not result.complete and result.unreachable == (2, 3)
    assert set(result.T_camera_from_rig) == set(result.T_rig_from_camera) == {0, 1}


def test_independent_cycle_and_provenance(triangle):
    direct = triangle.edges[0, 2]
    tree = rig.build_rig(triangle)
    [(path, error)] = rig.independent_cycles(triangle, tree)
    assert path == (0, 1, 2)
    assert_allclose(error.residual, np.eye(4), atol=1e-15)
    assert error.rotation_deg == pytest.approx(0, abs=2e-6)
    assert error.translation == pytest.approx(0, abs=1e-15)
    assert triangle.edges[0, 2] is direct and direct.capture_ids == ("a", "b")
    assert_array_equal(direct.T, T20)
    first = triangle.edges[0, 1]
    assert first.observation_count == 3 and first.per_view_rms_px == ((0.2, 0.3),) * 3


def test_perturbation_and_absolute_accuracy_have_separate_residuals(triangle):
    perturbation = pose((0, 0.03, 0), (0.01, 0, 0))
    edges = [replace(e, T=e.T @ perturbation) if e.source == 0 and e.destination == 2 else e
             for e in triangle.edges.values()]
    graph = rig.CameraGraph(triangle.camera_ids, edges)
    error = rig.cycle_error(graph, (0, 1, 2))
    assert_allclose(error.residual, np.linalg.inv(perturbation), atol=1e-15)
    assert error.rotation_rad == pytest.approx(0.03)
    assert error.rotation_deg == pytest.approx(np.degrees(0.03))
    assert error.translation == pytest.approx(0.01)
    star = rig.build_rig(graph, "star")
    absolute = rig.compare_transforms(star.T_camera_from_rig[2], T20)
    assert_allclose(absolute.residual, perturbation, atol=1e-15)


def test_synthetic_stereo_pipeline_and_export(tmp_path):
    result = run_synthetic_rig(load_synthetic_rig_config())
    ideal, noisy, perturbed = (result["graphs"][name] for name in ("ideal", "noisy", "perturbed"))
    assert tuple(edge.observation_count for edge in ideal.edges.values()) == (18, 12, 18)
    assert ideal.connected and result["rigs"]["ideal"]["baseline"].paths[2] == (0, 1, 2)
    for key, edge in ideal.edges.items():
        assert edge.rms_px < 1e-4 and edge.capture_ids == noisy.edges[key].capture_ids
        assert noisy.edges[key].rms_px > 0.5
    rows = result["metrics"]["pairwise_edge_errors"]
    assert all(row["rotation_deg"] < 1e-4 and row["translation"] < 1e-6
               for row in rows if row["condition"] == "ideal")
    assert noisy.edges[0, 2] is perturbed.edges[0, 2]
    assert not np.allclose(noisy.edges[1, 2].T, perturbed.edges[1, 2].T)
    _, clean, injected = result["metrics"]["cycle_consistency"]
    assert injected["rotation_deg"] > 1.4 > clean["rotation_deg"]
    assert injected["translation"] > 0.01 > clean["translation"]
    paths = save_synthetic_rig_outputs(result, {}, tmp_path)
    assert (paths["calibration"] / "camera_graph.json").is_file()
    assert (paths["metrics"] / "cycle_consistency.csv").is_file()
