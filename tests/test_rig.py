"""Deterministic multi-camera geometry and synthetic calibration checks."""

from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from rig_calibration import rig, stereo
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
                              np.eye(4, dtype=complex), np.eye(4, dtype=bool),
                              np.eye(4).astype(str), np.diag([1, 1, 1, np.inf]),
                              np.eye(4) + np.eye(4, k=1) * 0.1,
                              np.eye(4) + np.eye(4, k=-3) * 0.1])
def test_reject_invalid_transforms(T):
    with pytest.raises(ValueError):
        rig.validate_transform(T)


@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-7, 1e-6, np.deg2rad(1.5),
                                   np.pi - 1e-8, np.pi],
                         ids=["identity", "1e-8-rad", "1e-7-rad", "1e-6-rad",
                              "1.5-deg", "near-pi", "pi"])
@pytest.mark.parametrize("reference", [np.eye(4), T20], ids=["identity-frame", "rotated-frame"])
def test_transform_error_stable_angles_and_residual_units(angle, reference):
    # Analytic z rotation avoids using a rotation-vector inverse as an oracle.
    c, s = np.cos(angle), np.sin(angle)
    delta = np.array([[c, -s, 0, 0.03], [s, c, 0, -0.04],
                      [0, 0, 1, 0.12], [0, 0, 0, 1]])
    estimate = reference @ delta
    error = rig.compare_transforms(estimate, reference)
    assert_allclose(error.residual, np.linalg.inv(reference) @ estimate, rtol=0, atol=1e-15)
    assert_allclose(error.residual, delta, rtol=0, atol=1e-15)
    # An absolute tolerance far below 1e-8 ensures tiny angles cannot round to zero.
    assert error.rotation_rad == pytest.approx(angle, rel=1e-8, abs=1e-16)
    assert error.rotation_deg == pytest.approx(np.degrees(angle), rel=1e-8, abs=1e-14)
    assert error.translation == pytest.approx(0.13, rel=1e-14)
    assert error.metrics() == dict(rotation_rad=error.rotation_rad, rotation_deg=error.rotation_deg,
                                   translation=error.translation)
    for R, reference_R in ((estimate[:3, :3], reference[:3, :3]),
                           (reference[:3, :3], estimate[:3, :3])):
        assert stereo.rotation_distance_rad(R, reference_R) == pytest.approx(angle, rel=1e-8, abs=1e-16)
        assert stereo.rotation_distance_deg(R, reference_R) == pytest.approx(
            np.degrees(angle), rel=1e-8, abs=1e-14)


@pytest.mark.parametrize("T", [np.eye(4), T10, T20])
def test_transform_compared_with_itself_is_identity(T):
    error = rig.compare_transforms(T, T)
    assert_allclose(error.residual, np.eye(4), rtol=0, atol=1e-15)
    assert error.rotation_rad == pytest.approx(0, abs=1e-16)
    assert error.rotation_deg == pytest.approx(0, abs=1e-14)
    assert error.translation == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("operation", [
    lambda bad: rig.invert_transform(bad),
    lambda bad: rig.compose_transforms(bad, T10),
    lambda bad: rig.compose_transforms(T10, bad),
    lambda bad: rig.relative_transform(bad, T10),
    lambda bad: rig.relative_transform(T10, bad),
    lambda bad: rig.compare_transforms(bad, T10),
    lambda bad: rig.compare_transforms(T10, bad),
])
def test_transform_operations_validate_inputs(operation):
    with pytest.raises(ValueError):
        operation(np.diag([1, 1, -1, 1]))


def test_inverse_and_order_of_composition():
    point = np.array([0.1, 0.2, 1.2, 1.0])
    assert_allclose(rig.invert_transform(T10) @ (T10 @ point), point)
    assert_allclose(rig.compose_transforms(T21, T10) @ point, T21 @ (T10 @ point))
    assert not np.allclose(T21 @ T10, T10 @ T21)
    assert_allclose(rig.relative_transform(T20, T10), T21, atol=1e-15)
    assert_allclose(rig.relative_transform(T10, T20), np.linalg.inv(T21), atol=1e-15)
    assert_allclose(rig.invert_transform(T10) @ T10, np.eye(4), atol=1e-15)
    assert_allclose(T10 @ rig.invert_transform(T10), np.eye(4), atol=1e-15)


def test_edge_direction_and_reverse_traversal(triangle):
    edge = triangle.edges[0, 1]
    assert_array_equal(edge.directed(0, 1), T10)
    assert_allclose(edge.directed(1, 0), np.linalg.inv(T10), atol=1e-15)
    assert_array_equal(triangle.transform(0, 1), T10)
    assert_allclose(triangle.transform(1, 0), np.linalg.inv(T10), atol=1e-15)
    assert_array_equal(rig.compose_path(triangle, (1,)), np.eye(4))
    assert_allclose(rig.compose_path(triangle, (0, 1, 2)), T20, atol=1e-15)
    with pytest.raises(ValueError, match="direction"):
        edge.directed(0, 2)
    assert_allclose(rig.compose_path(triangle, (2, 1, 0)), np.linalg.inv(T20), atol=1e-15)


def test_graph_rejects_duplicate_measurement(triangle):
    edge = rig.RigEdge(1, 0, rig.invert_transform(T10))
    with pytest.raises(ValueError, match="duplicate"):
        rig.CameraGraph(triangle.camera_ids, [triangle.edges[0, 1], edge])


@pytest.mark.parametrize("cameras", [(), (0, 0), (-1, 0), (0, True), (0, 1.0), ("0",)])
def test_graph_rejects_invalid_camera_ids(cameras):
    with pytest.raises(ValueError, match="camera IDs"):
        rig.CameraGraph(cameras, [])


def test_graph_rejects_unknown_endpoint_and_self_edge():
    with pytest.raises(ValueError, match="endpoint"):
        rig.CameraGraph((0, 1), [rig.RigEdge(0, 2, T10)])
    with pytest.raises(ValueError, match="distinct"):
        rig.RigEdge(1, 1, np.eye(4))


@pytest.mark.parametrize("reference", [-1, 3, None, "0", False, 0.0, []])
def test_graph_rejects_invalid_reference(triangle, reference):
    with pytest.raises(ValueError, match="reference.*known camera"):
        triangle.reachable(reference)


@pytest.mark.parametrize("path", [(), (0, 3), (3,)])
def test_compose_path_rejects_empty_or_unknown_cameras(triangle, path):
    with pytest.raises(ValueError, match="nonempty path of known cameras"):
        rig.compose_path(triangle, path)


def test_connected_graph_and_star(triangle):
    assert triangle.connected
    assert triangle.components() == ((0, 1, 2),)
    assert triangle.reachable() == (0, 1, 2)
    star = rig.build_rig(triangle, "star")
    assert star.complete and star.topology == "star"
    assert star.selected_edges == ((0, 1), (0, 2))
    assert star.paths[2] == (0, 2)
    assert_allclose(star.T_camera_from_rig[1], T10, atol=1e-15)
    assert_allclose(star.T_camera_from_rig[2], T20, atol=1e-15)
    for camera in star.paths:
        assert_allclose(star.T_rig_from_camera[camera],
                        np.linalg.inv(star.T_camera_from_rig[camera]), atol=1e-15)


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


@pytest.mark.parametrize("topology", ["star", "spanning_tree", "auto"])
def test_topologies_with_all_measurements_reversed(triangle, topology):
    graph = rig.CameraGraph((2, 0, 1), [
        rig.RigEdge(e.destination, e.source, np.linalg.inv(e.T), e.capture_ids, e.rms_px)
        for e in reversed(tuple(triangle.edges.values()))
    ])
    result = rig.build_rig(graph, topology)
    assert result.complete and result.reference == 0
    assert result.topology == ("star" if topology == "star" else "spanning_tree")
    assert result.selected_edges == (((0, 1), (0, 2)) if topology == "star" else ((0, 1), (1, 2)))
    assert result.paths == {0: (0,), 1: (0, 1), 2: (0, 2) if topology == "star" else (0, 1, 2)}
    for camera, expected in enumerate((np.eye(4), T10, T20)):
        assert_allclose(result.T_camera_from_rig[camera], expected, atol=1e-15)
        assert_allclose(result.T_rig_from_camera[camera], np.linalg.inv(expected), atol=1e-15)


@pytest.mark.parametrize("reverse_order", [False, True])
@pytest.mark.parametrize(("captures", "rms", "expected", "topology"), [
    ((3, 3, 2), (0.5, 0.4, 0.01), ((0, 2), (0, 1)), "star"),  # captures before RMS
    ((3, 3, 3), (0.2, 0.3, 0.1), ((0, 1), (1, 2)), "spanning_tree"),  # RMS tie-break
    ((3, 3, 3), (0.2, 0.2, 0.2), ((0, 1), (0, 2)), "star"),  # camera-ID tie-break
    ((3, 3, 3), (None, 0.3, 0.1), ((0, 2), (1, 2)), "spanning_tree"),
])
def test_auto_quality_ranking_is_deterministic(reverse_order, captures, rms, expected, topology):
    edges = [rig.RigEdge(a, b, T, tuple(str(i) for i in range(count)), quality)
             for (a, b, T), count, quality in zip(((0, 1, T10), (0, 2, T20), (1, 2, T21)),
                                                 captures, rms, strict=True)]
    graph = rig.CameraGraph((2, 1, 0), edges[::-1] if reverse_order else edges)
    result = rig.build_rig(graph)
    assert result.complete and result.selected_edges == expected and result.topology == topology
    explicit_tree = rig.build_rig(graph, "spanning_tree")
    assert explicit_tree.topology == "spanning_tree" and explicit_tree.selected_edges == expected
    assert_allclose(result.T_camera_from_rig[2], T20, atol=1e-15)


@pytest.mark.parametrize("topology", ["star", "spanning_tree", "auto"])
def test_isolated_reference_and_disconnected_component(topology):
    graph = rig.CameraGraph((3, 2, 0, 1), [rig.RigEdge(2, 1, T21)])
    assert not graph.connected
    assert graph.camera_ids == (0, 1, 2, 3)
    assert graph.components() == ((0,), (1, 2), (3,))
    assert graph.reachable() == (0,) and graph.reachable(2) == (1, 2) and graph.reachable(3) == (3,)
    result = rig.build_rig(graph, topology)
    assert not result.complete and result.unreachable == (1, 2, 3)
    assert result.selected_edges == () and result.paths == {0: (0,)}
    assert set(result.T_camera_from_rig) == set(result.T_rig_from_camera) == {0}
    assert_array_equal(result.T_camera_from_rig[0], np.eye(4))
    assert_array_equal(result.T_rig_from_camera[0], np.eye(4))
    assert not list(rig.independent_cycles(graph, result))


@pytest.mark.parametrize("topology", ["star", "spanning_tree", "auto"])
def test_single_camera_is_a_complete_rig(topology):
    graph = rig.CameraGraph((0,), [])
    assert graph.connected and graph.components() == ((0,),) and graph.reachable() == (0,)
    result = rig.build_rig(graph, topology)
    assert result.complete and result.unreachable == () and result.selected_edges == ()
    assert result.paths == {0: (0,)}
    assert_array_equal(result.T_camera_from_rig[0], np.eye(4))
    assert not list(rig.independent_cycles(graph, result))


def test_missing_reference_camera_and_invalid_topology(triangle):
    graph = rig.CameraGraph((1, 2), [rig.RigEdge(1, 2, T21)])
    assert graph.connected and graph.reachable(1) == (1, 2)
    with pytest.raises(ValueError, match="reference"):
        graph.reachable()
    for topology in ("star", "spanning_tree", "auto"):
        with pytest.raises(ValueError, match="camera 0"):
            rig.build_rig(graph, topology)
    with pytest.raises(ValueError, match="topology"):
        rig.build_rig(triangle, "chain")


@pytest.mark.parametrize("path", [(), (0,), (0, 1), (0, 1, 0), (0, 1, 2, 1)])
def test_cycle_rejects_non_alternate_paths(triangle, path):
    with pytest.raises(ValueError, match="simple alternate path"):
        rig.cycle_error(triangle, path)


def test_independent_cycle_and_provenance(triangle):
    direct = triangle.edges[0, 2]
    tree = rig.build_rig(triangle)
    [(path, error)] = rig.independent_cycles(triangle, tree)
    assert path == (0, 1, 2)
    assert_allclose(error.residual, np.eye(4), atol=1e-15)
    assert error.rotation_rad == pytest.approx(0, abs=1e-15)
    assert error.rotation_deg == pytest.approx(0, abs=1e-13)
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


def test_independent_triangle_residual_is_not_constructed_from_rig_poses(triangle):
    # Corrupt a selected tree edge, leaving the independently measured direct edge alone.
    delta = pose((0.01, -0.02, 0.015), (0.012, -0.005, 0.003))
    changed = replace(triangle.edges[1, 2], T=delta @ T21)
    graph = rig.CameraGraph(triangle.camera_ids, [triangle.edges[0, 1], changed, triangle.edges[0, 2]])
    before = {key: (edge, edge.T.copy(), edge.capture_ids, edge.rms_px, edge.per_view_rms_px)
              for key, edge in graph.edges.items()}
    tree = rig.build_rig(graph, "spanning_tree")
    [(path, error)] = rig.independent_cycles(graph, tree)
    expected = np.linalg.inv(T20) @ changed.T @ T10
    assert path == (0, 1, 2)
    assert_allclose(error.residual, expected, rtol=0, atol=1e-15)
    assert error.rotation_rad == pytest.approx(np.linalg.norm([0.01, -0.02, 0.015]), rel=1e-12)
    assert error.rotation_deg == pytest.approx(np.degrees(error.rotation_rad), rel=1e-14)
    assert error.translation == pytest.approx(np.linalg.norm(expected[:3, 3]), rel=1e-12)
    assert error.translation > 0 and not np.allclose(error.residual, np.eye(4))
    assert not np.allclose(tree.T_camera_from_rig[2], graph.edges[0, 2].T)
    reverse = rig.cycle_error(graph, (2, 1, 0))
    assert_allclose(reverse.residual, T20 @ np.linalg.inv(T10) @ np.linalg.inv(changed.T),
                    rtol=0, atol=1e-15)
    # A star must use its own alternate path to test the remaining independent edge.
    [(star_path, star_error)] = rig.independent_cycles(graph, rig.build_rig(graph, "star"))
    assert star_path == (1, 0, 2)
    assert_allclose(star_error.residual, np.linalg.inv(changed.T) @ T20 @ np.linalg.inv(T10),
                    rtol=0, atol=1e-15)
    for key, (edge, T, ids, rms, per_view) in before.items():
        assert graph.edges[key] is edge
        assert_array_equal(edge.T, T)
        assert (edge.capture_ids, edge.rms_px, edge.per_view_rms_px) == (ids, rms, per_view)


@pytest.mark.parametrize("per_view", [None, np.array([[0.2, 0.3], [0.4, 0.5]])])
def test_edge_from_stereo_preserves_direction_and_fit_provenance(per_view):
    fit = SimpleNamespace(R10=T10[:3, :3].copy(), t10=T10[:3, 3].copy(),
                          capture_ids=["capture-b", "capture-a"], rms=0.35,
                          per_view_rms=None if per_view is None else per_view.copy())
    edge = rig.RigEdge.from_stereo(2, 0, fit)
    assert (edge.source, edge.destination) == (2, 0)
    assert_array_equal(edge.T, T10)
    assert edge.capture_ids == ("capture-b", "capture-a") and edge.observation_count == 2
    assert edge.rms_px == 0.35
    assert edge.per_view_rms_px == (None if per_view is None else ((0.2, 0.3), (0.4, 0.5)))
    assert not edge.T.flags.writeable
    result = rig.build_rig(rig.CameraGraph((0, 2), [edge]))
    assert result.topology == "star" and result.paths[2] == (0, 2)
    assert_allclose(result.T_camera_from_rig[2], np.linalg.inv(T10), atol=1e-15)
    assert_allclose(result.T_rig_from_camera[2], T10, atol=1e-15)
    fit.R10[:] = 0
    fit.t10[:] = 0
    fit.capture_ids.reverse()
    if fit.per_view_rms is not None:
        fit.per_view_rms[:] = 9
    assert_array_equal(edge.T, T10)
    assert edge.capture_ids == ("capture-b", "capture-a")
    assert edge.per_view_rms_px == (None if per_view is None else ((0.2, 0.3), (0.4, 0.5)))


@pytest.mark.parametrize("change", [
    dict(capture_ids=("a", "a")), dict(capture_ids=("",)), dict(capture_ids=(1,)),
    dict(rms_px=-0.1), dict(rms_px=np.nan), dict(rms_px=np.inf),
    dict(per_view_rms_px=((0.2, 0.3),)),
    dict(capture_ids=("a",), per_view_rms_px=((0.2,),)),
    dict(capture_ids=("a",), per_view_rms_px=((-0.2, 0.3),)),
    dict(capture_ids=("a",), per_view_rms_px=((np.nan, 0.3),)),
    dict(capture_ids=("a",), per_view_rms_px=((0.2, np.inf),)),
])
def test_edge_rejects_invalid_fit_provenance(change):
    with pytest.raises(ValueError):
        rig.RigEdge(0, 1, T10, **change)


def test_edge_owns_transform_without_freezing_input():
    original = T10.copy()
    edge = rig.RigEdge(0, 1, original)
    assert original.flags.writeable and not np.shares_memory(edge.T, original)
    original[:3, 3] = 100
    assert_array_equal(edge.T, T10)
    with pytest.raises(ValueError, match="read-only"):
        edge.T[0, 3] = 10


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
    exported = json.loads((paths["calibration"] / "camera_graph.json").read_text())
    for condition, graph in result["graphs"].items():
        for saved, edge in zip(exported[condition]["edges"], graph.edges.values(), strict=True):
            assert (saved["source"], saved["destination"]) == (edge.source, edge.destination)
            assert saved["direction"] == f"T_{edge.destination}_from_{edge.source}"
            assert saved["capture_ids"] == list(edge.capture_ids)
            assert saved["capture_count"] == edge.observation_count and saved["rms_px"] == edge.rms_px
            assert_array_equal(saved["T"], edge.T)
            if edge.per_view_rms_px is None:
                assert saved["per_view_rms_px"] is None
            else:
                assert_array_equal(saved["per_view_rms_px"], edge.per_view_rms_px)
            metrics = saved["ground_truth_error"]
            assert metrics["rotation_deg"] == pytest.approx(np.degrees(metrics["rotation_rad"]), abs=1e-14)
    calibration = json.loads((paths["calibration"] / "rig_calibration.json").read_text())
    assert calibration["reference_camera"] == 0 and calibration["convention"] == rig.TRANSFORM_CONVENTION
    for condition, selections in result["rigs"].items():
        for name, selection in selections.items():
            saved = calibration["conditions"][condition][name]
            assert saved["complete"] == selection.complete and saved["topology"] == selection.topology
            for camera, T in selection.T_camera_from_rig.items():
                assert_array_equal(saved["T_camera_from_rig"][str(camera)], T)
                assert_allclose(saved["T_rig_from_camera"][str(camera)], np.linalg.inv(T), atol=1e-15)
