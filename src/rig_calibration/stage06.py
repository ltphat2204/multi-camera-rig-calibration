"""Three-camera synthetic experiment and Stage 06 artifact export."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from .camera_model import create_intrinsic_matrix, create_checkerboard_points, project_points_opencv
from .dataset import PROJECT_ROOT
from .intrinsic import BoardGeometry, CalibrationView
from .rig import (TRANSFORM_CONVENTION, CameraGraph, RigEdge, build_rig, compare_transforms,
                  compose_path, compose_transforms, independent_cycles, invert_transform)
from .stereo import StereoPair, calibrate_stereo, homogeneous_transform
from .visualization import plot_camera_graph, plot_rig_errors, plot_rig_poses


def _pose(rvec_rad, t):
    return homogeneous_transform(cv2.Rodrigues(np.asarray(rvec_rad, dtype=float))[0], t)


def generate_observations(config, pixel_noise_std):
    """Return board geometry, camera truth, intrinsics and matched raw pixel views.

    The separate noise stream and sorted camera order keep geometry and visibility
    identical between conditions. Out-of-frame projections are not accepted.
    """
    if not np.isfinite(pixel_noise_std) or pixel_noise_std < 0:
        raise ValueError("pixel noise standard deviation must be finite and nonnegative")
    geometry = config["calibration"]
    board = BoardGeometry(**geometry["inner_corners"], square_size=geometry["square_size"],
                          length_unit=geometry["length_unit"])
    objects = create_checkerboard_points(board.columns, board.rows, board.square_size)
    size = tuple(config["image_size"])
    cameras = dict(sorted(config["cameras"].items()))
    if tuple(cameras) != (0, 1, 2):
        raise ValueError("Stage 06 requires camera IDs 0, 1 and 2")
    truth = {i: _pose(cam["rvec_rad"], cam["t_m"]) for i, cam in cameras.items()}
    if not np.array_equal(truth[0], np.eye(4)):
        raise ValueError("camera 0 must define the rig frame")
    K = {i: create_intrinsic_matrix(*cam["intrinsics"]) for i, cam in cameras.items()}
    D = {i: np.asarray(cam["distortion"], dtype=float) for i, cam in cameras.items()}
    scene_seed, noise_seed = np.random.SeedSequence(config["random_seed"]).spawn(2)
    scene, noise = np.random.default_rng(scene_seed), np.random.default_rng(noise_seed)
    distribution = config["board_poses"]
    views = {i: {} for i in cameras}
    for index in range(distribution["count"]):
        capture = f"synthetic-{index:03d}"
        board_pose = _pose(scene.uniform(distribution["rvec_min_rad"], distribution["rvec_max_rad"]),
                           scene.uniform(distribution["t_min_m"], distribution["t_max_m"]))
        for i, camera in cameras.items():
            if index not in range(*camera["capture_range"]):
                continue
            T = compose_transforms(truth[i], board_pose)
            pixels = project_points_opencv(objects, K[i], T[:3, :3], T[:3, 3], D[i])
            observed = pixels + noise.normal(0, pixel_noise_std, pixels.shape)
            if any(np.any((points < 0) | (points >= size)) for points in (pixels, observed)):
                raise ValueError(f"{capture}, camera {i}: board corners must stay inside the sensor")
            views[i][capture] = CalibrationView(capture, i, size, objects, observed)
    return board, truth, K, D, views


def matched_stereo_pairs(board, views, source, destination, *, split="fit"):
    """Adapt complete canonical views from physical IDs to Stage 05's local (0, 1)."""
    ids = np.arange(board.columns * board.rows)
    return [StereoPair(cid, split, replace(views[source][cid], camera_id=0),
                       replace(views[destination][cid], camera_id=1), ids, ids)
            for cid in sorted(views[source].keys() & views[destination].keys())]


def edge_from_stereo(source, destination, fit):
    return RigEdge(source, destination, homogeneous_transform(fit.R10, fit.t10),
                   fit.capture_ids, fit.rms, fit.per_view_rms)


def estimate_edges(board, K, D, views, image_size, pairs):
    """Fit each pair separately, preserving physical camera IDs on the result."""
    edges = []
    for source, destination in pairs:
        observations = matched_stereo_pairs(board, views, source, destination)
        if len(observations) < 3:
            raise ValueError(f"edge {source}->{destination} has fewer than three matched captures")
        fit = calibrate_stereo(observations, board, image_size, K[source], D[source],
                               K[destination], D[destination])
        edges.append(edge_from_stereo(source, destination, fit))
    return edges


def _relative_truth(truth, source, destination):
    return compose_transforms(truth[destination], invert_transform(truth[source]))


def _error_fields(error):
    return dict(rotation_rad=error.rotation_rad, rotation_deg=error.rotation_deg,
                translation=error.translation)


def _path_label(path):
    return " → ".join(map(str, path))


def _evaluate(truth, graphs, rigs, paths, corners_per_capture):
    pairwise, global_pose, cycle, path_comparison = [], [], [], []
    for condition, graph in graphs.items():
        for edge in graph.edges.values():
            pair = edge.source, edge.destination
            error = compare_transforms(edge.T, _relative_truth(truth, *pair))
            pairwise.append(dict(condition=condition, edge=_path_label(pair), source=edge.source,
                                 destination=edge.destination, capture_count=edge.observation_count,
                                 corner_pairs=edge.observation_count * corners_per_capture, fit_rms_px=edge.rms_px,
                                 **_error_fields(error)))
        for selection, rig in rigs[condition].items():
            for camera, T in rig.T_camera_from_rig.items():
                path = rig.paths[camera]
                global_pose.append(dict(condition=condition, selection=selection, topology=rig.topology,
                                        camera=camera, path=_path_label(path), edge_count=len(path) - 1,
                                        **_error_fields(compare_transforms(T, truth[camera]))))
        for path, error in independent_cycles(graph, rigs[condition]["baseline"]):
            cycle.append(dict(condition=condition, direct=_path_label((path[0], path[-1])),
                              path=_path_label(path), **_error_fields(error), residual=error.residual))
        for path in paths.values():
            T = compose_path(graph, path)
            error = compare_transforms(T, _relative_truth(truth, path[0], path[-1]))
            path_comparison.append(dict(condition=condition, path=_path_label(path), edge_count=len(path) - 1,
                                        **_error_fields(error), T_last_from_first=T))
    return dict(pairwise_edge_errors=pairwise, global_pose_errors=global_pose,
                cycle_consistency=cycle, path_comparison=path_comparison)


def run_stage06(config):
    """Run ideal, noisy and deliberately contaminated conditions without any real data."""
    graphs = {}
    for condition, sigma in (("ideal", 0.0), ("noisy", config["pixel_noise_std_px"])):
        board, truth, K, D, views = generate_observations(config, sigma)
        edges = estimate_edges(board, K, D, views, config["image_size"], config["pairwise_edges"])
        graphs[condition] = CameraGraph(truth, edges)
    perturb = config["perturbation"]
    source, destination = perturb["edge"]
    delta = _pose(np.deg2rad(perturb["rvec_deg"]), perturb["t_m"])
    edge = graphs["noisy"].edges[tuple(sorted((source, destination)))]
    if (source, destination) != (edge.source, edge.destination):
        raise ValueError("perturbation must use the measured edge direction")
    # Keep the original fit (and its metrics) in the noisy graph for comparison.
    contaminated = replace(edge, T=compose_transforms(delta, edge.T))
    graphs["perturbed"] = CameraGraph(truth, [contaminated if item is edge else item for item in edges])
    rigs = {condition: {name: build_rig(graph, topology) for name, topology in
                       (("baseline", config["topology"]), ("star", "star"), ("tree", "spanning_tree"))}
            for condition, graph in graphs.items()}
    paths = {label: path for label, path in {"Direct 0 → 2": (0, 2), "Via 0 → 1 → 2": (0, 1, 2)}.items()
             if all(tuple(sorted(pair)) in graphs["ideal"].edges for pair in zip(path, path[1:]))}
    metrics = _evaluate(truth, graphs, rigs, paths, board.columns * board.rows)
    metadata = dict(schema_version=1, dataset="synthetic checkerboard; no real data", opencv=cv2.__version__,
                    numpy=np.__version__, config=config, convention=TRANSFORM_CONVENTION, reference_camera=0,
                    image_size=config["image_size"], length_unit=board.length_unit, board=asdict(board),
                    K=K, D=D, distortion_order="OpenCV coefficient order",
                    correspondence="one board; canonical row-major corner IDs starting at zero",
                    noise_std_px_by_condition=dict(ideal=0.0, noisy=sigma, perturbed=sigma),
                    perturbation_T=delta,
                    independence="Each edge fitted separately; shared captures/pixels can correlate errors.",
                    confidence="More matched captures, then lower fit RMS; no estimated covariance.",
                    perturbed_fit_metrics="Original noisy stereo fit, before perturbation.")
    return dict(truth=truth, graphs=graphs, rigs=rigs, paths=paths, metrics=metrics, metadata=metadata)


def stage06_figures(result):
    metadata, metrics = result["metadata"], result["metrics"]
    ideal, perturbed = (result["rigs"][condition] for condition in ("ideal", "perturbed"))
    plot_args = metadata["K"], metadata["image_size"], metadata["length_unit"]
    unit = metadata["length_unit"]
    return {
        "camera_graph": plot_camera_graph(result["graphs"]["ideal"],
                                          {"Star": ideal["star"].selected_edges,
                                           "Quality-ranked tree": ideal["tree"].selected_edges},
                                          paths=result["paths"]),
        "rig_3d_visualization": plot_rig_poses({"Ideal star": ideal["star"].T_camera_from_rig,
                                                "Ideal tree": ideal["tree"].T_camera_from_rig}, *plot_args),
        "ground_truth_vs_estimated": plot_rig_poses({"Ground truth": result["truth"],
                                                     "Perturbed star": perturbed["star"].T_camera_from_rig,
                                                     "Perturbed tree": perturbed["tree"].T_camera_from_rig}, *plot_args),
        "edge_errors": plot_rig_errors(metrics["pairwise_edge_errors"], "edge", unit, "Pairwise error vs truth"),
        "cycle_consistency": plot_rig_errors(metrics["cycle_consistency"], "path", unit,
                                             "Independent cycle residual (direct inverse × tree path)"),
        "path_error_accumulation": plot_rig_errors(metrics["path_comparison"], "path", unit,
                                                   "One vs two measured links: error vs truth"),
    }


def load_stage06_config(project_root=PROJECT_ROOT):
    return yaml.safe_load((Path(project_root) / "configs/synthetic_rig.yaml").read_text(encoding="utf-8"))


def save_stage06_outputs(result, figures, project_root=PROJECT_ROOT):
    """Export Stage 06 only; matrices appear as nested arrays (JSON in CSV cells)."""
    root = Path(project_root).resolve()
    output = (root / result["metadata"]["config"]["output_dir"]).resolve()
    if Path(result["metadata"]["config"]["output_dir"]).is_absolute() or not output.is_relative_to(root):
        raise ValueError("output_dir must be relative to the project")
    paths = {key: output / key / "stage06" for key in ("calibration", "metrics", "figures")}
    if any(path != path.resolve() for path in paths.values()):
        raise ValueError("Stage 06 output directories must not redirect to other directories")
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    graph_records = {}
    for condition, graph in result["graphs"].items():
        graph_records[condition] = dict(camera_ids=graph.camera_ids, components=graph.components(),
                                        connected=graph.connected, reachable_from_camera_0=graph.reachable(),
                                        edges=[])
        for edge in graph.edges.values():
            pair = edge.source, edge.destination
            truth = _relative_truth(result["truth"], *pair)
            graph_records[condition]["edges"].append(dict(
                **asdict(edge), direction=f"T_{edge.destination}_from_{edge.source}", R=edge.T[:3, :3],
                t=edge.T[:3, 3], capture_count=edge.observation_count, T_ground_truth=truth,
                ground_truth_error=_error_fields(compare_transforms(edge.T, truth))))
    calibration = dict(reference_camera=0, convention=TRANSFORM_CONVENTION, T_camera_from_rig_ground_truth=result["truth"],
                       conditions={condition: {name: dict(**asdict(rig), complete=rig.complete)
                                               for name, rig in selections.items()}
                                   for condition, selections in result["rigs"].items()})
    for name, data in (("metadata", result["metadata"]), ("camera_graph", graph_records),
                       ("rig_calibration", calibration)):
        (paths["calibration"] / f"{name}.json").write_text(
            json.dumps(data, default=np.ndarray.tolist, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, rows in result["metrics"].items():
        records = [{key: json.dumps(value.tolist()) if isinstance(value, np.ndarray) else value
                    for key, value in row.items()} for row in rows]
        pd.DataFrame(records).to_csv(paths["metrics"] / f"{name}.csv", index=False)
    for name, figure in figures.items():
        figure.savefig(paths["figures"] / f"{name}.png", dpi=140)
    return paths
