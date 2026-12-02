"""Write calibration reports and figures to their existing artifact directories."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import PROJECT_ROOT
from .rig import TRANSFORM_CONVENTION as RIG_CONVENTION, compare_transforms, relative_transform
from .stereo import (TRANSFORM_CONVENTION, homogeneous_transform, invert_transform,
                     stereo_baseline, stereo_camera_center)


def _json_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported JSON value {type(value).__name__}")


def save_stereo_outputs(paths, stereo, rectification, maps, metadata, options, pnp_rows,
                         pnp_summaries, epipolar_rows, cross_rows):
    """Persist calibration, maps, point-weighted summaries and capture-level evidence."""
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    unit = stereo.board.length_unit
    center = stereo_camera_center(stereo.R10, stereo.t10)
    baseline = stereo_baseline(stereo.R10, stereo.t10)
    validation = options["validation_split"]
    payload = dict(schema_version=1, **asdict(stereo), camera_order=metadata["camera_order"],
                   intrinsics_provenance=metadata["intrinsics"], transform_convention=TRANSFORM_CONVENTION,
                   T_1_from_0=homogeneous_transform(stereo.R10, stereo.t10),
                   T_0_from_1=invert_transform(stereo.R10, stereo.t10), C1_in_camera0=center,
                   baseline=baseline, length_unit=unit, pnp=pnp_summaries,
                   held_out_epipolar=[row for row in epipolar_rows
                                      if row["capture_id"] == "aggregate" and row["split"] == validation],
                   held_out_cross_camera=cross_rows[-1])
    settings = options["rectification"]
    for name, data in (
        ("stereo_calibration", payload),
        ("rectification", dict(schema_version=1, **asdict(rectification), original_size=stereo.image_size,
                               camera_order=metadata["camera_order"], map_representation=settings["map_representation"],
                               interpolation=settings["interpolation"])),
        ("metadata", dict(schema_version=1, **metadata, options=options)),
    ):
        (paths["calibration"] / f"{name}.json").write_text(
            json.dumps(data, default=_json_array, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    np.savez_compressed(paths["calibration"] / "stereo_maps.npz", map0_1=maps[0][0], map0_2=maps[0][1],
                        map1_1=maps[1][0], map1_2=maps[1][1])
    per_view = [dict(capture_id=capture, left_rms_px=None if stereo.per_view_rms is None else stereo.per_view_rms[i, 0],
                     right_rms_px=None if stereo.per_view_rms is None else stereo.per_view_rms[i, 1])
                for i, capture in enumerate(stereo.capture_ids)]
    for name, rows in (
        ("stereo_calibration_summary", [dict(fit_rms_px=stereo.rms, fit_count=len(stereo.capture_ids),
                                             validation_count=sum(row["status"] == "valid" for row in cross_rows),
                                             validation_cross_camera_rms_px=cross_rows[-1]["rms"],
                                             included_count=len(metadata["included"]),
                                             excluded_count=len(metadata["excluded"]), baseline=baseline,
                                             length_unit=unit, rectification_axis=rectification.axis)]),
        ("per_view_errors", per_view), ("pnp_relative_poses", pnp_rows),
        ("epipolar_errors", epipolar_rows), ("cross_camera_reprojection", cross_rows),
    ):
        records = [{key: json.dumps(value.tolist()) if isinstance(value, np.ndarray) else value
                    for key, value in row.items()} for row in rows]
        pd.DataFrame(records).to_csv(paths["metrics"] / f"{name}.csv", index=False)


def save_synthetic_rig_outputs(result, figures, project_root=PROJECT_ROOT):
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
            truth = relative_transform(result["truth"][edge.destination], result["truth"][edge.source])
            graph_records[condition]["edges"].append(dict(
                **asdict(edge), direction=f"T_{edge.destination}_from_{edge.source}", R=edge.T[:3, :3],
                t=edge.T[:3, 3], capture_count=edge.observation_count, T_ground_truth=truth,
                ground_truth_error=compare_transforms(edge.T, truth).metrics()))
    calibration = dict(reference_camera=0, convention=RIG_CONVENTION, T_camera_from_rig_ground_truth=result["truth"],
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


def save_mathworks_rig_outputs(calibration, metadata, tables, license_text, figures, project_root=PROJECT_ROOT):
    """Keep real-data artifacts separate from both the synthetic run and Stage 05."""
    paths = {kind: Path(project_root) / "outputs" / kind / "stage06" / "mathworks_charuco"
             for kind in ("calibration", "metrics", "figures")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    for name, payload in (("rig_calibration", calibration), ("metadata", metadata)):
        (paths["calibration"] / f"{name}.json").write_text(
            json.dumps(payload, default=np.ndarray.tolist, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (paths["calibration"] / "LICENSE").write_text(license_text, encoding="utf-8")
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(paths["metrics"] / f"{name}.csv", index=False)
    for name, figure in figures.items():
        figure.savefig(paths["figures"] / f"{name}.png", dpi=140)
    return paths
