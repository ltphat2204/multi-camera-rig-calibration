"""Aggregate held-out stereo metrics without fitting to the destination view."""

import numpy as np

from .stereo import (cross_camera_reprojection, epipolar_errors, error_summary,
                     rectification_errors, rectified_pair_points)


def _metric_rows(capture_id, split, groups, metrics):
    return [dict(capture_id=capture_id, split=split, metric=name, unit=unit, **error_summary(values))
            for (name, unit), values in zip(groups, metrics, strict=True)]


def evaluate_epipolar_rectification(pairs, stereo, rectification):
    groups = (("E_sampson", "normalized"), ("F_sampson", "px"),
              ("rectified_vertical" if rectification.axis == "horizontal" else "rectified_horizontal", "px"))
    rows, pooled = [], {}
    for pair in pairs:
        rectified = rectified_pair_points(pair, stereo, rectification)
        metrics = (*epipolar_errors(pair, stereo), rectification_errors(*rectified, rectification.axis))
        rows.extend(_metric_rows(pair.capture_id, pair.split, groups, metrics))
        pooled.setdefault(pair.split, []).append(metrics)
    for split, records in pooled.items():
        rows.extend(_metric_rows("aggregate", split, groups, tuple(map(np.concatenate, zip(*records)))))
    return rows


def evaluate_cross_camera(pairs, stereo, **pnp_options):
    rows, results, errors = [], {}, []
    for pair in pairs:
        result = cross_camera_reprojection(pair, stereo, **pnp_options)
        results[pair.capture_id] = result
        error = [] if result.residuals is None else np.linalg.norm(result.residuals, axis=1)
        errors.extend(error)
        rows.append(dict(capture_id=pair.capture_id, split=pair.split,
                         status="valid" if result.reason is None else "rejected",
                         reason=result.reason, left_pose_rms_px=result.left_pose.rms_px, **error_summary(error)))
    rows.append(dict(capture_id="aggregate", split=None, status="summary", reason=None,
                     left_pose_rms_px=None, **error_summary(errors)))
    return rows, results
