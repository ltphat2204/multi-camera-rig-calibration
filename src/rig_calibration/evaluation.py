"""Aggregate held-out stereo metrics without fitting to the destination view."""

from dataclasses import replace
from itertools import product

import cv2
import numpy as np

from .camera_model import camera_center, project_points_opencv, transform_points
from .distortion import undistort_points
from .rig import compose_transforms, validate_transform
from .stereo import (cross_camera_reprojection, epipolar_distances, epipolar_errors,
                     error_summary, estimate_board_pose, homogeneous_transform,
                     rectification_errors, rectified_pair_points, rotation_distance_deg)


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


def reprojection_residuals(observed, predicted):
    """Return observed minus predicted as finite (N, 2) pixel vectors."""
    observed, predicted = (np.asarray(a, dtype=float) for a in (observed, predicted))
    if (observed.ndim != 2 or observed.shape[1] != 2 or observed.shape != predicted.shape
            or not np.isfinite(observed).all() or not np.isfinite(predicted).all()):
        raise ValueError("expected matching finite (N, 2) pixel arrays")
    return observed - predicted


def failure_case(context, reason, available, accepted=0, *, corner_ids=(), failed_image=True):
    """Record one rejection in its protocol; counts are not pooled across methods."""
    return dict(context, reason=reason, available=int(available), accepted=int(accepted),
                rejected=int(available - accepted), corner_ids=list(map(int, corner_ids)),
                failed_image=failed_image)


def partition_corners(ids, objects):
    """Alternate columns, offset by row, on a planar board; masks follow input order."""
    ids, xyz = np.asarray(ids), np.asarray(objects, dtype=float)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)
            or xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all() or not len(ids)):
        raise ValueError("expected unique integer corner IDs and finite board points")
    col = np.unique(xyz[:, 0], return_inverse=True)[1]
    row = np.unique(xyz[:, 1], return_inverse=True)[1]
    pose = (col + row) % 2 == 0
    return pose, ~pose


def _view_arrays(view, ids):
    ids, xyz, pixels = (np.asarray(a) for a in (ids, view.object_points, view.image_points))
    n = ids.size
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any() or len(set(ids)) != n
            or xyz.shape != (n, 3) or pixels.shape not in ((n, 2), (n, 1, 2))):
        raise ValueError("invalid or duplicate corner IDs, or mismatched points")
    return ids, xyz.astype(float), pixels.reshape(n, 2).astype(float)


def _view_context(view, dataset, split, method):
    w, h = view.image_size
    return dict(dataset=dataset, split=split, method=method, camera_id=int(view.camera_id),
                capture_id=str(view.capture_id), width=int(w), height=int(h), unit="px")


def _valid_observations(xyz, xy, size):
    return (np.isfinite(xyz).all(axis=1) & np.isfinite(xy).all(axis=1)
            & ((xy >= 0) & (xy < size)).all(axis=1))


def _pose(view, xyz, xy, K, D):
    if len(xyz) < 6:
        raise ValueError("insufficient points for pose estimation (need six)")
    if (np.linalg.matrix_rank(xyz - xyz[0]) < 2 or
            np.linalg.matrix_rank(xy - xy[0]) < 2 or len(np.unique(xy, axis=0)) != len(xy)):
        raise ValueError("degenerate pose estimation points")
    pose = estimate_board_pose(replace(view, object_points=xyz, image_points=xy),
                               K, D, max_rms_px=None)
    if not pose.valid:
        raise ValueError(pose.reason)
    return pose


def _project_rows(context, ids, xyz, observed, K, D, R, t):
    failures = []
    visible = transform_points(xyz, R, t)[:, 2] > 0 if len(xyz) else np.zeros(0, bool)
    if not visible.all():
        failures.append(failure_case(context, "point behind camera", len(ids), sum(visible),
                                     corner_ids=ids[~visible], failed_image=not visible.any()))
    ids, xyz, observed = ids[visible], xyz[visible], observed[visible]
    if not len(ids):
        return [], failures
    try:
        predicted = project_points_opencv(xyz, K, R, t, D)
        residuals = reprojection_residuals(observed, predicted)
    except (ValueError, cv2.error) as exc:
        return [], failures + [failure_case(context, f"projection failed: {exc}", len(ids), corner_ids=ids)]
    return [dict(context, corner_id=int(i), observed_x=q[0], observed_y=q[1],
                 predicted_x=p[0], predicted_y=p[1], residual_x=e[0], residual_y=e[1],
                 residual_px=float(np.linalg.norm(e)))
            for i, q, p, e in zip(ids, observed, predicted, residuals, strict=True)], failures


def evaluate_view(view, ids, K, D, *, dataset, split, method, pose=None, disjoint=False):
    """Score a saved (R,t) pose or solve a board-only pose with fixed K,D."""
    context = _view_context(view, dataset, split, method)
    failures = []
    try:
        ids, xyz, xy = _view_arrays(view, ids)
        valid = _valid_observations(xyz, xy, view.image_size)
        if not valid.all():
            failures.append(failure_case(context, "invalid observed corner", len(ids), sum(valid),
                                         corner_ids=ids[~valid], failed_image=not valid.any()))
        if not valid.any():
            return [], failures or [failure_case(context, "no observations", 0)]
        if disjoint:
            # Invalid pixels must not change the board partition of other corners.
            known = np.isfinite(xyz).all(axis=1)
            use, score = (mask[valid[known]] for mask in partition_corners(ids[known], xyz[known]))
        else:
            use = score = np.ones(sum(valid), bool)
        ids, xyz, xy = ids[valid], xyz[valid], xy[valid]
        if pose is not None and disjoint:
            raise ValueError("disjoint validation requires a fresh pose using only the pose subset")
        context.update(pose_count=int(sum(use)), evaluation_count=int(sum(score)),
                       pose_corner_ids=tuple(map(int, ids[use])))
        if not score.any():
            raise ValueError("no evaluation corners")
        if pose is None:
            fitted = _pose(view, xyz[use], xy[use], K, D)
            pose = fitted.R, fitted.t
            context.update(pose_rms_px=fitted.rms_px)
    except ValueError as exc:
        return [], failures + [failure_case(context, str(exc), np.size(ids))]
    rows, rejected = _project_rows(context, ids[score], xyz[score], xy[score], K, D, *pose)
    return rows, failures + rejected


def evaluate_direction(source, source_ids, target, target_ids, source_model, target_model,
                       T_target_from_source, *, dataset, split):
    """Predict target pixels using only the source pose and fixed rig geometry."""
    context = _view_context(target, dataset, split, "cross_camera")
    src, dst = int(source.camera_id), int(target.camera_id)
    context.update(source_camera_id=src, camera_pair="-".join(map(str, sorted((src, dst)))),
                   direction=f"{src}->{dst}")
    source_context = dict(context, camera_id=src, width=int(source.image_size[0]),
                          height=int(source.image_size[1]))
    if source.capture_id != target.capture_id or src == dst:
        return [], [failure_case(context, "mismatched capture or camera IDs", len(target_ids))]
    failures = []
    views = []
    for view, ids, ctx in ((source, source_ids, source_context), (target, target_ids, context)):
        try:
            ids, xyz, xy = _view_arrays(view, ids)
        except ValueError as exc:
            return [], failures + [failure_case(ctx, str(exc), len(ids))]
        valid = _valid_observations(xyz, xy, view.image_size)
        if not valid.all():
            failures.append(failure_case(ctx, "invalid observed corner", len(ids), sum(valid),
                                         corner_ids=ids[~valid], failed_image=not valid.any()))
        views.append((ids[valid], xyz[valid], xy[valid]))
    (sid, sxyz, sxy), (tid, txyz, txy) = views
    lookup = dict(zip(sid, sxyz, strict=True))
    matched = np.array([i in lookup and np.allclose(lookup[i], p, rtol=1e-6, atol=1e-10)
                        for i, p in zip(tid, txyz, strict=True)], dtype=bool)
    if not matched.all() or not len(tid):
        failures.append(failure_case(context, "unmatched target ID or board coordinate", len(tid), sum(matched),
                                     corner_ids=tid[~matched], failed_image=not matched.any()))
    if not matched.any():
        return [], failures
    try:
        pose = _pose(source, sxyz, sxy, *source_model)
    except ValueError as exc:
        return [], failures + [failure_case(source_context, str(exc), len(sid), corner_ids=sid),
                               failure_case(context, "source pose unavailable", sum(matched),
                                            corner_ids=tid[matched])]
    T = compose_transforms(T_target_from_source, homogeneous_transform(pose.R, pose.t))
    context.update(pose_count=len(sid), evaluation_count=int(sum(matched)),
                   pose_corner_ids=tuple(map(int, sid)), pose_rms_px=pose.rms_px)
    rows, rejected = _project_rows(context, tid[matched], txyz[matched], txy[matched],
                                   *target_model, T[:3, :3], T[:3, 3])
    return rows, failures + rejected


def _inside_roi(xy, roi):
    x, y, w, h = roi
    return ((xy >= (x, y)) & (xy < (x + w, y + h))).all(axis=1)


def evaluate_pair_geometry(pair, stereo, rectification=None, *, dataset):
    """Score a certified, canonically ordered pair; never recompute rectification."""
    context = _view_context(pair.right, dataset, pair.split, "epipolar")
    context.update(source_camera_id=int(pair.left.camera_id),
                   camera_pair=f"{pair.left.camera_id}-{pair.right.camera_id}")
    ids = np.asarray(pair.corner_ids_left)
    if not np.array_equal(ids, pair.corner_ids_right):
        return [], [], [failure_case(context, "pair corner IDs disagree", len(ids))]
    epipolar, rectified, failures = [], [], []
    try:
        x0 = undistort_points(pair.left.image_points, stereo.K0, stereo.D0, coordinates="pixel")
        x1 = undistort_points(pair.right.image_points, stereo.K1, stereo.D1, coordinates="pixel")
        sampson = epipolar_distances(x0, x1, stereo.F, allow_degenerate=True)
        valid = np.isfinite(sampson) & np.isfinite(sampson**2)
        if not valid.all():
            failures.append(dict(failure_case(context, "invalid Sampson denominator or distance", len(ids),
                                 sum(valid), corner_ids=ids[~valid], failed_image=not valid.any()),
                                 invalid_sampson=int(sum(~valid))))
        epipolar = [dict(context, corner_id=int(i), metric="sampson_px", value=float(d),
                         sampson_squared_px2=float(d*d)) for i, d in zip(ids[valid], sampson[valid], strict=True)]
    except (ValueError, cv2.error) as exc:
        failures.append(failure_case(context, f"epipolar: {exc}", len(ids), corner_ids=ids))
    if rectification is None:
        return epipolar, rectified, failures
    context = dict(context, method="rectification", rectified_width=rectification.output_size[0],
                   rectified_height=rectification.output_size[1], axis=rectification.axis,
                   roi0=rectification.ROI0, roi1=rectification.ROI1)
    try:
        p0, p1 = rectified_pair_points(pair, stereo, rectification)
        if rectification.axis != "horizontal":
            raise ValueError("vertical disparity is not vertical alignment error for this pair")
        in0, in1 = _inside_roi(p0, rectification.ROI0), _inside_roi(p1, rectification.ROI1)
        for points_in_roi, view in ((in0, pair.left), (in1, pair.right)):
            if not points_in_roi.all():
                failures.append(dict(failure_case(dict(context, camera_id=int(view.camera_id)),
                                     "outside valid rectification ROI (retained in all-point metrics)",
                                     len(ids), len(ids), corner_ids=ids[~points_in_roi], failed_image=False),
                                     flagged=int(sum(~points_in_roi))))
        rectified = [dict(context, corner_id=int(i), metric="vertical_residual", value=float(a-b),
                          y0_rect=a, y1_rect=b, in_roi0=bool(r0), in_roi1=bool(r1), in_both_rois=bool(r0 and r1))
                     for i, a, b, r0, r1 in zip(ids, p0[:, 1], p1[:, 1], in0, in1, strict=True)]
    except (ValueError, cv2.error) as exc:
        failures.append(failure_case(context, f"rectification: {exc}", len(ids), corner_ids=ids))
    return epipolar, rectified, failures


def synthetic_pose_errors(estimate, truth):
    """Compare T_camera_from_rig (or same-direction relative poses) in one frame/unit."""
    estimate, truth = map(validate_transform, (estimate, truth))
    R, t = estimate[:3, :3], estimate[:3, 3]
    R0, t0 = truth[:3, :3], truth[:3, 3]
    return dict(rotation_deg=rotation_distance_deg(R, R0), translation_error=float(np.linalg.norm(t-t0)),
                camera_center_error=float(np.linalg.norm(camera_center(R, t)-camera_center(R0, t0))))


def _group(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    return groups


def _summary(values):
    stats = error_summary(values)
    return dict(n=stats.pop("count"), **stats)


def summarize_reprojection(rows, failures=(), *, grid=(6, 4)):
    """Pool per point, not per image. Include empty cells and failure-only images."""
    cols, height = grid
    if any(type(v) is not int or v <= 0 for v in grid):
        raise ValueError("grid must have positive integer dimensions")
    keys = ("dataset", "split", "method", "camera_id", "camera_pair", "direction", "width", "height")
    images, cameras, regions = [], [], []
    for extra, out in ((("capture_id",), images), ((), cameras)):
        fields = keys + extra
        points, rejected = _group(rows, fields), _group(failures, fields)
        for key in dict.fromkeys((*points, *rejected)):
            group, failed = points.get(key, []), rejected.get(key, [])
            counts = dict(evaluated_images=len({r["capture_id"] for r in group}),
                          failed_images=len({r["capture_id"] for r in failed if r["failed_image"]}),
                          rejected_observations=sum(r["rejected"] for r in failed),
                          valid_correspondences=len(group))
            row = dict(zip(fields, key, strict=True), unit="px", **counts,
                       **_summary([r["residual_px"] for r in group]))
            if extra and group:
                row.update({k: group[0].get(k) for k in ("pose_count", "evaluation_count", "pose_rms_px")})
            out.append(row)
            if extra or not group:
                continue
            bins = {}
            for r in group:
                x, y = int(r["observed_x"] * cols / r["width"]), int(r["observed_y"] * height / r["height"])
                bins.setdefault((x, y), []).append(r["residual_px"])
            for x, y in product(range(cols), range(height)):
                regions.append(dict(zip(fields, key, strict=True), unit="px", grid_x=x, grid_y=y,
                                    grid_cols=cols, grid_rows=height, **_summary(bins.get((x, y), []))))
    return cameras, images, regions


def summarize_pair_geometry(rows, failures=()):
    """Per-capture and split-pooled geometry statistics, including invalid counts."""
    keys = ("dataset", "split", "method", "camera_pair", "width", "height")
    result = []
    for extra in (("capture_id",), ()):
        fields = keys + extra
        groups, rejected = _group(rows, fields), _group(failures, fields)
        for key in dict.fromkeys((*groups, *rejected)):
            group = groups.get(key, [])
            bad = rejected.get(key, [])
            values = np.array([r["value"] for r in group])
            context = dict(zip(fields, key, strict=True), unit="px", rejected_observations=sum(r["rejected"] for r in bad),
                           evaluated_images=len({r["capture_id"] for r in group}),
                           failed_images=len({r["capture_id"] for r in bad if r["failed_image"]}),
                           valid_correspondences=len(group))
            stats = dict(context, **_summary(np.abs(values)))
            if context["method"] == "epipolar":
                stats.update(invalid=sum(r.get("invalid_sampson", 0) for r in bad))
                stats.update({f"sampson_squared_{k}_px2": v for k, v in
                              _summary([r["sampson_squared_px2"] for r in group]).items() if k != "n"})
            else:
                for field in ("mean", "median", "p95"):
                    stats[f"absolute_{field}"] = stats.pop(field)
                stats.update(signed_mean=float(values.mean()) if len(values) else None,
                             outside_roi=sum(not r["in_both_rois"] for r in group))
            result.append(stats)
    return result
