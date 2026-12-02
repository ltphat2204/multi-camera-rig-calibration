"""Stateless calibration overlays and experiment figures."""
from collections.abc import Iterable
from typing import TYPE_CHECKING

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .board_detection import Detection, Pattern, Points, StereoObservation
from .rig import invert_transform

if TYPE_CHECKING:
    from .intrinsic import IntrinsicCalibration, PoseEvaluation

Image = NDArray[np.uint8]


def draw_checkerboard_corners(image: Image, detection: Detection, pattern: Pattern) -> Image:
    """Return a BGR copy with OpenCV's grid overlay in original pixel coordinates."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    if detection.found:
        cv2.drawChessboardCorners(canvas, pattern, detection.points, True)
    return canvas


def draw_corner_indices(image: Image, detection: Detection, pattern: Pattern) -> Image:
    """Return a BGR overlay with zero-based point indices."""
    canvas = draw_checkerboard_corners(image, detection, pattern)
    if detection.found:
        for index, point in enumerate(detection.points.reshape(-1, 2)):
            x, y = np.rint(point).astype(int)
            for color, thickness in (((0, 0, 0), 2), ((255, 255, 255), 1)):
                cv2.putText(canvas, str(index), (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                            0.33, color, thickness, cv2.LINE_AA)
    return canvas


def compare_detections(image: Image, classic: Detection, sb: Detection, pattern: Pattern) -> Figure:
    """Display both methods on the same image, with indices or a failure label."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, detection in zip(axes, (classic, sb)):
        ax.imshow(cv2.cvtColor(draw_corner_indices(image, detection, pattern), cv2.COLOR_BGR2RGB))
        status = detection.failure_reason or detection.orientation_failure
        ax.set_title(f"{detection.method} ({status})" if status else detection.method)
        ax.axis("off")
    return fig


def plot_corner_coverage(point_sets: Iterable[Points], image_size: tuple[int, int]) -> Figure:
    """Overlay corner locations from multiple views on one original-size pixel grid."""
    width, height = image_size
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for points in point_sets:
        xy = points.reshape(-1, 2)
        ax.scatter(*xy.T, s=5, alpha=0.45)
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal",
           xlabel="x (px)", ylabel="y (px)")
    return fig


def show_stereo_correspondences(left_image: Image, right_image: Image,
                                pair: StereoObservation) -> Figure:
    """Display a validated pair with the same index on each physical corner."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, image, observation in zip(axes, (left_image, right_image), (pair.left, pair.right)):
        overlay = draw_corner_indices(image, observation.detection, observation.pattern)
        ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Capture {pair.capture_id} · Camera {observation.camera_id}")
        ax.axis("off")
    return fig


def plot_reprojection_overlay(image: Image, observed: Points, residuals: Points) -> Figure:
    """Plot observed pixels and projections reconstructed from observed minus residual."""
    xy = observed.reshape(-1, 2)
    projected = xy - residuals.reshape(-1, 2)
    fig, ax = plt.subplots(layout="constrained")
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.scatter(*xy.T, s=22, facecolors="none", edgecolors="cyan", label="Observed")
    ax.scatter(*projected.T, s=9, marker="+", color="yellow", label="Projected")
    ax.set(xlabel="x (px)", ylabel="y (px)")
    ax.legend()
    return fig


def plot_per_view_rms(results: dict[str, "PoseEvaluation"]) -> Figure:
    """Compare capture-level RMS across named groups such as fit and validation."""
    fig, ax = plt.subplots(layout="constrained")
    for label, result in results.items():
        ax.bar(result.capture_ids, result.errors.per_view_rms, label=label)
    ax.set(xlabel="Capture ID", ylabel="Reprojection RMS (px)")
    ax.legend()
    return fig


def plot_reprojection_vectors(
    observed: Points, residuals: Points, image_size: tuple[int, int], *, magnification: float = 20,
    observed_to_predicted: bool = False,
) -> Figure:
    """Draw residual vectors with display-only magnification."""
    delta = residuals.reshape(-1, 2)
    xy = observed.reshape(-1, 2)
    origin, arrows, direction = ((xy, -delta, "Observed-to-predicted") if observed_to_predicted
                                 else (xy - delta, delta, "Projected-to-observed"))
    width, height = image_size
    fig, ax = plt.subplots(layout="constrained")
    ax.quiver(*origin.T, *(magnification * arrows).T, angles="xy", scale_units="xy", scale=1)
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal", xlabel="x (px)", ylabel="y (px)",
           title=f"{direction} vectors ({magnification:g}×)")
    return fig


def plot_checkerboard_poses(result: "IntrinsicCalibration") -> Figure:
    """Show checkerboard inner-corner outlines in the camera coordinate system."""
    board = result.board
    x, y = (board.columns - 1) * board.square_size, (board.rows - 1) * board.square_size
    outline = np.array([[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, 0, 0]])
    fig = plt.figure(layout="constrained")
    ax = fig.add_subplot(projection="3d")
    for capture, rvec, tvec in zip(result.capture_ids, result.rvecs, result.tvecs, strict=True):
        camera_points = outline @ cv2.Rodrigues(rvec)[0].T + tvec
        ax.plot(*camera_points.T, label=capture)
    ax.set(xlabel=f"X right ({board.length_unit})", ylabel=f"Y down ({board.length_unit})",
           zlabel=f"Z forward ({board.length_unit})", aspect="equal")
    ax.legend(title="Capture", fontsize="small")
    return fig


def plot_intrinsic_stability(results: dict[str, "IntrinsicCalibration"]) -> Figure:
    """Show focal lengths, principal point coordinates, and all five distortion coefficients."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for label, result in results.items():
        for ax, values, names in zip(
            axes, ((result.K[0, 0], result.K[1, 1]), (result.K[0, 2], result.K[1, 2]), result.D),
            (("fx", "fy"), ("cx", "cy"), result.distortion_order), strict=True,
        ):
            for value, name in zip(values, names, strict=True):
                ax.scatter(label, value, label=name if label == next(iter(results)) else None,
                           color=f"C{names.index(name)}")
    for ax, title in zip(axes, ("Focal length (px)", "Principal point (px)", "Distortion")):
        ax.set_ylabel(title)
        ax.legend(ncols=5)
    axes[-1].tick_params(axis="x", labelrotation=25)
    return fig


def plot_undistortion_comparison(image: Image, corrections, *, points=None, pattern=None) -> Figure:
    """Show original BGR image and corrected images with ROI, invalid pixels and corner grids.

    Each correction is (image, maps, corrected pixel points, invalid pixel mask).
    """
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 1 + len(corrections), figsize=(16, 4), layout="constrained")
    panels = [(image, "Original", points, None, None)]
    for corrected, maps, xy, invalid in corrections:
        label = f"Alpha {maps.alpha:g}" if maps is not None else "Direct correction"
        panels.append((corrected, label, xy, maps, invalid))
    for ax, (frame, label, xy, maps, invalid) in zip(axes, panels, strict=True):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if invalid is not None:
            overlay = np.zeros((*invalid.shape, 4))
            overlay[invalid] = (1, 0.24, 0.24, 0.65)
            ax.imshow(overlay)
        if maps is not None:
            x, y, width, height = maps.roi
            dx, dy = maps.crop_offset
            ax.add_patch(Rectangle((x - dx - 0.5, y - dy - 0.5), width, height,
                                   fill=False, edgecolor="yellow", linewidth=1.3))
        if xy is not None:
            grid = np.asarray(xy).reshape(-1, 2)
            ax.scatter(*grid.T, s=5, color="cyan")
            if pattern is not None:
                columns, rows = pattern
                grid = grid.reshape(rows, columns, 2)
                for line in (*grid, *grid.transpose(1, 0, 2)):
                    ax.plot(*line[[0, -1]].T, color="cyan", linewidth=0.55)
        ax.set_title(label)
        ax.set_axis_off()
    return fig


def plot_distortion_displacement(K, D, image_size: tuple[int, int]) -> Figure:
    """Show raw-to-undistorted pixel displacement at fixed K, in pixel units."""
    from .distortion import undistort_points

    width, height = image_size
    x, y = np.meshgrid(np.linspace(0, width - 1, 19), np.linspace(0, height - 1, 15))
    raw = np.column_stack((x.ravel(), y.ravel()))
    delta = undistort_points(raw, K, D, coordinates="pixel") - raw
    fig, ax = plt.subplots(layout="constrained")
    vectors = ax.quiver(*raw.T, *delta.T, np.linalg.norm(delta, axis=1),
                        angles="xy", scale_units="xy", scale=1)
    fig.colorbar(vectors, ax=ax, label="Displacement (px)")
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal",
           xlabel="x (px)", ylabel="y (px)", title="Optical correction at fixed K")
    return fig


def plot_residuals_by_radius(series: dict, bins: np.ndarray) -> Figure:
    """Plot (dimensionless radius, pixel magnitude) samples and residual distributions."""
    fig, (spatial, distribution) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    maximum = max(np.max(magnitude) for _, magnitude in series.values())
    error_bins = np.linspace(0, max(maximum, 0.001), 20)
    for index, (label, (radius, magnitude)) in enumerate(series.items()):
        spatial.scatter(radius, magnitude, s=9, alpha=0.35, color=f"C{index}")
        distribution.hist(magnitude, bins=error_bins, histtype="step", label=label)
    for edge in bins[1:-1]:
        spatial.axvline(edge, color="0.75", linewidth=0.8)
    spatial.set(xlabel="Undistorted normalized radius", ylabel="Residual magnitude (px)")
    distribution.set(xlabel="Residual magnitude (px)", ylabel="Points")
    distribution.legend()
    return fig


def plot_calibration_model_comparison(fits: dict, validations: dict) -> Figure:
    """Compare point-weighted fit and validation RMS in original image pixels."""
    fig, ax = plt.subplots(layout="constrained")
    positions = np.arange(len(fits))
    ax.bar(positions - 0.18, [result.errors.rms for result in fits.values()], 0.36, label="Fit")
    ax.bar(positions + 0.18, [validations[model].errors.rms for model in fits], 0.36,
           label="Validation")
    ax.set(xticks=positions, xticklabels=list(fits), ylabel="Reprojection RMS (px)")
    ax.legend()
    return fig


def plot_stereo_geometry(K0, K1, image_size: tuple[int, int], R10, t10, unit: str) -> Figure:
    """Draw both camera frames in camera 0 coordinates, using X1 = R10 @ X0 + t10."""
    width, height = image_size
    R01 = np.asarray(R10).T
    center0 = np.zeros(3)
    center1 = -R01 @ np.asarray(t10).reshape(3)
    baseline = np.linalg.norm(center1)
    depth = 0.3 * baseline if baseline > 0 else 1.0
    pixels = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1],
                       [0, height - 1, 1]])
    fig = plt.figure(layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot(*np.stack((center0, center1)).T, "k--", label=f"Baseline: {baseline:.3g} {unit}")
    for index, (K, center, rotation) in enumerate(((K0, center0, np.eye(3)),
                                                    (K1, center1, R01))):
        rays = np.linalg.solve(K, pixels.T).T
        corners = (depth * rays / rays[:, 2:]) @ rotation.T + center
        color = f"C{index}"
        ax.plot(*corners[[0, 1, 2, 3, 0]].T, color=color, label=f"Camera {index}")
        for corner in corners:
            ax.plot(*np.stack((center, corner)).T, color=color, alpha=0.6)
        for vector, name, axis_color in zip(rotation.T, "xyz", ("tab:red", "tab:green", "tab:blue")):
            tip = center + 0.6 * depth * vector
            ax.plot(*np.stack((center, tip)).T, color=axis_color, linewidth=2)
            ax.text(*tip, f"{name}{index}", color=axis_color)
    ax.set(xlabel=f"X right ({unit})", ylabel=f"Y down ({unit})", zlabel=f"Z forward ({unit})",
           aspect="equal", title="Stereo geometry in camera 0 coordinates")
    ax.legend()
    return fig


def plot_relative_pose_stability(rows: Iterable[dict], unit: str) -> Figure:
    """Compare valid per-capture poses with robust centers and the stereo fit."""
    rows = list(rows)
    positions = np.arange(len(rows))
    valid = np.array([bool(row["valid"]) for row in rows], dtype=bool)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    metrics = (
        ("Rotation difference (deg)", "rotation_from_medoid_deg", "Medoid", "rotation_from_stereo_deg"),
        (f"Translation difference ({unit})", "translation_from_median", "Median", "translation_from_stereo"),
    )
    valid_rows = [row for row, ok in zip(rows, valid) if ok]
    valid_positions = positions[valid]
    for ax, (ylabel, reference, label, stereo_field) in zip(axes, metrics):
        for index, (field, name) in enumerate(((reference, label), (stereo_field, "Stereo fit"))):
            values = np.asarray([row.get(field) for row in valid_rows], dtype=float)
            finite = np.isfinite(values)
            if finite.any():
                ax.scatter(valid_positions[finite], values[finite], color=f"C{index}", label=name)
        if (~valid).any():
            ax.scatter(positions[~valid], np.full((~valid).sum(), 0.05), marker="x", color="0.45",
                       transform=ax.get_xaxis_transform(), label="Invalid pose")
        ax.set_ylabel(ylabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    axes[-1].set(xlabel="Capture ID", xticks=positions,
                 xticklabels=[row["capture_id"] for row in rows])
    axes[-1].tick_params(axis="x", labelrotation=25)
    return fig


def _finite_point_pairs(points):
    xy0, xy1 = (np.asarray(xy, dtype=float).reshape(-1, 2) for xy in points)
    if xy0.shape != xy1.shape:
        raise ValueError("Point arrays must contain the same number of correspondences")
    finite = np.isfinite(xy0).all(axis=1) & np.isfinite(xy1).all(axis=1)
    return xy0[finite], xy1[finite]


def _clip_epiline(line, width: int, height: int):
    """Intersect ax + by + c = 0 with the image rectangle without assuming a slope."""
    if not np.isfinite(line).all():
        return None
    a, b, c = map(float, line)
    xmax, ymax = width - 1, height - 1
    candidates = []
    if b != 0:
        candidates.extend((x, -(a * x + c) / b) for x in (0, xmax))
    if a != 0:
        candidates.extend((-(b * y + c) / a, y) for y in (0, ymax))
    hits = [(x, y) for x, y in candidates
            if -1e-8 <= x <= xmax + 1e-8 and -1e-8 <= y <= ymax + 1e-8]
    if len(hits) >= 2:
        # Sort along the line's dominant direction so duplicates at corners are harmless.
        hits.sort(key=lambda xy: xy[int(abs(a) >= abs(b))])
        if hits[0] != hits[-1]:
            return np.clip([hits[0], hits[-1]], (0, 0), (xmax, ymax))
    return None


def plot_epipolar_geometry(images: tuple[Image, Image], points, F) -> Figure:
    """Overlay matched ideal pixels and their clipped epilines for x1.T @ F @ x0 = 0."""
    from matplotlib.collections import LineCollection

    xy0, xy1 = _finite_point_pairs(points)
    p0, p1 = (np.column_stack((xy, np.ones(len(xy)))) for xy in (xy0, xy1))
    F = np.asarray(F)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    colors = plt.get_cmap("tab20")(np.arange(len(xy0)) % 20)
    epilines = (p1 @ F, p0 @ F.T)
    for index, (ax, image, xy, lines) in enumerate(zip(axes, images, (xy0, xy1), epilines, strict=True)):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        height, width = image.shape[:2]
        segments, line_colors = [], []
        for line, color in zip(lines, colors):
            segment = _clip_epiline(line, width, height)
            if segment is not None:
                segments.append(segment)
                line_colors.append(color)
        if segments:
            ax.add_collection(LineCollection(segments, colors=line_colors, linewidths=0.85, alpha=0.7),
                              autolim=False)
        ax.scatter(*xy.T, s=15, color=colors, edgecolors="black", linewidths=0.35)
        ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5), title=f"Camera {index} · Ideal pixels")
        ax.set_axis_off()
    return fig


def _orthogonal_dimension(axis: str) -> int:
    if axis not in ("horizontal", "vertical"):
        raise ValueError("axis must be 'horizontal' or 'vertical'")
    return 1 if axis == "horizontal" else 0


def plot_rectification_comparison(images: tuple[Image, Image], rectified: tuple[Image, Image],
                                  axis: str) -> Figure:
    """Show before/after stereo pairs with shared row or column guides within each pair."""
    orthogonal = _orthogonal_dimension(axis)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    pairs = axes if axis == "horizontal" else axes.T
    for panels, pair, label in zip(pairs, (images, rectified), ("Before", "Rectified")):
        size = min(image.shape[1 - orthogonal] for image in pair)
        guides = (size - 1) * np.arange(1, 8) / 8
        for index, (ax, image) in enumerate(zip(panels, pair, strict=True)):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw_guide = ax.axhline if orthogonal else ax.axvline
            for guide_index, guide in enumerate(guides):
                draw_guide(guide, color=f"C{guide_index}", linewidth=1, alpha=0.85)
            ax.set_title(f"{label} · Camera {index}")
            ax.set_axis_off()
    return fig


def plot_rectified_correspondences(rectified: tuple[Image, Image], points, axis: str) -> Figure:
    """Connect matched rectified pixels and histogram signed camera 1 minus camera 0 residuals."""
    from matplotlib.collections import LineCollection

    orthogonal = _orthogonal_dimension(axis)
    xy0, xy1 = _finite_point_pairs(points)
    residuals = xy1[:, orthogonal] - xy0[:, orthogonal]
    height0, width0 = rectified[0].shape[:2]
    offset = (width0, 0) if axis == "horizontal" else (0, height0)
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(12, 5), width_ratios=(2, 1), layout="constrained")
    for image, (dx, dy) in zip(rectified, ((0, 0), offset), strict=True):
        height, width = image.shape[:2]
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                  extent=(dx - 0.5, dx + width - 0.5, dy + height - 0.5, dy - 0.5))
    height1, width1 = rectified[1].shape[:2]
    shifted = xy1 + offset
    if len(xy0):
        ax.add_collection(LineCollection(np.stack((xy0, shifted), axis=1), colors="cyan",
                                         linewidths=0.65, alpha=0.55), autolim=False)
        ax.scatter(*xy0.T, s=10, color="cyan")
        ax.scatter(*shifted.T, s=10, color="yellow")
    ax.set(xlim=(-0.5, max(width0, offset[0] + width1) - 0.5),
           ylim=(max(height0, offset[1] + height1) - 0.5, -0.5),
           title="Rectified matches · Camera 0 (cyan), Camera 1 (yellow)")
    ax.set_axis_off()
    if len(residuals):
        hist.hist(residuals, bins="auto", color="C0", alpha=0.8)
    else:
        hist.text(0.5, 0.5, "No finite correspondences", ha="center", transform=hist.transAxes)
    hist.axvline(0, color="0.3", linestyle="--", linewidth=1)
    component = "y" if orthogonal else "x"
    hist.set(xlabel=f"{component}₁ − {component}₀ (px)", ylabel="Points", title="Orthogonal residuals")
    return fig


def plot_rig_poses(pose_sets, intrinsics, image_size, unit, *, depth=0.05) -> Figure:
    """Plot named sets of T_camera_from_rig, using their inverses for drawing."""
    width, height = image_size
    pixels = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1],
                       [0, height - 1, 1]])
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    for series, (label, poses) in enumerate(pose_sets.items()):
        style = ("-", "--", ":", "-.")[series % 4]
        ax.plot([], [], [], style, color="0.25", label=label)
        for camera, T in sorted(poses.items()):
            pose = invert_transform(T)
            center, rotation = pose[:3, 3], pose[:3, :3]
            color = f"C{camera % 10}"
            rays = np.linalg.solve(intrinsics[camera], pixels.T).T
            corners = (depth * rays / rays[:, 2:]) @ rotation.T + center
            ax.scatter(*center, color=color, marker=("o", "x", "+", "s")[series % 4])
            ax.plot(*corners[[0, 1, 2, 3, 0]].T, style, color=color)
            for corner in corners:
                ax.plot(*np.stack((center, corner)).T, style, color=color, alpha=0.7)
            for vector, axis_color in zip(rotation.T, ("tab:red", "tab:green", "tab:blue")):
                ax.plot(*np.stack((center, center + 0.6 * depth * vector)).T, style, color=axis_color)
            if series == 0:
                ax.text(*center, f"  Camera {camera}", color=color)
    ax.set(xlabel=f"X right ({unit})", ylabel=f"Y down ({unit})", zlabel=f"Z forward ({unit})",
           aspect="equal", title="Camera centers, frustums and axes (x red, y green, z blue)")
    ax.legend()
    return fig


def plot_camera_graph(graph, topologies, *, paths=None) -> Figure:
    """Show the observation graph with selected edges or named directed paths highlighted."""
    panels = list(topologies.items()) + list((paths or {}).items())
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4),
                             squeeze=False, layout="constrained")
    angles = np.pi / 2 + np.arange(len(graph.camera_ids)) * 2 * np.pi / len(graph.camera_ids)
    xy = dict(zip(graph.camera_ids, np.column_stack((np.cos(angles), np.sin(angles)))))
    for ax, (label, selection) in zip(axes.flat, panels):
        for (i, j), edge in graph.edges.items():
            a, b = xy[i], xy[j]
            selected = label in topologies and (i, j) in selection
            ax.plot(*np.stack((a, b)).T, "-" if selected else "--",
                    color="C0" if selected else "0.7", lw=2)
            midpoint = 0.54 * (a + b)
            ax.text(*midpoint, str(edge.observation_count), ha="center", va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        if paths and label in paths:
            for i, j in zip(selection, selection[1:]):
                a, b = xy[i], xy[j]
                ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "C1",
                                                            "lw": 2, "shrinkA": 14, "shrinkB": 14})
        for camera, point in xy.items():
            ax.annotate(f"C{camera}", point, ha="center", va="center", color="white",
                        bbox={"boxstyle": "circle", "facecolor": f"C{camera % 10}", "edgecolor": "none"})
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=label)
        ax.set_axis_off()
    fig.suptitle("Camera observation graph · labels show paired captures")
    return fig


def plot_rig_errors(rows, label, unit, title) -> Figure:
    """Compare experiment groups without combining angle and translation units."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    rows = tuple(rows)
    labels = list(dict.fromkeys(row[label] for row in rows))
    groups = list(dict.fromkeys(row["condition"] for row in rows))
    width = 0.8 / max(1, len(groups))
    for ax, metric, ylabel in zip(axes, ("rotation_deg", "translation"),
                                  ("Rotation error (deg)", f"Translation error ({unit})")):
        for i, condition in enumerate(groups):
            values = {row[label]: row[metric] for row in rows if row["condition"] == condition}
            ax.bar(np.arange(len(labels)) + (i - (len(groups) - 1) / 2) * width,
                   [values.get(key, np.nan) for key in labels], width=width, label=condition)
        ax.set(ylabel=ylabel)
    axes[-1].set_xticks(np.arange(len(labels)), labels)
    if groups:
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "No measurements", transform=axes[0].transAxes, ha="center")
    fig.suptitle(title)
    return fig


def plot_synthetic_rig_experiment(result):
    """Build the rig experiment figures from computed poses and errors."""
    metadata, metrics = result["metadata"], result["metrics"]
    ideal, perturbed = (result["rigs"][condition] for condition in ("ideal", "perturbed"))
    unit = metadata["length_unit"]
    plot_args = metadata["K"], metadata["image_size"], unit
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


def plot_mathworks_rig_experiment(graph, calibration, image_size):
    """Plot the selected real rig and the paths used for the cycle check."""
    rig, cycle = calibration["rig"], calibration["cycle"]
    paths = {"Direct 0 → 2": cycle["direct_path"], "Via 0 → 1 → 2": cycle["alternate_path"]}
    K = {camera: intrinsics["K"] for camera, intrinsics in calibration["intrinsics"].items()}
    return dict(camera_graph=plot_camera_graph(graph, {"Selected rig": rig["selected_edges"]}, paths=paths),
                rig_3d_visualization=plot_rig_poses({"Estimated": rig["T_camera_from_rig"]}, K, image_size,
                                                    calibration["length_unit"], depth=0.025))


def _validation_series(rows, field, keys=("dataset", "method", "split")):
    series = {}
    for row in rows:
        value = row.get(field)
        if value is not None and np.isfinite(value):
            label = " · ".join(str(row[k]) for k in keys)
            series.setdefault(label, []).append(value)
    return series


def _validation_histogram(series, xlabel, bins):
    fig, ax = plt.subplots(layout="constrained")
    edges = np.histogram_bin_edges(np.concatenate(list(series.values())), bins=bins)
    for label, values in series.items():
        ax.hist(values, bins=edges, histtype="step", label=label)
    ax.set(xlabel=xlabel, ylabel="Points")
    ax.legend(fontsize="small")
    return fig


def plot_residual_histogram(rows, *, bins=30):
    """Plot point magnitudes on a shared pixel grid."""
    return _validation_histogram(_validation_series(rows, "residual_px"), "Reprojection magnitude (px)", bins)


def plot_residual_boxplot(rows):
    """Compare point magnitudes without hiding fliers."""
    series = _validation_series(rows, "residual_px")
    fig, ax = plt.subplots(layout="constrained")
    ax.boxplot(list(series.values()))
    ax.set_xticks(range(1, len(series) + 1), series, rotation=30, ha="right")
    ax.set_ylabel("Reprojection magnitude (px)")
    return fig


def _validation_pixels(rows):
    xy = np.array([[r["observed_x"], r["observed_y"]] for r in rows])
    return xy, np.array([[r["residual_x"], r["residual_y"]] for r in rows])


def plot_residual_vectors(rows, *, magnification=20):
    """Show one camera/protocol group, with observed → predicted arrows."""
    row = rows[0]
    return plot_reprojection_vectors(*_validation_pixels(rows), (row["width"], row["height"]),
                                     magnification=magnification, observed_to_predicted=True)


def plot_residual_overlay(image, rows):
    """Overlay one target capture in original pixels."""
    if image.shape[:2][::-1] != (rows[0]["width"], rows[0]["height"]):
        raise ValueError("overlay resolution does not match evaluated capture")
    return plot_reprojection_overlay(image, *_validation_pixels(rows))


def plot_region_heatmap(rows):
    """Show RMS and sample counts in one camera/protocol grid; grey means unsampled."""
    row = rows[0]
    grid = np.full((row["grid_rows"], row["grid_cols"]), np.nan)
    fig, ax = plt.subplots(layout="constrained")
    for region in rows:
        x, y = region["grid_x"], region["grid_y"]
        if region["n"]:
            grid[y, x] = region["rms"]
            ax.text(x, y, str(region["n"]), ha="center", va="center", color="white",
                    bbox=dict(facecolor="black", alpha=.5, edgecolor="none", pad=1))
    heatmap = ax.imshow(grid, cmap=plt.get_cmap("viridis").with_extremes(bad="0.85"), vmin=0)
    fig.colorbar(heatmap, ax=ax, label="Reprojection RMS (px)")
    ax.set(xlabel="Grid column", ylabel="Grid row", title="Regional RMS (cell labels: point counts)")
    return fig


def plot_per_image_comparison(rows):
    """Compare capture RMS for the protocols that produced measurements."""
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    labels = list(dict.fromkeys((r["camera_id"], r["capture_id"]) for r in rows if r["n"]))
    for method in dict.fromkeys(r["method"] for r in rows if r["n"]):
        group = [r for r in rows if r["method"] == method and r["n"]]
        ax.scatter([labels.index((r["camera_id"], r["capture_id"])) for r in group],
                   [r["rms"] for r in group], label=method)
    ax.set_xticks(range(len(labels)), [f"{i}: {c}" for i, c in labels], rotation=30, ha="right")
    ax.set(xlabel="Camera: capture", ylabel="Reprojection RMS (px)")
    ax.legend()
    return fig


def plot_geometry_distribution(rows, xlabel, *, bins=30):
    """Plot a single geometry metric, retaining signs for rectification."""
    return _validation_histogram(_validation_series(rows, "value", ("dataset", "camera_pair", "split")),
                                 xlabel, bins)


def plot_synthetic_ground_truth(rows, *, unit="m"):
    """Plot three distinct transform errors, never mixing their units."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), layout="constrained", sharex=True)
    for ax, field, label in zip(axes, ("rotation_deg", "camera_center_error", "translation_error"),
                                ("Rotation (deg)", f"Camera center ({unit})", f"Translation ({unit})")):
        ax.bar(range(len(rows)), [r[field] for r in rows])
        ax.set_ylabel(label)
    axes[-1].set_xticks(range(len(rows)), [f'{r["condition"]} · cam {r["camera"]}' for r in rows],
                       rotation=30, ha="right")
    return fig
