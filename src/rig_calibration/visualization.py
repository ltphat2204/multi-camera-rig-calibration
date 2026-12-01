"""Stateless checkerboard overlays and experiment figures."""
from collections.abc import Iterable
from typing import TYPE_CHECKING

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .board_detection import Detection, Pattern, Points, StereoObservation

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
) -> Figure:
    """Draw projected-to-observed vectors with display-only magnification."""
    delta = residuals.reshape(-1, 2)
    projected = observed.reshape(-1, 2) - delta
    width, height = image_size
    fig, ax = plt.subplots(layout="constrained")
    ax.quiver(*projected.T, *(magnification * delta).T, angles="xy", scale_units="xy", scale=1)
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal", xlabel="x (px)", ylabel="y (px)",
           title=f"Projected-to-observed residuals ({magnification:g}×)")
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
