"""Stateless checkerboard overlays and experiment figures."""
from collections.abc import Iterable

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .board_detection import Detection, Pattern, Points, StereoObservation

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
