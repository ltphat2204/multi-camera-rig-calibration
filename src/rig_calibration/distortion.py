"""Monocular correction for OpenCV's standard five-coefficient pinhole model."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

DISTORTION_ORDER = ("k1", "k2", "p1", "p2", "k3")
MODEL_COEFFICIENTS = {
    "pinhole": (),
    "radial": ("k1", "k2"),
    "brown_conrady": DISTORTION_ORDER,
}
_MAP_TYPES = {"float32": cv2.CV_32FC1, "fixed16": cv2.CV_16SC2}
_INTERPOLATION = {"linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}
Size = tuple[int, int]
ROI = tuple[int, int, int, int]
FloatArray = NDArray[np.float64]


def get_distortion_model_flags(model: str) -> int:
    """Return constraint flags for a named standard pinhole configuration."""
    if model not in MODEL_COEFFICIENTS:
        raise ValueError(f"unsupported distortion model: {model!r}")
    if model == "brown_conrady":
        return 0
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    if model == "pinhole":
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    return flags


def validate_distortion_coefficients(
    coefficients: ArrayLike, *, model: str = "brown_conrady",
    order: tuple[str, ...] = DISTORTION_ORDER,
) -> FloatArray:
    """Validate a (5,), (1, 5), or (5, 1) vector in standard OpenCV order."""
    get_distortion_model_flags(model)
    values = np.asarray(coefficients, dtype=float)
    if tuple(order) != DISTORTION_ORDER or values.shape not in ((5,), (1, 5), (5, 1)):
        raise ValueError("expected five coefficients ordered k1, k2, p1, p2, k3")
    values = values.reshape(5)
    if not np.isfinite(values).all() or any(
        value != 0 for name, value in zip(DISTORTION_ORDER, values)
        if name not in MODEL_COEFFICIENTS[model]
    ):
        raise ValueError("coefficients must be finite and fixed coefficients must be zero")
    return values


def validate_camera_matrix(matrix: ArrayLike) -> FloatArray:
    """Validate a 3 x 3 zero-skew intrinsic matrix with focal lengths in pixels."""
    K = np.asarray(matrix, dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or K[0, 1] != 0 or K[1, 0] != 0
            or not np.array_equal(K[2], [0, 0, 1])):
        raise ValueError("expected a finite zero-skew pinhole matrix with positive focal lengths")
    return K


def _size(size: Size) -> Size:
    if len(size) != 2 or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in size):
        raise ValueError("expected positive integer (width, height)")
    return tuple(map(int, size))


def undistort_points(
    points: ArrayLike, K: ArrayLike, D: ArrayLike, *,
    coordinates: Literal["normalized", "pixel"], new_K: ArrayLike | None = None,
) -> FloatArray:
    """Convert raw pixels (N, 2) or (N, 1, 2) to (N, 2) camera rays or pixels.

    Normalized outputs are dimensionless (x/z, y/z). Pixel outputs use
    the original K by default, or the supplied corrected image matrix.
    """
    xy = np.asarray(points, dtype=float)
    if (xy.ndim not in (2, 3) or xy.shape[1:] not in ((2,), (1, 2))
            or not np.isfinite(xy).all()):
        raise ValueError("expected finite points shaped (N, 2) or (N, 1, 2)")
    K, D = validate_camera_matrix(K), validate_distortion_coefficients(D)
    if coordinates == "normalized" and new_K is None:
        projection = None
    elif coordinates == "pixel":
        projection = K if new_K is None else validate_camera_matrix(new_K)
    else:
        raise ValueError("use normalized coordinates without new_K, or pixel coordinates")
    if not len(xy):
        return np.empty((0, 2))
    return cv2.undistortPoints(xy.reshape(-1, 1, 2), K, D, P=projection).reshape(-1, 2)


def compute_normalized_radius(points: ArrayLike, K: ArrayLike, D: ArrayLike) -> FloatArray:
    """Return dimensionless radii from the optical axis for raw observed pixels."""
    return np.linalg.norm(undistort_points(points, K, D, coordinates="normalized"), axis=1)


def get_optimal_camera_matrix(
    K: ArrayLike, D: ArrayLike, image_size: Size, *,
    alpha: float = 0, output_size: Size | None = None,
) -> tuple[FloatArray, ROI]:
    """Return corrected K and valid (x, y, width, height) in output pixels."""
    size = _size(image_size)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    return cv2.getOptimalNewCameraMatrix(
        validate_camera_matrix(K), validate_distortion_coefficients(D), size,
        alpha, size if output_size is None else _size(output_size),
    )


def crop_camera_matrix(K: ArrayLike, offset: tuple[int, int]) -> FloatArray:
    """Return a copy of K expressed relative to the crop's top-left pixel."""
    updated = validate_camera_matrix(K).copy()
    updated[:2, 2] -= offset
    return updated


def undistort_image(image: NDArray, K: ArrayLike, D: ArrayLike, *,
                    new_K: ArrayLike | None = None) -> NDArray:
    """Correct an image directly with linear interpolation at its original size."""
    K = validate_camera_matrix(K)
    return cv2.undistort(image, K, validate_distortion_coefficients(D),
                         newCameraMatrix=K if new_K is None else validate_camera_matrix(new_K))


@dataclass(frozen=True)
class UndistortionMaps:
    """Inverse pixel maps and geometry for one monocular output grid.

    roi and K_new describe the uncropped output. effective_K and output_size
    describe the saved maps. crop_offset is relative to the uncropped output.
    """
    map1: NDArray
    map2: NDArray | None
    K: FloatArray
    D: FloatArray
    K_new: FloatArray
    image_size: Size
    uncropped_size: Size
    output_size: Size
    roi: ROI
    alpha: float
    representation: str
    interpolation: str
    crop_offset: tuple[int, int]

    @property
    def effective_K(self) -> FloatArray:
        return crop_camera_matrix(self.K_new, self.crop_offset)


def build_undistortion_maps(
    K: ArrayLike, D: ArrayLike, image_size: Size, *, alpha: float = 0,
    output_size: Size | None = None, representation: str = "float32",
    interpolation: str = "linear", crop: bool = False,
) -> UndistortionMaps:
    """Construct inverse maps using identity rectification and optional ROI crop."""
    if representation not in _MAP_TYPES or interpolation not in _INTERPOLATION:
        raise ValueError("unsupported map representation or interpolation")
    K, D = validate_camera_matrix(K).copy(), validate_distortion_coefficients(D).copy()
    size = _size(image_size)
    output = size if output_size is None else _size(output_size)
    new_K, roi = get_optimal_camera_matrix(K, D, size, alpha=alpha, output_size=output)
    x, y, width, height = roi
    if crop and (width <= 0 or height <= 0):
        raise ValueError("cannot crop to an empty valid ROI")
    offset = (x, y) if crop else (0, 0)
    final_size = (width, height) if crop else output
    map_type = _MAP_TYPES[representation]
    fixed_nearest = representation == "fixed16" and interpolation == "nearest"
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, np.eye(3), crop_camera_matrix(new_K, offset), final_size,
        cv2.CV_32FC1 if fixed_nearest else map_type,
    )
    if fixed_nearest:
        map1, map2 = cv2.convertMaps(map1, map2, map_type, nninterpolation=True)
    return UndistortionMaps(map1, map2, K, D, new_K, size, output, final_size,
                            tuple(roi), float(alpha), representation, interpolation, offset)


def remap_image(image: NDArray, maps: UndistortionMaps) -> NDArray:
    """Apply inverse maps with the stored interpolation and a constant zero border."""
    if image.ndim not in (2, 3) or image.shape[:2][::-1] != maps.image_size:
        raise ValueError("image resolution must match the map's source resolution")
    return cv2.remap(image, maps.map1, maps.map2, _INTERPOLATION[maps.interpolation],
                     borderMode=cv2.BORDER_CONSTANT)


def save_undistortion_maps(path: str | Path, maps: UndistortionMaps) -> None:
    """Save inverse maps and versioned geometry metadata in one compressed NPZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in vars(maps).items() if key not in ("map1", "map2")}
    metadata.update(schema_version=1, distortion_order=DISTORTION_ORDER,
                    effective_K=maps.effective_K.tolist())
    arrays = {"map1": maps.map1, "metadata": json.dumps(metadata, allow_nan=False)}
    if maps.map2 is not None:
        arrays["map2"] = maps.map2
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def load_undistortion_maps(path: str | Path) -> UndistortionMaps:
    """Load saved maps with their source and output coordinate conventions."""
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(arrays["metadata"].item())
        if metadata.pop("schema_version") != 1:
            raise ValueError("unsupported undistortion map schema version")
        order = metadata.pop("distortion_order")
        metadata.pop("effective_K")
        metadata["D"] = validate_distortion_coefficients(metadata["D"], order=order)
        for key in ("K", "K_new"):
            metadata[key] = validate_camera_matrix(metadata[key])
        for key in ("image_size", "uncropped_size", "output_size", "roi", "crop_offset"):
            metadata[key] = tuple(metadata[key])
        return UndistortionMaps(arrays["map1"], arrays.get("map2"), **metadata)
