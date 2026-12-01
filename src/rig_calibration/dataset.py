"""Local stereo dataset preparation."""
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ("left", "right")
SPLIT_NAMES = ("fit", "validation", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MANIFEST_COLUMNS = ["capture_id"] + [
    f"{side}_{field}" for side in CAMERAS
    for field in ("camera_id", "image_path", "width", "height")
]


def load_config(config_path="configs/opencv_stereo.yaml", *, project_root=PROJECT_ROOT):
    """Load and validate YAML, resolving paths relative to the repository."""
    root = Path(project_root).resolve()
    try:
        config = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
        dataset, board = config["dataset"], config["calibration"]
        for value in (dataset["name"], dataset["source"], board["target"],
                      board["camera_model"], board["length_unit"], board["geometry_verification"]):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("dataset and calibration labels must be nonempty strings")
        ids = dataset["camera_ids"]
        if ids != {"left": 0, "right": 1} or any(type(i) is not int for i in ids.values()):
            raise ValueError("camera IDs must be left 0 and right 1")
        if board["reference_camera"] != "left":
            raise ValueError("left must be the reference camera")
        if type(dataset["timestamps_available"]) is not bool:
            raise ValueError("timestamps_available must be a boolean")
        resolution = dataset["image_resolution"]
        corners = board["inner_corners"]
        counts = [corners["rows"], corners["columns"]]
        if resolution is not None:
            counts.extend([resolution["width"], resolution["height"]])
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("dimensions and corner counts must be positive integers")
        size = board["square_size"]
        if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
            raise ValueError("square_size must be finite and positive")
        if type(config["random_seed"]) is not int:
            raise ValueError("random_seed must be an integer")
        for key in ("validation_count", "test_count"):
            count = config["split"][key]
            if type(count) is not int or count < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        conventions = config["coordinate_conventions"]
        if not isinstance(conventions, dict) or not conventions:
            raise ValueError("coordinate_conventions must be a nonempty mapping")
        for section, keys in (
            (dataset, ("data_root", "left_image_dir", "right_image_dir", "processed_dir")),
            (config, ("output_dir",)),
        ):
            for key in keys:
                path = Path(section[key])
                resolved = (root / path).resolve()
                if path.anchor or not resolved.is_relative_to(root):
                    raise ValueError(f"{key} must be relative to the repository")
                section[key] = resolved
        raw = dataset["data_root"]
        left, right = (dataset[f"{side}_image_dir"] for side in CAMERAS)
        if not all(p.is_relative_to(raw) for p in (left, right)) or (
            left.is_relative_to(right) or right.is_relative_to(left)
        ):
            raise ValueError("camera directories must be separate and under data_root")
        for path in (dataset["processed_dir"], config["output_dir"]):
            if path.is_relative_to(raw) or raw.is_relative_to(path):
                raise ValueError("output paths must be separate from the raw dataset")
        config["project_root"] = root
        return config
    except (KeyError, TypeError, ValueError, OSError, OverflowError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid dataset configuration {config_path}: {error}") from error


def discover_images(config):
    """Return sorted supported files and issues for each camera directory."""
    images = {side: [] for side in CAMERAS}
    issues = []
    for side in CAMERAS:
        directory = config["dataset"][f"{side}_image_dir"]
        if not directory.is_dir():
            issues.append(dict(kind="missing_camera_directory", camera=side, path=directory))
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file():
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    images[side].append(path)
                else:
                    issues.append(dict(kind="unsupported_file", camera=side, path=path))
    return images, issues


def pair_stereo_images(images):
    """Match the two-digit suffix in leftNN/rightNN and report ambiguous captures."""
    indexed = {side: defaultdict(list) for side in CAMERAS}
    issues = []
    for side in CAMERAS:
        for path in images[side]:
            match = re.fullmatch(rf"{side}([0-9]{{2}})", path.stem)
            if match:
                indexed[side][match[1]].append(path)
            else:
                issues.append(dict(kind="invalid_filename", camera=side, path=path))
    pairs = {}
    for capture in sorted(indexed["left"].keys() | indexed["right"].keys()):
        candidates = {side: indexed[side].get(capture, []) for side in CAMERAS}
        for side, paths in candidates.items():
            if not paths:
                other_side = "right" if side == "left" else "left"
                issues.append(dict(kind="missing_counterpart", camera=side, capture_id=capture,
                                   other_paths=candidates[other_side]))
            elif len(paths) > 1:
                issues.append(dict(kind="duplicate_capture_id", camera=side, capture_id=capture,
                                   paths=paths))
        if all(len(paths) == 1 for paths in candidates.values()):
            pairs[capture] = {side: paths[0] for side, paths in candidates.items()}
    return pairs, issues


def validate_pairs(config, images, pairs, inventory_issues=()):
    """Decode each discovered image and retain dimensions and all validation issues."""
    sizes = {side: {} for side in CAMERAS}
    issues = list(inventory_issues)
    valid_pairs = {}
    excluded = set()
    resolution = config["dataset"]["image_resolution"]
    expected = (resolution["width"], resolution["height"]) if resolution else None
    if not any(images.values()):
        issues.append(dict(kind="empty_dataset"))
    for side in CAMERAS:
        by_size = defaultdict(list)
        for path in images[side]:
            if not path.is_file():
                issues.append(dict(kind="missing_image", camera=side, path=path))
                continue
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.size == 0:
                issues.append(dict(kind="unreadable_image", camera=side, path=path))
                continue
            height, width = image.shape[:2]
            del image
            sizes[side][path] = (width, height)
            by_size[(width, height)].append(path)
        if len(by_size) > 1:
            issues.append(dict(kind="within_camera_dimension_mismatch", camera=side,
                               observations=[dict(size=size, paths=paths)
                                             for size, paths in sorted(by_size.items())]))
            if expected is None:
                # A mixed camera has no unambiguous resolution without a configured size.
                excluded.update(sizes[side])
        for size, paths in by_size.items():
            if expected is not None and size != expected:
                excluded.update(paths)
                issues.append(dict(kind="unexpected_resolution", camera=side,
                                   size=size, expected=expected, paths=paths))
    for capture, pair in pairs.items():
        left, right = (sizes[side].get(pair[side]) for side in CAMERAS)
        if left is None or right is None:
            continue
        if left != right:
            issues.append(dict(kind="between_camera_dimension_mismatch", capture_id=capture,
                               left_size=left, right_size=right))
        elif excluded.isdisjoint(pair.values()):
            valid_pairs[capture] = pair
    if not valid_pairs:
        issues.append(dict(kind="no_valid_pairs"))
    return dict(discovered_images={side: len(images[side]) for side in CAMERAS},
                dimensions=sizes, valid_pairs=valid_pairs, issues=issues)


def build_manifest(config, report):
    """Tabulate valid pairs using POSIX-style paths relative to the repository."""
    rows = []
    for capture, pair in sorted(report["valid_pairs"].items()):
        row = {"capture_id": capture}
        for side, path in pair.items():
            width, height = report["dimensions"][side][path]
            row.update({
                f"{side}_camera_id": config["dataset"]["camera_ids"][side],
                f"{side}_image_path": path.relative_to(config["project_root"]).as_posix(),
                f"{side}_width": width,
                f"{side}_height": height,
            })
        rows.append(row)
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def create_splits(manifest, config):
    """Shuffle sorted captures with a local seed, retaining fit and then test on tiny sets."""
    captures = sorted(manifest["capture_id"])
    if len(set(captures)) != len(captures):
        raise ValueError("manifest contains duplicate capture IDs")
    random.Random(config["random_seed"]).shuffle(captures)
    available = max(0, len(captures) - 1)
    test_count = min(config["split"]["test_count"], available)
    end = test_count + min(config["split"]["validation_count"], available - test_count)
    splits = {
        "fit": sorted(captures[end:]),
        "validation": sorted(captures[test_count:end]),
        "test": sorted(captures[:test_count]),
    }
    labels = {capture: name for name, ids in splits.items() for capture in ids}
    return manifest.assign(split=manifest["capture_id"].map(labels)), splits


def save_dataset_artifacts(config, manifest, splits, report):
    """Export CSV and JSON artifacts, preserving any previously frozen assignments."""
    dataset = config["dataset"]
    destination = dataset["processed_dir"]
    paths = {name: destination / filename for name, filename in (
        ("manifest", "manifest.csv"), ("splits", "splits.json"), ("metadata", "metadata.json"),
    )}
    assignments = manifest.groupby("split")["capture_id"].agg(list).to_dict()
    if (
        set(splits) != set(SPLIT_NAMES)
        or manifest["capture_id"].duplicated().any()
        or not manifest["split"].isin(SPLIT_NAMES).all()
        or any(sorted(assignments.get(name, [])) != sorted(splits[name]) for name in SPLIT_NAMES)
    ):
        raise ValueError("manifest and splits must assign each capture exactly once")
    if paths["splits"].exists():
        frozen = json.loads(paths["splits"].read_text(encoding="utf-8"))
        if splits != frozen:
            raise ValueError(f"Capture assignments differ from frozen splits in {paths['splits']}")
    metadata = {
        "dataset": dataset["name"],
        "source": dataset["source"],
        "source_revision": dataset.get("source_revision"),
        "provenance": dataset.get("provenance"),
        "pair_reference": dataset.get("pair_reference"),
        "path_base": "repository root",
        "camera_ids": dataset["camera_ids"],
        "discovered_images": report["discovered_images"],
        "valid_pairs": len(manifest),
        "validation_issues": report["issues"],
        "configured_image_resolution": dataset["image_resolution"],
        "observed_dimensions": {
            side: [dict(path=path, width=width, height=height)
                   for path, (width, height) in report["dimensions"][side].items()]
            for side in CAMERAS
        },
        "calibration": config["calibration"],
        "coordinate_conventions": config["coordinate_conventions"],
        "timestamps_available": dataset["timestamps_available"],
        "split": {**config["split"], "unit": "capture_id", "seed": config["random_seed"],
                  "counts": {name: len(ids) for name, ids in splits.items()}},
        "limitations": dataset.get("limitations", []),
    }
    metadata_text = json.dumps(
        metadata, indent=2,
        default=lambda path: path.relative_to(config["project_root"]).as_posix(),
    )
    destination.mkdir(parents=True, exist_ok=True)
    config["output_dir"].mkdir(parents=True, exist_ok=True)
    manifest.to_csv(paths["manifest"], index=False, lineterminator="\n")
    paths["metadata"].write_text(metadata_text + "\n", encoding="utf-8")
    paths["splits"].write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return paths
