import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rig_calibration import dataset


@pytest.fixture
def config(tmp_path):
    source = dataset.PROJECT_ROOT / "configs/opencv_stereo.yaml"
    fixture_config = tmp_path / "dataset.yaml"
    fixture_config.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    config = dataset.load_config("dataset.yaml", project_root=tmp_path)
    for side in dataset.CAMERAS:
        config["dataset"][f"{side}_image_dir"].mkdir(parents=True)
    return config


def write_image(config, side, name, size=(640, 480)):
    path = config["dataset"][f"{side}_image_dir"] / name
    width, height = size
    assert cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))
    return path


def inspect(config):
    images, discovery_issues = dataset.discover_images(config)
    pairs, pairing_issues = dataset.pair_stereo_images(images)
    return dataset.validate_pairs(config, images, pairs, discovery_issues + pairing_issues)


def test_load_config(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path / "data")
    loaded = dataset.load_config("dataset.yaml", project_root=tmp_path)
    assert loaded == config
    assert loaded["dataset"]["camera_ids"] == {"left": 0, "right": 1}
    assert loaded["dataset"]["left_image_dir"] == tmp_path / "data/raw/opencv_stereo/left"


@pytest.mark.parametrize("section, key, value", [
    ("dataset", "left_image_dir", "../outside"),
    ("dataset", "processed_dir", "data/raw/opencv_stereo/derived"),
    ("dataset", "camera_ids", {"left": False, "right": True}),
    ("dataset", "image_resolution", {"width": 0, "height": 480}),
    ("dataset", "timestamps_available", "false"),
    ("calibration", "square_size", float("nan")),
    ("split", "test_count", -1),
])
def test_invalid_config(config, tmp_path, section, key, value):
    path = tmp_path / "dataset.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw[section][key] = value
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dataset configuration"):
        dataset.load_config(path, project_root=tmp_path)


def test_missing_config_fields(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text("dataset: {}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dataset configuration"):
        dataset.load_config(path, project_root=tmp_path)


def test_pairing_by_capture_id(config):
    write_image(config, "left", "left02.jpg")
    write_image(config, "left", "left03.jpg")
    write_image(config, "right", "right01.jpg")
    write_image(config, "right", "right03.jpg")
    report = inspect(config)
    assert list(report["valid_pairs"]) == ["03"]
    assert [(i["camera"], i["capture_id"]) for i in report["issues"]] == [
        ("left", "01"), ("right", "02"),
    ]
    assert all(i["kind"] == "missing_counterpart" for i in report["issues"])


def test_duplicate_invalid_name_and_unsupported_file(config):
    write_image(config, "left", "left01.jpg")
    write_image(config, "left", "left01.png")
    write_image(config, "left", "right02.jpg")
    write_image(config, "right", "right01.jpg")
    (config["dataset"]["right_image_dir"] / "readme.txt").touch()
    report = inspect(config)
    assert not report["valid_pairs"]
    assert {i["kind"] for i in report["issues"]} == {
        "unsupported_file", "invalid_filename", "duplicate_capture_id", "no_valid_pairs",
    }


def test_invalid_and_disappearing_images(config):
    missing = write_image(config, "left", "left01.jpg")
    write_image(config, "right", "right01.jpg").write_bytes(b"not a JPEG")
    images, issues = dataset.discover_images(config)
    pairs, pairing_issues = dataset.pair_stereo_images(images)
    missing.unlink()
    report = dataset.validate_pairs(config, images, pairs, issues + pairing_issues)
    assert not report["valid_pairs"]
    assert {i["kind"] for i in report["issues"]} == {
        "missing_image", "unreadable_image", "no_valid_pairs",
    }


def test_empty_dataset(config):
    config["dataset"]["left_image_dir"].rmdir()
    report = inspect(config)
    assert report["discovered_images"] == {"left": 0, "right": 0}
    assert {i["kind"] for i in report["issues"]} == {
        "empty_dataset", "missing_camera_directory", "no_valid_pairs",
    }
    manifest, splits = dataset.create_splits(dataset.build_manifest(config, report), config)
    assert manifest.empty
    assert splits == {"fit": [], "validation": [], "test": []}


@pytest.mark.parametrize("expected, valid_captures", [
    ({"width": 640, "height": 480}, ["01"]), (None, []),
])
def test_dimension_mismatches(config, expected, valid_captures):
    config["dataset"]["image_resolution"] = expected
    write_image(config, "left", "left01.png")
    write_image(config, "right", "right01.png")
    write_image(config, "left", "left02.png", size=(320, 240))
    write_image(config, "right", "right02.png")
    report = inspect(config)
    assert list(report["valid_pairs"]) == valid_captures
    within, between = [next(i for i in report["issues"] if i["kind"] == kind) for kind in (
        "within_camera_dimension_mismatch", "between_camera_dimension_mismatch",
    )]
    assert within["camera"] == "left"
    assert between["capture_id"] == "02"
    assert between["left_size"] == (320, 240)


def test_deterministic_disjoint_complete_splits(config):
    ids = [f"{i:02}" for i in range(13)]
    manifest = pd.DataFrame({"capture_id": ids})
    labeled, splits = dataset.create_splits(manifest, config)
    assert splits == dataset.create_splits(manifest.iloc[::-1], config)[1]
    assert {name: len(group) for name, group in splits.items()} == {
        "fit": 9, "validation": 2, "test": 2,
    }
    assert sorted(capture for group in splits.values() for capture in group) == ids
    for name, group in splits.items():
        assert sorted(labeled.loc[labeled["split"] == name, "capture_id"]) == group
    with pytest.raises(ValueError, match="duplicate"):
        dataset.create_splits(pd.concat([manifest, manifest]), config)


def test_manifest_round_trip_and_frozen_splits(config):
    for capture in ("01", "03"):
        for side in dataset.CAMERAS:
            write_image(config, side, f"{side}{capture}.jpg")
    report = inspect(config)
    manifest, splits = dataset.create_splits(dataset.build_manifest(config, report), config)
    paths = dataset.save_dataset_artifacts(config, manifest, splits, report)
    csv = pd.read_csv(paths["manifest"], dtype={"capture_id": str})
    pd.testing.assert_frame_equal(csv, manifest)
    assert csv.iloc[0]["left_image_path"] == "data/raw/opencv_stereo/left/left01.jpg"
    assert csv.iloc[0]["right_width"] == 640
    assert json.loads(paths["splits"].read_text()) == splits
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["valid_pairs"] == 2
    assert metadata["path_base"] == "repository root"
    assert metadata["split"]["counts"] == {"fit": 1, "validation": 0, "test": 1}
    before = {path: path.read_bytes() for path in paths.values()}
    dataset.save_dataset_artifacts(config, manifest, splits, report)
    swapped = {"fit": splits["test"], "test": splits["fit"], "validation": []}
    changed = manifest.assign(split=manifest["split"].map({"fit": "test", "test": "fit"}))
    with pytest.raises(ValueError, match="frozen splits"):
        dataset.save_dataset_artifacts(config, changed, swapped, report)
    assert all(path.read_bytes() == content for path, content in before.items())
