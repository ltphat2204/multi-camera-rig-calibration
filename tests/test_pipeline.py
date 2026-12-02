"""Stage 08 configuration and local baseline integration checks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rig_calibration.dataset import PROJECT_ROOT
from rig_calibration.pipeline import load_pipeline_config, run_pipeline


@pytest.fixture
def config_root(tmp_path):
    (tmp_path / "configs").mkdir()
    for name in ("stage08.yaml", "opencv_stereo.yaml"):
        (tmp_path / "configs" / name).write_bytes((PROJECT_ROOT / "configs" / name).read_bytes())
    return tmp_path


def test_load_config_and_reject_unsupported_input(config_root):
    config = load_pipeline_config(project_root=config_root)
    assert config["dataset_adapter"] == "opencv_stereo"
    assert config["baseline"]["dataset"]["camera_ids"] == {"left": 0, "right": 1}
    path = config_root / "configs/stage08.yaml"
    for before, after in (("camera_ids: [0, 1]", "camera_ids: [1, 0]"),
                          ("calibration/stage08/calibration.json", "calibration/stage05/calibration.json"),
                          ("detector: classic", "detector: sb"),
                          ("export_format: json", "export_format: yaml")):
        path.write_text((PROJECT_ROOT / "configs/stage08.yaml").read_text().replace(before, after))
        with pytest.raises(ValueError, match="Invalid Stage 08 configuration"):
            load_pipeline_config(project_root=config_root)
    with pytest.raises(ValueError, match="repository-relative"):
        load_pipeline_config(str(path), project_root=config_root)


def test_local_pipeline_and_independent_loader():
    required = (PROJECT_ROOT / "data/processed/opencv_stereo/stage02_observations.npz",
                PROJECT_ROOT / "outputs/calibration/stage04/left/intrinsics.json",
                PROJECT_ROOT / "outputs/calibration/stage04/right/intrinsics.json")
    if not all(path.is_file() for path in required):
        pytest.skip("local frozen Stage 02/04 OpenCV prerequisites are unavailable")
    summary = run_pipeline()
    assert summary["status"] == "passed"
    assert summary["max_projection_difference_px"] <= 1e-8
    assert summary["max_transform_difference"] <= 1e-10
    for name in ("export_validation.json", "transformation_roundtrip.csv", "projection_roundtrip.csv",
                 "reprojection_comparison.csv", "pipeline_summary.json"):
        assert (PROJECT_ROOT / summary["metrics"] / name).is_file()
    for name in ("final_rig_geometry.png", "reprojection_overlay_before_export.png",
                 "reprojection_overlay_after_export.png"):
        assert (PROJECT_ROOT / summary["figures"] / name).is_file()
    code = """import json
from rig_calibration.calibration_artifact import load_calibration_artifact
artifact = load_calibration_artifact('outputs/calibration/stage08/calibration.json')
print(json.dumps({'ids': sorted(artifact.cameras), 'unit': artifact.length_unit,
                  'center': artifact.rig.T_rig_from_camera[1][:3, 3].tolist()}))
"""
    output = subprocess.check_output([sys.executable, "-c", code], cwd=PROJECT_ROOT, text=True)
    loaded = json.loads(output)
    assert loaded["ids"] == [0, 1]
    assert loaded["unit"] == "square unit"
    assert len(loaded["center"]) == 3
