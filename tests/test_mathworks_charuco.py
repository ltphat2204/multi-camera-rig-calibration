"""Test real-data ingestion without downloading the MathWorks archive."""

from io import BytesIO
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from rig_calibration.mathworks_charuco import CAMERAS, _detect_views, run_mathworks_rig


def test_reject_unverified_archive(tmp_path):
    archive = tmp_path / "unknown.zip"
    with ZipFile(archive, "w"):
        pass
    with pytest.raises(ValueError, match="SHA-256"):
        run_mathworks_rig(archive)


def test_detect_canonical_ids_and_keep_capture_splits():
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_1000)
    target = aruco.CharucoBoard((5, 5), 0.0915, 0.068, dictionary, np.arange(144, 156, dtype=np.int32))
    image = np.full((720, 1280), 255, np.uint8)
    image[110:610, 390:890] = target.generateImage((500, 500))
    complete = cv2.imencode(".png", image)[1].tobytes()
    image[:, :590] = 255  # Cut out two board columns; the view must not be used.
    partial = cv2.imencode(".png", image)[1].tobytes()
    stream = BytesIO()
    with ZipFile(stream, "w") as zipfile:
        for vendor in CAMERAS.values():
            for i in range(1, 21):
                zipfile.writestr(f"{vendor}/Image{i:03d}.png", partial if i == 1 else complete)
    with ZipFile(stream) as zipfile:
        views, records = _detect_views(zipfile)
    assert tuple(views["fit"][0]) == tuple(f"Image{i:03d}" for i in range(2, 17))
    assert tuple(views["validation"][1]) == ("Image017", "Image018")
    assert tuple(views["test"][2]) == ("Image019", "Image020")
    assert not records[0]["used"] and len(records[0]["corner_ids"]) < 16
    assert records[1]["corner_ids"] == list(range(16))
    points = views["fit"][0]["Image002"].image_points.reshape(4, 4, 2)
    assert np.all(np.diff(points[..., 0], axis=1) > 0)
    assert np.all(np.diff(points[..., 1], axis=0) > 0)
