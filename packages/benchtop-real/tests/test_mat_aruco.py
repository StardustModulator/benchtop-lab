# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The corner fiducials are real ArUco markers: OpenCV regenerates the bits and detects the drawn markers."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_real.mat import FIDUCIALS, paper, render_svg, sheets
from benchtop_real.mat.aruco import ARUCO_4X4_50, marker_cells

NS = {"svg": "http://www.w3.org/2000/svg"}
_PX_PER_MM = 10


def test_cells_have_a_black_border_round_the_data_bits() -> None:
    for marker in ARUCO_4X4_50:
        cells = marker_cells(marker)
        assert len(cells) == 6
        assert all(len(row) == 6 for row in cells)
        assert all(cells[0])
        assert all(cells[5])
        assert all(row[0] and row[5] for row in cells)
    assert len({marker_cells(m) for m in ARUCO_4X4_50}) == 4


def test_unknown_marker_is_refused() -> None:
    with pytest.raises(ValueError, match="uses ids"):
        marker_cells(7)


def test_bits_are_opencvs_dict_4x4_50() -> None:
    cv2 = pytest.importorskip("cv2")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker in ARUCO_4X4_50:
        image = dictionary.generateImageMarker(marker, 6)
        assert np.array_equal(image < 128, np.array(marker_cells(marker)))


def _raster_from_svg(group: ET.Element) -> tuple[npt.NDArray[np.uint8], int]:
    """Paint a marker group's black rectangles on white, with a quiet zone, at 10 px per mm."""
    rects = [
        tuple(float(r.get(k, "nan")) for k in ("x", "y", "width", "height"))
        for r in group.iterfind("svg:rect", NS)
    ]
    left, top = min(r[0] for r in rects), min(r[1] for r in rects)
    size = 400
    image = np.full((size, size), 255, np.uint8)
    pad = 80
    for x, y, w, h in rects:
        x0, y0 = round((x - left) * _PX_PER_MM) + pad, round((y - top) * _PX_PER_MM) + pad
        image[y0 : y0 + round(h * _PX_PER_MM), x0 : x0 + round(w * _PX_PER_MM)] = 0
    return image, int(group.get("data-marker", "-1"))


def test_drawn_markers_are_detected_with_their_ids_upright() -> None:
    cv2 = pytest.importorskip("cv2")
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    root = ET.fromstring(render_svg(sheets(paper("a3"))[0]).encode())  # noqa: S314  (our own output)
    seen = []
    for fid in FIDUCIALS:
        group = root.find(f".//svg:g[@id='fiducial-{fid.id}']", NS)
        assert group is not None
        image, marker = _raster_from_svg(group)
        corners, ids, _rejected = detector.detectMarkers(image)
        assert ids is not None
        assert ids.ravel().tolist() == [marker] == [fid.id]
        # OpenCV lists corners clockwise from the marker's top-left: upright on the page means the first
        # corner is the top-left one.
        first = corners[0][0][0]
        assert first[0] < 120
        assert first[1] < 120
        seen.append(marker)
    assert sorted(seen) == [0, 1, 2, 3]
