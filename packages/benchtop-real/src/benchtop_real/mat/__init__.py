# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The printable grid mat for real evaluations (PLAN §9): geometry, layout, SVG and PDF.

`write_mat(out, paper)` writes the mat for one paper size; `mat_spec()` is its geometry as data. See
`geometry.py` for the dimensions and `layout.py` for the printed sheets.
"""

from benchtop_real.mat.files import MatFiles, mat_file_stem, write_mat
from benchtop_real.mat.geometry import (
    FIDUCIALS,
    TOUCH_POINTS,
    Fiducial,
    TouchPoint,
    ZoneSpot,
    mat_spec,
    zone_spots,
)
from benchtop_real.mat.layout import PAPERS, Paper, paper, sheets
from benchtop_real.mat.pdf import render_pdf
from benchtop_real.mat.svg import render_svg

__all__ = [
    "FIDUCIALS",
    "PAPERS",
    "TOUCH_POINTS",
    "Fiducial",
    "MatFiles",
    "Paper",
    "TouchPoint",
    "ZoneSpot",
    "mat_file_stem",
    "mat_spec",
    "paper",
    "render_pdf",
    "render_svg",
    "sheets",
    "write_mat",
    "zone_spots",
]
