<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Grid mat `benchtop-grid-3x3-v1`

The printable mat for real-arm evaluations (PLAN §9, ADR-046): a 3 × 3 grid of 60 mm zones `A1`–`C3`, the
front edge of the SO-101's base, four ArUco markers, two calibration touch points and a 100 mm ruler.

| Paper | Sheets | Print this |
| --- | ---: | --- |
| A3 | 1 | `benchtop-grid-3x3-v1-a3.pdf` |
| US Tabloid (11 × 17 in) | 1 | `benchtop-grid-3x3-v1-tabloid.pdf` |
| A4 | 2, taped | `benchtop-grid-3x3-v1-a4.pdf` |
| US Letter | 2, taped | `benchtop-grid-3x3-v1-letter.pdf` |

Print at **100 % (actual size)**, never "fit to page", and check that the ruler measures 100 mm. The SVG files
are the same drawings (one per sheet); `mat.json` lists every position in base-frame millimetres.

These files are generated; do not edit them. Regenerate with:

```bash
uv run benchtop real mat --out hardware/grid-mat
```

A test fails when they drift from the generator. How to lay the mat out, place the cameras and light the scene:
[Grid mat](../../docs/guides/grid-mat.md), [Cameras and lighting](../../docs/guides/camera-and-lighting.md),
[Safety](../../docs/guides/real-arm-safety.md).

Licence: CC BY 4.0. The marker patterns are OpenCV's ArUco `DICT_4X4_50` (Apache-2.0).
