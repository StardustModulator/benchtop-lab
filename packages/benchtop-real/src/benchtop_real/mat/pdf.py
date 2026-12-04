# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Render sheets as a small, dependency-free, byte-for-byte reproducible PDF.

Each `Sheet` becomes one page whose MediaBox is the paper size. The drawing is vector (strokes, fills, Bézier
circles, clip paths) and the text uses the standard PDF fonts (Times, Helvetica, Courier in WinAnsi encoding),
so nothing is embedded and every reader has them. The document asks viewers not to scale when printing
(`/PrintScaling /None`), which is what a mat measured in millimetres needs. There is no creation date, so the
same mat always gives the same bytes.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING, Final

from benchtop_real.mat.drawing import COLOURS, Circle, Group, Line, Rect, Text, View, mono_width

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_real.mat.drawing import Item, Sheet

__all__ = ["PT_PER_MM", "render_pdf"]

PT_PER_MM: Final = 72 / 25.4
"""PostScript points per millimetre."""

_KAPPA: Final = 0.5522847498
_FONTS: Final[dict[tuple[str, bool], tuple[str, str]]] = {
    ("sans", False): ("F1", "Helvetica"),
    ("sans", True): ("F2", "Helvetica-Bold"),
    ("display", False): ("F3", "Times-Roman"),
    ("display", True): ("F6", "Times-Bold"),
    ("mono", False): ("F4", "Courier"),
    ("mono", True): ("F5", "Courier-Bold"),
}
_FONT_ORDER: Final = ("F1", "F2", "F3", "F4", "F5", "F6")
_FONT_NAMES: Final = dict(_FONTS.values())


def _n(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _rgb(colour: str) -> str:
    hex_ = COLOURS[colour].lstrip("#")
    return " ".join(_n(int(hex_[i : i + 2], 16) / 255) for i in (0, 2, 4))


def _string(text: str) -> bytes:
    """A PDF literal string in WinAnsi (cp1252) encoding, with backslashes and parentheses escaped."""
    try:
        raw = text.encode("cp1252")
    except UnicodeEncodeError as error:
        raise ValueError(
            f"Cannot set {text!r} in a standard PDF font: "
            f"{error.object[error.start : error.end]!r} is not in WinAnsi. "
            "Use a WinAnsi character (for example '-' or an en dash for a minus sign)."
        ) from error
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def _text_string(text: str) -> bytes:
    """A PDF text string (document metadata) in UTF-16BE with a byte-order mark, as hex."""
    return b"<FEFF" + text.encode("utf-16-be").hex().upper().encode() + b">"


class _Painter:
    """Turns items into content-stream operators, converting page millimetres (y down) to points (y up)."""

    def __init__(self, page_height: float) -> None:
        self.height = page_height
        self.ops: list[bytes] = []

    def x(self, value: float) -> str:
        return _n(value * PT_PER_MM)

    def y(self, value: float) -> str:
        return _n((self.height - value) * PT_PER_MM)

    def emit(self, text: str) -> None:
        self.ops.append(text.encode("ascii"))

    def stroke_style(self, colour: str, width: float, dash: tuple[float, ...]) -> None:
        pattern = " ".join(_n(d * PT_PER_MM) for d in dash)
        self.emit(f"{_rgb(colour)} RG {_n(width * PT_PER_MM)} w [{pattern}] 0 d")

    def paint(self, fill: str | None, stroke: str | None) -> None:
        if fill:
            self.emit(f"{_rgb(fill)} rg")
        self.emit("B" if fill and stroke else ("f" if fill else "S"))

    def draw(self, items: Sequence[Item], dx: float, dy: float) -> None:
        for item in items:
            if isinstance(item, Line):
                self.stroke_style(item.colour, item.width, item.dash)
                self.emit(
                    f"{self.x(item.x1 + dx)} {self.y(item.y1 + dy)} m "
                    f"{self.x(item.x2 + dx)} {self.y(item.y2 + dy)} l S"
                )
            elif isinstance(item, Rect):
                box = item.box
                if item.stroke:
                    self.stroke_style(item.stroke, item.width, item.dash)
                self.emit(
                    f"{self.x(box.x + dx)} {self.y(box.y + box.height + dy)} "
                    f"{_n(box.width * PT_PER_MM)} {_n(box.height * PT_PER_MM)} re"
                )
                self.paint(item.fill, item.stroke)
            elif isinstance(item, Circle):
                if item.stroke:
                    self.stroke_style(item.stroke, item.width, ())
                self.circle(item.cx + dx, item.cy + dy, item.r)
                self.paint(item.fill, item.stroke)
            elif isinstance(item, Text):
                self.text(item, dx, dy)
            elif isinstance(item, Group):
                self.draw(item.items, dx, dy)
            else:
                self.view(item, dx, dy)

    def circle(self, cx: float, cy: float, r: float) -> None:
        k = _KAPPA * r
        x, y = self.x, self.y
        self.emit(
            f"{x(cx + r)} {y(cy)} m "
            f"{x(cx + r)} {y(cy - k)} {x(cx + k)} {y(cy - r)} {x(cx)} {y(cy - r)} c "
            f"{x(cx - k)} {y(cy - r)} {x(cx - r)} {y(cy - k)} {x(cx - r)} {y(cy)} c "
            f"{x(cx - r)} {y(cy + k)} {x(cx - k)} {y(cy + r)} {x(cx)} {y(cy + r)} c "
            f"{x(cx + k)} {y(cy + r)} {x(cx + r)} {y(cy + k)} {x(cx + r)} {y(cy)} c h"
        )

    def text(self, item: Text, dx: float, dy: float) -> None:
        if item.anchor != "start" and item.font != "mono":
            raise ValueError(
                f"Text {item.text!r} is anchored at its {item.anchor} in the {item.font} role; "
                "the PDF renderer only knows the widths of the mono font. "
                "Anchor it at the start or use font='mono'."
            )
        shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[item.anchor] * mono_width(
            item.text, item.size, item.tracking
        )
        # Direction of the baseline on the page (y down) for a clockwise rotation of 0 or ±90 degrees.
        ux, uy = {0: (1.0, 0.0), 90: (0.0, 1.0), -90: (0.0, -1.0)}[item.rotate]
        x0, y0 = item.x + dx - ux * shift, item.y + dy - uy * shift
        a, b = ux, -uy  # the baseline direction in PDF space (y up)
        c, d = -b, a  # the glyphs' up direction, 90 degrees anticlockwise from the baseline
        key, _ = _FONTS[(item.font, item.bold)]
        size = item.size * PT_PER_MM
        self.emit(
            f"BT {_rgb(item.colour)} rg /{key} {_n(size)} Tf {_n(item.tracking * size)} Tc "
            f"{_n(a)} {_n(b)} {_n(c)} {_n(d)} {self.x(x0)} {self.y(y0)} Tm"
        )
        self.ops.append(_string(item.text) + b" Tj ET")

    def view(self, item: View, dx: float, dy: float) -> None:
        box = item.clip
        ox, oy = dx + item.dx, dy + item.dy
        self.emit(
            f"q {self.x(box.x + ox)} {self.y(box.y + box.height + oy)} "
            f"{_n(box.width * PT_PER_MM)} {_n(box.height * PT_PER_MM)} re W n"
        )
        self.draw(item.items, ox, oy)
        self.emit("Q")


def _page_stream(sheet: Sheet) -> bytes:
    painter = _Painter(sheet.height)
    painter.emit(f"1 1 1 rg 0 0 {_n(sheet.width * PT_PER_MM)} {_n(sheet.height * PT_PER_MM)} re f")
    painter.draw(sheet.items, 0.0, 0.0)
    return b"\n".join(painter.ops)


def render_pdf(sheets: Sequence[Sheet], *, title: str) -> bytes:
    """All sheets as one PDF, one page each.

    Args:
        sheets: The pages, in order.
        title: Document title.

    Returns:
        The PDF file's bytes (PDF 1.7, Flate-compressed content streams, no timestamps).

    Raises:
        ValueError: If there are no sheets, or a text cannot be set in a standard font.
    """
    if not sheets:
        raise ValueError("A PDF needs at least one sheet.")
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in once the pages exist
    pages = add(b"")
    info = add(
        b"<< /Title " + _text_string(title) + b" /Producer (Benchtop Lab) /Creator (benchtop real mat) >>"
    )
    fonts = {
        key: add(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /{_FONT_NAMES[key]} "
            "/Encoding /WinAnsiEncoding >>".encode()
        )
        for key in _FONT_ORDER
    }
    resources = "<< /Font << " + " ".join(f"/{key} {ref} 0 R" for key, ref in fonts.items()) + " >> >>"
    kids: list[int] = []
    for sheet in sheets:
        data = zlib.compress(_page_stream(sheet), 9)
        content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        media = f"[0 0 {_n(sheet.width * PT_PER_MM)} {_n(sheet.height * PT_PER_MM)}]"
        kids.append(
            add(
                f"<< /Type /Page /Parent {pages} 0 R /MediaBox {media} /Resources {resources} "
                f"/Contents {content} 0 R >>".encode()
            )
        )
    objects[pages - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{kid} 0 R' for kid in kids)}] /Count {len(kids)} >>".encode()
    )
    objects[catalog - 1] = (
        f"<< /Type /Catalog /Pages {pages} 0 R /ViewerPreferences << /PrintScaling /None "
        "/PickTrayByPDFSize true >> >>"
    ).encode()

    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        info,
        xref,
    )
    return bytes(out)
