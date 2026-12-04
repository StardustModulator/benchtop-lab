# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a `Sheet` as a standalone SVG whose user unit is the millimetre.

The root has `width="…mm"`, `height="…mm"` and a matching `viewBox`, so a browser or Inkscape prints it at its
true size, and every coordinate in the file is a physical distance (the tests measure the mat from it). Fonts
are named with the docs' fallback stacks (ADR-025) and are not embedded: a printed mat needs no web fonts.
"""

from __future__ import annotations

from html import escape
from itertools import count
from typing import TYPE_CHECKING, Final

from benchtop_real.mat.drawing import COLOURS, Circle, Group, Line, Rect, Text, View

if TYPE_CHECKING:
    from collections.abc import Iterator

    from benchtop_real.mat.drawing import Item, Sheet

__all__ = ["render_svg"]

_FAMILIES: Final[dict[str, str]] = {
    "display": "'Instrument Serif', 'Iowan Old Style', Charter, Georgia, serif",
    "sans": "Geist, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "mono": "'Geist Mono', ui-monospace, 'SF Mono', Menlo, Consolas, 'Courier New', monospace",
}


def _n(value: float) -> str:
    """A coordinate with at most three decimals and no trailing zeros (`12`, `12.5`, `-0.125`)."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _dash(dash: tuple[float, ...]) -> str:
    return f' stroke-dasharray="{" ".join(_n(d) for d in dash)}"' if dash else ""


def _paint(fill: str | None, stroke: str | None, width: float) -> str:
    out = f' fill="{COLOURS[fill]}"' if fill else ' fill="none"'
    if stroke:
        out += f' stroke="{COLOURS[stroke]}" stroke-width="{_n(width)}"'
    return out


def _text(item: Text) -> str:
    attrs = [
        f'x="{_n(item.x)}"',
        f'y="{_n(item.y)}"',
        f'font-family="{_FAMILIES[item.font]}"',
        f'font-size="{_n(item.size)}"',
        f'fill="{COLOURS[item.colour]}"',
    ]
    if item.bold:
        attrs.append('font-weight="600"')
    if item.anchor != "start":
        attrs.append(f'text-anchor="{item.anchor}"')
    if item.tracking:
        attrs.append(f'letter-spacing="{_n(item.tracking * item.size)}"')
    if item.rotate:
        attrs.append(f'transform="rotate({item.rotate} {_n(item.x)} {_n(item.y)})"')
    return f"<text {' '.join(attrs)}>{escape(item.text, quote=False)}</text>"


def _items(items: tuple[Item, ...], clips: Iterator[int], depth: int) -> list[str]:
    pad = "  " * depth
    out: list[str] = []
    for item in items:
        if isinstance(item, Line):
            out.append(
                f'{pad}<line x1="{_n(item.x1)}" y1="{_n(item.y1)}" x2="{_n(item.x2)}" y2="{_n(item.y2)}" '
                f'stroke="{COLOURS[item.colour]}" stroke-width="{_n(item.width)}"{_dash(item.dash)}/>'
            )
        elif isinstance(item, Rect):
            box = item.box
            out.append(
                f'{pad}<rect x="{_n(box.x)}" y="{_n(box.y)}" '
                f'width="{_n(box.width)}" height="{_n(box.height)}"'
                f"{_paint(item.fill, item.stroke, item.width)}{_dash(item.dash)}/>"
            )
        elif isinstance(item, Circle):
            out.append(
                f'{pad}<circle cx="{_n(item.cx)}" cy="{_n(item.cy)}" r="{_n(item.r)}"'
                f"{_paint(item.fill, item.stroke, item.width)}/>"
            )
        elif isinstance(item, Text):
            out.append(pad + _text(item))
        elif isinstance(item, Group):
            attrs = f' id="{escape(item.id)}"' if item.id else ""
            attrs += "".join(f' data-{key}="{escape(value)}"' for key, value in item.data)
            out.append(f"{pad}<g{attrs}>")
            if item.title:
                out.append(f"{pad}  <title>{escape(item.title, quote=False)}</title>")
            out.extend(_items(item.items, clips, depth + 1))
            out.append(f"{pad}</g>")
        else:
            out.extend(_view(item, clips, depth))
    return out


def _view(item: View, clips: Iterator[int], depth: int) -> list[str]:
    pad = "  " * depth
    clip_id = f"clip-{next(clips)}"
    box = item.clip
    return [
        f'{pad}<g transform="translate({_n(item.dx)} {_n(item.dy)})">',
        f'{pad}  <clipPath id="{clip_id}"><rect x="{_n(box.x)}" y="{_n(box.y)}" width="{_n(box.width)}" '
        f'height="{_n(box.height)}"/></clipPath>',
        f'{pad}  <g clip-path="url(#{clip_id})">',
        *_items(item.items, clips, depth + 2),
        f"{pad}  </g>",
        f"{pad}</g>",
    ]


def render_svg(sheet: Sheet) -> str:
    """The sheet as an SVG document, sized in millimetres.

    Args:
        sheet: The page to draw.

    Returns:
        UTF-8 SVG text with an SPDX header, a `<title>`, a `<desc>`, a white page and the items in order.
    """
    width, height = _n(sheet.width), _n(sheet.height)
    meta = "".join(f' data-{key}="{escape(value)}"' for key, value in sheet.meta)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        # REUSE-IgnoreStart (the generated file's header, not this module's licence)
        "<!-- SPDX-FileCopyrightText: 2026 Benchtop Lab contributors -->",
        "<!-- SPDX-License-Identifier: CC-BY-4.0 -->",
        # REUSE-IgnoreEnd
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc" '
        f'data-page="{sheet.number}" data-pages="{sheet.count}"{meta}>',
        f'  <title id="title">{escape(sheet.title, quote=False)}</title>',
        f'  <desc id="desc">{escape(sheet.description, quote=False)}</desc>',
        f'  <rect id="page" x="0" y="0" width="{width}" height="{height}" fill="{COLOURS["paper"]}"/>',
        *_items(sheet.items, count(1), 1),
        "</svg>",
    ]
    return "\n".join(lines) + "\n"
