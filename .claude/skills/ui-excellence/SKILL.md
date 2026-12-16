---
name: ui-excellence
description: Design system, typography, colour tokens, accessibility rules and a review checklist for every Benchtop Lab user interface (MkDocs site, grader HTML report cards, dataset-doctor reports, dashboards, landing page, charts, rich CLI output). Use before building or changing anything a person looks at.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# UI excellence: the Benchtop Lab design system

Standing rule from the owner: every interface we ship must look and read like the best university-lab and research
sites (MIT CSAIL / Stanford AI Lab project pages, Distill.pub) with Linear/Vercel-level polish. "Good enough" is a
failing grade. Calm, precise, typographically excellent, fast, accessible. No template look, no stock gradients,
no emoji decoration, no visual noise.

Principles, in priority order:
1. **Legibility first.** Text is the product. Comfortable measure, generous leading, real hierarchy.
2. **One system.** Every surface (docs, reports, CLI, charts) uses the same tokens below. No one-off colours or sizes.
3. **Honest data.** Charts show uncertainty (Wilson / bootstrap intervals), label axes with units, never truncate
   axes to exaggerate, and are readable in greyscale and by colour-blind readers.
4. **Accessible by construction.** WCAG 2.2 AA minimum, in both light and dark themes.
5. **Quiet motion.** Motion only to explain state changes, 150–250 ms, and disabled under `prefers-reduced-motion`.

## 1. Typography

Look and feel: an editorial **type-specimen** layout, after the "6 fonts behind almost every clean product" post
that the owner chose as the reference (<https://x.com/athrix_codes/status/2127262050686841286>, ADR-025): big
serif display type, small monospace uppercase eyebrow labels ("GLYPHS", "HEADLINE", "DESIGNER"), spec-sheet
key/value rows in mono, generous whitespace, warm paper backgrounds and a smooth size ramp.

Font pairing (all SIL OFL-1.1 with no Reserved Font Name, self-hosted as WOFF2 subsets; **never** load fonts from a
CDN or Google Fonts, which would be third-party tracking, see ADR-001). OFL-1.1 is permitted for font files only;
vendor them under `docs/assets/fonts/<family>/` with their `OFL.txt` and `UPSTREAM.md`, list them in NOTICE and
REUSE.toml, and rebuild them with `tools/subset-fonts.sh` (pinned upstream URLs and checksums). Satoshi and General
Sans from the same post are **not** allowed: their ITF Free Font License is not an open-source licence.

| Role | Family | Use | Fallback stack (`tokens.css`) |
| --- | --- | --- | --- |
| Display + h1/h2 | **Instrument Serif** (400 roman + italic only) | hero, page title, sections | `--font-display`: `"Instrument Serif", "Instrument Serif Fallback", "Iowan Old Style", Charter, Georgia, serif` |
| h3+, UI, nav, body prose | **Geist** (variable 100–900, roman + italic) | subsections, lesson text, tables, buttons | `--font-sans`: `"Geist", "Geist Fallback", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif` |
| Code, numbers, labels | **Geist Mono** (variable 100–900, roman only) | code, CLI, metrics, eyebrow labels, spec rows | `--font-mono`: `"Geist Mono", "Geist Mono Fallback", ui-monospace, "SF Mono", Menlo, Consolas, monospace` |

The `… Fallback` faces are metric-matched local fonts (`size-adjust` and ascent/descent overrides in `fonts.css`
over Times New Roman / Arial / Courier New or their Liberation clones), so nothing jumps when the web font arrives.
If a surface cannot embed fonts (e.g. a single-file HTML report that must stay < 1.5 MB), use the fallback stacks;
they are chosen to degrade gracefully. Subset to Latin + Latin-Extended + punctuation/math, `font-display: swap`.

Type scale: modular, ratio **1.25 (major third)**, base **17 px** (1.0625 rem) for prose, 15 px for dense UI.

| Token | Size | Line height | Family · weight | Tracking | Use |
| --- | --- | --- | --- | --- | --- |
| `--fs-display` | 3.815rem (clamp 2.25rem → 3.815rem; one step up because Instrument Serif sets small) | 1.04 | display · 400 | -0.02em | landing hero, report title |
| `--fs-h1` | 2.441rem | 1.1 | display · 400 | -0.02em | page title |
| `--fs-h2` | 1.953rem | 1.2 | display · 400 | -0.02em | section |
| `--fs-h3` | 1.563rem | 1.3 | sans · 600 | -0.01em | subsection |
| `--fs-h4` | 1.25rem | 1.4 | sans · 600 | 0 | minor heading |
| `--fs-body` | 1.0625rem | 1.65 (prose) / 1.5 (UI) | sans · 400 | 0 | body |
| `--fs-small` | 0.875rem | 1.5 | sans · 400–500 | 0.005em | captions, meta |
| `--fs-micro` | 0.75rem | 1.4 | mono · 500 | 0.08em, uppercase | eyebrows, table headers, spec keys |
| `--fs-code` | 0.9em of context | 1.55 | mono · 400 | 0 | code |

Instrument Serif has one weight: hierarchy comes from size, tight tracking (`--tracking-display`) and whitespace,
never from bold. Never set it below `--fs-h2` or in UI chrome; use its italic sparingly for one emphasised word in a
headline (`# Learn robot learning by *measuring* it`).

Specimen patterns (`theme.css`, reuse them on every surface):
- **Eyebrow label**: Geist Mono, `--fs-micro`, weight 500, uppercase, `letter-spacing: var(--tracking-label)`
  (0.08em), `--color-text-muted`. Docs: a paragraph with `{ .eyebrow }`. The same style is used for table headers,
  navigation section titles, h5/h6 and footer directions.
- **Spec rows**: a `<dl class="spec">`: each `dt` is an eyebrow label, each `dd` Geist Mono `--fs-small` in
  `--color-text`, one row per pair on a hairline `--color-border` rule, key column ≈ 10rem (stacks below 480 px).
  Use for metadata blocks: licence, versions, seed, command, hardware.

Rules:
- Measure: prose **60–75 characters** (`max-width: 68ch`). Tables and figures may break out wider (up to 1100 px),
  Distill-style.
- Vertical rhythm on a **4 px grid**; space before a heading > space after it (≈ 2:1).
- Use real typographic characters: curly quotes, en dash for ranges (10–20), em dash or spaced en dash for breaks,
  `×` for dimensions, proper minus `−` in numbers, non-breaking space between number and unit (`30 fps`, `4.5 h`).
- Numbers in tables: `font-variant-numeric: tabular-nums lining-nums`, right-aligned, consistent decimals,
  uncertainty shown as `0.82 [0.74, 0.88]` with the interval in `--color-text-muted`.
- `text-wrap: balance` on headings, `text-wrap: pretty` on paragraphs, `hanging-punctuation: first` where supported,
  hyphenation only for prose (`hyphens: auto` with `lang` set).
- Never use more than two weights on one screen besides bold emphasis. Never fake bold or italic.
- Never centre long text. Never justify without hyphenation. No ALL CAPS beyond `--fs-micro` labels.

## 2. Colour tokens

The palette comes from the same post (ADR-025): the six specimen cards are warm off-white **paper** (Instrument
Serif), **sand** (General Sans), near-black **charcoal** (Geist), **royal blue** (Satoshi), **coral** (Cal Sans) and
**sage** (Inter), each with a tonal ramp. Light theme: paper page, sand surfaces, charcoal ink. Dark theme: charcoal
page, paper ink. One accent, royal blue; sage carries success/Pass and coral carries Distinction.

Tonal ramps (`--<hue>-50` … `--<hue>-900` in `tokens.css`), sampled with PIL as band medians from the post's
images. They are primitives: components use the `--color-*` roles below, never a ramp step directly.

| Ramp | 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paper | `#F2F1EC` | `#DCDBD7` | `#C5C4C0` | `#AFAEAA` | `#989793` | `#82817D` | `#6B6A68` | `#545452` | `#3E3D3B` | `#272725` |
| sand | `#FCFCFA` | `#D9D2C8` | `#C1BBB2` | `#ABA79E` | `#948F89` | `#7E7B74` | `#67645F` | `#4F4E4A` | `#393834` | `#232220` |
| charcoal | `#EFEFEF` | `#D5D5D5` | `#BCBCBC` | `#A1A1A1` | `#878787` | `#6D6D6D` | `#535353` | `#393939` | `#1F1F1F` | `#050505` |
| blue | `#F0F2FC` | `#CDD2F4` | `#A9B2E9` | `#8291E2` | `#5F70DC` | `#3B4FD4` | `#2E40A6` | `#222D7C` | `#161E4D` | `#080D21` |
| coral | `#FDF4F1` | `#F9D8D2` | `#EEBAB1` | `#EC9F8C` | `#E8826C` | `#E0664C` | `#B4513A` | `#833B2B` | `#55271C` | `#24110D` |
| sage | `#F5F7F4` | `#DAE1D9` | `#BFCABE` | `#A4B5A2` | `#89A086` | `#6F8A6B` | `#576E54` | `#3F503F` | `#293328` | `#111610` |

Roles. Every text pairing below was measured (WCAG contrast ratio against `bg`, `surface` and `surface-raised`,
plus highlighted code lines, `==marks==` and callout tints, all in `tests/test_docs_design_tokens.py`); where a
sampled step missed 4.5:1 it was darkened (light) or lightened (dark) just enough, as the last column says.
Keep it that way when adding tokens.

| Token | Light | Dark | Contrast (light / dark, vs bg; min over bg/surface/raised) | Derived from (light / dark) |
| --- | --- | --- | --- | --- |
| `--color-bg` | `#F2F1EC` | `#1F1F1F` | – | paper-50 / charcoal-800 |
| `--color-surface` | `#E6E2DA` | `#272725` | – | sand-100 50 % over paper-50 / paper-900 |
| `--color-surface-raised` | `#FCFCFA` | `#2E2D2B` | – | sand-50 / between paper-900 and charcoal-700 |
| `--color-text` | `#1F1F1F` | `#F2F1EC` | 14.6 / 14.6 (≥ 12.2 on every surface) | charcoal-800 / paper-50 |
| `--color-text-muted` | `#4F4E4A` | `#C5C4C0` | 7.4 / 9.4 (≥ 6.4) | sand-700 / paper-200 |
| `--color-text-subtle` | `#67645F` | `#AFAEAA` | 5.2 / 7.4 (≥ 4.6 on surface) | sand-600 / paper-300 |
| `--color-border` | `#C5C4C0` | `#393939` | decorative only | paper-200 / charcoal-700 |
| `--color-border-strong` | `#7E7B74` | `#82817D` | 3.7 / 4.2 (inputs, focus-adjacent UI) | sand-500 / paper-500 |
| `--color-accent` | `#3B4FD4` | `#909CE6` | 5.7 / 6.3 (≥ 5.0) | blue-500 / blue-300 lightened |
| `--color-on-accent` | `#FFFFFF` | `#1F1F1F` | 6.5 / 6.3 on accent | white / charcoal-800 |
| `--color-link` | `#3346C4` | `#A9B2E9` | 6.6 / 8.0 (≥ 5.8) | blue-500 darkened / blue-200 |
| `--color-success` | `#4B6148` | `#A4B5A2` | 6.0 / 7.6 (≥ 5.2) | sage-600 darkened / sage-300 |
| `--color-warning` | `#8A5200` | `#E8A93B` | 5.6 / 8.0 (≥ 4.9) | ochre (not in the post) |
| `--color-danger` | `#B3245A` | `#FF8FB3` | 5.6 / 7.7 (≥ 4.9) | raspberry (not in the post) |
| `--color-focus` | `#3B4FD4` | `#909CE6` | 2 px outline + 2 px offset; ≥ 5.0 on every surface | = accent |

- Status is **never** conveyed by colour alone: pair with an icon/glyph and a word (`✓ Pass`, `▲ Merit`, `✕ Fail`).
- Grades: Fail = danger (raspberry), Pass = success (sage), Merit = accent (royal blue), Distinction = coral,
  `#A2462F` light / `#EC9F8C` dark (≥ 4.5:1). Danger is a cool raspberry, not red, so it never reads as coral.
- Tinted backgrounds for callouts: the status colour at 8 % (light) / 14 % (dark) alpha over `bg`, text stays
  `--color-text`.
- Dark mode is a first-class theme, not an inversion: honour `prefers-color-scheme`, offer a toggle that persists
  in `localStorage` (no cookies), avoid pure `#000`/`#FFF` text on bg, reduce image brightness slightly
  (`filter: brightness(.92)`) only for photos, never for charts.
- Data-visualisation palette (colour-blind safe, Okabe–Ito), in order:
  `#0072B2 #E69F00 #009E73 #D55E00 #CC79A7 #56B4E9 #F0E442 #000000` (use `#F2F1EC` instead of black in dark).
  Okabe–Ito stays for data series: under simulated deuteranopia and protanopia the post's coral and sage both
  collapse to a similar olive (`#E0664C` → `#A49549`, `#6F8A6B` → `#87826D`), so they cannot carry categories.
  Use blue-500 / coral-500 / sage-500 only as a single highlight or annotation next to neutral series, never as
  the only cue. Sequential: viridis / cividis. Diverging: `RdBu` centred on a meaningful zero. Never rainbow/jet.

## 3. Space, layout, shape

- Spacing scale (rem): `0.25 0.5 0.75 1 1.5 2 3 4 6 8` as `--space-1 … --space-10`.
- Breakpoints: 480, 768, 1024, 1280 px. Mobile first. Content column 68ch, wide column 1100 px, page max 1280 px.
- Radii: `--radius-sm: 4px` (inputs, code), `--radius-md: 8px` (cards), `--radius-lg: 12px` (hero panels). No pills
  unless it is a tag.
- Elevation: borders before shadows. One shadow token: `0 1px 2px rgb(0 0 0 / .06), 0 4px 12px rgb(0 0 0 / .06)`
  (dark: rely on `--color-surface-raised` plus a 1 px border instead).
- Hit targets ≥ 44 × 44 px on touch, ≥ 24 × 24 px on pointer (WCAG 2.5.8).

## 4. Surface-specific guidance

**MkDocs Material site** (from S04): custom palette via `extra_css` mapping the tokens above onto
`--md-*` variables for both `scheme: default` and `scheme: slate`; self-hosted fonts (`theme.font: false`);
`navigation.instant`, `navigation.sections`, `content.code.copy`, `search.suggest`; Distill-style figure captions
(`<figure>` + numbered `<figcaption>`); KaTeX for maths; admonitions restyled to the callout tokens; no
Google Analytics or any analytics plugin.

**Grader report cards and dataset-doctor reports (HTML)**: single self-contained file (inline CSS/SVG, base64
posters for videos or relative paths beside it), opens offline, works without JavaScript (JS only enhances:
sorting, theme toggle). Layout: header with task, policy, date, overall grade badge and the headline metric with
its interval; then a summary row of 3–5 key numbers; then failure-taxonomy breakdown (horizontal bar chart with
intervals); then per-split tables; then failure videos as a grid with captions; then reproducibility block (seed,
versions, command) as spec rows (§1) in Geist Mono. Title in Instrument Serif, section labels as eyebrows, paper
background and sand surfaces from the light tokens (the dark theme from the dark ones). Include `@media print`
styles (A4/Letter, no dark mode, page breaks between sections) so a report prints as a clean portfolio PDF.
Generate HTML from Jinja2 templates with autoescape on.

**Charts (matplotlib)**: one shared style module (`benchtop_core.style` or equivalent) applying the tokens:
`font.family` Geist for labels and ticks with `["Geist", "DejaVu Sans", "Arial", "sans-serif"]` (register the
vendored files with `matplotlib.font_manager.addfont`; matplotlib needs TTF/OTF, so point it at the upstream TTFs or
convert the WOFF2 with fontTools at runtime, never download), Instrument Serif only for a figure title, Geist Mono
for tick labels of numeric axes and annotations of values; figure and axes facecolor `--color-bg`, text
`--color-text`, grid `--color-border`; dark-theme variants from the dark tokens; 10–11 pt labels, no top/right
spines, light grid on y only, Okabe–Ito cycle, `svg` for web and 2× PNG for raster, `bbox_inches="tight"`,
units in axis labels, intervals as error bars or bands.
Every figure gets alt text.

**Rich CLI output**: terminals pick their own font and background, so the CLI keeps the ANSI base colours
(green/yellow/red, `dim`, `bold`) that every terminal theme remaps to stay readable; do not hard-code the hex
tokens there. Semantic styles only (`success`, `warning`, `error`, `muted`, `accent`) defined once in a
theme; honour `NO_COLOR`, `FORCE_COLOR`, non-TTY (plain text, no spinners), and terminal width; tables with
right-aligned tabular numbers; errors say what happened, likely cause, next command (CLAUDE.md). No emoji except
the status glyphs `✓ ✕ ▲ •`. Output must stay readable on both dark and light terminals.

**Landing page**: same tokens; one clear headline, one-sentence value proposition, a real screenshot/GIF of a report
card, three proof points, a copy-paste install command, then links. No dark patterns, no trackers, no cookie banner
(because no cookies). Lighthouse ≥ 95 in Performance, Accessibility, Best Practices, SEO.

## 5. Accessibility (WCAG 2.2 AA, non-negotiable)

- Text contrast ≥ 4.5:1 (≥ 3:1 for ≥ 24 px or ≥ 18.66 px bold); UI components and chart marks ≥ 3:1.
- Semantic HTML first (`header`, `nav`, `main`, `figure`, `table` with `th scope`); one `h1`; no heading skips.
- Visible focus on every interactive element (`:focus-visible` outline using `--color-focus`); full keyboard use;
  skip-to-content link.
- `lang` on `<html>`; alt text for every image and chart (describe the finding, not the pixels); captions for videos.
- Reflow at 320 px wide without horizontal scrolling (tables scroll inside their own container).
- Respect `prefers-reduced-motion` and `prefers-color-scheme`.

## 6. Verification (do it, don't assume it)

When a session builds or changes UI, before finishing:
1. Render it. For HTML/docs: take screenshots at 375, 768 and 1280 px in light **and** dark (Playwright if
   available in the dev group; otherwise headless Chromium) and look at them. Fix what looks off.
2. Run an automated accessibility check (axe-core via Playwright, or `pa11y`) when the tools are available; zero
   serious/critical violations.
3. Add tests: template renders with autoescape, report HTML contains required landmarks/sections, theme tokens file
   matches this skill, contrast of token pairs ≥ thresholds (a tiny pure-Python WCAG contrast test), CLI output
   under `NO_COLOR` has no ANSI codes.
4. Check performance: report HTML < 1.5 MB without videos, no layout shift from fonts (size-adjusted fallbacks).
5. Record screenshots of notable UI in the PR description (never commit large binaries; keep committed images
   < 300 KB, optimised; launch GIFs in `docs/launch/assets/` may reach 1 MB, ADR-074).

## 7. Review checklist (reviewer agents use this for any UI diff)

- [ ] Uses only the tokens above (no stray hex values, font sizes or spacing).
- [ ] Font pairing and type scale applied; prose measure 60–75ch; headings balanced; tabular numbers in tables.
- [ ] Typographic details correct (quotes, dashes, minus, units with non-breaking space).
- [ ] Light and dark themes both designed and checked; no unreadable chart or image in dark mode.
- [ ] Contrast meets AA for all text and ≥ 3:1 for UI/chart elements; status never colour-only.
- [ ] Keyboard navigable, visible focus, semantic landmarks, alt text, captions, `lang` set.
- [ ] Responsive at 320/375/768/1280 px; no horizontal page scroll.
- [ ] Charts: units, honest axes, uncertainty shown, colour-blind-safe palette, alt text.
- [ ] Works offline, no CDN fonts, no trackers/analytics, no cookies.
- [ ] Reduced motion respected; motion purposeful and short.
- [ ] CLI: honours NO_COLOR / non-TTY / width; semantic theme; readable errors.
- [ ] Screenshots (light + dark, mobile + desktop) were taken and inspected; a11y check run or its absence noted.
- [ ] Would this hold up next to a Distill.pub article or a Stanford/MIT lab project page? If not, it is not done.
