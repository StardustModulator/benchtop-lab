#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
#
# Rebuild the docs site's vendored WOFF2 fonts from pinned upstream releases (ADR-025).
#
#   tools/subset-fonts.sh            # writes docs/assets/fonts/{instrument-serif,geist,geist-mono}/*.woff2
#
# Downloads each upstream file over HTTPS, checks its SHA-256, then subsets it with fontTools (pinned below) to
# a Latin and a Latin-Extended WOFF2. The unicode ranges match the `unicode-range` values in
# docs/assets/stylesheets/fonts.css; change both together. After a run, refresh the checksum tables in each
# UPSTREAM.md (tests/test_docs_site.py compares them with the files).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
FONTS="$ROOT/docs/assets/fonts"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

FONTTOOLS="fonttools[woff]==4.69.1"
INSTRUMENT="https://raw.githubusercontent.com/google/fonts/0b58fb370093f9a9f4ff785d94405710b79de67c/ofl/instrumentserif"
GEIST="https://github.com/vercel/geist-font/releases/download/v1.9.2/geist-font-v1.9.2.zip"

LATIN="U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2190-2199,U+2212,U+2215,U+221E,U+2248,U+2260,U+2264-2265,U+FEFF,U+FFFD"
LATIN_EXT="U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF"

fetch() { # url file sha256
  curl --fail --silent --show-error --location --proto '=https' --output "$WORK/$2" "$1"
  echo "$3  $WORK/$2" | sha256sum --check --quiet
}

fetch "$INSTRUMENT/InstrumentSerif-Regular.ttf" InstrumentSerif-Regular.ttf \
  498efd461f6ddfcb7a111bf9a565709d2085d48201d501ead960d93e84ffbb88
fetch "$INSTRUMENT/InstrumentSerif-Italic.ttf" InstrumentSerif-Italic.ttf \
  08939b8bdf534afec24ae0ef5e03f948940cd9a8fe08e7fecbad040e62327385
fetch "$GEIST" geist.zip 15f066d58dcb99fb10014a49913009fdaf41e464cfb8851a44b44e593c95d3d8
unzip -q "$WORK/geist.zip" -d "$WORK/geist"
VAR="$WORK/geist/geist-font"

subset() { # source target-pattern (%s = latin | latin-ext)
  local unicodes
  for range in latin latin-ext; do
    if [[ $range == latin ]]; then unicodes=$LATIN; else unicodes=$LATIN_EXT; fi
    # shellcheck disable=SC2059
    uvx --quiet --from "$FONTTOOLS" pyftsubset "$1" --unicodes="$unicodes" --flavor=woff2 \
      --output-file="$FONTS/$(printf "$2" "$range")" --layout-features='*' --name-IDs='*' --name-legacy \
      --name-languages='*' --notdef-outline --no-hinting --desubroutinize
  done
}

subset "$WORK/InstrumentSerif-Regular.ttf" "instrument-serif/instrument-serif-%s-normal.woff2"
subset "$WORK/InstrumentSerif-Italic.ttf" "instrument-serif/instrument-serif-%s-italic.woff2"
subset "$VAR/Geist/variable/Geist[wght].ttf" "geist/geist-%s-wght-normal.woff2"
subset "$VAR/Geist/variable/Geist-Italic[wght].ttf" "geist/geist-%s-wght-italic.woff2"
subset "$VAR/GeistMono/variable/GeistMono[wght].ttf" "geist-mono/geist-mono-%s-wght-normal.woff2"

curl --fail --silent --show-error --location --proto '=https' --output "$FONTS/instrument-serif/OFL.txt" \
  "$INSTRUMENT/OFL.txt"
cp "$VAR/OFL.txt" "$FONTS/geist/OFL.txt"
cp "$VAR/OFL.txt" "$FONTS/geist-mono/OFL.txt"
# The repository's trailing-whitespace hook strips one trailing space from each licence text; match it.
sed -i 's/[[:space:]]*$//' "$FONTS"/{instrument-serif,geist,geist-mono}/OFL.txt
( cd "$FONTS" && sha256sum instrument-serif/*.woff2 geist/*.woff2 geist-mono/*.woff2 )
