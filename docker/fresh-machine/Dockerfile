# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
#
# A machine that has never seen Benchtop Lab: stock Ubuntu with only what docs/start/install.md asks a Linux
# learner to install (git, uv, and the offscreen OpenGL packages `benchtop doctor` names). No Python: uv
# downloads it, as the install guide says. The repository is not in the image; the run clones it.
# CI's fresh-machine workflow builds and runs it (docs/guides/fresh-machine.md):
#
#   docker build -t benchtop-fresh docker/fresh-machine
#   docker run --rm -v "$PWD:/src:ro" -v "$PWD/outputs/fresh-machine:/record" benchtop-fresh
#
# The run clones /src into a new folder, installs, times the quickstart and does P0 to P3 end to end
# (tools/fresh_machine.py), then writes fresh-machine.json, fresh-machine.md and the logs to /record.

# The stock image by tag on purpose: the check is "a machine set up today", so it follows Ubuntu's updates.
FROM ubuntu:24.04

# git and certificates for the clone and the downloads; the offscreen OpenGL packages from install.md (the same
# list `benchtop doctor` prints when rendering fails). Nothing else: no compilers, no ffmpeg, no Python.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
        ca-certificates git libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

# uv, as a learner installs it: one static binary (the version every CI job pins), pinned by digest too.
COPY --from=ghcr.io/astral-sh/uv:0.13.8@sha256:5cc1805e2426484abca4ad46ea783bab281fdb225fd82d8ce6d66a81254bac85 /uv /usr/local/bin/uv

# A learner's account, not root. /src is the read-only repository the run clones; git must accept it although
# another user owns it.
RUN useradd --create-home --shell /bin/bash learner \
    && mkdir /record && chown learner /record \
    && git config --system --add safe.directory '*'
USER learner
WORKDIR /home/learner

# install.md, "Linux without a display": render offscreen through EGL.
ENV MUJOCO_GL=egl

ENTRYPOINT ["uv", "run", "--no-project", "--python", "3.12", "/src/tools/fresh_machine.py", \
    "--source", "file:///src", "--workdir", "/home/learner/benchtop-lab", "--record", "/record"]
