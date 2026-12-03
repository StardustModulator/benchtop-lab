# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
#
# Benchtop Lab grader for instructors: `benchtop grade PROJECT --batch /submissions --out /grades`
# (PLAN §7.6; how to run it: docs/guides/batch-grading.md). Build from the repository root:
#
#   docker build -f docker/grader/Dockerfile -t benchtop-grader .
#
# Run every submission with no network, a read-only root file system and read-only submissions:
#
#   docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --user "$(id -u):$(id -g)" \
#     --security-opt no-new-privileges --pids-limit 512 \
#     -v "$PWD/submissions:/submissions:ro" -v "$PWD/grades:/grades" \
#     benchtop-grader p3_first_policy --batch /submissions --out /grades
#
# The image holds the exact locked dependencies (uv.lock, CPU PyTorch) and the project rubrics; it downloads
# nothing at run time. Episodes render with OSMesa (software OpenGL), so it needs no GPU and no display.

FROM python:3.12-slim-bookworm

# Offscreen OpenGL for episode videos: OSMesa (software) and EGL, plus the GL runtime MuJoCo loads.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libosmesa6 libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/benchtop

WORKDIR /benchtop
COPY . /benchtop
# The locked environment only (--frozen: uv.lock is not re-resolved), without dev tools, with CPU PyTorch.
RUN uv sync --frozen --no-dev --all-packages --extra cpu \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin grader

ENV PATH=/opt/benchtop/bin:$PATH \
    HOME=/tmp \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib

USER grader
ENTRYPOINT ["benchtop", "grade"]
CMD ["--help"]
