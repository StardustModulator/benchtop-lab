# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
#
# Convenience targets. Each one is a thin wrapper over the commands in CLAUDE.md "The gate".

.DEFAULT_GOAL := help
.PHONY: help setup lint format type test test-slow test-render test-all benchmark hooks docs reuse licenses sbom \
	secrets audit envhub gate

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

setup: ## Install every package and dev tool, then the git hooks
	uv sync --all-packages --all-groups
	uv run pre-commit install

lint: ## Lint, format check and import contracts
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

format: ## Apply ruff fixes and formatting
	uv run ruff check --fix .
	uv run ruff format .

type: ## Strict type check
	uv run mypy

test: ## Fast tests with the coverage gate (excludes slow, render, network, gpu, hardware)
	uv run pytest -q --cov --cov-fail-under=85

# Both suites have tests now (S03), so an empty selection (pytest exit code 5) fails the target.
# SLOW_ARGS narrows it to some test paths (CI's slow job runs it in shards); --durations shows where time goes.
test-slow: ## Slow suite (LeRobot training/eval, long simulations)
	uv run pytest -q -m "slow" --durations=15 $(SLOW_ARGS)

test-render: ## Render suite (needs offscreen OpenGL; MUJOCO_GL defaults to egl)
	MUJOCO_GL=$${MUJOCO_GL:-egl} uv run pytest -q -m "render"

test-all: test test-slow test-render ## Fast tests plus the slow and render suites

# The nightly benchmark job runs this; the thresholds file records the same command (S64, ADR-072).
BENCHMARK_THRESHOLDS ?= baselines/performance/nightly-ubuntu.json
benchmark: ## Throughput vs the nightly regression thresholds (needs offscreen OpenGL)
	MUJOCO_GL=$${MUJOCO_GL:-egl} uv run python -m benchtop_sim.benchmark --steps 5000 --resets 300 \
		--render-steps 60 --thresholds $(BENCHMARK_THRESHOLDS)

# The hooks skipped here have their own targets and CI jobs; gitleaks's hook only scans staged changes.
hooks: ## File hygiene and workflow lint (pre-commit hooks not covered by lint, type or reuse)
	SKIP=ruff-check,ruff-format,mypy,lint-imports,reuse,gitleaks uv run pre-commit run --all-files --show-diff-on-failure

reuse: ## REUSE licensing check (isolated external tool, ADR-010)
	uvx --from 'reuse[charset-normalizer]==6.3.0' reuse lint

licenses: ## Check every package in uv.lock against the licence allowlist (tools/license_policy.toml)
	uv run python tools/license_audit.py

sbom: ## Write the CycloneDX SBOM with licences to dist/sbom.cdx.json
	uv run python tools/sbom.py

# CI runs the same scan with a checksum-verified gitleaks (.github/workflows/ci.yml); locally use the one pre-commit
# installs or any gitleaks 8.x on PATH (GITLEAKS=/path/to/gitleaks).
GITLEAKS ?= gitleaks
secrets: ## Scan the whole git history (every ref) for secrets with gitleaks
	@command -v $(GITLEAKS) >/dev/null || { echo "gitleaks not found. Install gitleaks 8.x or set GITLEAKS=/path/to/gitleaks (pre-commit keeps one under ~/.cache/pre-commit)."; exit 2; }
	$(GITLEAKS) git --redact --no-banner --log-opts="--all" .

audit: reuse licenses secrets sbom ## The security and licence audit (docs/project/audit.md)

docs: ## Build the docs site strictly and check it for external requests and missing landmarks
	uv run mkdocs build --strict
	uv run python tools/check_site.py site

envhub: ## Export every task to ./envhub/<task> (git-ignored EnvHub folders; replaces earlier exports)
	uv run benchtop envs export --all --out envhub --overwrite

gate: lint type test ## The default local gate
