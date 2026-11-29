# Changelog

All notable changes to Benchtop Lab are listed here, newest first. The file is generated from the commit history
with [git-cliff](https://git-cliff.org/); do not edit it by hand. Versions follow
[PEP 440](https://peps.python.org/pep-0440/) and the six packages always share one version.


## Unreleased

### Features

- **sim:** Vendor Menagerie SO-101 at a pinned commit with joint limits table
- **sim:** Add the LeRobot units to actuator target conversion
- **sim:** Add scene specs and the MjSpec scene builder
- **core:** Add LeRobot 0.7 compat layer with contract tests
- **tools:** Shared-version bump script and built-site privacy and landmark check

### Fixes

- **cli:** Make NO_COLOR strip every ANSI code and treat FORCE_COLOR=0 as off
- **cli:** Apply one colour policy to help screens and isolate CLI tests
- **sim:** Address review of the scene builder and SO-101 constants
- **doctor:** Satisfy ruff on the recovered WIP and silence the MPS probe warning on virtual Macs
- **compat:** Return image-dtype camera frames as HWC uint8 and leave cameras out without images
- **doctor:** Import LeRobot, measure memory honestly and harden the render probe
- **doctor:** ASCII output for streams that cannot encode Unicode and a stacked layout below 60 columns
- **doctor:** Suggest reinstalling torch instead of an extra that the next uv run undoes; record the review
- **docs:** REUSE annotations for vendored fonts and hook findings on the S04 checkpoint
- **docs:** Self-host KaTeX fonts and fix what axe-core and screenshots found

### Documentation

- Phase 2 plan, architecture, milestones and Claude Code setup
- Add UI excellence standing rule, ui-excellence skill and reviewer checks
- **adr:** Accept ADR-004 and record ADR-010 on copyleft dev tools
- Record S01 in PROGRESS and update CONTRIBUTING setup note
- **sim:** Document the scene builder and vendored model in the package README
- Record S05 in PROGRESS
- **progress:** Record S03 and drop the empty-suite guards from make test-slow/test-render
- **progress:** S03 test counts after the rebase onto S05
- **readme:** Status under construction, docs badge and how to preview the site
- **progress:** Record S04 after rebasing onto S03 and S05

### Refactoring

- **doctor:** Import MuJoCo in the render probe and split the checks from the probes

### Tests

- **sim:** Check units against the official Space and run docstring examples
- **doctor:** Cover every check passing and failing, the render protocol and the CLI
- **docs:** Site config, navigation, privacy, design tokens, CLI hook and changelog

### Build and CI

- Add uv workspace with six src-layout packages and the benchtop CLI
- Add GitHub Actions gate, nightly matrix and repository hygiene files
- Address review of workflows, templates and config tests
- **lab:** Pin mujoco to the 4.0 series like benchtop-sim
- **docs:** Strict docs build on every PR, Pages deploy from main, nightly lychee link check

### Maintenance

- Add pre-commit hooks, REUSE licensing metadata and Makefile
- Address review of tooling config
- Clarify duplicate-conftest hint and complete S01 licence record
- **claude:** Work within the usage budget and plan for nightly builds
- **claude:** Run every session and subagent on Opus 5.5 at high effort; owner-driven schedule
- Let reuse and gitleaks scan the vendored SO-101 files

### wip

- **S03:** Runner checkpoint after five_hour usage limit (hooks skipped)
- **S03:** Runner checkpoint after paused (claude exit 143)
- **S04:** Runner checkpoint after five_hour usage limit (hooks skipped)
