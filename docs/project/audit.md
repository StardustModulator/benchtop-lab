---
title: "Security and licence audit"
description: "The S68 audit of Benchtop Lab: REUSE licensing of every file, the licence of every locked dependency, a secret scan of the whole git history, a CycloneDX SBOM and a vulnerability scan."
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Audit · S68
{ .eyebrow }

# Security and licence audit

Before v1.0, every file in the repository, every package in the lockfile and every commit in the history was
checked: does each file say who wrote it and under which licence, may we depend on each package, has a secret
ever been committed, and does any locked package have a known vulnerability. Every check below is clean. Two
groups of dependencies carry licences outside the allowlist and wait on a decision from the project owner;
nothing in them is vendored, imported or redistributed by Benchtop Lab.
{ .lead }

<dl class="spec">
<dt>Audited</dt><dd>15 Dec 2026, <code>main</code> at <code>cb1813a</code> plus this session's <code>setuptools</code> fix (provisional: re-run once S63–S67 land)</dd>
<dt>Files</dt><dd>1,175 files checked by REUSE</dd>
<dt>Dependencies</dt><dd>173 packages in <code>uv.lock</code> (183 entries; torch and friends appear once per wheel flavour)</dd>
<dt>History</dt><dd>1,031 commits on every ref, about 26&nbsp;MB of patches</dd>
<dt>Tools</dt><dd>reuse 6.3.0 · gitleaks 8.30.1 · uv 0.13.8 · pip-audit 2.10.0</dd>
<dt>Re-run</dt><dd><code>make audit</code> (and <code>uvx pip-audit</code> as below)</dd>
</dl>

## Results at a glance

Each section below gives the command that produced its result; `make audit` runs all but the vulnerability scan.

| Check | Result |
| --- | --- |
| File licensing (REUSE 3.3) | ✓ Compliant: 1,175 / 1,175 files with copyright and licence; 3 licences used (Apache-2.0, CC-BY-4.0, OFL-1.1), none missing or unused |
| Dependency licences | ✓ 141 allowed, 32 under an owner exception (D10, D12), 0 violations, 0 policy problems |
| Secrets in history | ✓ No leaks in 1,031 commits; no allowlist or baseline is used |
| Known vulnerabilities | ✓ None after this session's fix (was: `setuptools` 81.0.0, two advisories) |
| SBOM | ✓ CycloneDX 1.5, 183 components, every one with a licence; byte-for-byte reproducible from the same lock and environment |
| Vendored files | ✓ 23 SO-101 model files match `SHA256SUMS`; no compiled binaries tracked |

## File licensing

`reuse lint` checks that every file names its copyright holder and licence, either in an SPDX header or through
`REUSE.toml` for files that cannot carry one (lockfiles, JSON, notebooks, generated figures). Code is Apache-2.0
and written content CC BY 4.0 (ADR-003); the vendored fonts keep SIL OFL-1.1 and the Menagerie SO-101 model keeps
Apache-2.0, each with its upstream licence file and an entry in `NOTICE`. REUSE is GPL-3.0-or-later, so it runs
as an isolated tool through `uvx` and pre-commit and never enters `uv.lock` (ADR-010).

The vendored model is unchanged from upstream: `sha256sum -c SHA256SUMS` in
`packages/benchtop-sim/src/benchtop_sim/assets/robotstudio_so101/` verifies all 23 files, and `git ls-files` lists
no compiled binaries (`.so`, `.dll`, `.dylib`, `.exe`, `.whl`, `.jar`).

```text
$ make reuse
* Files with copyright information: 1175 / 1175
* Files with license information: 1175 / 1175
Congratulations! Your project is compliant with version 3.3 of the REUSE Specification :-)
```

## Dependency licences

`tools/license_audit.py` gives every package in `uv.lock` an SPDX licence expression and checks it against the
allowlist in `tools/license_policy.toml` (ADR-071). It walks the lockfile, not the installed packages, so no
locked package can be missed. A licence comes from the first of these that applies:

1. an override in the policy, for exact package names, with the evidence it was read from (19 overrides, one
   listing the 30 NVIDIA wheels; most exist because a package's metadata says only “BSD”);
2. the package's `License-Expression`;
3. its `License` field, when that is SPDX or a well-known name;
4. its classifiers, when they all name the same licence.

A field that names something the policy does not recognise fails rather than falling back to a weaker one, and
a copyleft word anywhere in a package's own licence fields fails it even when another field looks permissive.
Two limits are worth knowing. The CUDA wheels are not installed in CI, so there their licence is the policy's
override alone. The CUDA 13 set was checked against its own metadata on this audit's machine (the default sync
installs it); the CUDA 12 set of the `cu` extra was not installed anywhere, so its licence rests on the
override's evidence, the same vendor and licence as the CUDA 13 set. And a
package locked at several versions (torch, once per wheel flavour) is judged by its installed version; the
audit says so in its output.

The allowlist is CLAUDE.md's (Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, PSF-2.0, MPL-2.0) plus four
permissive ids that locked packages declare: MIT-CMU (Pillow), BSL-1.0 and Zlib (inside torch's expression),
CNRI-Python (regex), and the LLVM exception (torch). An expression `A OR B` passes if one side does; `A AND B` needs both.
The table groups the locked packages by resolved licence (`uv run python tools/license_audit.py --summary`);
the fold-out under it lists every name.

| Licence (SPDX) | Packages | Status |
| --- | ---: | --- |
| `MIT` | 58 | ✓ Allowed |
| `Apache-2.0` | 34 | ✓ Allowed |
| `LicenseRef-NVIDIA-Proprietary` | 31 | ▲ Owner exception, D12 (ADR-071) |
| `BSD-3-Clause` | 28 | ✓ Allowed |
| `BSD-2-Clause` | 5 | ✓ Allowed |
| `ISC` | 5 | ✓ Allowed |
| `MPL-2.0` | 3 | ✓ Allowed |
| `PSF-2.0` | 2 | ✓ Allowed |
| `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` | 1 | ✓ Allowed |
| `Apache-2.0 AND CNRI-Python` | 1 | ✓ Allowed |
| `Apache-2.0 OR BSD-2-Clause` | 1 | ✓ Allowed |
| `LGPL-3.0-or-later` | 1 | ▲ Owner exception, D10 (ADR-016) |
| `MIT OR Apache-2.0` | 1 | ✓ Allowed |
| `MIT-CMU` | 1 | ✓ Allowed |
| `MPL-2.0 AND MIT` | 1 | ✓ Allowed |

??? note "Every locked package, by licence"

    **`MIT`** (58): annotated-doc, annotated-types, anyio, ast-serialize, attrs, backrefs, cfgv, charset-normalizer, daqp, draccus, einops, execnet, farama-notifications, filelock, glfw, gymnasium, h11, identify, iniconfig, jsonschema, jsonschema-specifications, librt, markdown-it-py, mdurl, mergedeep, mkdocs-get-deps, mkdocs-material, mkdocs-material-extensions, mypy, mypy-extensions, paginate, platformdirs, pluggy, pre-commit, pydantic, pydantic-core, pymdown-extensions, pytest, pytest-cov, pytest-xdist, python-discovery, pytz, pyyaml, pyyaml-env-tag, referencing, rich, rpds-py, ruff, setuptools, termcolor, toml, triton, typer, typing-inspect, typing-inspection, urllib3, virtualenv, zipp

    **`Apache-2.0`** (34): accelerate, benchtop-core, benchtop-data, benchtop-grade, benchtop-lab, benchtop-real, benchtop-sim, cmake, coverage, cuda-bindings, cuda-pathfinder, datasets, diffusers, ghp-import, hf-xet, huggingface-hub, importlib-metadata, lazy-importer, lerobot, mink, mujoco, mujoco-core, mujoco-studio, mujoco-studio-wasm, opencv-python-headless, pyarrow, requests, safetensors, sortedcontainers, types-jsonschema, types-psutil, types-pyyaml, tzdata, watchdog

    **`LicenseRef-NVIDIA-Proprietary`** (31): cuda-toolkit, nvidia-cublas, nvidia-cublas-cu12, nvidia-cuda-cccl, nvidia-cuda-cupti, nvidia-cuda-cupti-cu12, nvidia-cuda-nvrtc, nvidia-cuda-nvrtc-cu12, nvidia-cuda-runtime, nvidia-cuda-runtime-cu12, nvidia-cudnn-cu12, nvidia-cudnn-cu13, nvidia-cufft, nvidia-cufft-cu12, nvidia-cufile, nvidia-cufile-cu12, nvidia-curand-cu12, nvidia-cusolver, nvidia-cusolver-cu12, nvidia-cusparse, nvidia-cusparse-cu12, nvidia-cusparselt-cu12, nvidia-cusparselt-cu13, nvidia-nccl-cu12, nvidia-nccl-cu13, nvidia-nvjitlink, nvidia-nvjitlink-cu12, nvidia-nvshmem-cu12, nvidia-nvshmem-cu13, nvidia-nvtx, nvidia-nvtx-cu12

    **`BSD-3-Clause`** (28): av, babel, click, cloudpickle, colorama, dill, fsspec, httpcore, httpx, idna, jinja2, jsonlines, markdown, markupsafe, mpmath, multiprocess, networkx, nodeenv, numpy, pandas, psutil, pyopengl, python-dateutil, scipy, sympy, torchcodec, torchvision, websockets

    **`BSD-2-Clause`** (5): grimp, import-linter, mkdocs, pygments, xxhash

    **`ISC`** (5): griffelib, mkdocs-autorefs, mkdocstrings, mkdocstrings-python, shellingham

    **`MPL-2.0`** (3): certifi, hypothesis, pathspec

    **`PSF-2.0`** (2): distlib, typing-extensions

    **`Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`** (1): torch

    **`Apache-2.0 AND CNRI-Python`** (1): regex

    **`Apache-2.0 OR BSD-2-Clause`** (1): packaging

    **`LGPL-3.0-or-later`** (1): qpsolvers

    **`MIT OR Apache-2.0`** (1): git-cliff

    **`MIT-CMU`** (1): pillow

    **`MPL-2.0 AND MIT`** (1): tqdm

173 locked packages: 141 allowed, 32 under an owner exception, 0 violations, 0 policy problems.

### Waiting on the owner

These are the only packages outside the allowlist. They are recorded as exceptions in the policy file, each
naming its open decision, so they pass the check without being hidden; if either decision is "no", the
exception is removed and the check fails until the packages are gone.

| Packages | Licence | Why they are in the lock | Decision |
| --- | --- | --- | --- |
| `qpsolvers` | LGPL-3.0-or-later | Needed by mink, the comparison IK solver of P1, through the optional extra `benchtop-sim[mink]` and the dev group. The default install has no LGPL code. | D10 (ADR-016) |
| `cuda-toolkit` and 30 `nvidia-*` wheels | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) | PyTorch's own Linux wheels on PyPI depend on the CUDA 13 set, and the `cu` extra's cu126 index on the CUDA 12 set. Installed unmodified, never vendored or imported by us; the `cpu` extra installs none of them. | D12 (ADR-071), new |

### Bundled native code

Some wheels carry third-party native libraries under their own licences, listed in the wheel's licence file:
NumPy bundles lapack-lite (BSD-3-Clause), dragon4 (MIT), libdivide (Zlib) and OpenBLAS (BSD-3-Clause); SciPy
bundles OpenBLAS and the GCC runtime library `libgfortran` (GPL-3.0-or-later with the GCC Runtime Library
Exception, which covers programs that link to it); PyAV's wheels bundle FFmpeg under the LGPL, which PLAN §11
already notes. None of these is copied into this repository.

## Secrets

gitleaks 8.30.1 scanned the patches of all 1,031 commits on every branch and tag the clone could see, with its
default rules, and found nothing. The repository has no gitleaks allowlist or baseline file, so nothing was waved
through. The same scan runs in CI on every pull request (full history), and a pre-commit hook scans staged
changes. Tokens are read only from the environment, and `.gitignore` excludes `.env*`, `*.pem`, `*.key`,
`.pypirc` and `hf_token*`.

```text
$ make secrets GITLEAKS=~/.cache/pre-commit/<repo>/golangenv-system/bin/gitleaks
INF 1031 commits scanned.
INF scanned ~26006530 bytes (26.01 MB) in 4.27s
INF no leaks found
```

## Known vulnerabilities

pip-audit 2.10.0 checked the pinned versions from `uv export` against the PyPA advisory database, once for CI's
`cpu` flavour (133 packages) and once for the default flavour with PyPI's torch (152 packages); the `cu` extra's
torch 2.14.1 was checked on its own. The first run found two advisories in `setuptools` 81.0.0 (pip-audit
printed three lines: PYSEC-2026-3447 came from two feeds), which LeRobot and torch pull in: PYSEC-2026-3447, alias CVE-2026-59890 (`MANIFEST.in` excludes could be bypassed with Unicode file names when
building an sdist) and GHSA-xmj3-9gf7-h52w (a Windows-only path escape when installing a legacy wheel). Neither
path is used by Benchtop Lab, but the fix was free: the lock now pins `setuptools` 84.2.1, inside LeRobot
0.7's `<85` range, and the second run found nothing.

```text
$ uv export --frozen --all-packages --all-groups --extra cpu --format requirements.txt --no-emit-workspace -o req.txt
$ uvx pip-audit==2.10.0 --disable-pip --no-deps -r req.txt
No known vulnerabilities found
```

This scan is a point-in-time check, not a CI gate: new advisories appear daily and would turn unrelated pull
requests red. Re-run it before each release.

## Software bill of materials

`make sbom` writes `dist/sbom.cdx.json`, a CycloneDX 1.5 document with 183 components (every locked
package version, the workspace members included) and their version, package URL, download URLs, SHA-256 hashes, the dependency graph and, added by `tools/sbom.py`, each
component's licence. It has no timestamp and its serial number derives from the lockfile's hash, so the same
`uv.lock`, uv version and synced environment always give the same file. It is a build artefact, not a committed
file: CI checks that it builds on every run, it refuses to build while the licence audit fails, and the v1.0
release is to attach it.

## Reproducing this audit

```bash
uv sync --all-packages --all-groups   # installs the metadata the licence check reads
make audit                            # reuse lint, licence allowlist, gitleaks over history, SBOM
```

When `make licenses` fails, it names the package, the licence it found and why it failed. Read the package's
licence file, then either add an override with that evidence to `tools/license_policy.toml` or, for a licence
outside the allowlist, ask the owner for a decision; never widen the allowlist to make a check pass.
