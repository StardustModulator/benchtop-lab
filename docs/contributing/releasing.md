---
title: Releasing
description: How Benchtop Lab versions are bumped and how the changelog is generated.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Releasing

The six packages share one version number, and the changelog is generated from commit messages. Publishing
anything (a git tag, a GitHub release, a PyPI upload) needs the owner's explicit approval, recorded in
[Progress](../PROGRESS.md).
{ .lead }

## One shared version

The version lives in seven places: the workspace root `pyproject.toml` and the `__version__` of each package.
Each package also pins its sibling packages to exactly that version, so an install from PyPI can never mix
releases. `tools/bump_version.py` keeps all of them in step.

```bash
uv run python tools/bump_version.py --check    # verify everything agrees (CI runs this as a test)
uv run python tools/bump_version.py 1.1.0.dev0 # write a new version everywhere
uv lock                                        # refresh the lockfile for the new version
```

The script prints the `uv sync … --reinstall-package` command to run next (add the `--extra` you installed
with, such as `--extra cpu`, or the sync swaps your CPU PyTorch for the default CUDA build): uv keys an
editable install's metadata on its `pyproject.toml`, so a package whose file the bump did not touch would
otherwise keep reporting the old version.

Versions follow [PEP 440](https://peps.python.org/pep-0440/): `1.1.0.dev0` while a release is in development,
`1.1.0rc1` for a release candidate, `1.1.0` for the release.

## Changelog

Commits follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat(sim): …`, `fix(grade): …`).
[git-cliff](https://git-cliff.org/) groups them into `CHANGELOG.md` using `cliff.toml`:

```bash
uv run git-cliff --output CHANGELOG.md                   # regenerate, newest changes under "Unreleased"
uv run git-cliff --tag v1.0.0 --output CHANGELOG.md      # write the changelog as release 1.0.0
```

The changelog is regenerated when a release is prepared, not on every pull request. It is shown on this site
under [Project → Changelog](../project/changelog.md).

## Release checklist

The release pull request is prepared by a build session; everything that publishes is done by the owner.

**In the release pull request** (1.0.0: session S70):

1. `bump_version.py <version>`, `uv lock`, and the `uv sync` command it prints.
2. Release notes in `docs/project/releases/v<version>.md`, linked from the navigation and the Project page.
3. The pre-release checks, each recorded in the notes:

    ```bash
    make audit                                                   # REUSE, licences, gitleaks over all refs, SBOM
    uv export --frozen --all-packages --all-groups --extra cpu --format requirements.txt \
        --no-emit-workspace -o dist/req.txt && uvx pip-audit==2.10.0 --disable-pip --no-deps -r dist/req.txt
    uv build --all-packages --out-dir dist && uvx twine check --strict dist/*.whl dist/*.tar.gz
    uv run python tools/launch_assets.py check                   # launch GIFs and screenshots still current
    ```

    Repeat the `pip-audit` line without `--extra cpu` for the default flavour.
4. `git-cliff --tag v<version> --output CHANGELOG.md` as the last commit, so the changelog lists the whole
   pull request; then merge it when CI is green.

**After the owner approves**, record it in [Progress](../PROGRESS.md) as a line of its own,
`- Owner approved the v1.0.0 release on <date>.` (the release tests then stop requiring the notes to say "not
tagged"), and tag the merged release commit itself, not whatever `main` has moved on to since:

```bash
git fetch origin && git checkout <release-sha>              # the merge of the release pull request
uv run python tools/bump_version.py --check                 # must say 1.0.0
git tag -a v1.0.0 <release-sha> -m "Benchtop Lab 1.0.0" && git push origin v1.0.0
export UV_NO_SYNC=1                                         # keep the environment you installed (e.g. CPU torch)
rm -rf dist && uv build --all-packages --out-dir dist && make sbom
gh release create v1.0.0 --verify-tag dist/*.whl dist/*.tar.gz dist/sbom.cdx.json --title "Benchtop Lab 1.0.0" \
    --notes "Release notes: https://github.com/StardustModulator/benchtop-lab/blob/v1.0.0/docs/project/releases/v1.0.0.md"
```

The changelog's heading carries the date it was generated; if the tag comes later, that date stays (the
release was ready then).

The SBOM (`dist/sbom.cdx.json`, CycloneDX 1.5) is reproducible from the tagged lockfile, so the attached file
matches what CI built. Then bump `main` to the next development version (`1.1.0.dev0`) in an ordinary pull
request.

**Decisions before publishing.** A tag and a GitHub release are publishing, so the owner settles first the
decisions [Progress](../PROGRESS.md) lists as needed before it: D1 (the name), D10 (the optional LGPL
`qpsolvers`) and D12 (the NVIDIA CUDA wheels). Publishing the docs site on GitHub Pages needs D9 (the `docs.yml`
deploy job runs once `PAGES_ENABLED` is set), and PyPI packages need D4; a Trusted Publishing workflow will be
added once D4 is approved, so no token is ever stored in CI.
