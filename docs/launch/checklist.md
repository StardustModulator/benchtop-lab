<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Launch checklist (for the owner)

Everything an agent could prepare is in this folder. Everything below that **publishes** something is the owner's
to do, after approving it in `docs/PROGRESS.md` (CLAUDE.md, "Hard rules"). No agent posts, tags, uploads or
emails. Tick items in a copy or in the PR that records the approval.

## 1. Before launch day

- [x] S68 (security and licence audit) has landed on `main` after S63–S67 (fresh-machine quickstart, nightly
      canary, editorial passes, CLI UX): landed on `main` (tip `17043af`), ADR-073.
- [ ] S70 has prepared v1.0.0 (version, changelog, release notes, `dist/sbom.cdx.json` from `make sbom`) and
      re-run `make audit` and the `pip-audit` commands in `docs/project/audit.md` on the release commit.
- [ ] Decisions that a public launch depends on, in PROGRESS.md "Blockers and decisions waiting on Shiva":
  - [ ] **D1** confirm the name "Benchtop Lab" (a rename after posting is expensive).
  - [ ] **D9** publish the docs site (GitHub Pages), so the posts can link to the lessons.
  - [ ] **D8** enable GitHub Discussions, where the posts invite questions and report cards.
  - [ ] **D12** accept the NVIDIA CUDA wheels in `uv.lock`, or move the default install to CPU torch
        (ADR-073); `docs/project/audit.md` explains both options.
  - [ ] **D6** a contact email for conduct and security reports (SECURITY.md, CODE_OF_CONDUCT.md).
  - [ ] Optional: **D4** PyPI (otherwise the posts say "install from source"), **D3** a Hugging Face account
        (needed for the HF blog post and the EnvHub Spaces), **D2** the GPU reference runs.
- [ ] Owner tags v1.0.0 and publishes the GitHub release (S70 prepares it; tagging is the owner's).

## 2. Refresh the drafts against the release

- [ ] Walk [`fact-sheet.md`](fact-sheet.md) against the tagged release. Re-check every row (in particular P7's
      unmeasured restore bar and the quickstart time) and every *Never claim* item. A number that is not in the
      fact sheet does not go in a post.
- [ ] Regenerate the assets if anything visible changed (`tools/launch_assets.py gifs`, `cards`, then `check`);
      look at each one once at full size.
- [ ] Replace every `<…>` placeholder in the drafts (release link, docs link, the owner's account names; the
      install commands are the README's quickstart, check they still match it).
      `grep -n '<[a-z]' docs/launch/drafts/v1.0-*.md` finds them.
- [ ] Follow the README's quickstart on a fresh machine and confirm it works as the posts describe.
- [ ] Every link in the drafts opens (repository, issues, docs site, release).
- [ ] Each community's current rules: Show HN guidelines, r/MachineLearning's `[P]` and self-promotion rules,
      r/robotics and r/ROS rules, the LeRobot Discord `#showcase` channel description.

## 3. Launch day (PLAN §16), in this order

| Step | Draft | Asset |
| --- | --- | --- |
| Show HN, morning US Eastern on a weekday | [`v1.0-show-hn.md`](drafts/v1.0-show-hn.md) | none (HN is text) |
| X thread | [`v1.0-x-thread.md`](drafts/v1.0-x-thread.md) | `demo-pick-place.gif`, `report-card-p3-light.png`, `demo-tour.gif` |
| LeRobot Discord `#showcase` | [`v1.0-lerobot-discord.md`](drafts/v1.0-lerobot-discord.md) | `demo-pick-place.gif` |
| r/robotics | [`v1.0-reddit.md`](drafts/v1.0-reddit.md) § r/robotics | `demo-pick-place.gif` |
| Hugging Face community blog | [`v1.0-hf-blog.md`](drafts/v1.0-hf-blog.md) | `demo-pick-place.gif`, `report-card-p3-light.png` |
| r/MachineLearning (weekend `[P]` thread), r/ROS, a day or more later | [`v1.0-reddit.md`](drafts/v1.0-reddit.md) | none |

Use the alt text from [`assets/manifest.json`](assets/manifest.json) for every image.

## 4. After posting

- [ ] Record what was posted, where and when in PROGRESS.md.
- [ ] Answer questions for the first day or two; turn bug reports into issues.
- [ ] Week +1: the technical post "Why your ACT policy looks good and still fails" (PLAN §16), only with measured
      numbers from P3, P4 and P7 (P4's thresholds stay provisional until D2; P7's restore bar until a clinic
      policy has been trained and deployed).
- [ ] Week +2: instructor outreach. Ongoing: answer LeRobot issues and forum threads where the doctor or the
      clinic genuinely helps; no link spam.
- [ ] Optional, when approved: the four GPU *help wanted* issues in `drafts/` (D2).
