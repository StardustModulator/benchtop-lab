<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Launch drafts (never posted)

Drafts of announcements, written by the build sessions for the owner to edit and post, or not. Nothing in this
folder is posted anywhere by an agent: publishing needs the owner's explicit approval, recorded in
`docs/PROGRESS.md` (CLAUDE.md, "Hard rules"). The folder is excluded from the docs site (`exclude_docs` in
`mkdocs.yml`), so a draft cannot go public by accident when the site is published.

| File | Where it would go | When | Status |
| --- | --- | --- | --- |
| `v0.1-lerobot-discord-showcase.md` | LeRobot Discord, `#showcase` | After the owner tags v0.1.0 (PLAN §16) | Draft, not posted |
| `v0.1-hf-forum.md` | Hugging Face forum, LeRobot category | Same | Draft, not posted |
| `help-wanted-gpu-p4.md` | An issue on this repository, label *help wanted* | When the owner approves (S40, ADR-051) | Draft, not opened |
| `help-wanted-gpu-p5.md` | Same | Same | Draft, not opened |
| `help-wanted-gpu-p6.md` | Same | Same | Draft, not opened |
| `help-wanted-gpu-p3-act-state.md` | Same | Same | Draft, not opened |

The four *help wanted* drafts ask for the GPU reference runs that would calibrate P3's ACT-state and P4–P6's
thresholds, which stay provisional because the build has no GPU account (D2). Each draft's first comment holds
the `gh issue create` command that opens it.

Before posting, check each draft against the [v0.1.0 release notes](../../project/releases/v0.1.0.md): every
number and feature in a draft has to be true of the tagged release. Replace the `<…>` placeholders (the release
link, and the docs link if decision D9 has published the site).
