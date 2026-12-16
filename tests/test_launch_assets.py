# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/launch_media.py, tools/launch_assets.py and the launch kit (S69): frame sampling, GIF encoding,
budgets, the Chrome command and its failures, the manifest check, and the committed assets and drafts."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from launch_assets import CARDS, DEFAULT_OUT, GIFS, chrome_args, find_chrome, main, screenshot
from launch_media import (
    GIF_BUDGET,
    GUTTER,
    GUTTER_RGB,
    PNG_BUDGET,
    TOTAL_BUDGET,
    budget_problems,
    compose,
    encode_gif,
    frame_ms,
    manifest_problems,
    sample,
    sha256,
)

if TYPE_CHECKING:
    import numpy.typing as npt

ROOT = Path(__file__).resolve().parents[1]
DRAFTS = ROOT / "docs" / "launch" / "drafts"
# REUSE-IgnoreStart (the drafts' header, not this module's licence)
CONTENT_HEADER = "<!-- SPDX-License-Identifier: CC-BY-4.0 -->"
# REUSE-IgnoreEnd


def _frames(n: int, h: int = 4, w: int = 6) -> list[npt.NDArray[np.uint8]]:
    return [np.full((h, w, 3), 20 * i % 256, dtype=np.uint8) for i in range(n)]


# sample -----------------------------------------------------------------------------------------------------


def test_sample_with_stride_one_keeps_every_frame() -> None:
    frames = _frames(5)
    assert len(sample(frames, 1)) == 5


@pytest.mark.parametrize(
    ("n", "stride", "expected"), [(10, 3, [0, 3, 6, 9]), (11, 3, [0, 3, 6, 9, 10]), (1, 4, [0])]
)
def test_sample_always_ends_on_the_last_frame(n: int, stride: int, expected: list[int]) -> None:
    frames = _frames(n)
    picked = sample(frames, stride)
    assert [int(f[0, 0, 0]) for f in picked] == [20 * i % 256 for i in expected]


def test_sample_of_nothing_is_nothing() -> None:
    assert sample([], 2) == []


def test_sample_rejects_a_stride_below_one() -> None:
    with pytest.raises(ValueError, match="stride"):
        sample(_frames(3), 0)


# compose ----------------------------------------------------------------------------------------------------


def test_compose_puts_views_side_by_side_with_a_paper_gutter() -> None:
    left = np.zeros((4, 6, 3), np.uint8)
    right = np.full((4, 5, 3), 255, np.uint8)
    out = compose([left, right])
    assert out.shape == (4, 6 + GUTTER + 5, 3)
    assert tuple(out[0, 6]) == GUTTER_RGB
    assert (out[:, :6] == 0).all()
    assert (out[:, 6 + GUTTER :] == 255).all()


def test_compose_of_one_view_is_that_view() -> None:
    view = _frames(1)[0]
    assert (compose([view]) == view).all()


def test_compose_refuses_no_views_and_mismatched_heights() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compose([])
    with pytest.raises(ValueError, match="same height"):
        compose([np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8)])


# encode_gif -------------------------------------------------------------------------------------------------


def test_encode_gif_loops_with_the_frame_duration_and_holds_the_last_frame() -> None:
    data = encode_gif(_frames(6), delay_ms=100, colors=16, hold_frames=3)
    image = Image.open(io.BytesIO(data))
    assert image.format == "GIF"
    assert image.info["loop"] == 0
    assert image.size == (6, 4)
    # Identical held frames may be merged by the encoder, so count the frames' total duration instead.
    total = 0
    for index in range(getattr(image, "n_frames", 1)):
        image.seek(index)
        total += image.info["duration"]
    assert total == 100 * (6 + 3)


def test_encode_gif_keeps_late_colours_in_its_shared_palette() -> None:
    frames = [np.zeros((4, 4, 3), np.uint8) for _ in range(20)]
    frames[-1] = np.full((4, 4, 3), (200, 30, 30), np.uint8)  # a colour only the last frame has
    image = Image.open(io.BytesIO(encode_gif(frames, delay_ms=50, colors=4)))
    image.seek(getattr(image, "n_frames", 1) - 1)
    red, green, blue = image.convert("RGB").getpixel((0, 0))  # type: ignore[misc]
    assert red > 150
    assert green < 80
    assert blue < 80


@pytest.mark.parametrize("colors", [1, 257])
def test_encode_gif_rejects_an_impossible_palette(colors: int) -> None:
    with pytest.raises(ValueError, match="colors"):
        encode_gif(_frames(2), delay_ms=50, colors=colors)


def test_encode_gif_needs_frames() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        encode_gif([], delay_ms=50, colors=8)


# budgets ----------------------------------------------------------------------------------------------------


def test_budgets_pass_files_at_their_limit() -> None:
    assert budget_problems({"a.gif": GIF_BUDGET, "b.png": PNG_BUDGET, "manifest.json": 10}) == []


@pytest.mark.parametrize(("name", "size"), [("a.gif", GIF_BUDGET + 1), ("b.png", PNG_BUDGET + 1)])
def test_a_file_over_its_budget_is_named(name: str, size: int) -> None:
    (problem,) = budget_problems({name: size})
    assert name in problem
    assert "over its budget" in problem


def test_the_folder_total_has_its_own_budget() -> None:
    sizes = {f"{i}.gif": GIF_BUDGET for i in range(TOTAL_BUDGET // GIF_BUDGET + 1)}
    assert budget_problems(sizes) == [
        f"the assets total {sum(sizes.values()):,} bytes, over the budget of {TOTAL_BUDGET:,}"
    ]


def test_the_budgets_fit_the_large_file_guard() -> None:
    hook = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    match = re.search(r"--maxkb=(\d+)", hook)
    assert match is not None
    assert max(GIF_BUDGET, PNG_BUDGET) <= int(match.group(1)) * 1000


# Chrome -----------------------------------------------------------------------------------------------------


def test_chrome_args_screenshot_a_local_file_at_the_viewport(tmp_path: Path) -> None:
    page, png = tmp_path / "report.html", tmp_path / "shot.png"
    args = chrome_args("chrome", page, png, width=390, height=800, dark=False)
    assert args[0] == "chrome"
    assert "--headless=new" in args
    assert "--window-size=390,800" in args
    assert f"--screenshot={png}" in args
    assert args[-1] == page.resolve().as_uri()
    assert args[-1].startswith("file://")
    assert "--force-dark-mode" not in args
    assert not any(arg.startswith("--user-data-dir") for arg in args)


def test_chrome_args_ask_for_the_dark_theme(tmp_path: Path) -> None:
    args = chrome_args("chrome", tmp_path / "r.html", tmp_path / "s.png", width=1, height=1, dark=True)
    assert "--force-dark-mode" in args


def test_find_chrome_explains_a_missing_explicit_path(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"(?s)Cause: .*Next: "):
        find_chrome(str(tmp_path / "nope"))


def test_find_chrome_accepts_an_existing_explicit_file(tmp_path: Path) -> None:
    chrome = tmp_path / "chrome"
    chrome.write_text("", encoding="utf-8")
    assert find_chrome(str(chrome)) == str(chrome)


def test_find_chrome_explains_when_none_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("launch_assets.shutil.which", lambda _name: None)
    with pytest.raises(SystemExit, match=r"(?s)No Chrome or Chromium found.*Cause: .*Next: "):
        find_chrome()


def test_find_chrome_takes_the_first_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "launch_assets.shutil.which", lambda name: f"/bin/{name}" if name == "chromium" else None
    )
    assert find_chrome() == "/bin/chromium"


def test_frame_ms_is_a_delay_a_gif_can_store() -> None:
    assert frame_ms(2, 30) == 70  # 66.7 ms rounds to the GIF's 10 ms ticks
    assert frame_ms(3, 30) == 100
    assert frame_ms(1, 1000) == 10  # never zero, which viewers would play as "as fast as possible"
    with pytest.raises(ValueError, match="at least 1"):
        frame_ms(0, 30)


def test_a_screenshot_that_chrome_never_writes_is_explained(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"(?s)wrote no screenshot \(exit status 1.*Cause: .*Next: "):
        screenshot(["false"], tmp_path / "shot.png")


def test_a_chrome_that_succeeds_without_a_file_is_explained(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"(?s)wrote no screenshot \(exit status 0.*Cause: "):
        screenshot(["true"], tmp_path / "shot.png")


def test_a_hanging_chrome_is_stopped_and_explained(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"(?s)took over 0.2 s.*Cause: .*hung.*Next: "):
        screenshot(["sleep", "5"], tmp_path / "shot.png", timeout_s=0.2)


def test_a_chrome_that_cannot_start_is_explained(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"(?s)could not start.*Next: pass --chrome"):
        screenshot([str(tmp_path / "no-chrome")], tmp_path / "shot.png")


def test_a_written_screenshot_passes(tmp_path: Path) -> None:
    png = tmp_path / "shot.png"
    png.write_bytes(b"png")
    screenshot(["true"], png)


# manifest ---------------------------------------------------------------------------------------------------


def _folder(tmp_path: Path) -> tuple[Path, Path]:
    """A tiny asset folder: one GIF and one card whose source is `root/results.json`."""
    root, folder = tmp_path / "repo", tmp_path / "repo" / "assets"
    folder.mkdir(parents=True)
    (root / "results.json").write_text("{}", encoding="utf-8")
    (folder / "a.gif").write_bytes(encode_gif(_frames(2), delay_ms=50, colors=4))
    (folder / "b.png").write_bytes(b"png")
    assets = {
        "a.gif": {"bytes": (folder / "a.gif").stat().st_size, "sha256": sha256(folder / "a.gif"), "alt": "x"},
        "b.png": {
            "bytes": 3,
            "sha256": sha256(folder / "b.png"),
            "alt": "y",
            "source": {"results": "results.json", "results_sha256": sha256(root / "results.json")},
        },
    }
    (folder / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "assets": assets}), encoding="utf-8"
    )
    return root, folder


def test_a_consistent_folder_has_no_problems(tmp_path: Path) -> None:
    root, folder = _folder(tmp_path)
    assert manifest_problems(folder, root) == []


def test_a_missing_manifest_says_how_to_make_one(tmp_path: Path) -> None:
    (problem,) = manifest_problems(tmp_path, tmp_path)
    assert "missing" in problem
    assert "launch_assets.py" in problem


def test_a_changed_missing_or_unlisted_file_is_reported(tmp_path: Path) -> None:
    root, folder = _folder(tmp_path)
    (folder / "b.png").write_bytes(b"PNG")
    (folder / "a.gif").unlink()
    (folder / "c.png").write_bytes(b"c")
    problems = manifest_problems(folder, root)
    assert any("b.png changed" in p for p in problems)
    assert any("a.gif is in the manifest but not" in p for p in problems)
    assert any("c.png is not in the manifest" in p for p in problems)


def test_a_card_whose_results_changed_is_stale(tmp_path: Path) -> None:
    root, folder = _folder(tmp_path)
    (root / "results.json").write_text('{"new": 1}', encoding="utf-8")
    (problem,) = manifest_problems(folder, root)
    assert "old results.json" in problem
    assert "cards" in problem


def test_an_asset_without_alt_text_is_reported(tmp_path: Path) -> None:
    root, folder = _folder(tmp_path)
    manifest = folder / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["assets"]["a.gif"]["alt"] = ""
    manifest.write_text(json.dumps(document), encoding="utf-8")
    assert manifest_problems(folder, root) == ["a.gif has no alt text"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("{not json", "cannot be read"),
        ("[]", "no `assets` object"),
        ('{"assets": {"a.gif": {"alt": "x"}}}', "a.gif's manifest entry has no `bytes` and `sha256`"),
        ('{"assets": {"a.gif": "nope"}}', "a.gif's manifest entry has no `bytes` and `sha256`"),
    ],
)
def test_a_malformed_manifest_is_reported_not_raised(tmp_path: Path, content: str, expected: str) -> None:
    (tmp_path / "manifest.json").write_text(content, encoding="utf-8")
    problems = manifest_problems(tmp_path, tmp_path)
    assert any(expected in problem for problem in problems), problems


def test_a_report_card_source_without_its_checksum_is_stale(tmp_path: Path) -> None:
    root, folder = _folder(tmp_path)
    manifest = folder / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    del document["assets"]["b.png"]["source"]["results_sha256"]
    manifest.write_text(json.dumps(document), encoding="utf-8")
    (problem,) = manifest_problems(folder, root)
    assert "shows an old results.json" in problem


def test_main_check_fails_on_a_broken_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--out", str(tmp_path)]) == 1
    assert "✕" in capsys.readouterr().err


POSTS = (
    "v1.0-show-hn.md",
    "v1.0-reddit.md",
    "v1.0-x-thread.md",
    "v1.0-lerobot-discord.md",
    "v1.0-hf-blog.md",
)


def _without_comments(markdown: str) -> str:
    """The text a reader would paste: Markdown without its HTML comments."""
    return re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL).strip()


# the committed launch kit -----------------------------------------------------------------------------------


def test_the_committed_assets_match_their_manifest_and_budgets() -> None:
    assert manifest_problems(DEFAULT_OUT, ROOT) == []
    assert main(["check"]) == 0


def test_every_planned_asset_is_committed_with_its_alt_text() -> None:
    manifest = json.loads((DEFAULT_OUT / "manifest.json").read_text(encoding="utf-8"))["assets"]
    for spec in (*GIFS, *CARDS):
        assert manifest[spec.file]["alt"] == spec.alt


def test_the_gifs_show_solved_episodes_on_training_seeds() -> None:
    manifest = json.loads((DEFAULT_OUT / "manifest.json").read_text(encoding="utf-8"))["assets"]
    for spec in GIFS:
        episodes = manifest[spec.file]["source"]["episodes"]
        assert [e["task"] for e in episodes] == list(spec.tasks)
        assert all(e["success"] and e["split"] == "train" for e in episodes)


def test_every_draft_is_marked_not_posted_and_licensed() -> None:
    for draft in sorted(DRAFTS.glob("*.md")):
        if draft.name == "README.md":
            continue
        head = draft.read_text(encoding="utf-8")[:600]
        assert head.startswith(CONTENT_HEADER), draft.name
        assert "DRAFT, NOT POSTED" in head or "DRAFT, NOT OPENED" in head, draft.name


def test_every_draft_is_listed_in_the_drafts_readme() -> None:
    readme = (DRAFTS / "README.md").read_text(encoding="utf-8")
    for draft in sorted(DRAFTS.glob("*.md")):
        if draft.name != "README.md":
            assert f"`{draft.name}`" in readme, draft.name


def test_assets_the_drafts_name_exist() -> None:
    names = {path.name for path in DEFAULT_OUT.iterdir()}
    for draft in sorted(DRAFTS.glob("*.md")):
        for name in re.findall(r"assets/([\w.-]+\.(?:gif|png))", draft.read_text(encoding="utf-8")):
            assert name in names, f"{draft.name} names {name}"


def _post_length(text: str) -> int:
    """Characters X counts: every link is 23 (t.co)."""
    return len(re.sub(r"https?://\S+", "x" * 23, text.strip()))


def test_every_x_post_fits_in_280_characters() -> None:
    thread = (DRAFTS / "v1.0-x-thread.md").read_text(encoding="utf-8")
    posts = re.split(r"^\*\*\d+/\d+\*\*.*$", thread, flags=re.MULTILINE)[1:]
    assert len(posts) == 6
    for number, post in enumerate(posts, 1):
        assert _post_length(post) <= 280, f"post {number}: {_post_length(post)} characters"


def test_the_discord_draft_fits_in_a_message() -> None:
    body = _without_comments((DRAFTS / "v1.0-lerobot-discord.md").read_text(encoding="utf-8"))
    assert len(body) < 2000


@dataclass(frozen=True)
class P3:
    """The P3 reference numbers the launch kit quotes, read from `results.json` (nominal = 100 exam seeds)."""

    mlp: str
    act: str
    mlp_interval: str
    act_interval: str
    difference: str
    grasped: tuple[int, int]
    reached: tuple[int, int]
    act_missed_grasp: int
    act_jitter: int
    grade: str


def _p3() -> P3:
    path = ROOT / "projects" / "p3_first_policy" / "reference" / "results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    nominal = {
        policy["id"]: next(s for s in policy["suites"] if s["suite_id"] == "nominal")
        for policy in results["policies"]
    }
    mlp, act = nominal["mlp"], nominal["act"]
    (comparison,) = [c for c in results["comparisons"] if c["suite_id"] == "nominal"]

    def entered(suite: dict[str, Any], stage: str) -> int:
        return int(next(row["entered"] for row in suite["stage_funnel"] if row["stage"] == stage))

    return P3(
        mlp=f"{mlp['successes']}/{mlp['n']}",
        act=f"{act['successes']}/{act['n']}",
        mlp_interval=f"[{mlp['lb95']:.2f}, {mlp['ub95']:.2f}]",
        act_interval=f"[{act['lb95']:.2f}, {act['ub95']:.2f}]",
        difference=f"+{comparison['diff']:.2f}, 95% interval [+{comparison['diff_lb95']:.2f}, "
        f"+{comparison['diff_ub95']:.2f}]",
        grasped=(entered(mlp, "grasp"), entered(act, "grasp")),
        reached=(entered(mlp, "reach"), entered(act, "reach")),
        act_missed_grasp=int(act["taxonomy_counts"].get("missed_grasp", 0)),
        act_jitter=int(act["taxonomy_counts"].get("jitter", 0)),
        grade=str(results["grade"]["level"]).capitalize(),
    )


def test_the_fact_sheet_quotes_p3_from_its_results() -> None:
    p3 = _p3()
    sheet = (ROOT / "docs" / "launch" / "fact-sheet.md").read_text(encoding="utf-8")
    assert f"| MLP | {p3.mlp}, rate 0.54, 95% interval {p3.mlp_interval} |" in sheet
    assert f"| ACT (state only) | {p3.act}, rate 0.26, 95% interval {p3.act_interval} |" in sheet
    assert f"MLP − ACT = {p3.difference}" in sheet
    assert f"| Grade | {p3.grade}," in sheet
    assert f"({p3.reached[0]} and {p3.reached[1]} of 100)" in sheet
    assert f"in {p3.grasped[0]} episodes, ACT in {p3.grasped[1]}" in sheet
    assert f"{p3.act_missed_grasp} `missed_grasp` and no `jitter`" in sheet
    assert p3.act_jitter == 0


def _numbers(text: str) -> str:
    """`54 of 100`, `54 / 100` and `54/100` all read as `54/100`."""
    return re.sub(r"(\d+) ?(?:/|of) ?(\d+)", r"\1/\2", text)


@pytest.mark.parametrize("name", POSTS)
def test_every_post_quotes_the_p3_numbers_from_its_results(name: str) -> None:
    p3 = _p3()
    text = _numbers((DRAFTS / name).read_text(encoding="utf-8"))
    for expected in (p3.mlp, p3.act, p3.mlp_interval, p3.act_interval):
        assert expected in text, f"{name}: {expected}"
    grasped = re.findall(r"\b(72|31)\b", text)
    assert {str(p3.grasped[0]), str(p3.grasped[1])} <= set(grasped), name


@pytest.mark.parametrize("name", ["v1.0-show-hn.md", "v1.0-reddit.md", "v1.0-hf-blog.md"])
def test_the_long_posts_quote_the_difference(name: str) -> None:
    p3 = _p3()
    text = (DRAFTS / name).read_text(encoding="utf-8")
    low, high = p3.difference.split("[", 1)[1].rstrip("]").split(", ")
    assert f"[{low}, {high}]" in text, name


@pytest.mark.parametrize("name", POSTS)
def test_no_post_makes_a_claim_the_fact_sheet_forbids(name: str) -> None:
    text = (DRAFTS / name).read_text(encoding="utf-8").lower()
    for forbidden in ("pip install benchtop", "stars", "testimonial", "used by", "notebooks work"):
        assert forbidden not in text, f"{name}: {forbidden}"
    assert "on deterministic policies" not in text, f"{name}: generalises the lerobot-eval check"


def _readme_quickstart() -> list[str]:
    """The commands in the README's quickstart block, without their trailing comments."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Quickstart", 1)[1]
    block = section.split("```bash\n", 1)[1].split("```", 1)[0]
    return [line.split("  #", 1)[0].strip() for line in block.splitlines() if line.strip()]


@pytest.mark.parametrize("name", ["v1.0-show-hn.md", "v1.0-hf-blog.md"])
def test_the_install_commands_in_a_post_are_the_readmes_quickstart(name: str) -> None:
    commands = _readme_quickstart()
    assert len(commands) >= 4, "the README's quickstart block moved; update this test"
    text = (DRAFTS / name).read_text(encoding="utf-8")
    for command in commands:
        assert command in text, f"{name} lost or changed the README's `{command}`"


def test_the_quickstart_times_in_the_posts_are_the_recorded_ones() -> None:
    guide = (ROOT / "docs" / "guides" / "fresh-machine.md").read_text(encoding="utf-8")
    ubuntu = re.search(r"^\| Ubuntu 24\.04, Docker, 4 CPUs \| [\d.]+ \| (\d+) \|", guide, re.MULTILINE)
    macos = re.search(r"^\| macOS arm64, 3 CPUs \| [\d.]+ \| (\d+) \|", guide, re.MULTILINE)
    assert ubuntu, "the fresh-machine guide's results table moved; update this test"
    assert macos, "the fresh-machine guide's results table moved; update this test"
    sheet = (ROOT / "docs" / "launch" / "fact-sheet.md").read_text(encoding="utf-8")
    assert f"**{ubuntu[1]} s** on Ubuntu 24.04" in sheet
    assert f"**{macos[1]} s** on a GitHub macOS arm64 runner" in sheet
    expected = {"v1.0-show-hn.md", "v1.0-reddit.md", "v1.0-hf-blog.md"}
    for name in POSTS:
        text = " ".join(_without_comments((DRAFTS / name).read_text(encoding="utf-8")).split())
        matches = list(_TIMED.finditer(text))
        times = {m[1] for m in matches}
        if name in expected:
            assert times == {ubuntu[1], macos[1]}, f"{name}: quickstart times {sorted(times)}"
        else:
            assert not times, f"{name} quotes a time {sorted(times)}; add it to the fact sheet and this test"
        for match in matches:
            before = text[max(0, match.start() - 250) : match.start()].lower()
            assert "downloads" in before, f"{name}: `{match[0]}` without the download caveat just before it"


_TIMED = re.compile(r"\b(\d+)(?: s\b| seconds\b| on a GitHub macOS)")
_RESTORE_UNMEASURED = re.compile(
    r"restor[^.]{0,120}(?:unmeasured|not measured)|(?:unmeasured|not measured)[^.]{0,120}restor"
)


@pytest.mark.parametrize("name", POSTS)
def test_every_post_says_p7s_restore_bar_is_unmeasured(name: str) -> None:
    text = " ".join(_without_comments((DRAFTS / name).read_text(encoding="utf-8")).split()).lower()
    assert _RESTORE_UNMEASURED.search(text), f"{name}: one sentence must say the restore bar is unmeasured"
