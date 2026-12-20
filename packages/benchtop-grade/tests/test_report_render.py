# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Report cards as rendered: snapshots, SVG charts, escaping, self-containment, structure and size.

Snapshots live in `tests/snapshots/`. After an intended change, regenerate them with
`BENCHTOP_UPDATE_SNAPSHOTS=1 uv run pytest packages/benchtop-grade/tests/test_report_render.py` and review the
diff.
"""

from __future__ import annotations

import hashlib
import os
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from benchtop_grade.documents import file_sha256, write_results
from benchtop_grade.examples import example_results, example_rubric
from benchtop_grade.report import REPORT_HTML, REPORT_MD, write_reports
from benchtop_grade.report.charts import Bar, BarGroup, Datum, Legend, bar_chart, interval_chart
from benchtop_grade.report.html import code_spans, render_html
from benchtop_grade.report.markdown import render_markdown
from benchtop_grade.report.view import build_view

if TYPE_CHECKING:
    from benchtop_grade.models import Results

SNAPSHOTS = Path(__file__).parent / "snapshots"
DATA_URI = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+")
BUNDLE = re.compile(
    r'(<script id="retry-renderer">).*?(</script>)|(<details class="notices">.*?<pre[^>]*>).*?(</pre>)', re.S
)
ANSWER = "More demos covered more object positions.\n\nThe heavy cube still slipped."


def snapshot_view() -> object:
    return build_view(
        example_results(),
        rubric=example_rubric(),
        reflections={"scaling_explanation": ANSWER},
        results_path="outputs/benchtop/grade/p3_first_policy/results.json",
    )


def check_snapshot(name: str, text: str) -> None:
    path = SNAPSHOTS / name
    if os.environ.get("BENCHTOP_UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert path.is_file(), f"missing snapshot {name}; run with BENCHTOP_UPDATE_SNAPSHOTS=1 to create it"
    assert text == path.read_text(encoding="utf-8"), f"{name} changed; review and regenerate the snapshot"


def without_bundle(html: str) -> str:
    """The page with the built renderer and the licence texts elided; `npm run check` compares those files."""
    return BUNDLE.sub(r"\1\3…\2\4", html)


def test_without_bundle_elides_only_the_built_assets() -> None:
    page = (
        '<p>before</p><details class="notices"><summary>Notices</summary><pre tabindex="0">MIT\ntext</pre>'
        '</details><script>theme()</script><script id="retry-renderer">one()\ntwo()</script><p>after</p>'
    )
    assert without_bundle(page) == (
        '<p>before</p><details class="notices"><summary>Notices</summary><pre tabindex="0">…</pre>'
        '</details><script>theme()</script><script id="retry-renderer">…</script><p>after</p>'
    )


def test_markdown_snapshot() -> None:
    check_snapshot("report.md", render_markdown(snapshot_view()))  # type: ignore[arg-type]


def test_html_snapshot() -> None:
    html = render_html(snapshot_view(), embed_fonts=False)  # type: ignore[arg-type]
    check_snapshot("report.html", without_bundle(DATA_URI.sub("data:…", html)))


# Charts ---------------------------------------------------------------------------------------------------


def parse_svg(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314 (our own output)


def test_interval_chart_is_accessible_and_escaped() -> None:
    svg = interval_chart(
        "c",
        [
            Datum("suite <a&b>", 0, "p1", 0.9, 0.7, 0.97, "0.90 [0.70, 0.97]"),
            Datum("suite <a&b>", 1, "p2", 0.5, 0.3, 0.7, "0.50 [0.30, 0.70]"),
            Datum("other", 0, "p1", 0.2, 0.05, 0.45, "0.20 [0.05, 0.45]"),
        ],
        title="Success <rate>",
        desc="What it shows.",
        axis_label="Success rate",
        legend=Legend(("p1", "p2"), (("interval", "95% interval"), ("threshold", "threshold"))),
        thresholds={("other", "p1"): [(0.6, "pass", "P")], ("other", "p2"): [(0.5, "merit", "M")]},
    )
    root = parse_svg(svg)
    assert root.get("role") == "img"
    assert root.get("aria-labelledby") == "c-t c-d"
    assert root.find("title").text == "Success <rate>"  # type: ignore[union-attr]
    assert root.find("desc").text == "What it shows."  # type: ignore[union-attr]
    texts = [element.text for element in root.iter("text")]
    assert "suite <a&b>" in texts
    assert [t for t in texts if t and re.fullmatch(r"\d\.\d\d", t)] == [
        "0.00",
        "0.25",
        "0.50",
        "0.75",
        "1.00",
    ]
    # Series differ by shape as well as colour: circle for the first, square for the second.
    assert root.find("circle[@class='mark s0']") is not None
    assert root.find("rect[@class='mark s1']") is not None
    assert len(root.findall("path[@class='threshold level-pass']")) == 2  # mark + legend sample
    assert root.findall("path[@class='threshold level-merit']") == []  # no row `p2` in group `other`
    assert not re.search(r"#[0-9A-Fa-f]{6}|<script|href=|style=", svg)


def test_a_value_with_no_interval_is_drawn_without_a_whisker() -> None:
    """A prediction (low == high) has no interval, so the chart must not draw a zero-width whisker for it."""
    svg = interval_chart(
        "c",
        [
            Datum("25 demonstrations", 0, "measured", 0.1, 0.03, 0.26, "3/30"),
            Datum("25 demonstrations", 1, "predicted", 0.2, 0.2, 0.2, "6/30"),
        ],
        title="Measured and predicted",
        desc="One measured value with its interval, one prediction without.",
        axis_label="Success rate",
    )
    root = parse_svg(svg)
    assert [path.get("class") for path in root.iter("path") if "whisker" in (path.get("class") or "")] == [
        "whisker s0"
    ]
    assert root.find("circle[@class='mark s0']") is not None
    assert root.find("rect[@class='mark s1']") is not None


def test_diverging_chart_is_centred_on_zero() -> None:
    svg = interval_chart(
        "d",
        [Datum("s", 0, "", 0.35, 0.07, 0.57, "+0.35")],
        title="t",
        desc="d",
        axis_label="Difference",
        diverging=True,
    )
    ticks = [e.text for e in parse_svg(svg).iter("text") if e.get("class") == "tick num"]
    assert ticks == ["−0.75", "−0.50", "−0.25", "0", "+0.25", "+0.50", "+0.75"]
    assert 'class="zero"' in svg


def test_bar_chart_lengths_are_proportional_and_clamped() -> None:
    svg = bar_chart(
        "b",
        [
            BarGroup("reach", (Bar(0, "p", 1.0, "20/20"),)),
            BarGroup("grasp", (Bar(0, "p", 0.5, "10/20", 0.3, 0.7), Bar(1, "q", 1.4, "x"))),
        ],
        title="t",
        desc="d",
        axis_label="Fraction",
    )
    widths = [float(rect.get("width", 0)) for rect in parse_svg(svg).iter("rect")]
    assert widths[1] == pytest.approx(widths[0] / 2, abs=0.2)
    assert widths[2] == widths[0]  # clamped to 1
    assert 'class="whisker ink"' in svg


# HTML ----------------------------------------------------------------------------------------------------


class Outline(HTMLParser):
    """Collect the tags, heading levels, ids and URLs of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.headings: list[int] = []
        self.ids: set[str] = set()
        self.urls: list[str] = []
        self.images: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        values = dict(attrs)
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if values.get("id"):
            self.ids.add(values["id"] or "")
        for key in ("href", "src", "srcset", "action", "poster"):
            if values.get(key):
                self.urls.append(values[key] or "")
        if tag == "img":
            self.images.append(values)


def outline(html: str) -> Outline:
    parser = Outline()
    parser.feed(html)
    return parser


def media_run(tmp_path: Path, results: Results | None = None) -> Path:
    """A run folder with results.json and a still, GIF and MP4 for every failed episode."""
    results = results or example_results()
    run = tmp_path / "run"
    write_results(results, run / "results.json")
    videos = run / "artifacts" / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for policy in results.policies:
        for suite in policy.suites:
            for episode in suite.episodes:
                if not episode.success:
                    noise = Image.effect_noise((240, 180), 64).convert("RGB")
                    noise.save(videos / f"{episode.seed}.png")
                    noise.save(videos / f"{episode.seed}.gif")
                    (videos / f"{episode.seed}.mp4").write_bytes(b"\0")
    return run


def test_html_is_self_contained(tmp_path: Path) -> None:
    run = media_run(tmp_path)
    files = write_reports(example_results(), run / "results.json", rubric_path=None)
    html = files.html.read_text(encoding="utf-8")
    # Bundled licences and library error strings contain URLs, not requests.
    markup = BUNDLE.sub("", html)
    assert "http:" not in markup
    assert "https:" not in markup
    page = outline(html)
    for url in page.urls:
        assert not url.startswith(("//", "http", "ftp")), url
        assert url.startswith(("#", "data:", "./artifacts/")), url
    assert "link" not in page.tags  # no external style sheets or preloads
    assert all((img.get("src") or "").startswith(("data:", "./artifacts/")) for img in page.images)
    assert len(html.encode()) < 1_500_000
    # Noise stills are the worst case for JPEG; the budget keeps the page small however many fit.
    assert html.count('src="data:image/jpeg;base64,') >= 16


def test_poster_budget_limits_embedded_stills(tmp_path: Path) -> None:
    run = media_run(tmp_path)
    view = build_view(example_results(), run_dir=run)
    html = render_html(view, poster_budget=100_000)
    embedded = html.count('src="data:image/jpeg;base64,')
    assert 0 < embedded < 24
    # Stills past the budget are still shown, by relative path, since their files are there.
    assert html.count('src="./artifacts/videos/') + embedded >= 24
    assert "The video files are not beside this report." not in html


def test_html_structure_and_landmarks() -> None:
    html = render_html(snapshot_view())  # type: ignore[arg-type]
    page = outline(html)
    assert html.startswith('<!DOCTYPE html>\n<html lang="en">')
    assert page.tags.count("h1") == 1
    assert page.tags.count("main") == 1
    for tag in ("nav", "header", "footer", "figure", "figcaption", "table", "svg"):
        assert tag in page.tags, tag
    steps = [b - a for a, b in zip(page.headings, page.headings[1:], strict=False)]
    assert max(steps) <= 1, "a heading level is skipped"
    for section in ("criteria", "success", "comparisons", "robustness", "stages", "failures", "gallery",
                    "reflections", "reproduce"):  # fmt: skip
        assert section in page.ids, section
        assert f'href="#{section}"' in html
    assert 'class="skip-link" href="#main"' in html
    assert "prefers-reduced-motion" in html
    assert "prefers-color-scheme: dark" in html
    assert "@media print" in html
    assert '<th scope="col">' in html
    assert '<th scope="row">' in html
    for word in ("✓ Met", "✕ Not met", "Merit"):  # status as glyph and word, never colour alone
        assert word in html
    assert 'font-family: "Dune Rise"' in html
    assert "data:font/woff2;base64," in html
    assert "More demos covered more object positions." in html


def test_html_escapes_learner_text() -> None:
    results = example_results()
    policies = [results.policies[0].model_copy(update={"ref": "<img src=x onerror=alert(1)>"})]
    results = results.model_copy(update={"policies": [*policies, results.policies[1]]})
    view = build_view(results, reflections={"scaling_explanation": "<script>alert('x')</script> & more"})
    html = render_html(view, embed_fonts=False)
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert(&#39;x&#39;)&lt;/script&gt; &amp; more" in html
    assert "<img src=x" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_reflections_reflow_soft_line_breaks_and_mark_up_code() -> None:
    """An editor's hard wrap is a space, as in Markdown; list items and paragraphs keep their breaks."""
    answer = (
        "The recorder stores `observation.state` as\nfloat32 of shape (6,),\n  in degrees.\n"
        "- first item\n- second `<b>`\n\nA second\nparagraph."
    )
    html = render_html(build_view(example_results(), reflections={"scaling_explanation": answer}))
    assert (
        "<p>The recorder stores <code>observation.state</code> as float32 of shape (6,), in degrees.\n"
        "- first item\n- second <code>&lt;b&gt;</code></p><p>A second paragraph.</p>"
    ) in html


def test_code_spans_escape_before_marking_up() -> None:
    assert str(code_spans("`<b>` & `x`")) == "<code>&lt;b&gt;</code> &amp; <code>x</code>"


def test_optional_sections_are_left_out_when_empty() -> None:
    results = example_results()
    only = results.policies[0]
    nominal = only.suites[0]
    passing = nominal.model_copy(
        update={
            "successes": nominal.n,
            "episodes": [
                e.model_copy(update={"success": True, "failure_category": None, "stage_reached": "release"})
                for e in nominal.episodes
            ],
            "taxonomy_counts": {},
            "stage_funnel": [],
        }
    )
    single = only.model_copy(update={"suites": [passing]})
    view = build_view(results.model_copy(update={"policies": [single], "comparisons": []}))
    html = render_html(view, embed_fonts=False)
    page = outline(html)
    for absent in ("comparisons", "robustness", "stages"):
        assert absent not in page.ids, absent
    assert "No episode failed, so there is nothing to classify." in html
    markdown = render_markdown(view)
    assert "## Comparisons" not in markdown
    assert "No episode failed." in markdown


def test_practice_runs_are_flagged() -> None:
    view = build_view(example_results().model_copy(update={"official": False}))
    assert "▲ Practice run." in render_html(view, embed_fonts=False)
    assert "Practice grade (not official)" in render_markdown(view)


# Markdown -------------------------------------------------------------------------------------------------


def test_markdown_table_cells_are_safe() -> None:
    results = example_results()
    policies = [results.policies[0].model_copy(update={"ref": "a|b\nc"}), results.policies[1]]
    text = render_markdown(build_view(results.model_copy(update={"policies": policies})))
    assert "`a\\|b c`" in text
    for line in text.splitlines():
        if line.startswith("|"):
            assert line.endswith("|")


# Writing --------------------------------------------------------------------------------------------------


def test_write_reports_uses_an_unchanged_rubric_and_the_reflections(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    rubric_path = project / "rubric.yaml"
    rubric_path.write_text("schema_version: 1\n")
    results = example_results().model_copy(update={"rubric_sha256": file_sha256(rubric_path)})
    (project / "reflections.md").write_text(f"## scaling_explanation\n{ANSWER}\n")
    run = tmp_path / "run"
    write_results(results, run / "results.json")
    files = write_reports(
        results, run / "results.json", rubric=example_rubric(), rubric_path=rubric_path, submission=project
    )
    assert files.notes == ()
    assert (files.markdown, files.html) == (run / REPORT_MD, run / REPORT_HTML)
    markdown = files.markdown.read_text(encoding="utf-8")
    assert markdown.startswith("# Your first policy: ✓ Merit")
    assert "> The heavy cube still slipped." in markdown


def test_write_reports_ignores_a_changed_rubric(tmp_path: Path) -> None:
    rubric_path = tmp_path / "rubric.yaml"
    rubric_path.write_text("schema_version: 1\n# edited\n")
    run = tmp_path / "run"
    write_results(example_results(), run / "results.json")
    files = write_reports(
        example_results(),
        run / "results.json",
        rubric=example_rubric(),
        rubric_path=rubric_path,
        out_dir=tmp_path / "out",
    )
    (note,) = files.notes
    assert "has changed since this run" in note
    assert files.html.parent == tmp_path / "out"
    html = files.html.read_text(encoding="utf-8")
    assert "has changed since this run" in html
    assert "<h1>p3_first_policy</h1>" in html


def test_reports_are_deterministic(tmp_path: Path) -> None:
    run = media_run(tmp_path)
    first = write_reports(example_results(), run / "results.json")
    digest = hashlib.sha256(first.html.read_bytes() + first.markdown.read_bytes()).hexdigest()
    second = write_reports(example_results(), run / "results.json")
    assert hashlib.sha256(second.html.read_bytes() + second.markdown.read_bytes()).hexdigest() == digest


def test_a_policy_without_failures_says_so_in_the_taxonomy() -> None:
    results = example_results()
    nominal = results.policies[0].suites[0]
    passing = nominal.model_copy(
        update={
            "successes": nominal.n,
            "episodes": [
                e.model_copy(update={"success": True, "failure_category": None, "stage_reached": "release"})
                for e in nominal.episodes
            ],
        }
    )
    perfect = results.policies[1].model_copy(update={"id": "perfect", "suites": [passing]})
    both = results.model_copy(update={"policies": [results.policies[0], perfect], "comparisons": []})
    view = build_view(both)
    assert all(row.counts[1].failures == 0 for row in view.taxonomy)
    html = render_html(view, embed_fonts=False)
    assert "0 of 0" not in html
    assert ">no failures</text>" in html
    assert '<span class="ci">no failures</span>' in html
    markdown = render_markdown(view)
    assert "0 of 0" not in markdown
    assert "| no failures |" in markdown


def test_markdown_does_not_pass_learner_html_through() -> None:
    view = build_view(
        example_results(),
        rubric=example_rubric(),
        reflections={"scaling_explanation": '<img src="https://example.org/t.png"> & <b>bold</b>'},
    )
    text = render_markdown(view)
    assert "<img" not in text
    assert "> &lt;img src=" in text
    assert "&amp; &lt;b&gt;bold&lt;/b&gt;" in text


def test_long_labels_are_cut_with_the_full_text_kept() -> None:
    label = "a_suite_id_that_is_far_too_long_for_the_label_column_of_a_chart"
    svg = interval_chart(
        "l", [Datum(label, 0, "", 0.5, 0.3, 0.7, "0.50")], title="t", desc="d", axis_label="Rate"
    )
    root = parse_svg(svg)
    cut = next(t for t in root.iter("text") if t.get("class") == "label")
    assert cut.find("title").text == label  # type: ignore[union-attr]
    assert "".join(cut.itertext()).endswith("…")


def test_gallery_links_are_encoded_and_cannot_become_a_scheme(tmp_path: Path) -> None:
    results = example_results()
    nominal = results.policies[0].suites[0]
    episodes = list(nominal.episodes)
    episodes[-1] = episodes[-1].model_copy(update={"video": "artifacts/javascript:x #1.mp4"})
    policy = results.policies[0].model_copy(
        update={"suites": [nominal.model_copy(update={"episodes": episodes})]}
    )
    results = results.model_copy(update={"policies": [policy], "comparisons": []})
    run = tmp_path / "my run"
    (run / "artifacts").mkdir(parents=True)
    for suffix in (".mp4", ".gif", ".png"):
        (run / f"artifacts/javascript:x #1{suffix}").write_bytes(b"x")
    view = build_view(results, run_dir=run, report_dir=tmp_path)
    item = next(g for g in view.gallery if g.seed == episodes[-1].seed)
    assert item.video == "./my%20run/artifacts/javascript%3Ax%20%231.mp4"
    html = render_html(view, embed_fonts=False)
    assert 'href="./my%20run/artifacts/javascript%3Ax%20%231.mp4"' in html
    assert "[Full video (MP4)](<./my%20run/artifacts/javascript%3Ax%20%231.mp4>)" in render_markdown(view)


def test_oversized_reflections_are_refused(tmp_path: Path) -> None:
    from benchtop_core.errors import BenchtopError

    (tmp_path / "reflections.md").write_text("## why\n" + "word " * 300_000)
    run = tmp_path / "run"
    write_results(example_results(), run / "results.json")
    with pytest.raises(BenchtopError, match="larger than 1 MiB"):
        write_reports(example_results(), run / "results.json", submission=tmp_path)


def test_a_report_failure_does_not_lose_the_grade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console

    from benchtop_grade import grading
    from benchtop_grade.scoring import Submission

    def broken(*_: object, **__: object) -> None:
        msg = "template exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(grading, "write_reports", broken)
    console = Console(record=True, width=200, color_system=None)
    path = tmp_path / "run" / "results.json"
    reports = grading._write_reports(
        example_results(),
        path,
        example_rubric(),
        tmp_path / "rubric.yaml",
        submission=Submission(),
        console=console,
    )
    assert reports is None
    text = console.export_text()
    assert "The grade is saved, but the report cards could not be written: template exploded" in text
    assert f"benchtop report {path.parent.as_posix()}" in text


def test_a_criterion_over_two_policies_draws_its_line_on_both_rows() -> None:
    from benchtop_grade.models import MetricCriterion

    def html_for(criterion: MetricCriterion) -> str:
        results = example_results()
        result = results.grade.criteria[0].model_copy(update={"criterion": criterion})
        grade = results.grade.model_copy(update={"criteria": [result]})
        return render_html(build_view(results.model_copy(update={"grade": grade})), embed_fonts=False)

    marks = 'class="threshold level-pass" d="M'
    one = html_for(MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.3))
    both = html_for(
        MetricCriterion(
            suite="nominal",
            metric="success_lb95",
            op=">=",
            value=0.3,
            policies=["act_state", "mlp_bc"],
            aggregate="max",
        )
    )
    assert both.count(marks) == one.count(marks) + 1  # the second policy's row gets the line too
    assert "for the better of <code>act_state</code>, <code>mlp_bc</code>" in both
    assert "better policy, <code>act_state</code>, had 18" in both
