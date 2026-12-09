# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6's per-instruction confusion matrix, per-colour grouping and held-out wording suites (ADR-057)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchtop_grade._metrics import episode_metrics
from benchtop_grade.adapters import ExpertAdapter
from benchtop_grade.checkpoint import RunPlan
from benchtop_grade.confusion import OBJECTS, confusion_matrix
from benchtop_grade.episode import _named_object, assemble_suite, build_env
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.examples import example_results, example_rubric
from benchtop_grade.models import EpisodeMetrics, EpisodeRecord, MetricCriterion, Rubric, Suite
from benchtop_grade.report.html import render_html
from benchtop_grade.report.markdown import render_markdown
from benchtop_grade.report.view import build_view
from benchtop_grade.runner import SuiteRunner
from benchtop_grade.scoring import _evaluate_metric, metric_value
from benchtop_grade.scoring import _groups as groups
from benchtop_grade.verify import EpisodeCheck, _differences, _mismatches, verify
from benchtop_sim.env import EnvConfig
from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_HELD_OUT_INSTRUCTIONS, SORT_INSTRUCTIONS, SortTask

SALT = "p6-test"


def episode(seed: int, named: str, inside: list[str], *, template: int = 0) -> EpisodeRecord:
    success = inside == [named]
    return EpisodeRecord(
        seed=seed,
        success=success,
        stage_reached="place" if success else "reach",
        steps=120 if success else 450,
        instruction=SORT_INSTRUCTIONS[template].format(colour=named),
        named_object=named,
        metrics=EpisodeMetrics(wrong_object=any(c != named for c in inside), objects_in_box=inside),
    )


# --- the matrix ------------------------------------------------------------------------------------------


def test_a_policy_that_follows_the_words_fills_the_diagonal() -> None:
    episodes = [episode(i, colour, [colour]) for i, colour in enumerate(OBJECTS * 3)]
    matrix = confusion_matrix(episodes)
    assert matrix is not None
    assert matrix.episodes == 12
    for row in matrix.rows:
        assert row.episodes == row.successes == row.correct == 3
        assert row.wrong == row.empty == 0
        assert sum(row.in_box) == 3


def test_a_policy_that_ignores_the_words_fills_one_column() -> None:
    episodes = [episode(i, colour, ["red"]) for i, colour in enumerate(OBJECTS)]
    matrix = confusion_matrix(episodes)
    assert matrix is not None
    assert [row.in_box for row in matrix.rows] == [(1, 0, 0, 0)] * 4
    assert [row.wrong for row in matrix.rows] == [0, 1, 1, 1]
    assert [row.successes for row in matrix.rows] == [1, 0, 0, 0]


def test_two_cubes_in_the_box_count_in_both_columns_and_an_empty_box_has_its_own() -> None:
    matrix = confusion_matrix([episode(0, "blue", ["green", "blue"]), episode(1, "blue", [])])
    assert matrix is not None
    blue = matrix.rows[OBJECTS.index("blue")]
    assert blue.in_box == (0, 1, 1, 0)
    assert (blue.episodes, blue.successes, blue.correct, blue.wrong, blue.empty) == (2, 0, 1, 1, 1)
    assert sum(blue.in_box) + blue.empty == 3  # more than the row's two episodes


def test_every_colour_has_a_row_even_when_no_episode_named_it() -> None:
    matrix = confusion_matrix([episode(0, "yellow", ["yellow"])])
    assert matrix is not None
    assert [row.named for row in matrix.rows] == list(OBJECTS)
    assert [row.episodes for row in matrix.rows] == [0, 0, 0, 1]


def test_episodes_without_sort_fields_have_no_matrix() -> None:
    plain = EpisodeRecord(seed=0, success=False, stage_reached=None, steps=10)
    assert confusion_matrix([plain]) is None
    assert confusion_matrix([]) is None
    # A named object that is not a sort cube is not counted.
    odd = plain.model_copy(update={"named_object": "box", "metrics": EpisodeMetrics(objects_in_box=[])})
    assert confusion_matrix([odd]) is None


# --- recording -------------------------------------------------------------------------------------------


def test_in_box_flags_become_the_box_contents_in_reported_order() -> None:
    raw = {"red_in_box": 0.0, "green_in_box": 1.0, "blue_in_box": 0.0, "yellow_in_box": 1.0, "drops": 0.0}
    metrics = episode_metrics(raw, success=False, steps=10, fps=30)
    assert metrics.objects_in_box == ["green", "yellow"]
    empty = episode_metrics(dict.fromkeys(("red_in_box", "blue_in_box"), 0.0), success=False, steps=1, fps=30)
    assert empty.objects_in_box == []
    assert episode_metrics({"drops": 0.0}, success=False, steps=1, fps=30).objects_in_box is None
    # A bare suffix names nothing.
    assert episode_metrics({"_in_box": 1.0}, success=False, steps=1, fps=30).objects_in_box is None


@pytest.mark.parametrize("value", [0.5, 2.0, float("nan"), "1"])
def test_an_in_box_flag_that_is_not_zero_or_one_is_refused(value: object) -> None:
    with pytest.raises(SuiteRunnerError, match="red_in_box"):
        episode_metrics({"red_in_box": value}, success=False, steps=1, fps=30)


def test_a_cube_cannot_be_in_the_box_twice() -> None:
    with pytest.raises(ValidationError, match="twice"):
        EpisodeMetrics(objects_in_box=["red", "red"])


def test_the_named_object_comes_from_the_instruction() -> None:
    assert _named_object("Could you sort the blue cube into the box?", [], 3) == "blue"
    assert _named_object("Put the cube in the box.", None, 3) is None  # not sort: no box contents
    with pytest.raises(SuiteRunnerError, match="exactly one cube"):
        _named_object("Put the red or the blue cube in the box.", [], 3)
    with pytest.raises(SuiteRunnerError, match="exactly one cube"):
        _named_object(None, [], 3)


# --- grouping and rubric checks --------------------------------------------------------------------------


def test_named_object_groups_are_the_four_colours_however_they_were_worded() -> None:
    episodes = [
        episode(16 * t + 4 * k + i, colour, [colour] if i % 2 else [], template=t)
        for t in range(4)
        for k, colour in enumerate(OBJECTS)
        for i in range(4)
    ]
    by_text = groups(episodes, "instruction")
    by_colour = groups(episodes, "named_object")
    assert len(by_text) == 16
    assert sorted(by_colour) == sorted(OBJECTS)
    assert all(len(group) == 16 for group in by_colour.values())
    assert {metric_value("success_rate", group) for group in by_colour.values()} == {0.5}


def _sort_rubric(**suite: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "project": "p6_test",
        "title": "P6 test",
        "task": "sort",
        "policy_inputs": ["state", "language"],
        "suites": [{"id": "nominal", "episodes": 10, **suite}],
        "grades": {
            "pass": [
                {
                    "suite": "nominal",
                    "metric": "success_rate",
                    "op": ">=",
                    "value": 0.4,
                    "aggregate": "min",
                    "group_by": "named_object",
                }
            ]
        },
    }


def test_a_sort_rubric_may_group_by_named_object_and_use_held_out_wording() -> None:
    rubric = Rubric.model_validate(_sort_rubric(instructions="held_out"))
    assert rubric.suites[0].instructions == "held_out"


def test_instructions_and_named_object_groups_need_the_sort_task() -> None:
    data = _sort_rubric(instructions="train")
    data["task"] = "pick_place"
    data["policy_inputs"] = ["state"]
    with pytest.raises(ValidationError) as caught:
        Rubric.model_validate(data)
    text = str(caught.value)
    assert "only the `sort` task has" in text
    assert "`group_by: named_object` needs task sort, not `pick_place`" in text


def test_an_unknown_instruction_set_is_refused() -> None:
    with pytest.raises(ValidationError):
        Suite(id="nominal", task="sort", instructions="paraphrased")  # type: ignore[arg-type]


# --- environments and runs -------------------------------------------------------------------------------


def worded(templates: tuple[str, ...]) -> set[str]:
    return {template.format(colour=colour) for template in templates for colour in OBJECTS}


CONFIG = EnvConfig(cameras=(), episode_length=2, environment_state=True)


def test_build_env_words_sort_with_the_chosen_instruction_set() -> None:
    held = build_env("sort", CONFIG, None, instructions="held_out")
    train = build_env("sort", CONFIG, None)
    try:
        held.reset(seed=7)
        train.reset(seed=7)
        assert held.task_description in {
            t.format(colour=c) for t in SORT_HELD_OUT_INSTRUCTIONS for c in OBJECTS
        }
        assert train.task_description in {t.format(colour=c) for t in SORT_INSTRUCTIONS for c in OBJECTS}
    finally:
        held.close()
        train.close()


@pytest.mark.parametrize(("task", "instructions"), [("pick_place", "held_out"), ("sort", "paraphrased")])
def test_build_env_refuses_an_instruction_set_it_cannot_use(task: str, instructions: str) -> None:
    with pytest.raises(SuiteRunnerError, match="instruction set") as raised:
        build_env(task, CONFIG, None, instructions=instructions)
    assert "train and held_out" in raised.value.cause
    assert "camera" not in raised.value.cause + raised.value.fix


def test_a_held_out_suite_records_its_wording_named_cubes_and_box_contents() -> None:
    runner = SuiteRunner(SALT, env_config=CONFIG, workers=1, progress=False)
    suite = Suite(id="paraphrased", task="sort", split="val", episodes=3, instructions="held_out")
    run = runner.run(suite, ExpertAdapter("sort"))
    result = run.result
    assert result is not None
    assert result.instructions == "held_out"
    held = worded(SORT_HELD_OUT_INSTRUCTIONS)
    for record in result.episodes:
        assert record.instruction in held
        assert record.named_object in OBJECTS
        assert record.named_object in (record.instruction or "")
        assert record.metrics.objects_in_box == []  # two steps: nothing is in the box yet
    # Same seeds, default wording: the same scenes and named cubes, other words.
    nominal = runner.run(suite.model_copy(update={"instructions": None}), ExpertAdapter("sort")).result
    assert nominal is not None
    assert nominal.instructions is None
    assert [e.named_object for e in nominal.episodes] == [e.named_object for e in result.episodes]
    assert all(e.instruction not in held for e in nominal.episodes)


# --- the report card -------------------------------------------------------------------------------------


EMPTY_BOX = EpisodeMetrics(objects_in_box=[])


def _sort_results(*, held_out: bool) -> object:
    stages = list(SortTask.stages)
    plan = RunPlan(
        suite_id="nominal",
        task="sort",
        split="exam",
        region="in_distribution",
        exam_salt=SALT,
        seeds=list(range(8)),
        stages=stages,
        policy_kind="expert",
        policy_ref="sort",
        fps=30,
        episode_length=450,
        cameras=[],
        image_height=128,
        image_width=128,
        environment_state=False,
        joint_noise=0.0,
        camera_jitter_m=0.0,
    )
    blind = [episode(i, colour, ["red"]) for i, colour in enumerate(OBJECTS * 2)]
    nominal = assemble_suite(plan, blind)
    suites = [nominal]
    if held_out:
        worded = plan.model_copy(update={"suite_id": "paraphrased", "instructions": "held_out"})
        missed = [
            e.model_copy(
                update={
                    "success": False,
                    "stage_reached": "reach",
                    "metrics": EpisodeMetrics(objects_in_box=[]),
                }
            )
            for e in blind
        ]
        suites.append(assemble_suite(worded, missed))
    results = example_results()
    policy = results.policies[0].model_copy(update={"suites": suites})
    return results.model_copy(update={"policies": [policy]})


def test_the_report_card_shows_the_confusion_matrix_of_a_sort_run() -> None:
    results = _sort_results(held_out=True)
    view = build_view(results, rubric=example_rubric())  # type: ignore[arg-type]
    assert [(c.suite_id, c.held_out) for c in view.confusion] == [("nominal", False), ("paraphrased", True)]
    markdown = render_markdown(view)
    assert "## Per-instruction confusion" in markdown
    assert "| red | **2** (1.00) | 0 (0.00) |" in markdown
    assert "| blue | 2 (1.00) | 0 (0.00) | **0** (0.00) |" in markdown
    assert "held-out wording" in markdown
    assert "What changed" in markdown
    html = render_html(view)
    assert 'id="confusion"' in html
    assert html.count('class="n hit"') == 8  # four diagonal cells in each of two matrices
    assert html.count("(the named cube)") == 8
    assert "What changed" in html
    robust = [r for r in view.robustness if r.suite_id == "paraphrased"]
    assert [(r.label, r.baseline) for r in robust] == [("held-out wording", "nominal")]


def test_a_report_without_sort_suites_has_no_confusion_section() -> None:
    view = build_view(example_results(), rubric=example_rubric())
    assert view.confusion == ()
    assert "confusion" not in render_markdown(view).lower()
    html = render_html(view)
    assert 'id="confusion"' not in html
    assert "What changed" not in html
    assert Counter(r.label for r in view.robustness)  # the example's mass suite is still compared


def _per_colour(results: object, *, strip: bool) -> object:
    policy = results.policies[0]  # type: ignore[attr-defined]
    if strip:  # a results.json written before episodes recorded the named cube
        suite = policy.suites[0]
        old = [e.model_copy(update={"named_object": None}) for e in suite.episodes]
        policy = policy.model_copy(update={"suites": [suite.model_copy(update={"episodes": old})]})
    criterion = MetricCriterion(
        suite="nominal", metric="success_rate", op=">=", value=0.2, aggregate="min", group_by="named_object"
    )
    return _evaluate_metric("merit", criterion, {policy.id: policy})


def test_a_per_colour_bar_is_measured_on_the_four_colours() -> None:
    result = _per_colour(_sort_results(held_out=False), strip=False)
    assert result.met is False  # type: ignore[attr-defined]  # only red succeeds: min over colours is 0
    assert "over 4 groups by named_object" in result.detail  # type: ignore[attr-defined]


def test_a_per_colour_bar_on_results_without_named_cubes_is_unmet_not_the_overall_rate() -> None:
    result = _per_colour(_sort_results(held_out=False), strip=True)
    assert result.met is False  # type: ignore[attr-defined]
    assert "do not record which cube was named" in result.detail  # type: ignore[attr-defined]
    assert "benchtop grade" in result.detail  # type: ignore[attr-defined]


def test_the_colours_are_the_sort_task_s_in_scene_order() -> None:
    assert tuple(SORT_COLOURS) == OBJECTS


def test_a_held_out_suite_is_a_robustness_row_and_renames_the_column() -> None:
    view = build_view(_sort_results(held_out=True), rubric=example_rubric())  # type: ignore[arg-type]
    (row,) = view.robustness
    assert (row.suite_id, row.label, row.held_out) == ("paraphrased", "held-out wording", True)
    plain = build_view(example_results(), rubric=example_rubric())
    assert not any(r.held_out for r in plain.robustness)
    assert "What changed" not in render_markdown(plain)


def test_a_quoted_instruction_in_the_gallery_keeps_its_own_full_stop_only() -> None:
    results = _sort_results(held_out=False)
    policy = results.policies[0]  # type: ignore[attr-defined]
    suite = policy.suites[0]
    failed = [
        e if e.success else e.model_copy(update={"failure_category": "wrong_object"}) for e in suite.episodes
    ]
    policy = policy.model_copy(update={"suites": [suite.model_copy(update={"episodes": failed})]})
    results = results.model_copy(update={"policies": [policy]})  # type: ignore[attr-defined]
    markdown = render_markdown(build_view(results, rubric=example_rubric()))
    assert "  Instruction: “Put the green cube in the box.”\n" in markdown
    assert "”." not in markdown


def test_a_per_colour_bar_with_a_colour_never_named_is_unmet() -> None:
    results = _sort_results(held_out=False)
    policy = results.policies[0]  # type: ignore[attr-defined]
    suite = policy.suites[0]
    no_yellow = [e for e in suite.episodes if e.named_object != "yellow"]
    policy = policy.model_copy(update={"suites": [suite.model_copy(update={"episodes": no_yellow})]})
    criterion = MetricCriterion(
        suite="nominal", metric="success_rate", op=">=", value=0.0, aggregate="min", group_by="named_object"
    )
    result = _evaluate_metric("merit", criterion, {policy.id: policy})
    assert result.met is False  # value 0.0 would pass on the three colours that were named
    assert "named yellow" in result.detail


def test_named_object_groups_come_in_scene_order() -> None:
    episodes = [episode(i, colour, [colour]) for i, colour in enumerate(reversed(OBJECTS))]
    assert list(groups(episodes, "named_object")) == list(OBJECTS)


def test_verify_notices_a_rerun_in_another_wording() -> None:
    recorded = episode(1, "blue", ["blue"])
    reworded = recorded.model_copy(
        update={"instruction": SORT_HELD_OUT_INSTRUCTIONS[0].format(colour="blue")}
    )
    assert _differences(recorded, reworded, exact=True) == ("instruction",)
    assert _differences(recorded, reworded, exact=False) == ("instruction",)
    assert _differences(recorded, recorded, exact=True) == ()


def test_verify_compares_the_cubes_in_the_box_on_the_same_platform() -> None:
    recorded = episode(1, "blue", ["blue"])
    swapped = recorded.model_copy(
        update={"metrics": recorded.metrics.model_copy(update={"objects_in_box": ["red"]})}
    )
    assert _differences(recorded, swapped, exact=True) == ("objects_in_box",)
    assert _differences(recorded, swapped, exact=False) == ()
    # A record written before `objects_in_box` existed has nothing to compare it with.
    unrecorded = recorded.metrics.model_copy(update={"objects_in_box": None})
    legacy = recorded.model_copy(update={"metrics": unrecorded})
    assert _differences(legacy, recorded, exact=True) == ()


def _check(seed: int, differences: tuple[str, ...]) -> EpisodeCheck:
    record = episode(seed, "blue", ["blue"])
    return EpisodeCheck("policy", "nominal", record, record, differences)


def test_cross_platform_tolerance_covers_success_flips_but_never_an_instruction() -> None:
    clean = [_check(seed, ()) for seed in range(8)]
    flip, reworded = _check(8, ("success",)), _check(9, ("instruction",))
    # Ten re-runs tolerate one success flip, but a changed instruction is reported on its own.
    assert _mismatches([*clean, flip, reworded], exact=False) == (1, [reworded])
    assert _mismatches([*clean, flip, _check(9, ())], exact=False) == (1, [])
    both = _check(9, ("success", "instruction"))
    assert _mismatches([*clean, flip, both], exact=False) == (1, [both])
    # Two flips in ten exceed the tolerance, so every differing re-run is reported.
    second = _check(9, ("success",))
    assert _mismatches([*clean, flip, second], exact=False) == (1, [flip, second])
    # The same platform tolerates nothing.
    assert _mismatches([*clean, flip], exact=True) == (0, [flip])


def _verify_with(
    monkeypatch: pytest.MonkeyPatch, checks: list[EpisodeCheck], *, same_platform: bool
) -> tuple[bool, list[str]]:
    monkeypatch.setattr("benchtop_grade.verify.static_findings", lambda *args, **kwargs: [])
    monkeypatch.setattr("benchtop_grade.verify._task_findings", lambda results: [])
    monkeypatch.setattr("benchtop_grade.verify.same_platform", lambda results: same_platform)
    monkeypatch.setattr("benchtop_grade.verify.rerun_sample", lambda *args, **kwargs: checks)
    report = verify(example_results(), example_rubric(), Path("rubric.yaml"), {}, sample=1)
    return report.verified, [finding.message for finding in report.findings]


def test_verify_reports_a_new_instruction_beside_a_tolerated_flip(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = episode(9, "blue", ["blue"])
    reworded = recorded.model_copy(
        update={"instruction": SORT_HELD_OUT_INSTRUCTIONS[0].format(colour="blue")}
    )
    checks = [_check(seed, ()) for seed in range(8)]
    reworded_check = EpisodeCheck("policy", "nominal", recorded, reworded, ("instruction",))
    checks += [_check(8, ("success",)), reworded_check]
    verified, messages = _verify_with(monkeypatch, checks, same_platform=False)
    assert not verified
    assert len(messages) == 1
    assert messages[0].startswith("`policy` on `nominal` seed 9: instruction 'Put the blue cube in the box.'")


def test_verify_names_the_cubes_in_the_box_when_they_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = episode(3, "blue", ["blue"])
    red = recorded.metrics.model_copy(update={"objects_in_box": ["red"]})
    rerun = recorded.model_copy(update={"metrics": red})
    check = EpisodeCheck("policy", "nominal", recorded, rerun, _differences(recorded, rerun, exact=True))
    verified, messages = _verify_with(monkeypatch, [check], same_platform=True)
    assert not verified
    assert messages == ["`policy` on `nominal` seed 3: objects_in_box ['blue'] → ['red']"]


def test_held_out_robustness_is_captioned_as_wording_not_perturbation() -> None:
    view = build_view(_sort_results(held_out=True), rubric=example_rubric())  # type: ignore[arg-type]
    assert view.robustness_change == ("held-out wording", "the same suite in the training wording")
    markdown = render_markdown(view)
    assert "Change in success rate with each held-out wording, against the same suite" in markdown
    html = render_html(view)
    assert "Change in success rate: held-out wording" in html
    assert "versus the same suite in the training wording" in html
    assert "under each perturbation" not in html
    lead = html.split('id="robustness"', 1)[1].split('class="prose"><p>', 1)[1].split("</p>", 1)[0]
    assert "How much each held-out wording changed the success rate against the same suite" in lead
    assert "perturb" not in lead
    plain = build_view(example_results(), rubric=example_rubric())
    assert plain.robustness_change[0] == "perturbation"
