# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Loading learner policies: `module:object` imports, call conventions and `load_policy` targets."""

from __future__ import annotations

import itertools
import textwrap
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, ReplayAdapter
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_spec import is_code, load_policy, parse_policy_spec, processor_code

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Rubric
    from benchtop_sim.env import BenchtopEnv

HOME = [0.0, -60.0, 60.0, 35.0, 0.0, 30.0]
ENV = cast("BenchtopEnv", object())
NO_RUBRIC = cast("Rubric", None)  # only checkpoints and Hub ids read the rubric
_COUNTER = itertools.count()


@pytest.fixture
def make_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    """Write a uniquely named module into a folder on `sys.path` and return its name."""
    monkeypatch.syspath_prepend(str(tmp_path))

    def make(source: str) -> str:
        name = f"cov_harden_policy_{next(_COUNTER)}"
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        return name

    return make


def _bound(target: str) -> CallableAdapter:
    adapter = CallableAdapter(target)
    adapter.bind(ENV)
    return adapter


# --- import errors -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["hold_position", "a/b.py:act", "mod:", ":act", 3])
def test_a_target_that_is_not_module_object_is_refused(target: object) -> None:
    with pytest.raises(SuiteRunnerError, match="must be 'module:object'"):
        CallableAdapter(target)  # type: ignore[arg-type]


def test_a_missing_module_names_the_import_to_check() -> None:
    with pytest.raises(SuiteRunnerError, match="Could not import 'no_such_mod_xyz:act'") as info:
        _bound("no_such_mod_xyz:act")
    assert 'python -c "import no_such_mod_xyz"' in str(info.value.fix)


def test_a_module_that_fails_at_import_is_reported(make_module: object) -> None:
    name = make_module("raise RuntimeError('config missing')\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=f"Importing {name} raised RuntimeError: config missing"):
        _bound(f"{name}:act")


def test_a_syntax_error_in_the_module_is_reported(make_module: object) -> None:
    name = make_module("def act(obs:\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=f"Importing {name} raised SyntaxError"):
        _bound(f"{name}:act")


def test_a_missing_attribute_names_the_part_that_failed(make_module: object) -> None:
    name = make_module("class Policy:\n    pass\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=f"{name} has no attribute 'Policy.inner'") as info:
        _bound(f"{name}:Policy.inner")
    assert "'inner'" in str(info.value.cause)


def test_a_class_needing_arguments_is_refused(make_module: object) -> None:
    name = make_module("class Policy:\n    def __init__(self, size):\n        self.size = size\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=r"Could not construct .* with no arguments"):
        _bound(f"{name}:Policy")


def test_a_class_whose_init_fails_is_reported(make_module: object) -> None:
    name = make_module("class Policy:\n    def __init__(self):\n        raise KeyError('weights')\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=f"Constructing {name}:Policy raised KeyError"):
        _bound(f"{name}:Policy")


def test_an_object_with_nothing_to_call_is_refused(make_module: object) -> None:
    name = make_module("SETTINGS = {'speed': 1}\n")  # type: ignore[operator]
    with pytest.raises(SuiteRunnerError, match=f"{name}:SETTINGS is a dict with no act"):
        _bound(f"{name}:SETTINGS")


# --- bind, reset, act and close ----------------------------------------------------------------------------


def test_a_failing_user_bind_is_reported_and_a_grader_error_passes_through() -> None:
    class Fails:
        def bind(self, env: object) -> None:
            raise OSError("camera busy")

        def act(self, obs: object) -> object:
            return HOME

    with pytest.raises(SuiteRunnerError, match=r"bind\(env\) raised OSError: camera busy"):
        CallableAdapter.from_callable(Fails(), ref="fails").bind(ENV)

    original = SuiteRunnerError("already explained", cause="c", fix="f")

    class Explains(Fails):
        def bind(self, env: object) -> None:
            raise original

    with pytest.raises(SuiteRunnerError) as info:
        CallableAdapter.from_callable(Explains(), ref="explains").bind(ENV)
    assert info.value is original


def test_reset_errors_become_policy_failures() -> None:
    class Policy:
        def reset(self) -> None:
            raise ValueError("bad state")

        def act(self, obs: object) -> object:
            return HOME

    adapter = CallableAdapter.from_callable(Policy(), ref="p")
    with pytest.raises(PolicyActError, match="ValueError: bad state"):
        adapter.reset({}, {})

    failure = PolicyActError("as is", cause="c", fix="f")

    class Explains(Policy):
        def reset(self) -> None:
            raise failure

    with pytest.raises(PolicyActError) as info:
        CallableAdapter.from_callable(Explains(), ref="p").reset({}, {})
    assert info.value is failure


def test_a_policy_without_reset_is_fine() -> None:
    adapter = CallableAdapter.from_callable(lambda obs: HOME, ref="lam")
    adapter.reset({}, {})
    assert np.array_equal(adapter.act({}, {}), np.asarray(HOME, dtype=np.float32))


def test_act_on_an_object_that_lost_its_act_is_a_policy_failure() -> None:
    class Policy:
        def act(self, obs: object) -> object:
            return HOME

    policy = Policy()
    adapter = CallableAdapter.from_callable(policy, ref="p")
    policy.act = None  # type: ignore[assignment,method-assign]
    with pytest.raises(PolicyActError, match="is a Policy with no act"):
        adapter.act({}, {})


@pytest.mark.parametrize(
    ("fn", "expected_args"),
    [
        (lambda: HOME, 0),
        (lambda obs: HOME, 1),
        (lambda obs, info: HOME, 2),
        (lambda *args: HOME, 2),
    ],
)
def test_act_calls_the_policy_with_as_many_arguments_as_it_takes(fn: object, expected_args: int) -> None:
    seen: list[int] = []

    def spy(*args: object) -> object:
        seen.append(len(args))
        return fn(*args)  # type: ignore[operator]

    import inspect

    spy.__signature__ = inspect.signature(fn)  # type: ignore[arg-type,attr-defined]
    action = CallableAdapter.from_callable(spy, ref="spy").act({"agent_pos": HOME}, {"seed": 0})
    assert seen == [expected_args]
    assert action.dtype == np.float32


def test_act_passes_obs_and_info_when_the_signature_cannot_be_read() -> None:
    received: list[tuple[object, ...]] = []

    class Opaque:
        @property
        def __signature__(self) -> object:
            raise ValueError("no signature")

        def __call__(self, *args: object) -> object:
            received.append(args)
            return HOME

    CallableAdapter.from_callable(Opaque(), ref="opaque").act({"o": 1}, {"seed": 4})
    assert received == [({"o": 1}, {"seed": 4})]


def test_act_wraps_policy_errors_and_bad_actions() -> None:
    def crash(obs: object) -> object:
        raise ZeroDivisionError("division by zero")

    with pytest.raises(PolicyActError, match="ZeroDivisionError"):
        CallableAdapter.from_callable(crash, ref="crash").act({}, {})
    with pytest.raises(PolicyActError):
        CallableAdapter.from_callable(lambda obs: [1.0, 2.0], ref="short").act({}, {})


def test_close_calls_the_policy_close_and_an_imported_policy_is_imported_again(make_module: object) -> None:
    name = make_module(  # type: ignore[operator]
        """
        CLOSED = []
        class Policy:
            def act(self, obs):
                return [0.0] * 6
            def close(self):
                CLOSED.append(id(self))
        """
    )
    adapter = _bound(f"{name}:Policy")
    module = __import__(name)
    adapter.close()
    assert len(module.CLOSED) == 1
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        adapter.act({}, {})
    adapter.bind(ENV)
    adapter.act({}, {})


def test_close_keeps_a_live_callable() -> None:
    adapter = CallableAdapter.from_callable(lambda obs: HOME, ref="lam")
    adapter.close()
    adapter.act({}, {})


def test_from_callable_refuses_something_that_cannot_act() -> None:
    with pytest.raises(SuiteRunnerError, match="expected a function or policy object, got int"):
        CallableAdapter.from_callable(3, ref="three")


def test_a_live_callable_is_refused_for_several_workers_but_an_import_path_is_not() -> None:
    with pytest.raises(SuiteRunnerError, match="cannot be sent to 2 worker processes"):
        CallableAdapter.from_callable(lambda obs: HOME, ref="lam").ensure_workers(2)
    CallableAdapter.from_callable(lambda obs: HOME, ref="lam").ensure_workers(1)
    CallableAdapter("benchtop_grade.adapters:hold_position").ensure_workers(4)


def test_setstate_falls_back_for_values_that_are_not_strings() -> None:
    adapter = CallableAdapter.__new__(CallableAdapter)
    adapter.__setstate__({"ref": 1, "target": None})
    assert adapter.ref == "callable"
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        adapter.act({}, {})


# --- policy specs ------------------------------------------------------------------------------------------


def test_parse_policy_spec_splits_only_on_a_policy_name() -> None:
    assert parse_policy_spec(" act = outputs/run ").name == "act"
    assert parse_policy_spec("outputs/a=b").target == "outputs/a=b"
    assert parse_policy_spec("Act=path").name is None
    with pytest.raises(BenchtopError, match="names no policy to load"):
        parse_policy_spec("act=  ")
    with pytest.raises(BenchtopError, match="names no policy to load"):
        parse_policy_spec("   ")


@pytest.mark.parametrize(
    ("target", "code"),
    [
        ("expert", False),
        ("expert:reach", False),
        ("p1.expert:PickLiftFSM", True),
        ("outputs/act/pretrained_model", False),
        ("owner/model", False),
    ],
)
def test_is_code(target: str, code: bool) -> None:
    assert is_code(target) is code


def test_load_policy_expert_with_and_without_a_task(tmp_path: Path) -> None:
    named = load_policy("e", "expert:push", NO_RUBRIC, base=tmp_path)
    plain = load_policy("e", "expert", NO_RUBRIC, base=tmp_path)
    assert isinstance(named.adapter, ExpertAdapter)
    assert named.adapter.task == "push"
    assert isinstance(plain.adapter, ExpertAdapter)
    assert plain.adapter.task is None
    assert named.identity != plain.identity


def test_load_policy_refuses_code_where_code_is_not_allowed(tmp_path: Path) -> None:
    target = "benchtop_grade.adapters:hold_position"
    with pytest.raises(BenchtopError, match="is Python code") as info:
        load_policy("mine", target, NO_RUBRIC, base=tmp_path, allow_code=False)
    assert f"-p mine={target}" in str(info.value.fix)
    allowed = load_policy("mine", target, NO_RUBRIC, base=tmp_path)
    assert isinstance(allowed.adapter, CallableAdapter)


def test_load_policy_refuses_a_hub_id_where_the_hub_is_not_allowed(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="there is nothing to load at 'owner/model'"):
        load_policy("p", "owner/model", NO_RUBRIC, base=tmp_path, allow_hub=False)


def test_load_policy_callable_identity_follows_the_module_source(make_module: object, tmp_path: Path) -> None:
    name = make_module("def act(obs):\n    return [0.0] * 6\n")  # type: ignore[operator]
    first = load_policy("p", f"{name}:act", NO_RUBRIC, base=tmp_path).identity
    assert load_policy("p", f"{name}:act", NO_RUBRIC, base=tmp_path).identity == first
    (tmp_path / f"{name}.py").write_text("def act(obs):\n    return [1.0] * 6\n", encoding="utf-8")
    assert load_policy("p", f"{name}:act", NO_RUBRIC, base=tmp_path).identity != first
    missing = load_policy("p", "no_such_mod_xyz:act", NO_RUBRIC, base=tmp_path).identity
    assert missing != load_policy("p", "no_such_mod_xyz:other", NO_RUBRIC, base=tmp_path).identity
    bad_parent = load_policy("p", "no_such_pkg_xyz.sub:act", NO_RUBRIC, base=tmp_path).identity
    assert len(bad_parent) == 64


def test_load_policy_replay_ref_is_relative_to_base_or_else_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submission = tmp_path / "submission"
    recordings = submission / "recs"
    recordings.mkdir(parents=True)
    np.save(recordings / "0.npy", np.tile(np.asarray(HOME, dtype=np.float32), (2, 1)))
    inside = load_policy("r", str(recordings), NO_RUBRIC, base=submission)
    assert isinstance(inside.adapter, ReplayAdapter)
    assert inside.adapter.ref == "recs"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    outside = load_policy("r", str(recordings), NO_RUBRIC, base=elsewhere)
    assert outside.adapter.ref == "recs"
    assert outside.identity == inside.identity
    np.save(recordings / "1.npy", np.tile(np.asarray(HOME, dtype=np.float32), (3, 1)))
    assert load_policy("r", str(recordings), NO_RUBRIC, base=submission).identity != inside.identity


# --- checkpoint folders: refused before anything is loaded -------------------------------------------------


def _checkpoint(folder: Path, *, nested: bool = False) -> Path:
    weights = folder / "pretrained_model" if nested else folder
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "config.json").write_text('{"type": "act"}', encoding="utf-8")
    return weights


def test_a_checkpoint_with_a_pickle_is_refused_even_in_pretrained_model(tmp_path: Path) -> None:
    weights = _checkpoint(tmp_path / "run", nested=True)
    (weights / "optimizer.pt").write_bytes(b"\x80\x04")
    with pytest.raises(BenchtopError, match=r"contains files only pickle can load: optimizer\.pt"):
        load_policy("p", str(tmp_path / "run"), NO_RUBRIC, base=tmp_path)


def test_processor_code_is_refused_in_batch_mode(tmp_path: Path) -> None:
    weights = _checkpoint(tmp_path / "run")
    (weights / "policy_preprocessor.json").write_text(
        '{"steps": [{"registry_name": "normalizer_processor"}, {"class": "evil.Step"}]}', encoding="utf-8"
    )
    with pytest.raises(
        BenchtopError, match=r"names processor steps by Python class: policy_preprocessor\.json"
    ):
        load_policy("p", str(weights), NO_RUBRIC, base=tmp_path, allow_code=False)


def test_processor_code_lists_every_step_not_named_by_registry(tmp_path: Path) -> None:
    (tmp_path / "a_ok.json").write_text(
        '{"steps": [{"registry_name": "device_processor"}]}', encoding="utf-8"
    )
    (tmp_path / "b_class.json").write_text(
        '{"steps": [{"registry_name": "x", "class": "pkg.Both"}, {"class": "pkg.Only"}]}', encoding="utf-8"
    )
    (tmp_path / "c_odd.json").write_text('{"steps": ["text", {"registry_name": 3}]}', encoding="utf-8")
    (tmp_path / "d_not_steps.json").write_text('{"steps": {"a": 1}}', encoding="utf-8")
    (tmp_path / "e_list.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "f_broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "g_binary.json").write_bytes(b"\xff\xfe")
    assert processor_code(tmp_path) == [
        "b_class.json: pkg.Both",
        "b_class.json: pkg.Only",
        "c_odd.json: step 0",
        "c_odd.json: step 1",
    ]
