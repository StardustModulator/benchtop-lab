# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_core.compat.load_policy` and friends (S26, ADR-034).

The fast tests use fakes and never import torch. The `slow` tests build tiny, randomly initialised ACT and
Diffusion checkpoints (`tests/plugins/benchtop_tiny_policies.py`) and load them for real.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import benchtop_core.compat._policies as module
import benchtop_core.compat._policy_card as card_module
from benchtop_core.compat import LoadedPolicy, PolicyCard, load_policy, read_policy_card, resolve_device
from benchtop_core.compat._policies import action_steps
from benchtop_core.errors import BenchtopError

ROOT = Path(__file__).resolve().parents[4]


# ------------------------------------------------------------------------------------------- devices


def _fake_torch(*, cuda: int = 0, mps: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda > 0, device_count=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.mark.parametrize(
    ("cuda", "mps", "request_", "expected"),
    [
        (0, False, "auto", "cpu"),
        (0, True, "auto", "mps"),
        (1, True, "auto", "cuda"),
        (2, False, " CUDA:1 ", "cuda:1"),
        (1, False, "cuda", "cuda"),
        (0, True, "mps", "mps"),
    ],
)
def test_devices_resolve_to_what_this_machine_has(
    monkeypatch: pytest.MonkeyPatch, cuda: int, mps: bool, request_: str, expected: str
) -> None:
    monkeypatch.setattr(card_module, "torch_module", lambda: _fake_torch(cuda=cuda, mps=mps))
    assert resolve_device(request_) == expected


def test_cpu_needs_no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_module, "torch_module", lambda: pytest.fail("cpu must not import torch"))
    assert resolve_device("Cpu") == "cpu"


@pytest.mark.parametrize(
    ("cuda", "mps", "request_", "message"),
    [
        (0, False, "cuda", "torch sees no CUDA GPU"),
        (1, False, "cuda:1", r"1 CUDA device\(s\)"),
        (0, False, "mps", "no Apple MPS device"),
        (0, False, "tpu", "Unknown device"),
        (0, False, "cuda:x", "Unknown device"),
    ],
)
def test_unavailable_devices_are_explained(
    monkeypatch: pytest.MonkeyPatch, cuda: int, mps: bool, request_: str, message: str
) -> None:
    monkeypatch.setattr(card_module, "torch_module", lambda: _fake_torch(cuda=cuda, mps=mps))
    with pytest.raises(BenchtopError, match=message) as caught:
        resolve_device(request_)
    assert "--device" in caught.value.fix


# ------------------------------------------------------------------------------------------- actions


def test_action_steps_accept_one_step_or_a_chunk() -> None:
    one = action_steps(np.arange(6.0), (6,))
    batch = action_steps(np.arange(6.0)[None], (6,))
    chunk = action_steps(np.arange(18.0).reshape(1, 3, 6), (6,))
    assert [step.tolist() for step in one] == [list(range(6))] == [step.tolist() for step in batch]
    assert [step[0] for step in chunk] == [0.0, 6.0, 12.0]
    assert all(step.dtype == np.float32 for step in [*one, *chunk])


@pytest.mark.parametrize("shape", [(2, 6), (1, 5), (7,), (1, 0, 6), (2, 3, 6), (1, 1, 1, 6)])
def test_action_steps_refuse_other_shapes(shape: tuple[int, ...]) -> None:
    with pytest.raises(BenchtopError, match="one action is"):
        action_steps(np.zeros(shape), (6,))


# ------------------------------------------------------------------------------------------- finding


def test_a_checkpoint_folder_or_its_parent_is_found(tmp_path: Path) -> None:
    model = tmp_path / "last" / "pretrained_model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    assert card_module.locate(model) == str(model)
    assert card_module.locate(tmp_path / "last") == str(model)
    assert card_module.locate("someone/act_so101") == "someone/act_so101"


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda root: root, "not a LeRobot checkpoint"),
        (lambda root: _touch(root / "model.safetensors"), "is a file"),
        (lambda root: root / "missing", "no checkpoint at"),
        (lambda root: str(root / "a" / "b"), "no checkpoint at"),
        (lambda root: "./owner/name", "no checkpoint at"),
    ],
)
def test_missing_checkpoints_are_explained(tmp_path: Path, make: Any, message: str) -> None:
    with pytest.raises(BenchtopError, match=message):
        card_module.locate(make(tmp_path))


def _touch(path: Path) -> Path:
    path.write_text("")
    return path


def test_threads_below_one_are_refused(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="threads must be at least 1"):
        load_policy(tmp_path, threads=0)


def test_cards_leave_out_placeholder_cameras_and_need_an_action() -> None:
    def feature(kind: str, shape: tuple[int, ...]) -> SimpleNamespace:
        return SimpleNamespace(type=SimpleNamespace(name=kind), shape=shape)

    config = SimpleNamespace(
        type="smolvla",
        empty_cameras=1,
        n_action_steps=50,
        input_features={
            "observation.state": feature("STATE", (6,)),
            "observation.images.empty_camera_0": feature("VISUAL", (3, 8, 8)),
            "observation.language": feature("LANGUAGE", (1,)),
        },
        output_features={"action": feature("ACTION", (6,))},
    )
    card = card_module.card_from_config(config)
    assert card == PolicyCard(
        "smolvla",
        (
            card_module.PolicyInputFeature("observation.state", "state", (6,)),
            card_module.PolicyInputFeature("observation.language", "other", (1,)),
        ),
        (6,),
        50,
    )
    config.output_features = {}
    with pytest.raises(BenchtopError, match="no `action` output"):
        card_module.card_from_config(config)


def test_missing_extras_and_hub_lookups_are_explained(tmp_path: Path) -> None:
    extra = card_module.missing_extra("diffusion", ImportError("pip install 'lerobot[diffusion]'"))
    assert "lerobot[diffusion]" in extra.what
    assert "uv pip install" in extra.fix
    assert "uv sync" in card_module.missing_extra(None, ImportError("no lerobot")).fix
    hub = card_module.unreadable("ckpts/act", OSError("404"))
    assert "Hugging Face Hub" in hub.what
    assert "typo" in hub.fix
    local = card_module.unreadable(str(tmp_path), OSError("bad"))
    assert "different LeRobot version" in local.cause


def test_saved_rename_maps_are_replaced() -> None:
    step = SimpleNamespace(rename_map={"a": "b"})
    module._clear_saved_renames(SimpleNamespace(steps=[step, SimpleNamespace()]))
    assert step.rename_map == {}


def test_importing_compat_still_does_not_import_torch() -> None:
    code = (
        "import sys, benchtop_core.compat; print('torch' in sys.modules or 'lerobot.policies' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == "False"


# ----------------------------------------------------- real checkpoints, marked slow


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from benchtop_tiny_policies import save_tiny_act, save_tiny_diffusion

    root = tmp_path_factory.mktemp("policies")
    return {
        "act": save_tiny_act(root / "act" / "pretrained_model", environment_state=7),
        "diffusion": save_tiny_diffusion(root / "diffusion", environment_state=7),
        "camera": save_tiny_act(root / "camera", cameras={"top": (16, 24)}, chunk_size=3),
    }


def _obs(**extra: object) -> dict[str, object]:
    return {
        "agent_pos": np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], np.float32),
        "environment_state": np.linspace(-0.5, 0.5, 7, dtype=np.float32),
        **extra,
    }


def _episode(policy: LoadedPolicy, seed: int, steps: int = 6, **extra: object) -> np.ndarray[Any, Any]:
    policy.reset(seed=seed)
    return np.stack([policy.act(_obs(**extra)) for _ in range(steps)])


@pytest.mark.slow
def test_cards_describe_tiny_act_and_diffusion(checkpoints: dict[str, Path]) -> None:
    act = read_policy_card(checkpoints["act"].parent)  # the folder that holds pretrained_model/
    assert act.policy_type == "act"
    assert [(f.name, f.kind, f.shape) for f in act.inputs] == [
        ("observation.state", "state", (6,)),
        ("observation.environment_state", "environment_state", (7,)),
    ]
    assert (act.action_shape, act.n_action_steps) == ((6,), 4)
    assert read_policy_card(checkpoints["diffusion"]).policy_type == "diffusion"


@pytest.mark.slow
def test_a_fresh_process_reads_cards_and_loads_policies(checkpoints: dict[str, Path]) -> None:
    """A spawned grading worker has imported no policy module; the types must still be known."""
    code = (
        "import sys; from benchtop_core.compat import load_policy; "
        "p = load_policy(sys.argv[1]); p.reset(seed=0); print(p.card.policy_type)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(checkpoints["diffusion"])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("diffusion")


@pytest.mark.slow
@pytest.mark.parametrize("name", ["act", "diffusion"])
def test_loaded_policies_return_six_finite_float32_targets(checkpoints: dict[str, Path], name: str) -> None:
    policy = load_policy(checkpoints[name])
    assert isinstance(policy, LoadedPolicy)
    assert policy.device == "cpu"
    actions = _episode(policy, seed=3)
    assert actions.shape == (6, 6)
    assert actions.dtype == np.float32
    assert np.isfinite(actions).all()
    assert np.array_equal(actions, _episode(policy, seed=3))  # reset clears every queue


@pytest.mark.slow
def test_diffusion_actions_depend_only_on_the_episode_seed(checkpoints: dict[str, Path]) -> None:
    policy = load_policy(checkpoints["diffusion"])
    first = _episode(policy, seed=11)
    assert not np.array_equal(first, _episode(policy, seed=12))
    assert np.array_equal(first, _episode(policy, seed=11))
    assert np.array_equal(first, _episode(load_policy(checkpoints["diffusion"]), seed=11))


@pytest.mark.slow
def test_rename_map_feeds_the_front_camera_to_a_policy_trained_on_top(checkpoints: dict[str, Path]) -> None:
    image = np.full((16, 24, 3), 200, np.uint8)
    plain = load_policy(checkpoints["camera"])
    plain.reset(seed=0)
    # LeRobot's own error, which the checkpoint adapter turns into a failed episode.
    with pytest.raises(KeyError, match=r"observation\.images\.top"):
        plain.act(_obs(pixels={"front": image}))
    renamed = load_policy(
        checkpoints["camera"], rename_map={"observation.images.front": "observation.images.top"}
    )
    actions = _episode(renamed, seed=0, pixels={"front": image})
    assert np.isfinite(actions).all()


@pytest.mark.slow
def test_images_must_be_hwc_uint8(checkpoints: dict[str, Path]) -> None:
    policy = load_policy(
        checkpoints["camera"], rename_map={"observation.images.front": "observation.images.top"}
    )
    policy.reset(seed=0)
    with pytest.raises(BenchtopError, match="dtype float32"):
        policy.act(_obs(pixels={"front": np.zeros((16, 24, 3), np.float32)}))


@pytest.mark.slow
def test_policy_output_dicts_and_action_chunks_are_unpacked(
    checkpoints: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    policy = load_policy(checkpoints["act"])
    inner = policy._policy  # type: ignore[attr-defined]
    calls: list[int] = []

    def chunk(batch: object) -> dict[str, torch.Tensor]:
        calls.append(1)
        return {"action": torch.arange(18.0).reshape(1, 3, 6)}

    monkeypatch.setattr(inner, "select_action", chunk)
    policy.reset(seed=0)
    actions = [policy.act(_obs()) for _ in range(4)]
    assert len(calls) == 2  # three queued steps, then a new chunk
    first = [a[0] for a in actions]
    assert first[1] - first[0] == pytest.approx(first[2] - first[1])
    assert first[3] == pytest.approx(first[0])


@pytest.mark.slow
def test_damaged_and_incomplete_checkpoints_are_explained(tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_act

    path = save_tiny_act(tmp_path / "pretrained_model", environment_state=7)
    (path / "policy_preprocessor.json").unlink()
    with pytest.raises(BenchtopError, match="Could not load the checkpoint") as caught:
        load_policy(path)
    assert "lerobot-train" in caught.value.fix
    weights = path / "model.safetensors"
    (path / "policy_preprocessor.json").write_text("{}")
    weights.write_bytes(b"\xff" * 16)  # a truncated, garbled safetensors header
    with pytest.raises(BenchtopError, match="Could not load the checkpoint"):
        load_policy(path)
    (path / "config.json").write_text(json.dumps({"type": "not-a-policy"}))
    with pytest.raises(BenchtopError, match="Could not load the checkpoint"):
        read_policy_card(path)
    (path / "config.json").write_text("{ not json")
    with pytest.raises(BenchtopError, match="Could not load the checkpoint"):
        read_policy_card(path)


@pytest.mark.slow
def test_peft_adapters_are_refused_with_a_clear_error(tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_act

    path = save_tiny_act(tmp_path / "pretrained_model", environment_state=7)
    config = json.loads((path / "config.json").read_text())
    config["use_peft"] = True
    (path / "config.json").write_text(json.dumps(config))
    (path / "adapter_config.json").write_text("{}")
    with pytest.raises(BenchtopError, match="PEFT adapter"):
        load_policy(path)


@pytest.mark.slow
def test_use_amp_runs_under_autocast(checkpoints: dict[str, Path]) -> None:
    policy = load_policy(checkpoints["act"])
    policy._amp = True  # type: ignore[attr-defined]  # as if the config set use_amp
    actions = _episode(policy, seed=0)
    assert actions.dtype == np.float32
    assert np.isfinite(actions).all()


@pytest.mark.slow
def test_threads_setting_reaches_torch(checkpoints: dict[str, Path]) -> None:
    import torch

    before = torch.get_num_threads()
    try:
        load_policy(checkpoints["act"], threads=2)
        assert torch.get_num_threads() == 2
        load_policy(checkpoints["act"], threads=None)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


@pytest.mark.slow
def test_an_image_checkpoint_loads_without_downloading_backbone_weights(
    checkpoints: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trained ACT config names torchvision's ImageNet weights; the grader container has no network."""
    import shutil

    from torchvision.models import _api  # type: ignore[import-untyped]

    folder = tmp_path / "camera"
    shutil.copytree(checkpoints["camera"], folder)
    config = json.loads((folder / "config.json").read_text())
    config["pretrained_backbone_weights"] = "ResNet18_Weights.IMAGENET1K_V1"
    (folder / "config.json").write_text(json.dumps(config))

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("tried to fetch torchvision backbone weights")

    # Patched where torchvision calls it, so a locally cached copy cannot hide the fetch.
    monkeypatch.setattr(_api.WeightsEnum, "get_state_dict", no_network)
    reference = load_policy(checkpoints["camera"])
    policy = load_policy(folder)
    image = np.full((16, 24, 3), 90, np.uint8)
    pixels = {"top": image}
    assert np.array_equal(_episode(policy, seed=1, pixels=pixels), _episode(reference, seed=1, pixels=pixels))
