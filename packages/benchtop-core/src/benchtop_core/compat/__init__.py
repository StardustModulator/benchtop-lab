# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The LeRobot boundary: with `benchtop_core.policies` (ADR-007), the only module that imports LeRobot.

Everything else in the monorepo uses the typed wrappers exported here, so a LeRobot API change is fixed in one
place and caught by the contract tests in `packages/benchtop-core/tests/compat/`.

Importing this package is cheap: `lerobot` and `torch` are imported only when a function that needs them is
called (PLAN §11), so `benchtop --help` and sim-only commands start fast.
"""

from benchtop_core.compat._accelerator import (
    AcceleratorInfo,
    MixedPrecision,
    choose_precision,
    describe_accelerator,
)
from benchtop_core.compat._datasets import (
    DatasetInfo,
    DatasetView,
    EpisodeInfo,
    FeatureSpec,
    Frame,
    open_dataset,
)
from benchtop_core.compat._envhub import HubEnvs, make_hub_env
from benchtop_core.compat._hardware import (
    SO101_MOTORS,
    ArmBackend,
    ArmRole,
    MotionNotAllowedError,
    MotorBus,
    SO101Arm,
    calibrate_command,
    calibration_file,
    connect_so101,
)
from benchtop_core.compat._hardware_fake import FakeSO101Bus
from benchtop_core.compat._policies import LoadedPolicy, load_policy
from benchtop_core.compat._policy_card import (
    ENV_STATE_KEY,
    IMAGE_PREFIX,
    STATE_KEY,
    PolicyCard,
    PolicyInputFeature,
    read_policy_card,
    resolve_device,
)
from benchtop_core.compat._recorder import DatasetRecorder, RecordingLog
from benchtop_core.compat._runtime import HubLogin, TorchInfo, hub_login, lerobot_import_error, torch_info
from benchtop_core.compat._version import (
    SUPPORTED_LEROBOT,
    LeRobotVersion,
    lerobot_version,
    require_supported_lerobot,
)

__all__ = [
    "ENV_STATE_KEY",
    "IMAGE_PREFIX",
    "SO101_MOTORS",
    "STATE_KEY",
    "SUPPORTED_LEROBOT",
    "AcceleratorInfo",
    "ArmBackend",
    "ArmRole",
    "DatasetInfo",
    "DatasetRecorder",
    "DatasetView",
    "EpisodeInfo",
    "FakeSO101Bus",
    "FeatureSpec",
    "Frame",
    "HubEnvs",
    "HubLogin",
    "LeRobotVersion",
    "LoadedPolicy",
    "MixedPrecision",
    "MotionNotAllowedError",
    "MotorBus",
    "PolicyCard",
    "PolicyInputFeature",
    "RecordingLog",
    "SO101Arm",
    "TorchInfo",
    "calibrate_command",
    "calibration_file",
    "choose_precision",
    "connect_so101",
    "describe_accelerator",
    "hub_login",
    "lerobot_import_error",
    "lerobot_version",
    "load_policy",
    "make_hub_env",
    "open_dataset",
    "read_policy_card",
    "require_supported_lerobot",
    "resolve_device",
    "torch_info",
]
