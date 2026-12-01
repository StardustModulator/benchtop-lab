# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo tasks, scenes, success checks, perturbations and scripted experts for the SO-101 arm."""

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.experts import (
    CartesianPlanner,
    ExpertError,
    FSMExpert,
    PickLiftExpert,
    PlanError,
    PlaybackExpert,
    PushExpert,
    ReachExpert,
    make_expert,
)
from benchtop_sim.geometry import Pose
from benchtop_sim.ik import AxisAlignment, DampedLeastSquaresIK, IKOptions, IKResult, IKTarget
from benchtop_sim.kinematics import KinematicChain, so101_chain
from benchtop_sim.regions import REGIONS, Region, Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.scene import CameraSpec, LightSpec, ObjectSpec, RobotSpec, SceneSpec, TableSpec
from benchtop_sim.so101 import JOINT_LIMITS, JOINT_NAMES, JOINTS, LEROBOT_SIM
from benchtop_sim.splits import SeedSplits
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks import (
    TASKS,
    ObstaclePlaceTask,
    PickLiftTask,
    PickPlaceTask,
    PushTask,
    ReachTask,
    SortTask,
    StackTask,
    make_task,
)
from benchtop_sim.units import ctrl_to_lerobot, lerobot_to_ctrl

__all__ = [
    "JOINTS",
    "JOINT_LIMITS",
    "JOINT_NAMES",
    "LEROBOT_SIM",
    "REGIONS",
    "TASKS",
    "AxisAlignment",
    "BenchtopEnv",
    "CameraSpec",
    "CartesianPlanner",
    "DampedLeastSquaresIK",
    "EnvConfig",
    "ExpertError",
    "FSMExpert",
    "IKOptions",
    "IKResult",
    "IKTarget",
    "InitState",
    "KinematicChain",
    "LightSpec",
    "ObjectPose",
    "ObjectSpec",
    "ObstaclePlaceTask",
    "PickLiftExpert",
    "PickLiftTask",
    "PickPlaceTask",
    "PlanError",
    "PlaybackExpert",
    "Pose",
    "PushExpert",
    "PushTask",
    "ReachExpert",
    "ReachTask",
    "Region",
    "RngStreams",
    "RobotSpec",
    "SceneSpec",
    "Sector",
    "SeedSplits",
    "SortTask",
    "StackTask",
    "TableSpec",
    "Task",
    "TaskStatus",
    "Workspace",
    "__version__",
    "ctrl_to_lerobot",
    "lerobot_to_ctrl",
    "make_expert",
    "make_task",
    "so101_chain",
]

__version__ = "0.1.0.dev0"
