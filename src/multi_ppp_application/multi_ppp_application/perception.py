"""Render paired work images on a single GL thread and estimate neck targets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mujoco as mj
import numpy as np
from src.calibration import Calibration
from src.rgb_camera import Camera, Frame, JointSample
from src.vision_targets import estimate_pick, estimate_place, Target


class SceneSample(Protocol):
    """Simulation-only snapshot. The detector never receives this object."""

    generation: int
    time_s: float
    qpos: list[float]
    qvel: list[float]
    box_position: list[float]
    box_rotation: list[float]


@dataclass(frozen=True)
class Estimate:
    """Two observations sharing a reset generation, camera time and robot sample."""

    episode_id: int
    generation: int
    captured_s: float
    pick: Target
    place: Target
    joints_ready: bool


def at_standby(q: np.ndarray, v: np.ndarray, command: np.ndarray) -> bool:
    """Check all six axes and the open gripper in radians and radians per second."""
    return bool(
        command.shape == (7,) and q.shape == v.shape == (7,)
        and abs(command[-1] - 0.15) <= 1e-9
        and np.all(np.abs(q - command) <= 0.001) and np.all(np.abs(v) <= 0.01)
    )


def estimate_pair(pick: Frame, place: Frame, calibration: Calibration,
                  episode: int, generation: int, command: np.ndarray) -> Estimate:
    """Use only calibrated RGB and synchronous joint samples for the two estimates."""
    joints: JointSample | None = pick.joints
    aligned: bool = bool(
        joints is not None and place.joints is not None and pick.time_s == place.time_s
        and joints.time_s == place.joints.time_s == pick.time_s
        and np.array_equal(joints.position, place.joints.position)
        and np.array_equal(joints.velocity, place.joints.velocity)
        and at_standby(joints.position[:7], joints.velocity[:7], command)
    )
    # 여기서는 촬영 동기성을 검사하고, 렌더링 및 검출 지연은 전이 시점에 따로 검사한다.
    pickup: Target = estimate_pick(
        pick, calibration, episode_id=episode, now_s=pick.time_s, max_age_s=0.0)
    packing: Target = estimate_place(
        place, calibration, episode_id=episode, now_s=pick.time_s, max_age_s=0.0)
    return Estimate(episode, generation, pick.time_s, pickup, packing, aligned)


class VirtualCamera:
    """Render live snapshots without advancing a second physics simulation."""

    def __init__(self, scene: Path) -> None:
        """Allocate the renderer once and warm it before the first automatic start."""
        self.model: mj.MjModel = mj.MjModel.from_xml_path(str(scene))
        # 두 영상을 유효 시간 안에 얻도록 오프스크린 그림자 맵의 크기를 줄인다.
        self.model.vis.quality.shadowsize = 1024
        self.model.vis.global_.offwidth = 1280
        self.model.vis.global_.offheight = 720
        self.data: mj.MjData = mj.MjData(self.model)
        self.calibration: Calibration = Calibration(self.model)
        self.camera: Camera = Camera(self.model, self.data, 0, 1280, 720)
        self.camera.capture('pickup_view')
        self.camera.capture('packing_view')

    def observe(self, sample: SceneSample, episode: int, command: np.ndarray) -> Estimate:
        """Restore both fixed views from exactly one sample, including the mocap box."""
        self.data.time = sample.time_s
        self.data.qpos[:] = sample.qpos
        self.data.qvel[:] = sample.qvel
        self.data.mocap_pos[0] = sample.box_position
        self.data.mocap_quat[0] = sample.box_rotation
        self.camera.episode_id = episode
        pick: Frame = self.camera.capture('pickup_view')
        place: Frame = self.camera.capture('packing_view')
        return estimate_pair(pick, place, self.calibration, episode, sample.generation, command)

    def close(self) -> None:
        """Release GL on the worker thread that created the context."""
        self.camera.renderer.close()
