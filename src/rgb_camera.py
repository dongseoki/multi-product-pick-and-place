"""v0 작업용 RGB와 시뮬레이션 시각 기준의 관절 표본."""

from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np

CAMERAS = ("pickup_view", "packing_view", "wrist_view")


def robot_joints(model):
    """베이스 아래의 팔·그리퍼 관절만 모델 순서대로 선택한다."""
    roots = model.body_rootid[model.jnt_bodyid]
    ids = np.flatnonzero(roots == model.body("g_base").id)
    if len(ids) != 12 or not np.all(model.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("v0 requires 12 robot hinges")
    return ids


@dataclass(frozen=True)
class JointSample:
    time_s: float
    position: np.ndarray
    velocity: np.ndarray


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    camera_id: str
    episode_id: int
    time_s: float
    joints: JointSample | None = None

    def bgr(self):
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)

    def valid(self, episode_id, now_s, max_age_s):
        if (
            not isinstance(self.rgb, np.ndarray)
            or self.rgb.dtype != np.uint8
            or self.rgb.ndim != 3
            or self.rgb.shape[2] != 3
            or not self.rgb.size
            or self.camera_id not in CAMERAS
            or self.episode_id != episode_id
            or not np.isfinite(max_age_s)
            or not 0 <= now_s - self.time_s <= max_age_s
        ):
            return False
        if self.joints is None:
            return self.camera_id != "wrist_view"
        return self.joints.time_s == self.time_s and all(
            a.shape == (12,) and np.isfinite(a).all()
            for a in (self.joints.position, self.joints.velocity)
        )


class Camera:
    """한 회차 동안 with 문으로 사용한다. 물리 스텝 사이에서 동기 호출한다."""

    def __init__(self, model, data, episode_id, width=1920, height=1080):
        self.model = model
        self.data = data
        self.episode_id = episode_id
        ids = robot_joints(model)
        self.q = model.jnt_qposadr[ids]
        self.v = model.jnt_dofadr[ids]
        self.snapshot = mj.MjData(model)
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.geomgroup[5] = 0
        self.renderer = mj.Renderer(model, width=width, height=height)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.renderer.close()

    def capture(self, camera_id: str) -> Frame:
        if camera_id not in CAMERAS:
            raise ValueError(camera_id)
        # mj_step 직후에도 렌더링 자세와 엔코더 시각을 맞추고 원본은 변경하지 않는다.
        snap = self.snapshot
        snap.time = self.data.time
        snap.qpos[:] = self.data.qpos
        snap.qvel[:] = self.data.qvel
        mj.mj_forward(self.model, snap)
        self.renderer.update_scene(snap, camera=camera_id, scene_option=self.options)
        joints = JointSample(snap.time, snap.qpos[self.q], snap.qvel[self.v])
        return Frame(
            self.renderer.render(), camera_id, self.episode_id, snap.time, joints
        )
