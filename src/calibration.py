"""v0 핀홀 카메라. 베이스 좌표는 월드와 일치하며 길이 단위는 m다."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rgb_camera import CAMERAS, Frame, robot_joints


@dataclass(frozen=True)
class View:
    intrinsic: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray  # OpenCV 카메라 축을 베이스 축으로 변환

    def project(self, point):
        uvw = self.intrinsic @ self.rotation.T @ (point - self.origin)
        if not np.isfinite(uvw).all() or uvw[2] <= 0:
            raise ValueError("point outside camera half-space")
        return uvw[:2] / uvw[2]

    def on_plane(self, pixel, z_m):
        """픽셀 중심에서 출발한 광선과 높이를 아는 수평면의 교점."""
        ray = self.rotation @ np.linalg.solve(self.intrinsic, [*pixel, 1.0])
        if abs(ray[2]) < 1e-9:
            raise ValueError("ray parallel to plane")
        scale = (z_m - self.origin[2]) / ray[2]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("no forward intersection")
        return self.origin + scale * ray


class Calibration:
    """장면 설계값과 촬영한 관절값만 사용한다. 실행 중인 MjData는 받지 않는다."""

    def __init__(self, model):
        self._model = model
        self._fk = mj.MjData(model)
        self._q = model.jnt_qposadr[robot_joints(model)]
        mj.mj_kinematics(model, self._fk)
        self._mounts = {}
        for name in CAMERAS:
            cam = model.camera(name)
            matrix = np.empty(9)
            mj.mju_quat2Mat(matrix, cam.quat)
            # MuJoCo의 위쪽 +Y, 전방 -Z를 OpenCV의 아래쪽 +Y, 전방 +Z로 변환
            rotation = matrix.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            if name == "wrist_view":
                if cam.bodyid[0] != model.body("gripper_base").id:
                    raise ValueError("unexpected wrist mount")
                mount = cam.pos.copy(), rotation
            else:
                mount = self._to_base(cam.bodyid[0], cam.pos, rotation)
            self._mounts[name] = mount

    def _to_base(self, body_id, offset, rotation):
        body = self._fk.body(int(body_id))
        axes = body.xmat.reshape(3, 3)
        return body.xpos + axes @ offset, axes @ rotation

    def view(self, frame: Frame, *, episode_id, now_s, max_age_s) -> View:
        if not frame.valid(episode_id, now_s, max_age_s):
            raise ValueError("invalid or stale camera frame")
        name = frame.camera_id
        origin, rotation = self._mounts[name]
        if name == "wrist_view":
            self._fk.qpos[self._q] = frame.joints.position
            mj.mj_kinematics(self._model, self._fk)
            origin, rotation = self._to_base(
                self._model.body("gripper_base").id, origin, rotation
            )
        h, w = frame.rgb.shape[:2]
        fovy = np.deg2rad(self._model.camera(name).fovy[0])
        f = 0.5 * h / np.tan(0.5 * fovy)
        k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        return View(k, origin.copy(), rotation.copy())
