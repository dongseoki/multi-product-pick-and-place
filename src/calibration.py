"""v0 핀홀 카메라. 베이스 좌표는 월드와 일치하며 길이 단위는 m다."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rgb_camera import CAMERAS, Frame, robot_joints


@dataclass(frozen=True)
class View:
    """한 프레임에서 영상 픽셀과 로봇 베이스 좌표를 연결하는 카메라 정보.

    픽셀 (u, v)는 왼쪽 위 픽셀 중심이 (0, 0)이고 오른쪽과 아래쪽으로 증가한다.
    베이스 좌표 (x, y, z)는 로봇 바닥을 원점으로 하며 길이 단위는 미터(m)다.

    Attributes:
        intrinsic: 초점거리와 주점(광축이 영상과 만나는 위치)을 담은 3×3 행렬.
            1920×1080 배치부 영상의 초점거리는 약 1444.3 px이고
            주점은 (959.5, 539.5) px이다.
        origin: 베이스 기준 카메라 광학 중심을 담은 길이 3의 배열(m).
            배치부 예시는 [0.06984411, 0.21046622, 0.738]이다.
        rotation: 카메라 기준 방향을 베이스 기준으로 바꾸는 3×3 회전행렬.
            각 열은 카메라의 오른쪽, 아래쪽, 전방을 나타내는 단위벡터다.
            행렬 원소는 단위가 없으며 배치부에서는 대각 원소가 (1, -1, -1)이다.
    """

    intrinsic: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray  # OpenCV 카메라 축을 베이스 축으로 변환

    def project(self, point):
        """베이스 기준의 공간 점이 영상에서 보일 픽셀 위치를 계산한다.

        Args:
            point: 베이스 기준 (x, y, z) 좌표(m). 예를 들어 배치부 광축 아래
                칸 바닥 높이의 점은 [0.06984411, 0.21046622, -0.007]이다.

        Returns:
            [u, v] 순서의 실수 배열(px). 위 예시는 1920×1080 영상에서
            [959.5, 539.5]가 된다. 화면 밖 좌표도 그대로 반환한다.

        Raises:
            ValueError: 점이 카메라 전방에 없거나 투영 계산값이 유한하지 않은 경우.
        """
        uvw = self.intrinsic @ self.rotation.T @ (point - self.origin)
        if not np.isfinite(uvw).all() or uvw[2] <= 0:
            raise ValueError("point outside camera half-space")
        return uvw[:2] / uvw[2]

    def on_plane(self, pixel, z_m):
        """광학 중심에서 픽셀을 지나는 직선이 지정한 수평면과 만나는 점을 구한다.

        Args:
            pixel: 원본 영상의 (u, v) 좌표(px). 예를 들어 1920×1080 영상의
                중앙은 (959.5, 539.5)다. 배열을 읽을 때의 순서는 rgb[v, u]다.
            z_m: 관찰한 특징점이 놓인 수평면의 베이스 기준 높이(m).
                v0 칸 바닥은 -0.007 m로 베이스 원점보다 7 mm 낮다.

        Returns:
            베이스 기준 [x, y, z] 좌표 배열(m). 배치부 영상 중앙과 칸 바닥
            높이를 사용하면 약 [0.06984411, 0.21046622, -0.007]이다.

        Raises:
            ValueError: 광선이 평면과 거의 평행하거나 카메라 앞쪽에 유한한
                교점이 없는 경우.
        """
        ray = self.rotation @ np.linalg.solve(self.intrinsic, [*pixel, 1.0])
        if abs(ray[2]) < 1e-9:
            raise ValueError("ray parallel to plane")
        scale = (z_m - self.origin[2]) / ray[2]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("no forward intersection")
        return self.origin + scale * ray


class Calibration:
    """v0 설치 치수와 촬영 당시 관절 각도로 프레임별 카메라 자세를 계산한다.

    고정 카메라의 위치와 방향은 처음에 계산해 둔다. 손목 카메라는 팔을 따라
    움직이므로 매번 촬영 시각의 관절 각도(rad)로 손목 자세를 다시 구한다.

    Example:
        calibration = Calibration(model)
        # 7번 회차의 1.25초에 촬영한 1920×1080 배치부 영상 예시
        view = calibration.view(frame, episode_id=7, now_s=1.26, max_age_s=0.02)
        xyz_m = view.on_plane((959.5, 539.5), z_m=-0.007)
    """

    def __init__(self, model):
        """고정 카메라의 베이스 기준 자세와 손목 카메라의 장착 자세를 저장한다.

        Args:
            model: 카메라 위치(m), 방향과 로봇 관절 구조를 정의한 v0 MjModel.

        Returns:
            None. 계산 결과는 이후 view 호출에서 재사용한다.

        Raises:
            ValueError: v0 관절 구성이 맞지 않거나 손목 카메라가 gripper_base에
                장착되어 있지 않은 경우.
        """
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
        """카메라가 장착된 부품의 현재 자세로 카메라 좌표계를 베이스에 맞춘다.

        Args:
            body_id: 카메라를 지지하는 MuJoCo 바디의 정수 ID.
            offset: 부품 원점에서 광학 중심까지의 부품 기준 변위 벡터(m).
                손목 카메라의 예시는 [0, 0.016, 0.112]다.
            rotation: 카메라의 방향 벡터를 부품 기준으로 변환하는 3×3 회전행렬.

        Returns:
            베이스 기준 광학 중심 배열(m)과 카메라에서 베이스로 방향을 변환하는
            3×3 회전행렬을 순서대로 담은 튜플.
        """
        body = self._fk.body(int(body_id))
        axes = body.xmat.reshape(3, 3)
        return body.xpos + axes @ offset, axes @ rotation

    def view(self, frame: Frame, *, episode_id, now_s, max_age_s) -> View:
        """촬영 시점의 카메라 자세와 영상 해상도에 맞는 변환 정보를 만든다.

        MuJoCo의 수직 화각(fovy)은 도(°) 단위다. 예를 들어 투입부의 41°를
        약 0.716 rad로 바꾼 뒤 영상 높이로 초점거리(px)를 계산한다.

        Args:
            frame: 원본 RGB 영상과 촬영 정보를 담은 Frame. 손목 영상에는
                같은 시각의 관절 각도(rad)와 각속도(rad/s)가 필요하다.
            episode_id: 이전 회차의 영상을 걸러내기 위한 현재 회차 번호.
            now_s: 유효성을 검사할 현재 시뮬레이션 시각(초).
            max_age_s: 허용할 최대 영상 나이(초). 예를 들어 0.02는 20 ms다.

        Returns:
            이 프레임의 내부 행렬, 베이스 기준 광학 중심과 회전행렬을 담은 View.
            project로 공간 점을 픽셀로, on_plane으로 픽셀을 수평면 위 점으로 바꾼다.

        Raises:
            ValueError: 영상 형식, 카메라 이름, 회차, 시각 또는 관절 표본이
                Frame.valid 검사를 통과하지 못한 경우.
        """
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
