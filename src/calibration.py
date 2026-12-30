"""v0 핀홀 카메라. 베이스 좌표는 월드와 일치하며 길이 단위는 m다."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rgb_camera import CAMERAS, Frame, robot_joint_ids

logger: logging.Logger = logging.getLogger(__name__)

# 광선이 평면과 이보다 평행에 가까우면 만나는 점을 믿을 수 없다.
MIN_RAY_SLOPE: float = 1e-9


class InvalidFrameError(ValueError):
    """Frame.is_valid_for에서 이미 거부 사유를 기록한 입력이다."""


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

    def project(self, point: np.ndarray) -> np.ndarray:
        """공간에 있는 점이 영상의 어느 픽셀에 보일지 구한다.

        Args:
            point: 로봇 바닥의 가운데를 원점으로 잰 점의 `[x, y, z]` 위치(m).
                예: `np.array([0.06984411, 0.21046622, -0.007])`은 배치부 카메라 바로 아래의
                칸 바닥 높이에 있는 점이다.

        Returns:
            왼쪽 위에서 잰 `[가로 u, 세로 v]` 픽셀 위치. 화면 밖이어도 그대로 돌려준다.
            예: 위의 예시 점은 1920×1080 영상의 한가운데인 `[959.5, 539.5]`에 보인다.

        Raises:
            ValueError: 점이 카메라의 뒤쪽에 있거나 위치를 계산할 수 없는 경우.

        함수 상세 설명:
            배치 후보의 중심을 영상에 표시하거나 그 주변의 색을 검사할 때 쓴다.
            예를 들어 칸 바닥의 중심은 view.project([x, y, -0.007])로 투영한다.

            핀홀 투영(Pinhole Projection)에서 K는 내부 행렬, C는 광학 중심,
            R은 카메라에서 베이스로의 회전이다. 베이스의 점 P를 카메라로
            옮길 때는 역회전 R.T를 사용한다.

                [X, Y, Z] = R.T @ (P - C)
                uvw = K @ [X, Y, Z]
                (u, v) = (uvw[0] / Z, uvw[1] / Z)

            K의 마지막 행이 [0, 0, 1]이므로 uvw[2]는 전방 깊이 Z(m)다.
            배열을 읽기 전에는 반올림한 좌표가 영상 안에 있는지 확인한다.
            가려짐 여부는 투영만으로 알 수 없다.

            참고 자료:
                OpenCV 핀홀 카메라 모델
                https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
        """
        uvw = self.intrinsic @ self.rotation.T @ (point - self.origin)
        if not np.isfinite(uvw).all() or uvw[2] <= 0:
            raise ValueError("point outside camera half-space")
        return uvw[:2] / uvw[2]

    def unproject_to_z_plane(self, pixel: Sequence[float] | np.ndarray, z_m: float) -> np.ndarray:
        """영상의 픽셀 하나가 실제로 어느 위치인지, 그 점의 높이를 알 때 구한다.

        영상만으로는 점이 얼마나 멀리 있는지 알 수 없다. 높이를 정해 주면 카메라에서 픽셀
        방향으로 뻗은 직선이 그 높이의 평면과 만나는 점을 찾을 수 있다.

        Args:
            pixel: 영상 왼쪽 위에서 잰 `(가로 u, 세로 v)` 픽셀 위치.
                예: `(959.5, 539.5)`는 1920×1080 영상의 한가운데다.
            z_m: 찾으려는 점의 높이(m). 로봇 바닥이 0이다. 예: `-0.007`은 v0 칸 바닥의 높이다.

        Returns:
            로봇 바닥의 가운데를 원점으로 잰 `[x, y, z]` 위치(m).
            예: 배치부 카메라에서 위의 예시 값을 넣으면 약 `[0.0698, 0.2105, -0.007]`이다.

        Raises:
            ValueError: 직선이 평면과 거의 나란하거나 카메라 앞쪽에서 만나지 않는 경우.

        함수 상세 설명:
            병뚜껑 윗면의 높이 z_cap(m)를 알면 윤곽의 각 픽셀을
            view.unproject_to_z_plane((u, v), z_cap)으로 변환해 실제 지름을 추정할 수 있다.
            한 픽셀에 여러 깊이의 점이 투영되므로 높이를 잘못 지정하면
            복원한 위치와 크기에도 오차가 생긴다.

            역투영(Back-projection)과 광선·평면 교차를 순서대로 계산한다.
            내부 행렬 K에 대해 K @ d = [u, v, 1]을 풀어 카메라 방향 d를 얻고,
            회전 R로 베이스 방향 ray를 구한다. C는 베이스 기준 광학 중심이다.

                ray = R @ d
                P = C + scale * ray
                P[2] = z_m  →  scale = (z_m - C[2]) / ray[2]

            ray는 단위벡터로 정규화하지 않는다. scale은 카메라 전방 축을
            따라 잰 깊이(m)다. abs(ray[2]) < 1e-9이면 교점 계산이 불안정하고,
            scale <= 0이면 교점이 광학 중심 또는 그 뒤에 있어 제외한다.

            참고 자료:
                OpenCV 핀홀 모델과 깊이의 모호성
                https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
                NumPy 선형 연립방정식 풀이
                https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html
        """
        ray = self.rotation @ np.linalg.solve(self.intrinsic, [*pixel, 1.0])
        if abs(ray[2]) < MIN_RAY_SLOPE:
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
        view = calibration.view_for_frame(frame, episode_id=7, now_s=1.26, max_age_s=0.02)
        xyz_m = view.unproject_to_z_plane((959.5, 539.5), z_m=-0.007)
    """

    def __init__(self, model: mj.MjModel) -> None:
        """카메라 세 대가 어디에 어떤 방향으로 달려 있는지 계산해 둔다.

        Args:
            model: 카메라와 로봇이 있는 v0 장면의 MuJoCo 모델.
                예: `mj.MjModel.from_xml_path("scenes/v0.xml")`.

        Raises:
            ValueError: 로봇의 관절 구성이 v0와 다르거나 손목 카메라가 그리퍼에 달려 있지 않은 경우.
            KeyError: 모델에 필요한 카메라나 로봇 부품이 없는 경우.

        함수 상세 설명:
            장면을 불러온 뒤 calibration = Calibration(model)로 한 번 준비한다.
            v0에서는 모델의 설치 치수와 자세를 알고 있으므로 영상에서 장착
            변환을 추정할 필요가 없다. 고정 카메라는 베이스 기준으로 저장하고
            손목 카메라는 움직이는 gripper_base 기준으로 저장한다.

            mju_quat2Mat으로 장착 쿼터니언을 회전행렬 R_mj로 변환한다.
            MuJoCo 카메라는 +Y가 위쪽이고 -Z가 전방이다. OpenCV의 오른쪽,
            아래쪽, 전방 축을 장착 바디 기준으로 표현하려면 X축은 유지하고
            Y축과 Z축의 부호를 바꾼다.

                R_mount = R_mj @ diag(1, -1, -1)

            참고 자료:
                MuJoCo 카메라 축과 장착 방식
                https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera
                https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mju-quat2mat
                OpenCV 카메라 좌표계
                https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
        """
        self._model: mj.MjModel = model
        # 촬영 순간의 손목 자세를 다시 계산할 때 쓰는 별도의 상태다.
        self._kinematics: mj.MjData = mj.MjData(model)
        self._qpos_indices: np.ndarray = model.jnt_qposadr[robot_joint_ids(model)]
        mj.mj_kinematics(model, self._kinematics)
        self._mounts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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

    def _to_base(
        self, body_id: int, offset: np.ndarray, rotation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """부품에 붙은 카메라의 위치와 방향을 로봇 바닥 기준으로 바꾼다.

        Args:
            body_id: 카메라가 붙은 부품의 번호. 예: `model.body("gripper_base").id`는 그리퍼다.
            offset: 부품의 원점에서 카메라까지의 `[x, y, z]` 거리(m).
                예: 손목 카메라는 `np.array([0, 0.016, 0.112])`다.
            rotation: 카메라의 방향을 부품 기준의 방향으로 바꾸는 3×3 회전 행렬.
                예: `np.diag([1.0, -1.0, -1.0])`은 똑바로 아래를 보는 카메라다.

        Returns:
            `(카메라의 위치 [x, y, z] m, 카메라의 방향을 나타내는 3×3 회전 행렬)`.
            예: 배치부 카메라의 위치는 약 `[0.0698, 0.2105, 0.738]`이다.

        함수 상세 설명:
            손목이 회전하면 장착 위치의 변위도 함께 회전한다. view_for_frame에서
            순기구학을 갱신한 뒤 _to_base(body_id, offset, rotation)을 호출해
            그 시점의 광학 중심과 방향을 얻는다.

            강체 변환(Rigid Transformation)의 합성에서 A = body.xmat은
            바디에서 베이스로의 회전이고 b = body.xpos는 바디 원점이다.
            위치에는 병진 b를 더하고 방향에는 회전만 적용한다.

                origin = b + A @ offset
                R_camera_to_base = A @ rotation

            참고 자료:
                Modern Robotics 3.3.1 동차 변환의 합성
                https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-1-homogeneous-transformation-matrices/
                MuJoCo 바디의 전역 위치와 자세
                https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjdata
        """
        body = self._kinematics.body(int(body_id))
        axes = body.xmat.reshape(3, 3)
        return body.xpos + axes @ offset, axes @ rotation

    def view_for_frame(
        self, frame: Frame, *, episode_id: int, now_s: float, max_age_s: float,
    ) -> View:
        """영상을 찍은 순간의 카메라 위치와 방향을 구해 픽셀을 실제 위치로 바꿀 준비를 한다.

        Args:
            frame: 찍은 영상과 그 순간의 기록. 예: `camera.capture("wrist_view")`의 반환값.
            episode_id: 지금 진행 중인 회차 번호. 예: `7`.
            now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
            max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

        Returns:
            이 영상 한 장에 맞는 `View`. `project`로 실제 위치를 픽셀로, `unproject_to_z_plane`으로
            픽셀을 실제 위치로 바꾼다.
            예: 1920×1080 배치부 영상이면 `view.intrinsic[0, 0]`(초점거리)은 약 `1444.3`픽셀이다.

        Raises:
            InvalidFrameError: 영상이 다른 회차의 것이거나, 오래됐거나, 형식이 잘못된 경우.
                `ValueError`의 한 종류다.

        함수 상세 설명:
            검출한 픽셀을 변환하기 전에 프레임마다 호출한다. 예를 들어
            calibration.view_for_frame(frame, episode_id=7, now_s=1.26, max_age_s=0.02)는
            7회차에서 최근 20 ms 이내에 촬영한 영상을 사용한다.

            손목 영상은 촬영 후에도 팔이 움직일 수 있다. 촬영 당시의 관절각을
            qpos에 넣고 mj_kinematics로 순기구학(Forward Kinematics)을 계산해
            장착 바디의 자세를 복원한다. 각속도는 표본 검증에만 사용한다.

            v0의 원근 카메라는 정사각형 픽셀과 영상 중앙의 주점을 가정한다.
            영상 높이 h, 너비 w, 수직 화각 θ(rad)에 대해 광축과 영상 상단이
            이루는 직각삼각형에서 tan(θ/2) = (h/2) / f가 성립한다.

                fx = fy = f = h / (2 * tan(θ/2))
                cx = (w - 1) / 2,  cy = (h - 1) / 2
                K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]

            픽셀 중심 번호가 0부터 시작하므로 주점은 양 끝 번호의 평균이다.
            검출용으로 영상을 자르거나 축소했다면 픽셀을 원본 좌표로 되돌린다.

            참고 자료:
                MuJoCo 수직 화각과 순기구학
                https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera-fovy
                https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-kinematics
                OpenCV 내부 행렬
                https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
        """
        if not frame.is_valid_for(episode_id, now_s, max_age_s):
            raise InvalidFrameError("invalid or stale camera frame")
        name = frame.camera_id
        origin, rotation = self._mounts[name]
        if name == "wrist_view":
            # 손목 카메라는 팔을 따라 움직이므로 촬영 순간의 관절각으로 자세를 복원한다.
            self._kinematics.qpos[self._qpos_indices] = frame.joints.position
            mj.mj_kinematics(self._model, self._kinematics)
            origin, rotation = self._to_base(
                self._model.body("gripper_base").id, origin, rotation
            )

        # 영상의 높이와 세로 시야각으로 초점거리를 구해 내부 행렬을 만든다.
        height_px, width_px = frame.rgb.shape[:2]
        fovy_rad = np.deg2rad(self._model.camera(name).fovy[0])
        focal_px = 0.5 * height_px / np.tan(0.5 * fovy_rad)
        intrinsic = np.array([
            [focal_px, 0, (width_px - 1) / 2], [0, focal_px, (height_px - 1) / 2], [0, 0, 1],
        ])
        logger.debug(
            "event=view_calibrated episode=%s camera=%s frame_time_s=%.6f "
            "focal_px=%.3f origin_m=%s",
            episode_id, name, frame.time_s, focal_px, origin,
        )
        return View(intrinsic, origin.copy(), rotation.copy())
