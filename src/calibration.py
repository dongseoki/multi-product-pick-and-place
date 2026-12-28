"""v0 핀홀 카메라. 베이스 좌표는 월드와 일치하며 길이 단위는 m다."""

import logging
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rgb_camera import CAMERAS, Frame, robot_joint_ids

logger = logging.getLogger(__name__)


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

    def unproject_to_z_plane(self, pixel, z_m):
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
        view = calibration.view_for_frame(frame, episode_id=7, now_s=1.26, max_age_s=0.02)
        xyz_m = view.unproject_to_z_plane((959.5, 539.5), z_m=-0.007)
    """

    def __init__(self, model):
        """고정 카메라의 베이스 기준 자세와 손목 카메라의 장착 자세를 저장한다.

        Args:
            model: 카메라 위치(m), 방향과 로봇 관절 구조를 정의한 v0 MjModel.

        Returns:
            None. 계산 결과는 이후 view_for_frame 호출에서 재사용한다.

        Raises:
            ValueError: v0 관절 구성이 맞지 않거나 손목 카메라가 gripper_base에
                장착되어 있지 않은 경우.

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
        self._model = model
        self._fk = mj.MjData(model)
        self._q = model.jnt_qposadr[robot_joint_ids(model)]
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
        body = self._fk.body(int(body_id))
        axes = body.xmat.reshape(3, 3)
        return body.xpos + axes @ offset, axes @ rotation

    def view_for_frame(self, frame: Frame, *, episode_id, now_s, max_age_s) -> View:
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
            project로 공간 점을 픽셀로, unproject_to_z_plane으로 픽셀을 수평면 위 점으로 바꾼다.

        Raises:
            ValueError: 영상 형식, 카메라 이름, 회차, 시각 또는 관절 표본이
                Frame.is_valid_for 검사를 통과하지 못한 경우.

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
            self._fk.qpos[self._q] = frame.joints.position
            mj.mj_kinematics(self._model, self._fk)
            origin, rotation = self._to_base(
                self._model.body("gripper_base").id, origin, rotation
            )
        h, w = frame.rgb.shape[:2]
        fovy = np.deg2rad(self._model.camera(name).fovy[0])
        f = 0.5 * h / np.tan(0.5 * fovy)
        k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        logger.debug(
            "event=view_calibrated episode=%s camera=%s frame_time_s=%.6f "
            "focal_px=%.3f origin_m=%s",
            episode_id, name, frame.time_s, f, origin,
        )
        return View(k, origin.copy(), rotation.copy())
