"""v0 작업용 RGB와 시뮬레이션 시각 기준의 관절 표본."""

from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np

CAMERAS = ("pickup_view", "packing_view", "wrist_view")


def robot_joints(model):
    """v0 모델에서 팔과 그리퍼의 회전 관절을 모델 순서대로 찾는다.

    Args:
        model: 로봇 베이스인 g_base를 포함하는 MuJoCo 모델(MjModel).

    Returns:
        관절 ID 12개를 담은 정수 배열. 각 ID로 jnt_qposadr와 jnt_dofadr를
        조회하면 각각 위치와 속도를 읽을 인덱스를 얻는다.

    Raises:
        ValueError: 베이스 아래 관절이 12개가 아니거나 회전 관절 외의 관절이 있는 경우.
    """
    roots = model.body_rootid[model.jnt_bodyid]
    ids = np.flatnonzero(roots == model.body("g_base").id)
    if len(ids) != 12 or not np.all(model.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("v0 requires 12 robot hinges")
    return ids


@dataclass(frozen=True)
class JointSample:
    """촬영 순간에 읽은 팔과 그리퍼의 관절 상태.

    Attributes:
        time_s: 시뮬레이션 시각(초). 예를 들어 1.25는 시작 후 1초 250밀리초다.
        position: 모델 순서의 관절 각도 12개(rad). 배열 모양은 (12,)이며
            예를 들어 position[0]이 π/2이면 첫 관절의 각도는 90도다.
        velocity: 같은 순서의 관절 각속도 12개(rad/s). 예를 들어 0.5는
            초당 약 28.6도씩 양의 방향으로 회전한다는 뜻이다.
    """

    time_s: float
    position: np.ndarray
    velocity: np.ndarray


@dataclass(frozen=True)
class Frame:
    """카메라 한 대가 촬영한 RGB 영상 한 장과 그 순간의 기록.

    Attributes:
        rgb: (높이, 너비, 3) 모양의 uint8 배열. 각 채널은 0~255이며
            1920×1080 영상에서 rgb[100, 200]은 (u=200, v=100) 픽셀의 RGB 값이다.
        camera_id: 촬영한 카메라 이름. 예를 들어 손목 카메라는 'wrist_view'다.
        episode_id: 영상이 속한 실험 회차 번호. 예를 들어 7은 7번 회차다.
        time_s: 촬영한 시뮬레이션 시각(초). 예를 들어 1.25초다.
        joints: 촬영 시각과 일치하는 JointSample. 고정 카메라에서는 생략할 수 있다.
    """

    rgb: np.ndarray
    camera_id: str
    episode_id: int
    time_s: float
    joints: JointSample | None = None

    def bgr(self):
        """OpenCV에서 BGR 순서를 기대하는 함수에 쓸 영상으로 변환한다.

        Returns:
            원본과 크기와 자료형이 같은 새 배열. 예를 들어 빨간색 픽셀
            [255, 0, 0]은 [0, 0, 255]가 된다. 원본 RGB 배열은 유지된다.
        """
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)

    def valid(self, episode_id, now_s, max_age_s):
        """영상 형식, 카메라 이름, 회차, 촬영 시각과 관절 표본을 검사한다.

        Args:
            episode_id: 현재 실험 회차 번호. 프레임의 회차와 같아야 한다.
            now_s: 검사 시점의 시뮬레이션 시각(초).
            max_age_s: 촬영 후 허용할 최대 경과 시간(초). 예를 들어 0.02는 20 ms다.

        Returns:
            같은 회차의 정상 RGB 영상이고 경과 시간이 0 이상 max_age_s 이하이면
            True를 반환한다. 관절 표본이 있으면 촬영 시각이 일치하고 각도와 각속도가
            각각 유한한 값 12개여야 한다. 손목 영상에 표본이 없으면 False다.
        """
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
    """한 회차 동안 세 카메라에서 작업용 RGB 영상을 수집한다.

    물리 스텝 사이에 capture를 동기 호출한다. 회차가 바뀌면 새로 생성한다.

    Example:
        with Camera(model, data, episode_id=7, width=1280, height=720) as camera:
            frame = camera.capture("pickup_view")
            # frame.rgb.shape == (720, 1280, 3)
    """

    def __init__(self, model, data, episode_id, width=1920, height=1080):
        """작업용 렌더러와 촬영 시점의 상태를 복사할 공간을 준비한다.

        Args:
            model: v0 장면과 카메라를 정의한 MjModel.
            data: 촬영할 때마다 현재 시각과 관절 상태를 읽을 MjData.
            episode_id: 이 인스턴스에서 촬영한 모든 영상에 기록할 회차 번호.
            width: 영상 너비(px). 기본값은 1920이다.
            height: 영상 높이(px). 기본값은 1080이다.

        Returns:
            None. 초기화한 인스턴스는 with 문에서 사용한다.
        """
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
        """촬영을 시작할 때 with 문의 as 변수에 Camera 인스턴스 자신을 반환한다."""
        return self

    def __exit__(self, *args):
        """with 블록을 벗어날 때 렌더러 자원을 해제한다.

        Args:
            *args: Python이 전달하는 예외 유형, 예외 객체, 추적 정보.
                정상 종료 시 세 값은 모두 None이다.

        Returns:
            None. 블록 안에서 발생한 예외는 호출자에게 전달된다.
        """
        self.renderer.close()

    def capture(self, camera_id: str) -> Frame:
        """현재 상태를 복사해 검증용 표시를 숨긴 RGB 영상 한 장을 촬영한다.

        Args:
            camera_id: 투입부 'pickup_view', 배치부 'packing_view',
                손목 'wrist_view' 중 하나.

        Returns:
            RGB 배열, 카메라 이름, 회차 번호, 촬영 시각(초)과 같은 시각의
            관절 각도(rad) 및 각속도(rad/s)를 담은 Frame.

        Raises:
            ValueError: 지원하지 않는 카메라 이름을 지정한 경우.
        """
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
