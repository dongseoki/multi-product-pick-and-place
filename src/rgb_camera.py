"""v0 작업용 RGB와 시뮬레이션 시각 기준의 관절 표본."""

import logging
from dataclasses import dataclass
from typing import Self

import cv2
import mujoco as mj
import numpy as np

logger: logging.Logger = logging.getLogger(__name__)
CAMERAS: tuple[str, ...] = ("pickup_view", "packing_view", "wrist_view")
# v0 로봇의 회전 관절 수. 팔 6개와 그리퍼 6개를 더한 값이다.
ROBOT_JOINT_COUNT: int = 12


def robot_joint_ids(model: mj.MjModel) -> np.ndarray:
    """로봇의 팔과 그리퍼에 있는 회전 관절 12개의 번호를 찾는다.

    Args:
        model: 로봇이 들어 있는 v0 장면의 MuJoCo 모델.
            예: `mj.MjModel.from_xml_path("scenes/v0.xml")`.

    Returns:
        관절 번호 12개를 작은 수부터 담은 배열. 이 번호로 관절의 각도와 속도가 저장된
        위치를 찾는다. 예: v0 장면은 `[0, 1, 2, ..., 11]`이다.

    Raises:
        ValueError: 로봇의 관절이 12개가 아니거나 회전하지 않는 관절이 섞여 있는 경우.
        KeyError: 모델에 로봇의 바닥 부품 `g_base`가 없는 경우.

    함수 상세 설명:
        촬영과 손목 자세 복원에서 같은 순서로 관절을 다룰 때 사용한다.
        관절이 속한 바디의 루트가 g_base인지 확인해 병 등 다른 물체의
        관절을 제외한다. flatnonzero는 조건에 맞는 ID를 오름차순으로 준다.

        MuJoCo에서 관절 ID는 상태 배열의 시작 주소와 다를 수 있다.
        예를 들어 자유 관절은 위치와 자세에 7개, 속도에 6개 원소를 쓴다.
        v0 로봇의 회전 관절(Hinge Joint)은 각 배열에서 한 칸씩 차지하므로
        다음과 같이 시작 주소만으로 각도와 각속도를 읽을 수 있다.

            ids = robot_joint_ids(model)
            angles = data.qpos[model.jnt_qposadr[ids]]
            rates = data.qvel[model.jnt_dofadr[ids]]

        참고 자료:
            MuJoCo 모델의 바디 계층과 관절 주소
            https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjmodel
    """
    roots = model.body_rootid[model.jnt_bodyid]
    ids = np.flatnonzero(roots == model.body("g_base").id)
    if len(ids) != ROBOT_JOINT_COUNT or not np.all(model.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE):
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

    def to_bgr(self) -> np.ndarray:
        """빨강과 파랑의 순서를 바꿔 OpenCV가 기대하는 색 순서의 영상을 만든다.

        Returns:
            크기가 같은 새 영상. 원본은 바뀌지 않는다.
            예: 빨간 픽셀 `[255, 0, 0]`은 `[0, 0, 255]`가 된다.

        함수 상세 설명:
            cv2.imwrite("frame.png", frame.to_bgr())처럼 BGR 입력을 받는
            함수에 전달할 때 쓴다. COLOR_RGB2BGR은 각 픽셀의 빨강과 파랑
            채널을 교환하며 밝기 값이나 픽셀 위치는 바꾸지 않는다.

                bgr[v, u] = rgb[v, u, ::-1]

            병뚜껑 검출처럼 cv2.COLOR_RGB2HSV를 지정하는 경우에는
            frame.rgb를 그대로 전달한다. 먼저 to_bgr()을 호출하면 빨강과
            파랑이 바뀐 상태로 색상 범위를 검사하게 된다.

            참고 자료:
                OpenCV cvtColor와 채널 순서
                https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html
        """
        return cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)

    def is_valid_for(self, episode_id: int, now_s: float, max_age_s: float) -> bool:
        """이 영상을 지금 회차의 로봇 동작에 써도 되는지 확인한다.

        Args:
            episode_id: 지금 진행 중인 회차 번호. 예: `7`.
            now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
            max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

        Returns:
            써도 되면 `True`, 아니면 `False`. 영상 형식과 카메라 이름이 맞고, 같은 회차에서
            찍었으며, 너무 오래되지 않아야 한다. 손목 영상에는 같은 순간의 관절 기록도 있어야 한다.
            예: 7회차의 1.25초에 찍은 영상을 위의 예시 값으로 확인하면 `True`다.

        함수 상세 설명:
            인식 결과를 현재 회차의 로봇 동작에 사용하기 전에 검사한다.
            예를 들어 frame.is_valid_for(7, 1.26, 0.02)는 7회차의 시뮬레이션
            시각 1.26초를 기준으로 다음 시간 조건을 적용한다.

                0 <= now_s - frame.time_s <= max_age_s

            회차가 바뀌면 같은 시각이 다시 나타날 수 있어 회차 번호도 비교한다.
            손목 카메라는 관절각에 따라 자세가 바뀌므로 관절 표본과 영상의
            시각이 정확히 같아야 한다. 이 조건은 v0의 동기 촬영 방식에 따른다.
            고정 카메라도 표본이 있으면 동일하게 검사한다.

            참고 자료:
                MuJoCo 시뮬레이션 시각과 상태 배열
                https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjdata
        """
        reason = self._rejection_reason(episode_id, now_s, max_age_s)
        if reason is None:
            return True
        logger.debug(
            "event=frame_rejected episode=%s camera=%s reason=%s frame_episode=%s "
            "frame_time_s=%s sim_time_s=%s max_age_s=%s",
            episode_id, self.camera_id, reason, self.episode_id, self.time_s, now_s, max_age_s,
        )
        return False

    def _rejection_reason(self, episode_id: int, now_s: float, max_age_s: float) -> str | None:
        """이 영상을 쓰면 안 되는 이유를 찾는다.

        Args:
            episode_id: 지금 진행 중인 회차 번호. 예: `7`.
            now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
            max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

        Returns:
            쓸 수 없는 이유를 나타내는 짧은 이름. 써도 되면 `None`.
            예: 6회차에 찍은 영상을 7회차에 쓰려고 하면 `"episode_mismatch"`다.
        """
        if (
            not isinstance(self.rgb, np.ndarray)
            or self.rgb.dtype != np.uint8
            or self.rgb.ndim != 3
            or self.rgb.shape[2] != 3
            or not self.rgb.size
        ):
            return "invalid_rgb"
        if self.camera_id not in CAMERAS:
            return "unknown_camera"
        if self.episode_id != episode_id:
            return "episode_mismatch"
        if not np.isfinite(max_age_s) or max_age_s < 0:
            return "invalid_max_age"
        if not 0 <= now_s - self.time_s <= max_age_s:
            return "frame_expired" if now_s - self.time_s > max_age_s else "invalid_timestamp"
        return self._joint_rejection_reason()

    def _joint_rejection_reason(self) -> str | None:
        """함께 저장한 관절 기록에 문제가 있으면 그 이유를 찾는다.

        Returns:
            문제를 나타내는 짧은 이름. 문제가 없으면 `None`.
            예: 손목 카메라로 찍었는데 관절 기록이 없으면 `"joints_missing"`이다.
            고정 카메라는 관절 기록이 없어도 `None`이다.
        """
        if self.joints is None:
            return "joints_missing" if self.camera_id == "wrist_view" else None
        if self.joints.time_s != self.time_s:
            return "joint_time_mismatch"
        samples = (self.joints.position, self.joints.velocity)
        if not all(a.shape == (ROBOT_JOINT_COUNT,) and np.isfinite(a).all() for a in samples):
            return "invalid_joints"
        return None


class Camera:
    """한 회차 동안 세 카메라에서 작업용 RGB 영상을 수집한다.

    물리 스텝 사이에 capture를 동기 호출한다. 회차가 바뀌면 새로 생성한다.

    Example:
        with Camera(model, data, episode_id=7, width=1280, height=720) as camera:
            frame = camera.capture("pickup_view")
            # frame.rgb.shape == (720, 1280, 3)
    """

    def __init__(
        self, model: mj.MjModel, data: mj.MjData, episode_id: int,
        width: int = 1920, height: int = 1080,
    ) -> None:
        """카메라로 영상을 찍을 준비를 한다.

        Args:
            model: 카메라가 있는 v0 장면의 MuJoCo 모델.
                예: `mj.MjModel.from_xml_path("scenes/v0.xml")`.
            data: 찍을 순간의 시각과 관절 상태를 읽을 시뮬레이션 상태. 예: `mj.MjData(model)`.
            episode_id: 찍은 영상에 적을 회차 번호. 예: `7`.
            width: 영상의 가로 픽셀 수. 예: `1920`.
            height: 영상의 세로 픽셀 수. 예: `1080`.

        Raises:
            ValueError: 로봇의 관절 구성이 v0와 다르거나 영상이 모델이 허용하는 크기보다 큰 경우.

        함수 상세 설명:
            회차 시작 시 Camera(model, data, episode_id=7)로 준비한 뒤
            여러 번 촬영해도 렌더러와 복사용 MjData를 재사용한다. qpos_indices와
            dof_indices에는 각각 관절각과 각속도를 읽을 인덱스를 저장한다.

            MjvOption은 렌더링할 요소를 선택한다. 모든 site와 5번 그룹의
            geom을 숨겨 검증용 표시가 색상 검출에 섞이지 않게 한다.
            이 설정은 물리 시뮬레이션의 충돌 판정에 영향을 주지 않는다.

            참고 자료:
                MuJoCo 시각화 그룹 설정
                https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjvoption
        """
        self.model: mj.MjModel = model
        self.data: mj.MjData = data
        self.episode_id: int = episode_id

        # 관절각과 각속도를 읽을 위치를 찾고, 촬영 순간을 복사할 공간을 만든다.
        joint_ids = robot_joint_ids(model)
        self.qpos_indices: np.ndarray = model.jnt_qposadr[joint_ids]
        self.dof_indices: np.ndarray = model.jnt_dofadr[joint_ids]
        self.snapshot: mj.MjData = mj.MjData(model)

        # 작업 영상에 검증용 표시가 찍히지 않도록 숨긴다.
        self.options: mj.MjvOption = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.geomgroup[5] = 0
        self.renderer: mj.Renderer = mj.Renderer(model, width=width, height=height)
        self._seen: set[str] = set()
        logger.info(
            "event=camera_initialized episode=%s width_px=%d height_px=%d",
            episode_id, width, height,
        )

    def __enter__(self) -> Self:
        """`with` 문에서 쓸 카메라를 돌려준다.

        Returns:
            이 카메라 자신. 예: `with Camera(model, data, episode_id=7) as camera:`의 `camera`다.

        함수 상세 설명:
            with Camera(model, data, episode_id=7) as camera: 구문에서
            Python이 자동으로 호출한다. 블록 안에서 camera.capture("pickup_view")
            등을 호출하면 초기화 때 만든 렌더러를 그대로 사용한다.

            참고 자료:
                Python 컨텍스트 관리자 진입
                https://docs.python.org/3/reference/datamodel.html#object.__enter__
        """
        return self

    def __exit__(self, *args: object) -> None:
        """`with` 문이 끝나면 그림을 그리는 데 쓴 자원을 정리한다.

        Args:
            *args: 도중에 오류가 났을 때 Python이 넘겨주는 오류 정보 3개.
                예: 정상적으로 끝나면 `(None, None, None)`이다.

        함수 상세 설명:
            with 블록을 정상적으로 끝내거나 촬영 중 예외로 빠져나올 때
            Python이 자동으로 호출한다. renderer.close()로 그래픽 자원을
            반납하므로 해당 카메라의 촬영은 블록 안에서 마친다.

            참고 자료:
                Python 컨텍스트 관리자 종료와 예외 처리
                https://docs.python.org/3/reference/datamodel.html#object.__exit__
        """
        self.renderer.close()

    def capture(self, camera_id: str) -> Frame:
        """지금 장면을 지정한 카메라로 찍는다.

        Args:
            camera_id: 카메라의 이름. 예: `"pickup_view"`는 병을 집는 쪽, `"packing_view"`는 박스 쪽,
                `"wrist_view"`는 손목에 달린 카메라다.

        Returns:
            영상과 함께 카메라 이름, 회차, 찍은 시각, 그 순간의 관절 상태를 담은 `Frame`.
            예: 1920×1080으로 준비했다면 `frame.rgb.shape`은 `(1080, 1920, 3)`이다.

        Raises:
            ValueError: 없는 카메라의 이름을 지정한 경우.

        함수 상세 설명:
            물리 스텝 사이에 frame = camera.capture("wrist_view")처럼
            동기 호출한다. 촬영 중에는 같은 data로 다음 스텝을 진행하지 않는다.

            화면에는 위치나 방향을 확인하려고 덧그린 표시가 보일 수 있다.
            이 함수는 그런 표시를 영상에 넣지 않는다. 예를 들어 색으로 물체를
            찾을 때 화면에 그려 둔 표시가 물체 색처럼 섞여 오인되는 일을 막는다.
            장면 속 물체 자체나 시뮬레이션의 충돌 판정은 바뀌지 않는다.

            mj_step 직후에는 적분된 관절각과 렌더링에 쓰이는 바디 자세가
            서로 다른 시점에 해당할 수 있다. 시각, 일반화 좌표(qpos), 일반화
            속도(qvel)를 복사한 뒤 복사본에 mj_forward를 호출하면 시간을
            진행시키지 않고 해당 자세로 장면을 갱신할 수 있다.

            영상과 관절 표본에는 같은 snap.time을 기록한다. 이후 팔이 움직여도
            Calibration.view_for_frame은 frame.joints.position으로 촬영 순간의 손목
            자세를 계산할 수 있다.

            참고 자료:
                MuJoCo 시뮬레이션 스텝과 순동역학(Forward Dynamics)
                https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward
        """
        if camera_id not in CAMERAS:
            raise ValueError(camera_id)
        # mj_step 직후에도 렌더링 자세와 엔코더 시각을 맞추고 원본은 변경하지 않는다.
        snap = self.snapshot
        snap.time = self.data.time
        snap.qpos[:] = self.data.qpos
        snap.qvel[:] = self.data.qvel
        # 런처 장면에서 박스는 mocap 바디이므로 qpos만으로는 현재 위치가 복원되지 않는다.
        snap.mocap_pos[:] = self.data.mocap_pos
        snap.mocap_quat[:] = self.data.mocap_quat
        mj.mj_forward(self.model, snap)
        self.renderer.update_scene(snap, camera=camera_id, scene_option=self.options)
        joints = JointSample(snap.time, snap.qpos[self.qpos_indices], snap.qvel[self.dof_indices])
        frame = Frame(
            self.renderer.render(), camera_id, self.episode_id, snap.time, joints
        )
        if camera_id not in self._seen:
            self._seen.add(camera_id)
            logger.info(
                "event=first_frame episode=%s camera=%s sim_time_s=%.6f",
                self.episode_id, camera_id, snap.time,
            )
        return frame
