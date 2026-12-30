"""단일 GL 스레드에서 작업 카메라 영상 두 장을 렌더링하고 병목 목표를 추정한다.

시뮬레이터 본체(StandbyMonitor)가 보내 준 한 스텝의 스냅샷을 사진 촬영용
MuJoCo 장면에 그대로 복원해 투입부(pickup_view)·배치부(packing_view) 영상을 찍는다.
검출기에는 시뮬레이션 정답 좌표 대신 보정된 RGB 영상과 촬영 순간의 관절 정보만 넘긴다.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mujoco as mj
import numpy as np
from src.calibration import Calibration
from src.rgb_camera import Camera, Frame, JointSample
from src.vision_targets import estimate_pick, estimate_place, Target


class SceneSample(Protocol):
    """시뮬레이션 한 스텝의 물리 상태 스냅샷 규약.

    가상 카메라가 장면을 복원해 사진을 찍을 때만 사용하며,
    물체 위치를 찾는 검출기(estimate_pick, estimate_place)에는 직접 전달하지 않는다.

    Attributes:
        generation: 리셋할 때마다 1씩 올라가는 세대 번호(이전 회차 스냅샷 구분용).
        time_s: 스냅샷이 찍힌 시뮬레이션 시각(초).
        qpos: 시뮬레이션 전체 관절 및 자유 물체(병 등)의 위치 배열.
        qvel: 시뮬레이션 전체 자유도의 속도 배열.
        box_position: mocap 바디인 상자(packing_box)의 위치 (x, y, z)(m).
        box_rotation: 상자(packing_box)의 회전 쿼터니언 (w, x, y, z).
    """

    generation: int
    time_s: float
    qpos: list[float]
    qvel: list[float]
    box_position: list[float]
    box_rotation: list[float]


@dataclass(frozen=True)
class Estimate:
    """같은 리셋 세대·촬영 시각·관절 표본으로 계산한 집기·놓기 목표 한 쌍.

    Attributes:
        episode_id: 이번 시험 회차 번호.
        generation: 이 추정 결과가 속한 리셋 세대 번호.
        captured_s: 두 카메라 영상이 촬영된 시뮬레이션 시각(초).
        pick: 투입부 영상에서 찾은 '집을 병목' 목표 추정 결과.
        place: 배치부 영상에서 찾은 '내려놓을 빈 칸의 병목' 목표 추정 결과.
        joints_ready: 두 영상의 촬영 시각·관절 표본이 일치하고,
            로봇 7축이 대기 자세에 안정적으로 멈춰 있었는지 여부.
    """

    episode_id: int
    generation: int
    captured_s: float
    pick: Target
    place: Target
    joints_ready: bool


def at_standby(q: np.ndarray, v: np.ndarray, command: np.ndarray) -> bool:
    """로봇 팔 6축과 열린 그리퍼 1축(총 7축)이 대기 자세에 멈춰 있는지 검사한다.

    Args:
        q: 현재 7축 관절 위치 배열(rad). 모양은 (7,).
        v: 현재 7축 관절 속도 배열(rad/s). 모양은 (7,).
        command: 대기 자세 목표 명령 배열(rad). 모양은 (7,)이며
            마지막 원소 command[-1]은 그리퍼 열림 명령 0.15여야 한다.

    Returns:
        아래 조건을 모두 만족하면 True, 하나라도 어긋나면 False다.
        - 세 배열의 모양이 모두 (7,)일 것
        - 그리퍼 명령이 열림 기준 0.15 rad과 1e-9 이내로 같을 것
        - 모든 축의 위치 오차 |q - command| <= 0.001 rad (약 0.057도 이하)
        - 모든 축의 속도 크기 |v| <= 0.01 rad/s (약 0.57도/초 이하, 정지 상태)
    """
    return bool(
        command.shape == (7,) and q.shape == v.shape == (7,)
        and abs(command[-1] - 0.15) <= 1e-9
        and np.all(np.abs(q - command) <= 0.001) and np.all(np.abs(v) <= 0.01)
    )


def estimate_pair(pick: Frame, place: Frame, calibration: Calibration,
                  episode: int, generation: int, command: np.ndarray) -> Estimate:
    """보정된 두 RGB 영상과 동기 관절 표본만으로 집기·놓기 목표를 추정한다.

    Args:
        pick: 투입부 고정 카메라('pickup_view')가 찍은 RGB 프레임.
        place: 배치부 고정 카메라('packing_view')가 찍은 RGB 프레임.
        calibration: 픽셀 좌표를 3차원 로봇 베이스 좌표로 바꾸는 카메라 보정 정보.
        episode: 현재 회차 번호.
        generation: 현재 리셋 세대 번호.
        command: 대기 자세 7축 목표 명령(rad).

    Returns:
        두 병목 목표(pick, place)와 촬영 동기성·대기 정지 여부(joints_ready)를
        함께 담은 Estimate.
    """
    # 1. 두 사진이 정확히 같은 시각·같은 관절 상태에서 찍혔고,
    #    그 순간 로봇 7축이 흔들림 없이 대기 자세에 있었는지 검사한다.
    joints: JointSample | None = pick.joints
    aligned: bool = bool(
        joints is not None and place.joints is not None and pick.time_s == place.time_s
        and joints.time_s == place.joints.time_s == pick.time_s
        and np.array_equal(joints.position, place.joints.position)
        and np.array_equal(joints.velocity, place.joints.velocity)
        and at_standby(joints.position[:7], joints.velocity[:7], command)
    )

    # 2. 두 영상과 카메라 보정값만으로 각각 집기·놓기 병목 좌표를 계산한다.
    #    max_age_s=0.0으로 두 영상의 촬영 시각 동기성(place.time_s == pick.time_s)만
    #    여기서 확인하고, 렌더링·검출에 걸린 지연은 이후 상태 전이 시점에 따로 검사한다.
    pickup: Target = estimate_pick(
        pick, calibration, episode_id=episode, now_s=pick.time_s, max_age_s=0.0)
    packing: Target = estimate_place(
        place, calibration, episode_id=episode, now_s=pick.time_s, max_age_s=0.0)
    return Estimate(episode, generation, pick.time_s, pickup, packing, aligned)


class VirtualCamera:
    """물리를 따로 진행하지 않고 스냅샷만으로 작업 영상을 찍는 가상 카메라.

    OpenGL(EGL) 컨텍스트는 생성한 스레드에서만 사용·해제해야 하므로,
    StandbyObserver의 단일 워커 스레드에서 생성·호출·종료한다.
    """

    def __init__(self, scene: Path) -> None:
        """렌더링용 MuJoCo 장면과 카메라를 한 번만 준비하고 예열 촬영을 마친다.

        Args:
            scene: 실행용 MuJoCo XML 장면 파일 경로(예: v0.xml).
        """
        # 1. 촬영 전용 MuJoCo 모델과 상태 버퍼를 불러온다(물리 적분에는 쓰지 않음).
        self.model: mj.MjModel = mj.MjModel.from_xml_path(str(scene))
        # 두 영상을 제한 시간 안에 렌더링하도록 오프스크린 그림자 맵 크기를 1024로 낮추고,
        # 오프스크린 버퍼 크기를 작업 해상도(1280x720)에 맞춘다.
        self.model.vis.quality.shadowsize = 1024
        self.model.vis.global_.offwidth = 1280
        self.model.vis.global_.offheight = 720
        self.data: mj.MjData = mj.MjData(self.model)

        # 2. 카메라 보정기와 정답 표식을 숨겨 찍는 Camera 인스턴스를 준비한다.
        self.calibration: Calibration = Calibration(self.model)
        self.camera: Camera = Camera(self.model, self.data, 0, 1280, 720)

        # 3. 첫 자동 회차가 시작될 때 그래픽 초기화 지연이 끼지 않도록 두 시점을 미리 한 번씩 촬영한다.
        self.camera.capture('pickup_view')
        self.camera.capture('packing_view')

    def observe(self, sample: SceneSample, episode: int, command: np.ndarray) -> Estimate:
        """스냅샷 하나로 투입부·배치부 영상을 찍고 두 병목 목표를 추정한다.

        Args:
            sample: StandbyMonitor에서 받은 단일 물리 스텝 상태 스냅샷.
            episode: 현재 시험 회차 번호.
            command: 대기 자세 7축 목표 명령(rad).

        Returns:
            스냅샷에서 렌더링한 두 영상으로 추정한 Estimate.
        """
        # 1. 스냅샷의 시각, 관절·병 상태(qpos/qvel), 상자(mocap) 위치·회전을 그대로 복사한다.
        #    mj_step을 부르지 않으므로 두 번째 물리 시뮬레이션이 진행되지 않는다.
        self.data.time = sample.time_s
        self.data.qpos[:] = sample.qpos
        self.data.qvel[:] = sample.qvel
        self.data.mocap_pos[0] = sample.box_position
        self.data.mocap_quat[0] = sample.box_rotation
        self.camera.episode_id = episode

        # 2. 같은 스냅샷 상태에서 투입부와 배치부 고정 카메라 사진을 차례로 찍는다.
        #    (Camera.capture 내부에서 mj_forward로 자세만 갱신하고 정답 표식은 숨긴다.)
        pick: Frame = self.camera.capture('pickup_view')
        place: Frame = self.camera.capture('packing_view')

        # 3. 찍힌 두 사진과 보정 정보로 집기·놓기 목표 및 동기성 결과를 계산한다.
        return estimate_pair(pick, place, self.calibration, episode, sample.generation, command)

    def close(self) -> None:
        """GL 컨텍스트를 만든 워커 스레드에서 렌더러 그래픽 자원을 해제한다."""
        self.camera.renderer.close()
