"""새로 찍은 사진으로 추정한 목표만 작업 관리자에 전달하고, 시뮬레이터의 정답 위치는 숨긴다."""

from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from ament_index_python.packages import get_package_share_path
from multi_ppp_interfaces.srv import CaptureScene, CheckStandby, ObserveStandby
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.client import Client
from rclpy.node import Node

from .planning_obstacles import PLACED_BOTTLE_COUNT, is_box_in_belt
from .simulation_environment import CONTROL_PERIOD_NS, SimulationEnvironment

if TYPE_CHECKING:
    from .perception import Estimate, VirtualCamera


def open_camera(scene: Path) -> 'VirtualCamera':
    """설치된 프로젝트 코드와 uv 패키지를 찾을 수 있게 한 뒤 가상 카메라를 만든다.

    ROS 2 Jazzy의 `rclpy`와 프로젝트의 파이썬 패키지를 한 프로그램에서 함께 쓰기 위한 준비다.

    Args:
        scene: 실행용 MuJoCo 장면 파일 경로. 예: `Path('batch/v0.xml')`.

    Returns:
        촬영 준비를 마친 카메라. 예: `observe()`를 부르면 두 곳을 찍는다.

    Raises:
        PackageNotFoundError: `multi_ppp_bringup` 패키지가 설치되지 않은 경우.
        FileNotFoundError: uv 패키지 위치가 적힌 `uv_site.txt`가 없는 경우.
        ValueError: 장면 파일을 읽을 수 없거나 내용이 잘못된 경우.
    """
    share: Path = get_package_share_path('multi_ppp_bringup')
    sys.path.extend([str(share / 'python'), (share / 'uv_site.txt').read_text()])
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from .perception import VirtualCamera
    return VirtualCamera(scene)


class StandbyObserver:
    """한 번에 사진 한 쌍만 처리하며, 현재 회차의 관측 결과를 서비스로 알려 준다."""

    def __init__(self, node: Node, environment: SimulationEnvironment) -> None:
        """별도 스레드에서 카메라를 준비하고 관측 서비스를 연다.

        사진을 처리하는 동안에도 서비스 응답과 대기 명령 전송이 멈추지 않게 한다.

        Args:
            node: 통신에 사용할 ROS 2 노드. 예: 회차를 관리하는 `EpisodeManagerNode`.
            environment: 회차 준비 결과를 보관하는 객체.
                예: `SimulationEnvironment(node, 'batch/layouts.csv')`.
        """
        self.env: SimulationEnvironment = environment
        self.worker: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1)
        self.camera: Future[VirtualCamera] = self.worker.submit(
            open_camera, environment.metadata.with_name('v0.xml'))
        self.render: Future[Estimate] | None = None
        self.episode: int | None = None
        self.capture: Client = node.create_client(CaptureScene, '/simulation/capture_scene')
        node.create_service(ObserveStandby, '/standby/observe', self.observe,
                            callback_group=MutuallyExclusiveCallbackGroup())

    def ready(self) -> bool:
        """카메라와 장면 복사 서비스를 사용할 수 있는지 확인한다.

        Returns:
            둘 다 준비됐으면 `True`, 아니면 `False`. 예: 카메라를 만드는 중이면 `False`다.

        Raises:
            Exception: 카메라를 만들다가 실패한 경우. `open_camera()`에서 난 오류를 그대로 전달한다.
        """
        if not self.camera.done():
            return False
        self.camera.result()
        return self.capture.service_is_ready()

    def reset(self) -> None:
        """이전 회차의 사진과, 취소된 작업에서 늦게 나온 결과를 버린다."""
        self.episode = None
        if self.render is not None:
            self.render.cancel()
        self.render = None

    async def observe(self, request: ObserveStandby.Request,
                      reply: ObserveStandby.Response) -> ObserveStandby.Response:
        """현재 회차의 시각과, 처리가 끝났으면 사진에서 찾은 두 목표를 응답에 채운다.

        사진을 처리하는 동안에도 시뮬레이션 시각을 알려 주어, 사진이 끝내 나오지 않으면
        요청한 쪽이 제한 시간을 넘겼다고 판단할 수 있게 한다.

        Args:
            request: 관측할 회차 번호가 담긴 요청. 예: `ObserveStandby.Request(episode_id=1)`.
            reply: ROS 2가 만들어 준, 값을 채울 빈 응답. 예: `ObserveStandby.Response()`.

        Returns:
            값을 채운 `reply`. 예: 사진을 처리하는 중이면 `targets_valid`는 `False`이고,
            회차가 준비되지 않았으면 `failure`는 `'episode not prepared'`다.
        """
        # 준비를 마친 현재 회차의 요청만 받는다.
        state: CheckStandby.Response | None = self.env.observation
        if not state or request.episode_id != self.episode or self.env.stopped:
            reply.failure = 'episode not prepared'
            return reply

        # 촬영할 때 팔 명령을 다시 보내면 실행 중인 궤적을 덮어쓸 수 있어 관측만 한다.
        try:
            sample: CaptureScene.Response = await self.capture.call_async(CaptureScene.Request())
        except Exception as error:
            reply.failure = f'snapshot failed: {error}'
            return reply
        if state is not self.env.observation or sample.generation != state.generation:
            reply.failure = 'simulation reset during recognition'
            return reply
        # 사진 처리가 끝나지 않아도 제한 시간을 잴 수 있도록 현재 시각을 먼저 채운다.
        reply.episode_id = request.episode_id
        reply.generation = state.generation
        reply.start_s = state.start_s
        reply.now_s = sample.time_s
        # 초기화 직후 최소 한 제어 주기가 지난 관절 상태로만 대기 여부를 판정한다.
        if sample.time_s - state.start_s < CONTROL_PERIOD_NS * 1e-9:
            return reply

        # 같은 시각의 두 RGB를 한 번에 렌더링한다. 처리 중에는 영상 대기 상태만 반환한다.
        command: np.ndarray = np.asarray(state.command)
        if self.render is None:
            self.render = self.worker.submit(
                self.camera.result().observe, sample, request.episode_id, command)
        elif self.render.done():
            try:
                result: Estimate = self.render.result()
                self._fill(reply, result, sample, command)
            except Exception as error:
                reply.failure = f'camera failed: {error}'
            finally:
                self.render = None
        return reply

    @staticmethod
    def _fill(reply: ObserveStandby.Response, result: 'Estimate',
              sample: CaptureScene.Response, command: np.ndarray) -> None:
        """사진에서 찾은 목표를 서비스 응답에 옮겨 적는다.

        다른 회차의 결과이면 아무것도 적지 않는다.

        Args:
            reply: 값을 채울 응답. 예: 1번 회차 번호와 현재 시각이 이미 적힌 응답.
            result: 사진 두 장으로 추정한 결과. 예: `VirtualCamera.observe()`의 결과.
            sample: 지금의 관절 상태가 담긴 장면. 예: `/simulation/capture_scene` 서비스의 응답.
            command: 대기 자세의 7축 목표 각도(rad).
                예: 약 `[1.504, -0.404, 1.852, 1.571, -1.638, -3.020, 0.15]`.
        """
        from .perception import at_standby
        if (result.generation, result.episode_id) != (reply.generation, reply.episode_id):
            return
        reply.captured_s = result.captured_s
        reply.joints_ready = result.joints_ready and at_standby(
            np.asarray(sample.qpos[:7]), np.asarray(sample.qvel[:7]), command)
        box_xy = result.place.box_center_m
        caps = result.place.cap_centers_m
        # 박스 중심과 놓인 병뚜껑 3개가 모두 유한하고 벨트 범위 안일 때만 유효 관측으로 채운다.
        obstacles_ok = (
            box_xy is not None and is_box_in_belt(box_xy)
            and len(caps) == PLACED_BOTTLE_COUNT
            and all(len(xy) == 2 and all(map(math.isfinite, xy)) for xy in caps)
        )
        if result.pick.valid and result.place.valid and obstacles_ok:
            reply.pick_m = list(result.pick.position_m)
            reply.place_m = list(result.place.position_m)
            reply.pick_error_m = result.pick.error_m
            reply.place_error_m = result.place.error_m
            reply.box_center_m = [float(box_xy[0]), float(box_xy[1])]
            reply.placed_caps_xy_m = [float(coord) for xy in caps for coord in xy]
            reply.targets_valid = True

    def close(self) -> None:
        """처리 중인 사진이 끝나기를 기다린 뒤 카메라와 스레드를 정리한다."""
        self.reset()
        try:
            if self.camera.exception() is None:
                self.worker.submit(self.camera.result().close).result()
        finally:
            self.worker.shutdown()
