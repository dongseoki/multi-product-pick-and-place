"""ros2_control이 사용하는 MuJoCo 시뮬레이터를 회차마다 초기화하고 일시정지·상태를 검증한다."""

import json
import logging
from math import isclose
from pathlib import Path
from time import monotonic
from typing import Any

from controller_manager_msgs.srv import ListControllers
from mujoco_ros2_control_msgs.srv import ResetWorld, SetPause, StepSimulation
from multi_ppp_interfaces.srv import CaptureScene, CheckStandby
from rclpy.client import Client
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.task import Future
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .arm_kinematics import ARM_JOINTS
from .layout_generator import Layout, read_layouts

logger: logging.Logger = logging.getLogger(__name__)


# 대기 명령의 길이는 250 Hz 제어기의 한 주기(4 ms)다.
CONTROL_PERIOD_NS: int = 4_000_000
# 일시정지 후 같은 세대의 물리 시각이 멈췄는지 두 번 읽는 사이의 실제 대기 시간(초)이다.
PAUSE_VERIFY_INTERVAL_S: float = 0.050


class SimulationEnvironment:
    """회차별 배치표와 시뮬레이터 확인 결과를 보관하고 초기화·일시정지 검증을 관리한다."""

    def __init__(self, node: Node, layouts_file: str) -> None:
        """배치표를 읽고 시뮬레이터에 요청을 보낼 통로를 만든다.

        Args:
            node: 통신에 사용할 ROS 2 노드. 예: 회차를 관리하는 `EpisodeManagerNode`.
            layouts_file: 회차별 배치표 CSV 경로. 예: `'batch/layouts.csv'`.

        Raises:
            FileNotFoundError: 배치표 파일이 없는 경우.
            KeyError: 배치표에 필요한 열이 없는 경우.
            ValueError: 배치표에 같은 회차가 두 번 나오거나 숫자가 아닌 값이 있는 경우.
        """
        self.node: Node = node
        self.steady_clock: Clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.layouts: dict[int, Layout] = read_layouts(layouts_file)
        self.metadata: Path = Path(layouts_file).with_name('run_config.json')
        logger.info('event=layouts_saved path=%s', layouts_file)
        prefix = '/mujoco_ros2_control_node/'
        self.pause: Client = node.create_client(SetPause, prefix + 'set_pause')
        self.reset: Client = node.create_client(ResetWorld, prefix + 'reset_world')
        self.step: Client = node.create_client(StepSimulation, prefix + 'step_simulation')
        self.check: Client = node.create_client(CheckStandby, '/simulation/check_standby')
        self.capture: Client = node.create_client(CaptureScene, '/simulation/capture_scene')
        self.controllers: Client = node.create_client(
            ListControllers, '/controller_manager/list_controllers')
        self.arm_commands: Publisher = node.create_publisher(
            JointTrajectory, '/arm_trajectory_controller/joint_trajectory', 1)
        self.gripper_commands: Publisher = node.create_publisher(
            Float64MultiArray, '/gripper_position_controller/commands', 1)
        self.observation: CheckStandby.Response | None = None
        self.stopped: bool = False

    def connected(self) -> bool:
        """시뮬레이터의 모든 서비스와 팔·그리퍼 제어기가 연결됐는지 확인한다.

        Returns:
            모두 연결됐으면 `True`, 하나라도 빠졌으면 `False`.
            예: 시뮬레이터가 아직 켜지는 중이면 `False`다.
        """
        publishers = (self.arm_commands, self.gripper_commands)
        return all(pub.get_subscription_count() > 0 for pub in publishers) and all(
            client.service_is_ready()
            for client in (self.pause, self.reset, self.step, self.check, self.capture,
                           self.controllers)
        )

    def stop(self) -> None:
        """준비 작업을 취소하고 시뮬레이터에 일시정지를 요청한다.

        요청만 보내고 실제로 멈췄는지는 확인하지 않는다. 늦게 도착한 응답으로 준비 작업이
        이어지는 것도 막는다.
        """
        self.stopped = True
        self.observation = None
        if self.pause.service_is_ready():
            self.pause.call_async(SetPause.Request(paused=True))

    async def _call(self, client: Client, request: Any) -> Any:
        """서비스에 요청을 보내고 성공한 응답만 돌려준다.

        Args:
            client: 요청을 보낼 서비스 연결. 예: 일시정지 서비스인 `self.pause`.
            request: 서비스에 맞는 요청 내용. 예: `SetPause.Request(paused=True)`.

        Returns:
            서비스가 보낸 응답. 예: `self.check`에 요청하면 `CheckStandby.Response`다.

        Raises:
            RuntimeError: 기다리는 동안 준비가 취소됐거나 서비스가 실패했다고 답한 경우.
        """
        response = await client.call_async(request)
        if self.stopped:
            raise RuntimeError('initialization canceled')
        if hasattr(response, 'success') and not response.success:
            raise RuntimeError(f'{client.srv_name}: {response.message}')
        return response

    async def _await_with_deadline(self, pending: Future, deadline_s: float) -> Any:
        """실제 시계 마감 시각 안에서만 비동기 응답을 기다린다.

        Args:
            pending: 결과를 받을 ROS `Future`. 예: `self.pause.call_async(...)`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 1.5`.

        Returns:
            응답 결과 객체. 예: `SetPause.Response`.

        Raises:
            TimeoutError: 마감 시각을 넘겨도 응답이 도착하지 않은 경우.
        """
        left_s = deadline_s - monotonic()
        if left_s <= 0.0:
            pending.cancel()
            raise TimeoutError('stop verification deadline exceeded')
        done: Future = Future()

        def _finish(_future: Future) -> None:
            if not done.done():
                done.set_result(True)

        def _expire() -> None:
            if not done.done():
                pending.cancel()
                done.set_exception(TimeoutError('stop verification deadline exceeded'))

        pending.add_done_callback(_finish)
        timer = self.node.create_timer(left_s, _expire, clock=self.steady_clock)
        try:
            await done
            if deadline_s - monotonic() <= 0.0:
                raise TimeoutError('stop verification deadline exceeded')
            return pending.result()
        finally:
            self.node.destroy_timer(timer)

    async def _sleep_wall(self, duration_s: float) -> None:
        """ROS 이벤트 루프를 막지 않고 실제 시간만큼 비동기로 대기한다.

        Args:
            duration_s: 대기할 실제 시간(초). 예: `0.050`.
        """
        done: Future = Future()
        timer = self.node.create_timer(
            duration_s, lambda: (not done.done()) and done.set_result(True),
            clock=self.steady_clock,
        )
        try:
            await done
        finally:
            self.node.destroy_timer(timer)

    async def capture_scene(self, deadline_s: float) -> CaptureScene.Response:
        """마감 시각 안에 채점·진단용 최신 물리 스냅샷을 한 번 읽는다.

        Args:
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 1.0`.

        Returns:
            최신 스냅샷 응답. 예: `CaptureScene.Response`.

        Raises:
            RuntimeError: 서비스가 준비되지 않은 경우.
            TimeoutError: 마감 시각 안에 응답을 받지 못한 경우.
        """
        if not self.capture.service_is_ready():
            raise RuntimeError('/simulation/capture_scene unavailable')
        return await self._await_with_deadline(
            self.capture.call_async(CaptureScene.Request()), deadline_s,
        )

    async def pause_and_verify(
        self, expected_generation: int, deadline_s: float,
    ) -> CaptureScene.Response:
        """물리 일시정지를 요청하고 50 ms 간격 두 응답으로 같은 세대의 시각 불변을 확인한다.

        Args:
            expected_generation: 멈춰야 할 현재 회차의 리셋 세대 번호. 예: `1`.
            deadline_s: 최초 중단 감지부터 공유하는 실제 마감 시각(초). 예: `monotonic() + 1.5`.

        Returns:
            정지가 확인된 마지막 스냅샷. 예: `first.time_s == last.time_s`인 응답.

        Raises:
            TimeoutError: 공유 마감 시각 안에 확인을 마치지 못한 경우.
            RuntimeError: 일시정지 거부, 세대 불일치 또는 물리 시각이 계속 진행된 경우.
        """
        if not self.pause.service_is_ready() or not self.capture.service_is_ready():
            raise RuntimeError('pause or capture service unavailable')
        reply: SetPause.Response = await self._await_with_deadline(
            self.pause.call_async(SetPause.Request(paused=True)), deadline_s,
        )
        if not reply.success:
            raise RuntimeError(f'set_pause rejected: {reply.message}')
        first: CaptureScene.Response = await self.capture_scene(deadline_s)
        wait_s = min(PAUSE_VERIFY_INTERVAL_S, deadline_s - monotonic())
        if wait_s < PAUSE_VERIFY_INTERVAL_S:
            raise TimeoutError('insufficient time to verify physics pause')
        await self._sleep_wall(PAUSE_VERIFY_INTERVAL_S)
        last: CaptureScene.Response = await self.capture_scene(deadline_s)
        if first.generation != expected_generation or last.generation != expected_generation:
            raise RuntimeError(
                f'generation mismatch during pause: expected={expected_generation} '
                f'got=({first.generation}, {last.generation})'
            )
        if first.time_s != last.time_s:
            raise RuntimeError(
                f'physics clock still running after pause: {first.time_s} -> {last.time_s}'
            )
        return last

    def _hold_standby(self, state: CheckStandby.Response) -> None:
        """초기화마다 팔 궤적과 그리퍼 열림 명령을 한 번씩 보낸다.

        Args:
            state: 초기화 직후 확인한 7축 대기 상태. 예: `/simulation/check_standby`의 응답.
        """
        point = JointTrajectoryPoint(positions=list(state.command[:-1]))
        point.time_from_start.nanosec = CONTROL_PERIOD_NS
        self.gripper_commands.publish(Float64MultiArray(data=[float(state.command[-1])]))
        self.arm_commands.publish(JointTrajectory(joint_names=list(ARM_JOINTS), points=[point]))

    async def prepare(self, episode: int) -> bool:
        """시뮬레이터를 이번 회차의 시작 상태로 되돌리고 올바른지 확인한다.

        Args:
            episode: 준비할 회차 번호. 예: `1`이면 키프레임 `episode_1`을 불러온다.

        Returns:
            준비를 마쳤으면 `True`. 제어기가 아직 켜지지 않았으면 `False`.

        Raises:
            KeyError: 배치표에 없는 회차인 경우.
            RuntimeError: 준비가 취소됐거나, 서비스가 실패했거나, 되돌린 상태가 예정과 다른 경우.
        """
        # 관절 상태 발행기와 팔·그리퍼 제어기가 모두 켜질 때까지 초기화를 미룬다.
        status: ListControllers.Response = await self._call(self.controllers, ListControllers.Request())
        active = {c.name for c in status.controller if c.state == 'active'}
        required = {'arm_trajectory_controller', 'gripper_position_controller', 'joint_state_broadcaster'}
        if not required <= active:
            return False

        # 물리 계산을 멈춘 채 이번 회차의 배치로 되돌린다.
        layout = self.layouts[episode]
        key = f'episode_{episode}'
        await self._call(self.pause, SetPause.Request(paused=True))
        before: CheckStandby.Response = await self._call(self.check, CheckStandby.Request())
        await self._call(self.reset, ResetWorld.Request(keyframe=key))
        request = CheckStandby.Request(keyframe=key)
        state: CheckStandby.Response = await self._call(self.check, request)
        if (not state.ready or state.generation != before.generation + 1 or
                state.first_step_checked):
            raise RuntimeError(state.reason or 'unexpected reset generation or premature step')
        actual = (*state.pickup_xy, *state.box_xy)
        if not all(isclose(a, b, abs_tol=1e-9) for a, b in zip(actual, layout.xy)):
            raise RuntimeError('reset does not match scheduled XY')

        # 대기 명령을 보낸 뒤 한 스텝만 진행해, 이전 회차의 명령이 남아 있지 않은지 확인한다.
        self._hold_standby(state)
        await self._call(self.step, StepSimulation.Request(steps=1))
        verified: CheckStandby.Response = await self._call(self.check, request)
        if not verified.ready or not verified.first_step_checked or (
                verified.generation != state.generation):
            raise RuntimeError(verified.reason or 'unverified first step')
        if before.generation == 0:
            config = json.loads(self.metadata.read_text())
            config['mujoco'] = verified.mujoco_version
            self.metadata.write_text(json.dumps(config, indent=2) + '\n')
        await self._call(self.pause, SetPause.Request(paused=False))
        self.observation = verified
        logger.info(
            'event=standby_ready trial_id=%s generation=%s pickup_xy=%s box_xy=%s hold_rad=%s',
            episode, state.generation, tuple(state.pickup_xy), tuple(state.box_xy),
            tuple(state.command),
        )
        return True
