"""ros2_control이 사용하는 MuJoCo 시뮬레이터를 회차마다 초기화하고 준비 상태를 확인한다."""

import json
import logging
from math import isclose
from pathlib import Path
from typing import Any

from controller_manager_msgs.srv import ListControllers
from mujoco_ros2_control_msgs.srv import ResetWorld, SetPause, StepSimulation
from multi_ppp_interfaces.srv import CheckStandby
from rclpy.client import Client
from rclpy.node import Node
from rclpy.publisher import Publisher
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .layout_generator import Layout, read_layouts
from .s1_planning import ARM_JOINTS

logger: logging.Logger = logging.getLogger(__name__)


# 대기 명령의 길이는 250 Hz 제어기의 한 주기(4 ms)다.
CONTROL_PERIOD_NS: int = 4_000_000


class SimulationEnvironment:
    """회차별 배치표와 시뮬레이터 확인 결과를 보관하고 초기화 순서를 관리한다."""

    def __init__(self, node: Node, layouts_file: str) -> None:
        """배치표를 읽고 시뮬레이터에 요청을 보낼 통로를 만든다.

        Args:
            node: 통신에 사용할 ROS 2 노드(통신에 참여하는 프로그램 단위).
                예: 회차를 관리하는 `EpisodeManagerNode`.
            layouts_file: 회차별 배치표 CSV 경로. 예: `'batch/layouts.csv'`.

        Raises:
            FileNotFoundError: 배치표 파일이 없는 경우.
            KeyError: 배치표에 필요한 열이 없는 경우.
            ValueError: 배치표에 같은 회차가 두 번 나오거나 숫자가 아닌 값이 있는 경우.
        """
        self.layouts: dict[int, Layout] = read_layouts(layouts_file)
        self.metadata: Path = Path(layouts_file).with_name('run_config.json')
        logger.info('event=layouts_saved path=%s', layouts_file)
        prefix = '/mujoco_ros2_control_node/'
        self.pause: Client = node.create_client(SetPause, prefix + 'set_pause')
        self.reset: Client = node.create_client(ResetWorld, prefix + 'reset_world')
        self.step: Client = node.create_client(StepSimulation, prefix + 'step_simulation')
        self.check: Client = node.create_client(CheckStandby, '/simulation/check_standby')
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
            for client in (self.pause, self.reset, self.step, self.check, self.controllers)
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

    def _hold_standby(self, state: CheckStandby.Response) -> None:
        """초기화마다 팔 궤적과 그리퍼 열림 명령을 한 번씩 보낸다.

        Args:
            state: 초기화 직후 확인한 7축 대기 상태. 예: `/simulation/check_standby`의 응답.
                command의 앞 6개는 팔, 마지막은 그리퍼의 목표 각도(rad)다.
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
            준비를 마쳤으면 `True`. 제어기가 아직 켜지지 않아 초기화를 시작하지 않았으면 `False`.
            예: 프로그램을 켠 직후 제어기를 기다리는 동안은 `False`다.

        Raises:
            KeyError: 배치표에 없는 회차인 경우.
            RuntimeError: 준비가 취소됐거나, 서비스가 실패했거나, 되돌린 위치·자세·명령이
                예정과 다른 경우.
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
        # 초기화가 정확히 한 번 일어났고 병과 상자가 배치표의 위치에 있는지 확인한다.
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
        # 첫 초기화 때만 실제로 쓰인 MuJoCo 버전을 실행 설정에 남긴다.
        if before.generation == 0:
            config = json.loads(self.metadata.read_text())
            config['mujoco'] = verified.mujoco_version
            self.metadata.write_text(json.dumps(config, indent=2) + '\n')
        # 모든 확인을 마친 뒤에만 물리 계산을 다시 시작한다.
        await self._call(self.pause, SetPause.Request(paused=False))
        self.observation = verified
        logger.info(
            'event=standby_ready trial_id=%s generation=%s pickup_xy=%s box_xy=%s hold_rad=%s',
            episode, state.generation, tuple(state.pickup_xy), tuple(state.box_xy),
            tuple(state.command),
        )
        return True
