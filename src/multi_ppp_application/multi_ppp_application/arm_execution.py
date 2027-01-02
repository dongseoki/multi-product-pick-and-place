"""검증한 팔 궤적을 MoveIt에 한 번 보내고 응답이 늦으면 취소를 요청한다."""

from time import monotonic

from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.client import Client
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.task import Future
from rclpy.timer import Timer
from trajectory_msgs.msg import JointTrajectory

from .arm_kinematics import ARM_JOINTS

ARM_CONTROLLER: str = 'arm_trajectory_controller'
# 단독 연결 시험에서 시뮬레이터가 멈춰도 응답을 기다릴 실제 시간의 상한이다.
ACTION_TIMEOUT_S: float = 5.0
# 최초 취소부터 관절 정지와 MuJoCo 일시정지 확인까지 공유하는 실제 시간 한도다.
CANCEL_TIMEOUT_S: float = 2.0


class ArmExecution:
    """한 회차의 팔 실행 요청 한 건을 관리한다. 완료와 중단 뒤에는 다시 보내지 않는다."""

    def __init__(self, node: Node) -> None:
        """팔 궤적을 보낼 통로와 결과를 받을 자리를 준비한다.

        Args:
            node: 실행 응답과 시간을 처리할 ROS 노드. 예: MuJoCo 실행 시험 노드.
        """
        self.node: Node = node
        self.client: ActionClient = ActionClient(node, ExecuteTrajectory, '/execute_trajectory')
        self.result: Future = Future()
        self.timer: Timer | None = None
        self.handle: ClientGoalHandle | None = None
        self.cancel_result: Future | None = None
        self.cancel_deadline_s: float | None = None
        self.cancel_timer: Timer | None = None
        self.controller_cancel: Client = node.create_client(
            CancelGoal, f'/{ARM_CONTROLLER}/follow_joint_trajectory/_action/cancel_goal')
        self.controller_goal_id: bytes | None = None
        self.controller_accepted: bool = False
        self.moveit_cancel_code: int | None = None
        self.terminal: tuple[int, int] | None = None

    def send(self, path: JointTrajectory) -> Future:
        """검사를 마친 팔 6축 궤적을 요청하고 기다리지 않고 돌아온다.

        Args:
            path: 관절별 각도(rad)와 시각이 담긴 궤적. 예: `S1Planner.plan_approach()`의 결과.

        Returns:
            실행 결과를 나중에 읽을 수 있는 객체. 예: 성공하면 `result()`는 MoveIt의 성공 코드 1이다.
            거부나 실행 실패는 RuntimeError, 시간 초과는 TimeoutError로 전달된다.

        Raises:
            ValueError: 팔 이외의 축이 들어 있거나 궤적이 비어 있는 경우.
            RuntimeError: 이미 요청했거나 실행 서버가 준비되지 않은 경우.
        """
        if self.timer is not None or self.result.done():
            raise RuntimeError('arm execution already requested or stopped')
        if tuple(path.joint_names) != ARM_JOINTS or not path.points:
            raise ValueError('expected a nonempty six-joint arm trajectory')
        if not self.client.server_is_ready():
            raise RuntimeError('MoveIt execution unavailable')
        goal = ExecuteTrajectory.Goal(controller_names=[ARM_CONTROLLER])
        goal.trajectory.joint_trajectory = path
        self.timer = self.node.create_timer(
            ACTION_TIMEOUT_S, self._timeout, clock=Clock(clock_type=ClockType.STEADY_TIME))
        try:
            self.client.send_goal_async(goal).add_done_callback(self._accepted)
        except Exception:
            self.timer.cancel()
            raise
        return self.result

    def _accepted(self, response: Future) -> None:
        """수락된 요청만 추적하고, 이미 중단한 뒤 도착한 수락은 즉시 취소한다.

        Args:
            response: 목표 수락 여부가 담긴 응답. 예: `send_goal_async()`가 돌려준 객체.
        """
        try:
            self.handle = response.result()
            if not self.handle.accepted:
                raise RuntimeError('MoveIt rejected trajectory')
            if self.cancel_result is not None:
                self._send_cancel()
            self.handle.get_result_async().add_done_callback(self._finished)
        except Exception as error:
            self._fail(error)

    def _finished(self, response: Future) -> None:
        """중단을 요청한 뒤에도 MoveIt의 실제 종료 상태를 기록한다.

        Args:
            response: 종료 상태와 결과를 담은 응답. 예: get_result_async()의 반환값.
        """
        self.timer.cancel()
        try:
            reply: ExecuteTrajectory.Impl.GetResultService.Response = response.result()
            code: int = reply.result.error_code.val
            self.terminal = (reply.status, code)
            if self.cancel_result is not None:
                self._check_cancel()
            elif self.terminal == (GoalStatus.STATUS_SUCCEEDED, MoveItErrorCodes.SUCCESS):
                self.result.set_result(code)
            else:
                raise RuntimeError(f'arm execution failed: status={reply.status} code={code}')
        except Exception as error:
            self._fail(error)

    def cancel(self, controller_goal_id: bytes | None = None) -> Future:
        """실행 성공 판정을 차단하고 같은 목표에 취소를 한 번만 요청한다.

        Args:
            controller_goal_id: 단독 실행에서 확인한 팔 제어기의 목표 번호 16바이트.
                예: 실행 중 상태에서 얻은 bytes(goal.goal_info.goal_id.uuid).
                아직 팔 목표가 없으면 None으로 MoveIt에만 요청한다.

        Returns:
            취소 접수와 MoveIt 종료를 함께 확인하는 객체. 예: 정상 취소 시 result()는
            (ROS 종료 상태, MoveIt 결과 코드)다. 거부나 응답 유실은 예외로 전달한다.
            팔 제어기 종료, 관절 정지와 물리 일시정지는 같은 마감 시각 안에 따로 확인한다.

        Raises:
            ValueError: 팔 목표 번호가 잘못됐거나 모든 목표를 취소하는 값인 경우.
            RuntimeError: 아직 전송하지 않았거나 이미 끝난 실행인 경우.
        """
        if self.cancel_result is not None:
            return self.cancel_result
        if self.timer is None or self.result.done():
            raise RuntimeError('no active trajectory')
        if controller_goal_id is not None:
            if len(controller_goal_id) != 16 or not any(controller_goal_id):
                raise ValueError('expected a nonzero controller goal ID')
            self.controller_goal_id = controller_goal_id
        self._begin_cancel(RuntimeError('arm execution interrupted'))
        return self.cancel_result

    def _begin_cancel(self, reason: Exception) -> None:
        """작업이 중단된 원인을 보존하고 취소 확인을 시작한다.

        Args:
            reason: 원래 실행 요청에 전달할 실패. 예: TimeoutError('arm execution timeout').
        """
        self.cancel_deadline_s = monotonic() + CANCEL_TIMEOUT_S
        self.cancel_result = Future()
        self.timer.cancel()
        self.result.set_exception(reason)
        self.cancel_timer = self.node.create_timer(
            CANCEL_TIMEOUT_S, self._cancel_timeout, clock=Clock(clock_type=ClockType.STEADY_TIME))
        if self.handle is not None and self.handle.accepted:
            self._send_cancel()
        if self.controller_goal_id is not None:
            # Jazzy에서는 MoveIt이 이동 종료 뒤에 취소를 처리할 수 있다.
            # 타임스탬프를 0으로 두고 지정한 팔 목표 한 건만 취소한다.
            request = CancelGoal.Request()
            request.goal_info.goal_id.uuid = list(self.controller_goal_id)
            try:
                self.controller_cancel.call_async(request).add_done_callback(self._controller_reply)
            except Exception as error:
                self._fail(error)

    def _controller_reply(self, response: Future) -> None:
        """팔 제어기가 지정한 목표 하나의 취소를 접수했는지 확인한다.

        Args:
            response: 팔 제어기의 취소 응답. 예: CancelGoal 서비스가 돌려준 객체.
        """
        try:
            reply: CancelGoal.Response = response.result()
            ids = [bytes(info.goal_id.uuid) for info in reply.goals_canceling]
            if reply.return_code != CancelGoal.Response.ERROR_NONE or ids != [self.controller_goal_id]:
                raise RuntimeError('controller cancellation not accepted')
            self.controller_accepted = True
            self._check_cancel()
        except Exception as error:
            self._fail(error)

    def _send_cancel(self) -> None:
        """목표가 뒤늦게 수락된 경우에도 해당 목표에 취소를 보낸다."""
        try:
            self.handle.cancel_goal_async().add_done_callback(self._cancel_reply)
        except Exception as error:
            self._fail(error)

    def _cancel_reply(self, response: Future) -> None:
        """취소 대상 목록에 이번 실행의 고유 번호가 있는지 확인한다.

        Args:
            response: 취소 접수 응답. 예: cancel_goal_async()의 반환값.
        """
        try:
            reply: CancelGoal.Response = response.result()
            matched = any(item.goal_id == self.handle.goal_id for item in reply.goals_canceling)
            # 제어기가 먼저 취소하면 MoveIt은 이미 종료한 목표라고 응답할 수 있다.
            ended = (reply.return_code == CancelGoal.Response.ERROR_GOAL_TERMINATED
                     and self.controller_goal_id is not None)
            if not ended and (reply.return_code != CancelGoal.Response.ERROR_NONE or not matched):
                raise RuntimeError(f'cancel not accepted: code={reply.return_code}')
            self.moveit_cancel_code = reply.return_code
            self._check_cancel()
        except Exception as error:
            self._fail(error)

    def _check_cancel(self) -> None:
        """취소 접수와 종료가 어떤 순서로 와도 둘 다 확인한 뒤에만 결과를 확정한다."""
        if self.cancel_result.done():
            return
        if monotonic() >= self.cancel_deadline_s:
            self._cancel_timeout()
        elif self.controller_goal_id is not None and not self.controller_accepted:
            return
        elif self.terminal is not None and self.moveit_cancel_code is not None:
            # 제어기에서 먼저 끊긴 경우 MoveIt 2.12.4는 ABORTED와 PREEMPTED를 함께 준다.
            status, code = self.terminal
            interrupted = status == GoalStatus.STATUS_ABORTED and self.controller_accepted
            if code != MoveItErrorCodes.PREEMPTED or not (status == GoalStatus.STATUS_CANCELED or interrupted):
                self._fail(RuntimeError(f'unexpected terminal after cancel: {self.terminal}'))
                return
            self.cancel_timer.cancel()
            self.cancel_result.set_result(self.terminal)

    def _fail(self, error: Exception) -> None:
        """이미 확정한 중단 원인을 덮어쓰지 않고 남은 응답 대기를 실패로 끝낸다.

        Args:
            error: 전달할 원인. 예: RuntimeError('MoveIt rejected trajectory').
        """
        self.timer.cancel()
        if not self.result.done():
            self.result.set_exception(error)
        if self.cancel_timer is not None:
            self.cancel_timer.cancel()
        if self.cancel_result is not None and not self.cancel_result.done():
            self.cancel_result.set_exception(error)

    def _cancel_timeout(self) -> None:
        """실제 시간 한도를 넘기면 취소 미확인으로 판정한다."""
        self._fail(TimeoutError('arm cancellation unconfirmed'))

    def _timeout(self) -> None:
        """실행 한도를 넘겼으면 취소를 시작하고 뒤늦은 성공을 차단한다."""
        if not self.result.done():
            self._begin_cancel(TimeoutError('arm execution timeout'))
