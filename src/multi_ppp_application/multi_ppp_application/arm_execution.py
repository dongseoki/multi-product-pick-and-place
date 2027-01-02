"""검증한 팔 궤적을 MoveIt에 한 번 보내고 응답이 늦으면 취소를 요청한다."""

from action_msgs.msg import GoalStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.task import Future
from rclpy.timer import Timer
from trajectory_msgs.msg import JointTrajectory

from .s1_planning import ARM_JOINTS

ARM_CONTROLLER: str = 'arm_trajectory_controller'
# 단독 연결 시험에서 시뮬레이터가 멈춰도 응답을 기다릴 실제 시간의 상한이다.
ACTION_TIMEOUT_S: float = 5.0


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
            if self.result.done():
                self.handle.cancel_goal_async()
                return
            self.handle.get_result_async().add_done_callback(self._finished)
        except Exception as error:
            if not self.result.done():
                self._stop(error)

    def _finished(self, response: Future) -> None:
        """ROS 액션과 MoveIt이 모두 성공한 경우에만 실행 성공을 알린다.

        Args:
            response: 종료 상태와 결과를 담은 응답. 예: `get_result_async()`의 반환값.
        """
        if self.result.done():
            return
        self.timer.cancel()
        try:
            reply: ExecuteTrajectory.Impl.GetResultService.Response = response.result()
            code: int = reply.result.error_code.val
            if reply.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'arm execution failed: status={reply.status} code={code}')
            self.result.set_result(code)
        except Exception as error:
            self.result.set_exception(error)

    def _stop(self, reason: Exception) -> None:
        """새 실행을 차단하고 진행 중인 요청의 취소를 시도한다. 정지 확인은 별도로 한다.

        Args:
            reason: 실행을 중단하는 원인. 예: `TimeoutError('arm execution timeout')`.
        """
        if self.result.done():
            return
        if self.timer is not None:
            self.timer.cancel()
        self.result.set_exception(reason)
        if self.handle is not None and self.handle.accepted:
            try:
                self.handle.cancel_goal_async()
            except Exception as error:
                self.node.get_logger().error(f'arm cancel request failed: {error}')

    def _timeout(self) -> None:
        """실제 시간으로 응답 한도를 넘기면 실행을 중단한다."""
        self._stop(TimeoutError('arm execution timeout'))
