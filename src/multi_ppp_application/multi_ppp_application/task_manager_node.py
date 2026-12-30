"""한 번에 한 작업을 처리하는 ExecuteTask 서버."""

from multi_ppp_interfaces.action import ExecuteTask
from multi_ppp_interfaces.srv import ObserveStandby
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.client import Client
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.task import Future
from rclpy.timer import Timer

from .behavior_state import BehaviorState
from .task_manager import StandbySample, TaskManager


def sample_from_response(data: ObserveStandby.Response, now_s: float) -> StandbySample:
    """ROS 응답을 시뮬레이터 정답 좌표가 없는 작업 관측으로 변환한다."""
    return StandbySample(
        data.episode_id, data.generation, data.start_s, max(data.now_s, now_s),
        data.captured_s,
        data.joints_ready, data.targets_valid, tuple(data.pick_m), tuple(data.place_m),
        data.pick_error_m, data.place_error_m,
    )


class TaskManagerNode(Node):
    """단일 스레드에서 타이머와 취소 요청을 번갈아 처리한다."""

    def __init__(self) -> None:
        """런처의 실제 인식 경로와 독립 Action 시험을 구분한다."""
        super().__init__('task_manager')
        required: bool = self.declare_parameter('require_observation', False).value
        self.manager: TaskManager = TaskManager(
            temporary=not required,
            recognition_timeout_s=self.declare_parameter('recognition_timeout_s', 3.0).value,
            max_age_s=self.declare_parameter('max_frame_age_s', 1.0).value,
        )
        self.camera: Client | None = (
            self.create_client(ObserveStandby, '/standby/observe') if required else None)
        self.steady_clock: Clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.period: float = self.declare_parameter('step_period_s', 0.02).value
        if self.period <= 0:
            raise ValueError('step_period_s must be positive')
        self.goal_time_s: float = 0.0
        self.busy: bool = False
        self.pending: Future | None = None
        self.server: ActionServer = ActionServer(
            self, ExecuteTask, 'execute_task', self.execute_callback,
            goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
        )

    def on_goal(self, request: ExecuteTask.Goal) -> GoalResponse:
        """실행 콜백이 시작되기 전부터 다른 요청을 차단한다."""
        if self.busy or request.episode_id == 0:
            return GoalResponse.REJECT
        if self.camera is not None and not self.camera.service_is_ready():
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def _report(self, goal: ServerGoalHandle, previous: BehaviorState,
                current: BehaviorState) -> None:
        goal.publish_feedback(ExecuteTask.Feedback(
            previous_state=previous.value, current_state=current.value,
        ))
        t: StandbySample | None = self.manager.targets
        if current is BehaviorState.PRE_APPROACH and t is not None:
            self.get_logger().info(
                f'event=targets_ready trial_id={t.episode_id} generation={t.generation} '
                f't_start_s={t.start_s:.6f} captured_s={t.captured_s:.6f} now_s={t.now_s:.6f} '
                f'pick_m={t.pick_m} place_m={t.place_m} '
                f'pick_error_m={t.pick_error_m:.6f} place_error_m={t.place_error_m:.6f}')

    def _observe(self) -> tuple[StandbySample | None, str]:
        """서비스 응답을 기다리는 동안에는 대기 상태를 유지한다."""
        if self.camera is None or self.manager.state is not BehaviorState.STANDBY:
            return None, ''
        if not self.camera.service_is_ready():
            return None, 'observation service unavailable'
        # 첫 응답 전에는 Goal 수신 시각이 확인 가능한 가장 이른 기준이다.
        now_s: float = self.get_clock().now().nanoseconds * 1e-9
        if self.get_clock().ros_time_is_active:
            session: tuple[int, float] | None = self.manager.session
            bound_s: float = session[1] if session else self.goal_time_s
            if now_s - bound_s >= self.manager.timeout_s:
                return None, 'initial recognition timeout'

        # 처리 중인 요청이 있으면 추가 요청을 보내지 않는다.
        try:
            if self.pending is None:
                request = ObserveStandby.Request(episode_id=self.manager.episode_id)
                self.pending = self.camera.call_async(request)
                return None, ''
            if not self.pending.done():
                return None, ''
            response: ObserveStandby.Response = self.pending.result()
            self.pending = None
            # 전송 중 경과한 시뮬레이션 시간도 영상 나이에 포함한다.
            if not self.get_clock().ros_time_is_active:
                now_s = response.now_s
            return sample_from_response(response, now_s), response.failure
        except Exception as error:
            return None, f'observation failed: {error}'

    def _tick(self, goal: ServerGoalHandle, done: Future) -> None:
        """관측 응답이 도착한 틱에도 취소를 먼저 처리한다."""
        if done.done():
            return
        if goal.is_cancel_requested:
            self.manager.request_cancel()
            done.set_result(True)
            return
        sample, failure = self._observe()
        transition: tuple[BehaviorState, BehaviorState] | None = self.manager.step(sample, failure)
        if transition:
            self._report(goal, *transition)
        elif sample and sample.captured_s > 0:
            self.get_logger().info(
                f'event=reobserve trial_id={sample.episode_id} '
                f'age_s={sample.now_s - sample.captured_s:.3f} '
                f'joints_ready={sample.joints_ready} targets_valid={sample.targets_valid}')
        if self.manager.is_finished():
            done.set_result(True)

    async def execute_callback(self, goal: ServerGoalHandle) -> ExecuteTask.Result:
        """관측 호출이 지연되어도 단일 실행기에서 취소 요청을 처리한다."""
        # 시뮬레이션이 멈춰 있어도 취소 요청을 확인한다.
        self.manager.start(goal.request.episode_id)
        self.goal_time_s = self.get_clock().now().nanoseconds * 1e-9
        done: Future = Future()
        timer: Timer = self.create_timer(
            self.period, lambda: self._tick(goal, done), clock=self.steady_clock)

        # S11은 Action 실패로 반환해 S10 임시 성공 저장을 막는다.
        message: str
        try:
            await done
            if goal.is_cancel_requested:
                goal.canceled()
                message = 'canceled'
            elif self.manager.state is BehaviorState.STOP:
                goal.abort()
                message = self.manager.failure
            else:
                goal.succeed()
                message = 'completed'
            return ExecuteTask.Result(final_state=self.manager.state.value, message=message)
        finally:
            if self.pending is not None:
                self.pending.cancel()
                self.pending = None
            self.destroy_timer(timer)
            self.busy = False
