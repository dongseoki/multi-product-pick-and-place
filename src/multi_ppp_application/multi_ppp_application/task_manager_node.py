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
    """ROS 응답을 작업 관리자가 쓰는 관측값으로 바꾼다.

    응답에는 시뮬레이터가 아는 정답 위치가 들어 있지 않다.

    Args:
        data: 관측 서비스의 응답. 예: 1번 회차의 `ObserveStandby.Response`.
        now_s: 응답을 받은 시뮬레이션 시각(초). 예: `0.8`.
            응답에 적힌 시각과 비교해 더 늦은 쪽을 현재 시각으로 쓴다.

    Returns:
        두 목표와 시각을 담은 관측값. 예: 응답의 시각이 `0.7`이면 `now_s`는 `0.8`이 된다.
    """
    return StandbySample(
        data.episode_id, data.generation, data.start_s, max(data.now_s, now_s),
        data.captured_s,
        data.joints_ready, data.targets_valid, tuple(data.pick_m), tuple(data.place_m),
        data.pick_error_m, data.place_error_m,
    )


class TaskManagerNode(Node):
    """단일 스레드에서 타이머와 취소 요청을 번갈아 처리한다."""

    def __init__(self) -> None:
        """설정을 읽고 작업 요청을 받을 서버를 연다.

        `require_observation` 설정이 참이면 사진으로 목표를 찾고, 거짓이면 상태 이동만 시험한다.

        Raises:
            ValueError: 진행 주기나 인식 제한 시간이 0 이하인 경우. 인식 제한 시간은
                무한대처럼 셀 수 없는 값이어도 발생한다.
        """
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
        """새 작업 요청을 받을지 정한다.

        실행이 시작되기 전부터 바쁨으로 표시해 다른 요청이 끼어들지 못하게 한다.

        Args:
            request: 실행할 회차 번호가 담긴 요청. 예: `ExecuteTask.Goal(episode_id=1)`.

        Returns:
            받아들이면 `GoalResponse.ACCEPT`, 거절하면 `GoalResponse.REJECT`.
            예: 다른 작업을 하는 중이면 `GoalResponse.REJECT`다.
        """
        if self.busy or request.episode_id == 0:
            return GoalResponse.REJECT
        if self.camera is not None and not self.camera.service_is_ready():
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def _report(self, goal: ServerGoalHandle, previous: BehaviorState,
                current: BehaviorState) -> None:
        """상태가 바뀐 것을 작업을 요청한 쪽에 알린다.

        Args:
            goal: 진행 중인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.
            previous: 바뀌기 전 상태. 예: `BehaviorState.STANDBY`(S0).
            current: 바뀐 뒤 상태. 예: `BehaviorState.PRE_APPROACH`(S1).
        """
        goal.publish_feedback(ExecuteTask.Feedback(
            previous_state=previous.value, current_state=current.value,
        ))
        # S1로 출발할 때는 나중에 확인할 수 있도록 사용한 목표와 시각을 남긴다.
        t: StandbySample | None = self.manager.targets
        if current is BehaviorState.PRE_APPROACH and t is not None:
            self.get_logger().info(
                f'event=targets_ready trial_id={t.episode_id} generation={t.generation} '
                f't_start_s={t.start_s:.6f} captured_s={t.captured_s:.6f} now_s={t.now_s:.6f} '
                f'pick_m={t.pick_m} place_m={t.place_m} '
                f'pick_error_m={t.pick_error_m:.6f} place_error_m={t.place_error_m:.6f}')

    def _observe(self) -> tuple[StandbySample | None, str]:
        """관측 서비스에 요청을 보내거나, 앞서 보낸 요청의 답을 확인한다.

        답을 기다리느라 멈추지 않으며, 한 번에 요청 하나만 보낸다.

        Returns:
            `(관측값, 실패 원인)`. 아직 답이 없으면 관측값은 `None`이고, 실패하지 않았으면
            원인은 빈 문자열이다.
            예: 요청을 막 보냈으면 `(None, '')`, 서비스가 꺼졌으면
            `(None, 'observation service unavailable')`이다.
        """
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
        """일정한 주기마다 작업을 한 단계 진행한다.

        관측 결과가 함께 도착했더라도 취소 요청을 먼저 처리한다.

        Args:
            goal: 진행 중인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.
            done: 작업이 끝났음을 알리는 신호. 예: 기다리는 중인 `Future()`이며, 끝나면 `True`를 넣는다.
        """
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
        """작업 하나를 끝까지 실행하고 결과를 돌려준다.

        관측이 늦어지거나 시뮬레이션이 멈춰도 취소 요청을 처리할 수 있다.

        Args:
            goal: 받아들인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.

        Returns:
            마지막 상태와 설명. 예: 정상으로 끝나면 `final_state`는 `'S10'`, `message`는
            `'completed'`이고, 취소되면 `message`는 `'canceled'`다.
        """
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
