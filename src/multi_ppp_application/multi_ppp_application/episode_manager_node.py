"""회차 정책과 ExecuteTask 액션 클라이언트를 연결하고 중단 시 물리 정지를 확인한다."""

from enum import auto, Enum
import logging
from math import isfinite
from time import monotonic

from action_msgs.msg import GoalStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetMotionPlan
from multi_ppp_interfaces.action import ExecuteTask
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.task import Future

from .arm_execution import CANCEL_TIMEOUT_S
from .behavior_state import BehaviorState
from .episode_manager import EpisodeManager, TEMPORARY_OBSERVATION
from .simulation_environment import SimulationEnvironment
from .standby_observer import StandbyObserver

logger: logging.Logger = logging.getLogger(__name__)
# 첫 GL 컨텍스트와 모델 로딩은 회차 리셋과 별도로 벽시계 30초까지 기다린다.
CAMERA_STARTUP_TIMEOUT_S: float = 30.0
# S1 시험 완료 후 최종 접촉 스냅샷 조회에 쓰는 실제 시간 여유(초)다.
SCORE_SNAPSHOT_TIMEOUT_S: float = 2.0


class Preparation(Enum):
    """초기 로딩과 회차별 리셋의 제한시간 및 중복 호출을 구분한다."""

    IDLE = auto()
    CAMERA = auto()
    WAITING = auto()
    RESETTING = auto()


class EpisodeManagerNode(Node):
    """목표 수락과 작업 결과를 비동기로 받아 한 회차씩 실행한다."""

    def __init__(self) -> None:
        """설정을 읽고 회차 관리, 시뮬레이터 연결과 작업 요청 통로를 준비한다.

        `s1_approach_test`가 참이면 P1-C1 한 회차만 실행하고 S2 진입에서 종료하며
        S10 전체 회차 성공을 기록하지 않는다.

        Raises:
            ValueError: 회차 수·회차 번호·대기 시간·제한 시간이 허용 범위를 벗어났거나
                S1 시험 모드에서 회차 수가 1이 아닌 경우.
            FileNotFoundError: 배치표 파일이 없는 경우.
        """
        super().__init__('episode_manager')
        self.s1_approach_test: bool = self.declare_parameter('s1_approach_test', False).value
        episode_count: int = self.declare_parameter('episode_count', 10).value
        if self.s1_approach_test and episode_count != 1:
            raise ValueError('s1_approach_test requires episode_count == 1')
        self.manager: EpisodeManager = EpisodeManager(
            episode_count,
            self.declare_parameter('start_episode_id', 1).value,
        )
        self.interval: float = self.declare_parameter('episode_interval_s', 0.0).value
        if not isfinite(self.interval) or self.interval < 0:
            raise ValueError('episode_interval_s must be finite and nonnegative')
        layouts: str = self.declare_parameter('layouts_file', '').value
        self.environment: SimulationEnvironment | None = (
            SimulationEnvironment(self, layouts) if layouts else None
        )
        self.observer: StandbyObserver | None = (
            StandbyObserver(self, self.environment) if self.environment else None
        )
        self.wait_started: float | None = None
        self.preparation: Preparation = Preparation.IDLE
        self.deadline: float = 0.0
        self.timeout: float = self.declare_parameter('timeout_s', 10.0).value
        if self.timeout <= 0:
            raise ValueError('timeout_s must be positive')
        self.client: ActionClient = ActionClient(self, ExecuteTask, 'execute_task')
        self.moveit_plan: object | None = (
            self.create_client(GetMotionPlan, '/plan_kinematic_path')
            if self.s1_approach_test else None
        )
        self.moveit_exec: ActionClient | None = (
            ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
            if self.s1_approach_test else None
        )
        self.completion: Future = Future()
        self.goal: ClientGoalHandle | None = None
        self.canceling: bool = False
        self.cancel_deadline_s: float | None = None
        self.finalizing: bool = False

    def start(self) -> None:
        """작업 서버가 켜졌는지 확인한 뒤 첫 회차를 시작한다."""
        if not self.client.wait_for_server(timeout_sec=self.timeout):
            self._fail('execute_task server unavailable')
            return
        self.create_timer(0.05, self._check_timeout)
        self._start_episode()

    def _start_episode(self) -> None:
        """다음 회차를 열고 환경 준비를 시작한다."""
        self.manager.start_episode()
        self.goal = None
        if self.environment is None:
            self._send_task_goal()
            return
        self.observer.reset()
        self.environment.observation = None
        self.preparation = Preparation.CAMERA
        self.deadline = monotonic() + CAMERA_STARTUP_TIMEOUT_S

    def _moveit_ready(self) -> bool:
        """S1 시험 모드에서 MoveIt 계획 서비스와 실행 액션이 준비됐는지 확인한다.

        Returns:
            S1 시험 모드가 아니거나 MoveIt 계획·실행 서버가 모두 준비됐으면 `True`, 아니면 `False`.
        """
        if not self.s1_approach_test:
            return True
        assert self.moveit_plan is not None and self.moveit_exec is not None
        return self.moveit_plan.service_is_ready() and self.moveit_exec.server_is_ready()

    def _poll_preparation(self) -> None:
        """환경 준비가 어디까지 됐는지 확인하고, 제한 시간을 넘기면 배치를 멈춘다."""
        if self.preparation is Preparation.CAMERA:
            if not self.observer.camera.done():
                if monotonic() >= self.deadline:
                    self._fail('camera startup timeout')
                return
            self.preparation = Preparation.WAITING
            self.deadline = monotonic() + self.timeout
        if monotonic() >= self.deadline:
            self._fail('initialization timeout')
        elif (self.preparation is Preparation.WAITING
              and self.environment.connected() and self._moveit_ready()):
            self.preparation = Preparation.RESETTING
            self.executor.create_task(self._prepare)

    async def _prepare(self) -> None:
        """시뮬레이터를 이번 회차의 시작 상태로 만들고 작업을 요청한다."""
        try:
            if not self.observer.ready():
                return
            if await self.environment.prepare(self.manager.episode_id):
                self.manager.record_start(self.environment.observation.start_s)
                self.observer.episode = self.manager.episode_id
                self.preparation = Preparation.IDLE
                self._send_task_goal()
        except Exception as error:
            if not self.completion.done():
                self._fail(f'initialization failed: {error}')
        finally:
            if self.preparation is Preparation.RESETTING:
                self.preparation = Preparation.WAITING

    def _send_task_goal(self) -> None:
        """작업 서버에 이번 회차를 실행해 달라고 요청한다."""
        episode = self.manager.episode_id
        self.deadline = monotonic() + self.timeout
        request = ExecuteTask.Goal(episode_id=episode)
        pending = self.client.send_goal_async(
            request, feedback_callback=lambda msg: self._on_feedback(episode, msg.feedback),
        )
        pending.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future: Future) -> None:
        """작업 서버가 요청을 받아들였는지 확인하고 최종 결과를 기다리기 시작한다.

        Args:
            future: 목표 수락 여부가 담긴 `Future`. 예: `accepted=True`.
        """
        self.goal = future.result()
        if not self.goal.accepted:
            self._fail('task rejected')
            return
        self.deadline = monotonic() + self.timeout
        episode = self.manager.episode_id
        result = self.goal.get_result_async()
        result.add_done_callback(lambda done: self._on_result(episode, done.result()))

    def _on_feedback(self, episode: int, feedback: ExecuteTask.Feedback) -> None:
        """작업 상태가 바뀌었다는 알림을 기록한다.

        Args:
            episode: 알림이 속한 회차 번호. 예: `1`.
            feedback: 바뀌기 전과 후의 상태 이름. 예: `from='S1', to='S2'`.
        """
        if self.manager.active and episode == self.manager.episode_id:
            logger.info(
                'episode=%s from=%s to=%s',
                episode, feedback.previous_state, feedback.current_state,
            )

    def _handle_s1_result(
        self, episode: int, response: ExecuteTask.Impl.GetResultService.Response,
    ) -> None:
        """S1 시험 모드 결과를 처리한다. S2 성공은 S10으로 저장하지 않고, 중단 시 물리 정지를 확인한다.

        Args:
            episode: 끝난 회차 번호. 예: `1`.
            response: `ExecuteTask` 최종 응답. 예: 정상 접근 시 `final_state='S2'`.
        """
        generation = (
            self.environment.observation.generation
            if (self.environment is not None and self.environment.observation is not None) else 0
        )
        if (not self.canceling and response.status == GoalStatus.STATUS_SUCCEEDED
                and response.result.final_state == BehaviorState.APPROACH.value):
            self.finalizing = True
            self.executor.create_task(self._finish_s1_success, episode, generation)
            return

        if response.result.final_state == BehaviorState.STOP.value:
            self.manager.abort_initialization(response.result.message)
        reason = (
            'task canceled' if self.canceling or response.status == GoalStatus.STATUS_CANCELED
            else f'task failed: {response.result.message}'
        )
        # 작업 노드가 계산한 남은 마감 시간과 회차 노드의 자체 마감 시간 중 더 이른 쪽을 공유한다.
        rem_s = max(0.0, float(response.result.stop_deadline_remaining_s))
        from_task_s = monotonic() + rem_s
        deadline_s = (
            min(self.cancel_deadline_s, from_task_s)
            if self.cancel_deadline_s is not None else from_task_s
        )
        self.finalizing = True
        self.executor.create_task(
            self._finalize_s1_stop, episode, reason, bool(response.result.stop_confirmed),
            generation, deadline_s,
        )

    async def _finish_s1_success(self, episode: int, expected_generation: int) -> None:
        """S1 시험 성공 시 최종 접촉 스냅샷을 대조해 금지 접촉 0회를 확인하고 종료한다.

        Args:
            episode: 끝난 회차 번호. 예: `1`.
            expected_generation: 현재 회차의 리셋 세대 번호. 예: `1`.
        """
        box_wall_contact = False
        if self.environment is not None and expected_generation > 0:
            try:
                frame = await self.environment.capture_scene(monotonic() + SCORE_SNAPSHOT_TIMEOUT_S)
                if frame.generation != expected_generation or frame.prohibited_contact:
                    detail = (
                        f'prohibited_contact={frame.first_prohibited_reason}:'
                        f'{frame.first_prohibited_geom_1}<->{frame.first_prohibited_geom_2}'
                    )
                    self._fail(f'S1 test rejected at final check: {detail}')
                    return
                box_wall_contact = bool(frame.box_wall_contact)
            except Exception as error:
                self._fail(f'S1 final snapshot failed: {error}')
                return
        self.manager.stop()
        logger.info(
            'event=s1_test_completed trial_id=%s final_state=S2 '
            'prohibited_contact=False box_wall_contact=%s',
            episode, box_wall_contact,
        )
        if not self.completion.done():
            self.completion.set_result(0)

    async def _finalize_s1_stop(
        self, episode: int, reason: str, task_stop_confirmed: bool,
        expected_generation: int, deadline_s: float,
    ) -> None:
        """작업 노드의 7축 정지 확인 결과 뒤에 MuJoCo 일시정지와 물리 시각 불변을 확인한다.

        Args:
            episode: 중단된 회차 번호. 예: `1`.
            reason: 최초 중단 사유. 예: `'task canceled'` 또는 `'task failed: S1 approach timeout'`.
            task_stop_confirmed: 작업 노드가 액션 종료와 7축 0.2초 정지를 확인했는지 여부.
            expected_generation: 일시정지를 확인할 리셋 세대 번호. 예: `1`.
            deadline_s: 최초 중단 감지부터 공유하는 실제 마감 시각(초). 예: `monotonic() + 1.5`.
        """
        pause_verified = False
        stop_error = ''
        paused_s = -1.0
        if task_stop_confirmed and self.environment is not None and expected_generation > 0:
            try:
                frame = await self.environment.pause_and_verify(expected_generation, deadline_s)
                pause_verified = True
                paused_s = frame.time_s
            except Exception as error:
                stop_error = str(error)
        elif not task_stop_confirmed:
            stop_error = 'task stop unconfirmed'
        else:
            pause_verified = True

        if pause_verified:
            logger.info(
                'event=s1_stop_confirmed trial_id=%s reason=%s paused_s=%.6f',
                episode, reason, paused_s,
            )
            self._fail(f'{reason}, stop confirmed')
        else:
            logger.error(
                'event=s1_stop_unconfirmed trial_id=%s reason=%s detail=%s',
                episode, reason, stop_error,
            )
            self._fail(f'{reason}, stop unconfirmed: {stop_error}')

    def _on_result(
        self, episode: int, response: ExecuteTask.Impl.GetResultService.Response,
    ) -> None:
        """작업의 최종 결과를 받아 회차를 저장하거나 배치를 멈춘다.

        Args:
            episode: 결과가 속한 회차 번호. 예: `1`.
            response: 성공 여부(`status`)와 작업 결과(`result`)가 담긴 응답.
        """
        if self.completion.done() or episode != self.manager.episode_id:
            return
        if self.observer:
            self.observer.reset()
        if self.s1_approach_test:
            self._handle_s1_result(episode, response)
            return
        if self.canceling:
            if response.status == GoalStatus.STATUS_CANCELED:
                self._fail('task timeout, cancel confirmed')
            else:
                self._fail('task timeout, cancellation not confirmed')
            return
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            if response.result.final_state == BehaviorState.STOP.value:
                self.manager.abort_initialization(response.result.message)
            self._fail(f'task failed: {response.result.message}')
        else:
            try:
                final_state = BehaviorState(response.result.final_state)
            except ValueError:
                self._fail('unexpected task result')
                return
            if not self.manager.finish_episode(episode, final_state, TEMPORARY_OBSERVATION):
                self._fail('unexpected task result')
                return

            logger.info(
                'episode=%s from=%s to=%s',
                episode, BehaviorState.FINALIZE.value, BehaviorState.NEXT_EPISODE.value,
            )
            self._advance_after_episode()

    def _advance_after_episode(self) -> None:
        """S12의 결정에 따라 다음 회차로 가거나 S13에서 전체 결과를 판정한다."""
        try:
            next_state = self.manager.decide_next_state()
        except RuntimeError as error:
            self._fail(str(error))
            return

        logger.info(
            'episode=%s from=%s to=%s',
            self.manager.episode_id, BehaviorState.NEXT_EPISODE.value, next_state.value,
        )
        if next_state is BehaviorState.STANDBY:
            if self.interval:
                self.wait_started = monotonic()
            else:
                self._start_episode()
        else:
            try:
                self.manager.finalize_batch()
            except RuntimeError as error:
                self._fail(str(error))
                return
            self.completion.set_result(0)

    def _check_timeout(self) -> None:
        """0.05초마다 현재 단계의 제한 시간과 회차 사이의 쉬는 시간을 확인한다."""
        if self.completion.done() or self.finalizing:
            return
        if self.wait_started is not None:
            elapsed = monotonic() - self.wait_started
            if elapsed >= self.interval:
                logger.info('event=interval_complete waited_s=%.3f', elapsed)
                self.wait_started = None
                self._start_episode()
            return
        if self.preparation is not Preparation.IDLE:
            self._poll_preparation()
            return
        if monotonic() < self.deadline:
            return
        if self.canceling:
            self._fail('cancellation timeout, execution unknown')
        elif self.goal is None:
            self._fail('goal response timeout, execution unknown')
        else:
            self.cancel_task()

    def cancel_task(self) -> None:
        """진행 중인 작업에 취소를 요청하고 배치를 멈춘다.

        S1 시험 모드에서는 취소 확인과 물리 일시정지 확인까지 실제 2.0초 마감을 공유한다.
        """
        if self.goal is None or self.canceling or self.completion.done():
            return
        self.canceling = True
        self.manager.stop()
        limit_s = CANCEL_TIMEOUT_S if self.s1_approach_test else self.timeout
        self.cancel_deadline_s = monotonic() + limit_s
        self.deadline = self.cancel_deadline_s
        self.goal.cancel_goal_async()

    def _fail(self, reason: str) -> None:
        """배치를 실패로 끝내고 시뮬레이터에 일시정지를 요청한다.

        Args:
            reason: 로그에 남길 실패 원인. 예: `'task rejected'`.
        """
        if self.environment is not None:
            self.environment.stop()
        if self.preparation is not Preparation.IDLE:
            state: BehaviorState = self.manager.abort_initialization(reason)
            logger.error('episode=%s from=S0 to=%s reason=%s', self.manager.episode_id,
                         state.value, reason)
        else:
            self.manager.stop()
        logger.error('Episode batch stopped: %s', reason)
        if not self.completion.done():
            self.completion.set_result(1)
