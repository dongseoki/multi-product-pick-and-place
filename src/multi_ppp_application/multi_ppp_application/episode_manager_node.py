"""회차 정책과 ExecuteTask 액션 클라이언트를 연결한다."""

from enum import auto, Enum
import logging
from math import isfinite
from time import monotonic

from action_msgs.msg import GoalStatus
from multi_ppp_interfaces.action import ExecuteTask
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.task import Future

from .behavior_state import BehaviorState
from .episode_manager import EpisodeManager, TEMPORARY_OBSERVATION
from .simulation_environment import SimulationEnvironment
from .standby_observer import StandbyObserver

logger: logging.Logger = logging.getLogger(__name__)
# 첫 GL 컨텍스트와 모델 로딩은 회차 리셋과 별도로 벽시계 30초까지 기다린다.
CAMERA_STARTUP_TIMEOUT_S: float = 30.0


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

        `layouts_file` 설정이 비어 있으면 시뮬레이터 없이 작업 요청만 시험한다.

        Raises:
            ValueError: 회차 수·회차 번호·대기 시간·제한 시간이 허용 범위를 벗어났거나
                배치표 내용이 잘못된 경우.
            FileNotFoundError: 배치표 파일이 없는 경우.
        """
        super().__init__('episode_manager')
        # 회차 설정과 환경 어댑터를 준비한다.
        self.manager: EpisodeManager = EpisodeManager(
            self.declare_parameter('episode_count', 10).value,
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
        # 회차 간 대기와 Action 응답 제한은 벽시계 기준이다.
        self.wait_started: float | None = None
        self.preparation: Preparation = Preparation.IDLE
        self.deadline: float = 0.0
        self.timeout: float = self.declare_parameter('timeout_s', 10.0).value
        if self.timeout <= 0:
            raise ValueError('timeout_s must be positive')
        self.client: ActionClient = ActionClient(self, ExecuteTask, 'execute_task')
        self.completion: Future = Future()
        self.goal: ClientGoalHandle | None = None
        self.canceling: bool = False

    def start(self) -> None:
        """작업 서버가 켜졌는지 확인한 뒤 첫 회차를 시작한다.

        제한 시간 안에 서버를 찾지 못하면 배치를 실패로 끝낸다.
        """
        if not self.client.wait_for_server(timeout_sec=self.timeout):
            self._fail('execute_task server unavailable')
            return
        self.create_timer(0.05, self._check_timeout)
        self._start_episode()

    def _start_episode(self) -> None:
        """다음 회차를 열고 환경 준비를 시작한다.

        시뮬레이터 없이 시험할 때는 준비를 건너뛰고 바로 작업을 요청한다.
        """
        self.manager.start_episode()
        self.goal = None
        if self.environment is None:
            # 시뮬레이터가 없는 Action 단독 시험은 1~3단계를 건너뛰고 4단계로 간다.
            self._send_task_goal()
            return
        # 1. 환경 초기화: 이전 회차의 관측을 비우고 타이머에서 _prepare()를 호출한다.
        self.observer.reset()
        self.environment.observation = None
        self.preparation = Preparation.CAMERA
        self.deadline = monotonic() + CAMERA_STARTUP_TIMEOUT_S

    def _poll_preparation(self) -> None:
        """환경 준비가 어디까지 됐는지 확인하고, 제한 시간을 넘기면 배치를 멈춘다.

        처음 한 번은 카메라 준비를 30초까지 기다린다. 그 뒤에는 회차마다 `timeout_s` 설정을 쓴다.
        """
        if self.preparation is Preparation.CAMERA:
            if not self.observer.camera.done():
                if monotonic() >= self.deadline:
                    self._fail('camera startup timeout')
                return
            self.preparation = Preparation.WAITING
            self.deadline = monotonic() + self.timeout
        if monotonic() >= self.deadline:
            self._fail('initialization timeout')
        elif self.preparation is Preparation.WAITING and self.environment.connected():
            self.preparation = Preparation.RESETTING
            self.executor.create_task(self._prepare)

    async def _prepare(self) -> None:
        """시뮬레이터를 이번 회차의 시작 상태로 만들고 작업을 요청한다.

        준비 중 오류가 나면 배치를 멈춘다. 아직 준비할 수 없으면 다음 확인 때 다시 시도한다.
        """
        try:
            if not self.observer.ready():
                return
            # SimulationEnvironment.prepare()가 물리 진행을 멈추고 ResetWorld로 대기 자세를 복원한다.
            # 2. 물체 배치: 같은 리셋에서 런처의 prepare_scene()이 만든 회차별 키프레임으로
            #    투입 병과 박스, 기존 병 3개를 예정 위치에 놓는다.
            # 3. 환경 준비 확인: CheckStandby로 배치·대기 자세·그리퍼 열림과 첫 스텝 명령을
            #    검증한다. 제어기 활성화 대기 중에는 요청을 보류하고 초기화 오류는 S11로 보낸다.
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
        """작업 서버에 이번 회차를 실행해 달라고 요청한다.

        응답은 기다리지 않고, 도착하면 `_on_goal_response()`가 처리한다.
        """
        episode = self.manager.episode_id
        self.deadline = monotonic() + self.timeout
        # 4. Pick & Place 실행 요청: Task Manager에 회차 ID만 담은 ExecuteTask Goal을 보낸다.
        request = ExecuteTask.Goal(episode_id=episode)
        pending = self.client.send_goal_async(
            request, feedback_callback=lambda msg: self._on_feedback(episode, msg.feedback),
        )
        pending.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future: Future) -> None:
        """작업 서버가 요청을 받아들였는지 확인하고 최종 결과를 기다리기 시작한다.

        Args:
            future: 나중에 도착한 응답을 담은 상자. 예: `future.result().accepted`가 `True`면
                요청이 받아들여진 것이다.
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
        # rclpy가 Goal UUID별로 콜백을 연결한다. 이전 회차의 늦은 알림은 버린다.
        """작업 상태가 바뀌었다는 알림을 기록한다.

        Args:
            episode: 알림이 속한 회차 번호. 예: `1`.
            feedback: 바뀌기 전과 후의 상태 이름.
                예: `ExecuteTask.Feedback(previous_state='S0', current_state='S1')`.
        """
        if self.manager.active and episode == self.manager.episode_id:
            logger.info(
                'episode=%s from=%s to=%s',
                episode, feedback.previous_state, feedback.current_state,
            )

    def _on_result(
        self, episode: int, response: ExecuteTask.Impl.GetResultService.Response,
    ) -> None:
        # 종료된 회차의 응답을 무시하고 현재 회차의 영상 작업을 정리한다.
        """작업의 최종 결과를 받아 회차를 저장하거나 배치를 멈춘다.

        Args:
            episode: 결과가 속한 회차 번호. 예: `1`.
            response: 성공 여부(`status`)와 작업 결과(`result`)가 담긴 응답.
                예: 정상 종료면 `response.result.final_state`가 `'S10'`이다.
        """
        if self.completion.done() or episode != self.manager.episode_id:
            return
        if self.observer:
            self.observer.reset()
        if self.canceling:
            if response.status == GoalStatus.STATUS_CANCELED:
                self._fail('task timeout, cancel confirmed')
            else:
                self._fail('task timeout, cancellation not confirmed')
            return
        # S11에서 끝난 회차는 원인만 보관하고 정상 결과를 저장하지 않는다.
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
            # 불합격도 판정과 기록을 마쳤으면 정상 종료한다.
            self.completion.set_result(0)

    def _check_timeout(self) -> None:
        """0.05초마다 현재 단계의 제한 시간과 회차 사이의 쉬는 시간을 확인한다."""
        if self.completion.done():
            return
        # 회차 사이에 쉬는 중이면 정해진 시간이 지난 뒤 다음 회차를 시작한다.
        if self.wait_started is not None:
            elapsed = monotonic() - self.wait_started
            if elapsed >= self.interval:
                logger.info('event=interval_complete waited_s=%.3f', elapsed)
                self.wait_started = None
                self._start_episode()
            return
        # 환경을 준비하는 중이면 준비 단계의 제한 시간을 따로 확인한다.
        if self.preparation is not Preparation.IDLE:
            self._poll_preparation()
            return
        # 작업 제한 시간이 지났으면 어디까지 진행됐는지에 따라 중단하거나 취소를 요청한다.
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

        취소 요청이 받아들여진 것만으로는 끝났다고 보지 않고 최종 상태를 기다린다.
        """
        if self.goal is None or self.canceling or self.completion.done():
            return
        self.canceling = True
        self.manager.stop()
        self.deadline = monotonic() + self.timeout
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
        self.completion.set_result(1)
