"""회차 정책과 ExecuteTask 액션 클라이언트를 연결한다."""

import logging
from math import isfinite
from time import monotonic

from action_msgs.msg import GoalStatus
from multi_ppp_interfaces.action import ExecuteTask
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.task import Future

from .behavior_state import BehaviorState
from .episode_manager import EpisodeManager, TEMPORARY_OBSERVATION
from .simulation_environment import SimulationEnvironment

logger = logging.getLogger(__name__)


class EpisodeManagerNode(Node):
    """목표 수락과 작업 결과를 비동기로 받아 한 회차씩 실행한다."""

    def __init__(self):
        """작업 서버와 회차 실행 제한을 설정한다."""
        super().__init__('episode_manager')
        self.manager = EpisodeManager(
            self.declare_parameter('episode_count', 10).value,
            self.declare_parameter('start_episode_id', 1).value,
        )
        self.interval = self.declare_parameter('episode_interval_s', 0.0).value
        if not isfinite(self.interval) or self.interval < 0:
            raise ValueError('episode_interval_s must be finite and nonnegative')
        layouts = self.declare_parameter('layouts_file', '').value
        self.environment = SimulationEnvironment(self, layouts) if layouts else None
        self.wait_started = None
        self.preparing = False
        self.pending_reset = False
        self.timeout = self.declare_parameter('timeout_s', 10.0).value
        if self.timeout <= 0:
            raise ValueError('timeout_s must be positive')
        self.client = ActionClient(self, ExecuteTask, 'execute_task')
        self.completion = Future()
        self.goal = None
        self.canceling = False

    def start(self):
        """서버 준비를 확인한 뒤 첫 요청을 보낸다."""
        if not self.client.wait_for_server(timeout_sec=self.timeout):
            self._fail('execute_task server unavailable')
            return
        self.create_timer(0.05, self._check_timeout)
        self._start_episode()

    def _start_episode(self):
        self.manager.start_episode()
        self.goal = None
        if self.environment is None:
            # 시뮬레이터가 없는 Action 단독 시험은 1~3단계를 건너뛰고 4단계로 간다.
            self._send_task_goal()
            return
        # 1. 환경 초기화: 이전 회차의 관측을 비우고 타이머에서 _prepare()를 호출한다.
        self.environment.observation = None
        self.preparing = True
        self.deadline = monotonic() + self.timeout

    async def _prepare(self):
        try:
            # SimulationEnvironment.prepare()가 물리 진행을 멈추고 ResetWorld로 대기 자세를 복원한다.
            # 2. 물체 배치: 같은 리셋에서 런처의 prepare_scene()이 만든 회차별 키프레임으로
            #    투입 병과 박스, 기존 병 3개를 예정 위치에 놓는다.
            # 3. 환경 준비 확인: CheckStandby로 배치·대기 자세·그리퍼 열림과 첫 스텝 명령을
            #    검증한다. 제어기 활성화 대기 중에는 요청을 보류하고 초기화 오류는 S11로 보낸다.
            if await self.environment.prepare(self.manager.episode_id):
                self.preparing = False
                self._send_task_goal()
        except Exception as error:
            if not self.completion.done():
                self._fail(f'initialization failed: {error}')
        finally:
            self.pending_reset = False

    def _send_task_goal(self):
        episode = self.manager.episode_id
        self.deadline = monotonic() + self.timeout
        # 4. Pick & Place 실행 요청: Task Manager에 회차 ID만 담은 ExecuteTask Goal을 보낸다.
        request = ExecuteTask.Goal(episode_id=episode)
        pending = self.client.send_goal_async(
            request, feedback_callback=lambda msg: self._on_feedback(episode, msg.feedback),
        )
        pending.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future):
        self.goal = future.result()
        if not self.goal.accepted:
            self._fail('task rejected')
            return
        self.deadline = monotonic() + self.timeout
        episode = self.manager.episode_id
        result = self.goal.get_result_async()
        result.add_done_callback(lambda done: self._on_result(episode, done.result()))

    def _on_feedback(self, episode, feedback):
        # rclpy가 Goal UUID별로 콜백을 연결한다. 이전 회차의 늦은 알림은 버린다.
        if self.manager.active and episode == self.manager.episode_id:
            logger.info(
                'episode=%s from=%s to=%s',
                episode, feedback.previous_state, feedback.current_state,
            )

    def _on_result(self, episode, response):
        if self.completion.done() or episode != self.manager.episode_id:
            return
        if self.canceling:
            if response.status == GoalStatus.STATUS_CANCELED:
                self._fail('task timeout, cancel confirmed')
            else:
                self._fail('task timeout, cancellation not confirmed')
            return
        if response.status != GoalStatus.STATUS_SUCCEEDED:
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

    def _advance_after_episode(self):
        """S12의 결정에 따라 다음 회차를 요청하거나 S13에 진입한다."""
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

    def _check_timeout(self):
        if self.completion.done():
            return
        if self.wait_started is not None:
            elapsed = monotonic() - self.wait_started
            if elapsed >= self.interval:
                logger.info('event=interval_complete waited_s=%.3f', elapsed)
                self.wait_started = None
                self._start_episode()
            return
        if self.preparing:
            if monotonic() >= self.deadline:
                self._fail('initialization timeout')
            elif not self.pending_reset and self.environment.connected():
                self.pending_reset = True
                self.executor.create_task(self._prepare)
            return
        if monotonic() < self.deadline:
            return
        if self.canceling:
            self._fail('cancellation timeout, execution unknown')
        elif self.goal is None:
            self._fail('goal response timeout, execution unknown')
        else:
            self.cancel_task()

    def cancel_task(self):
        """요청 수락만으로 취소를 확정하지 않고 최종 상태를 기다린다."""
        if self.goal is None or self.canceling or self.completion.done():
            return
        self.canceling = True
        self.manager.stop()
        self.deadline = monotonic() + self.timeout
        self.goal.cancel_goal_async()

    def _fail(self, reason):
        if self.environment is not None:
            self.environment.stop()
        if self.preparing:
            state = self.manager.abort_initialization(reason)
            logger.error('episode=%s from=S0 to=%s reason=%s', self.manager.episode_id,
                         state.value, reason)
        else:
            self.manager.stop()
        logger.error('Episode batch stopped: %s', reason)
        self.completion.set_result(1)
