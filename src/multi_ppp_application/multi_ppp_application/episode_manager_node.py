"""회차 정책과 ExecuteTask 액션 클라이언트를 연결한다."""

import logging
from time import monotonic

from action_msgs.msg import GoalStatus
from multi_ppp_interfaces.action import ExecuteTask
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.task import Future

from .behavior_state import BehaviorState
from .episode_manager import EpisodeManager, TEMPORARY_OBSERVATION

logger = logging.getLogger(__name__)


class EpisodeManagerNode(Node):
    """목표 수락과 작업 결과를 비동기로 받아 한 회차씩 실행한다."""

    def __init__(self):
        """작업 서버와 회차 실행 제한을 설정한다."""
        super().__init__('episode_manager')
        self.manager = EpisodeManager(self.declare_parameter('episode_count', 10).value)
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
        self._send_task_goal()

    def _send_task_goal(self):
        episode = self.manager.start_episode()
        self.goal = None
        self.deadline = monotonic() + self.timeout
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
            self._send_task_goal()
        else:
            try:
                self.manager.finalize_batch()
            except RuntimeError as error:
                self._fail(str(error))
                return
            # 불합격도 판정과 기록을 마쳤으면 정상 종료한다.
            self.completion.set_result(0)

    def _check_timeout(self):
        if self.completion.done() or monotonic() < self.deadline:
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
        self.manager.stop()
        logger.error('Episode batch stopped: %s', reason)
        self.completion.set_result(1)
