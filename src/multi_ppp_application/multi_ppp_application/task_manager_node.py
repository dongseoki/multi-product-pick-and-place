"""한 번에 한 작업을 처리하는 ExecuteTask 서버."""

from multi_ppp_interfaces.action import ExecuteTask
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.task import Future

from .task_manager import TaskManager


class TaskManagerNode(Node):
    """단일 스레드에서 타이머와 취소 요청을 번갈아 처리한다."""

    def __init__(self):
        """작업 서버와 임시 전이 주기를 설정한다."""
        super().__init__('task_manager')
        self.manager = TaskManager()
        self.period = self.declare_parameter('step_period_s', 0.02).value
        if self.period <= 0:
            raise ValueError('step_period_s must be positive')
        self.busy = False
        self.server = ActionServer(
            self, ExecuteTask, 'execute_task', self.execute_callback,
            goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
        )

    def on_goal(self, request):
        """실행 콜백이 시작되기 전부터 다른 요청을 차단한다."""
        if self.busy or request.episode_id == 0:
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    async def execute_callback(self, goal):
        """타이머를 기다리는 동안 실행기가 취소와 새 요청을 처리할 수 있게 한다."""
        self.manager.start(goal.request.episode_id)
        done = Future()

        def tick():
            if done.done():
                return
            if goal.is_cancel_requested:
                self.manager.request_cancel()
            transition = self.manager.step()
            if transition:
                previous, current = transition
                goal.publish_feedback(ExecuteTask.Feedback(
                    previous_state=previous.value, current_state=current.value,
                ))
            if self.manager.is_finished():
                done.set_result(True)

        timer = self.create_timer(self.period, tick)
        try:
            await done
            if goal.is_cancel_requested:
                goal.canceled()
                message = 'canceled'
            else:
                goal.succeed()
                message = 'completed'
            return ExecuteTask.Result(final_state=self.manager.state.value, message=message)
        finally:
            self.destroy_timer(timer)
            self.busy = False
