"""한 회차의 정상 동작 순서를 관리한다."""

from enum import Enum


class TaskState(Enum):
    """동작 설계의 초기화부터 회차 결과 확정까지의 상태."""

    STANDBY = 'S0'
    PRE_APPROACH = 'S1'
    APPROACH = 'S2'
    GRASP = 'S3'
    LIFT = 'S4'
    TRANSFER = 'S5'
    LOWER = 'S6'
    RELEASE = 'S7'
    RETRACT = 'S8'
    RETURN = 'S9'
    FINALIZE = 'S10'


NEXT_STATE = {
    TaskState.STANDBY: TaskState.PRE_APPROACH,
    TaskState.PRE_APPROACH: TaskState.APPROACH,
    TaskState.APPROACH: TaskState.GRASP,
    TaskState.GRASP: TaskState.LIFT,
    TaskState.LIFT: TaskState.TRANSFER,
    TaskState.TRANSFER: TaskState.LOWER,
    TaskState.LOWER: TaskState.RELEASE,
    TaskState.RELEASE: TaskState.RETRACT,
    TaskState.RETRACT: TaskState.RETURN,
    TaskState.RETURN: TaskState.FINALIZE,
}


class TaskManager:
    """각 작업의 정상 전이와 취소 여부를 관리한다."""

    def start(self, episode_id: int) -> None:
        """작업마다 대기 상태에서 시작한다."""
        self.episode_id = episode_id
        self.state = TaskState.STANDBY
        self.canceled = False

    def request_cancel(self) -> None:
        """추가 상태 전이를 차단한다."""
        self.canceled = True

    def is_finished(self) -> bool:
        """정상 종료 또는 취소로 더 이상 전이할 수 없는지 확인한다."""
        return self.canceled or self.state == TaskState.FINALIZE

    def step(self) -> tuple[TaskState, TaskState] | None:
        """임시 성공 조건으로 한 단계만 진행한다."""
        if self.is_finished():
            return None
        previous = self.state
        self.state = NEXT_STATE[previous]
        return previous, self.state
