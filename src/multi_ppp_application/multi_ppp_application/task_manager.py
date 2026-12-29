"""한 회차의 정상 동작 순서를 관리한다."""

from .behavior_state import BehaviorState


NEXT_STATE = {
    BehaviorState.STANDBY: BehaviorState.PRE_APPROACH,
    BehaviorState.PRE_APPROACH: BehaviorState.APPROACH,
    BehaviorState.APPROACH: BehaviorState.GRASP,
    BehaviorState.GRASP: BehaviorState.LIFT,
    BehaviorState.LIFT: BehaviorState.TRANSFER,
    BehaviorState.TRANSFER: BehaviorState.LOWER,
    BehaviorState.LOWER: BehaviorState.RELEASE,
    BehaviorState.RELEASE: BehaviorState.RETRACT,
    BehaviorState.RETRACT: BehaviorState.RETURN,
    BehaviorState.RETURN: BehaviorState.FINALIZE,
}


class TaskManager:
    """각 작업의 정상 전이와 취소 여부를 관리한다."""

    def start(self, episode_id: int) -> None:
        """작업마다 대기 상태에서 시작한다."""
        self.episode_id = episode_id
        self.state = BehaviorState.STANDBY
        self.canceled = False

    def request_cancel(self) -> None:
        """추가 상태 전이를 차단한다."""
        self.canceled = True

    def is_finished(self) -> bool:
        """정상 종료 또는 취소로 더 이상 전이할 수 없는지 확인한다."""
        return self.canceled or self.state is BehaviorState.FINALIZE

    def step(self) -> tuple[BehaviorState, BehaviorState] | None:
        """임시 성공 조건으로 한 단계만 진행한다."""
        if self.is_finished():
            return None
        previous = self.state
        self.state = NEXT_STATE[previous]
        return previous, self.state
