"""한 회차의 정상 동작 순서를 관리한다."""

from enum import Enum
import logging

logger = logging.getLogger(__name__)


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
    """회차별 상태 전이를 실행하고 기록한다."""

    def execute(self, episode_id: int) -> None:
        """모든 전이 조건을 임시 성공으로 처리하고 S10 진입 시 반환한다."""
        state = TaskState.STANDBY
        while state != TaskState.FINALIZE:
            next_state = NEXT_STATE[state]
            logger.info(
                'episode=%s from=%s to=%s', episode_id, state.value, next_state.value,
            )
            state = next_state
