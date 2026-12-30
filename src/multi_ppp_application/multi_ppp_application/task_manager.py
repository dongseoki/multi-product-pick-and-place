"""한 회차의 정상 동작 순서를 관리한다."""

from dataclasses import dataclass
from math import isfinite

from .behavior_state import BehaviorState


MAX_TARGET_ERROR_M: float = 0.002  # 영상 검출에 배분한 수평 오차 한도
NEXT_STATE: dict[BehaviorState, BehaviorState] = {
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


@dataclass(frozen=True)
class StandbySample:
    """동일 회차의 고정 RGB 두 장에서 얻은 베이스 좌표계 병목 목표(m)."""

    episode_id: int
    generation: int
    start_s: float
    now_s: float
    captured_s: float
    joints_ready: bool
    targets_valid: bool
    pick_m: tuple[float, float, float]
    place_m: tuple[float, float, float]
    pick_error_m: float
    place_error_m: float

    def valid(self, max_age_s: float) -> bool:
        """대기 관절, 영상 시각과 두 목표의 수평 오차 한도를 확인한다."""
        return (
            self.joints_ready and self.targets_valid
            and self.start_s < self.captured_s <= self.now_s
            and self.now_s - self.captured_s <= max_age_s
            and len(self.pick_m) == len(self.place_m) == 3
            and all(isfinite(x) for x in (*self.pick_m, *self.place_m))
            and 0 <= self.pick_error_m <= MAX_TARGET_ERROR_M
            and 0 <= self.place_error_m <= MAX_TARGET_ERROR_M
        )


class TaskManager:
    """각 작업의 정상 전이와 취소 여부를 관리한다."""

    def __init__(self, *, temporary: bool = False, recognition_timeout_s: float = 3.0,
                 max_age_s: float = 1.0) -> None:
        """임시 전이는 시뮬레이터 없는 Action 단독 시험에서만 허용한다."""
        if not all(isfinite(t) and t > 0 for t in (recognition_timeout_s, max_age_s)):
            raise ValueError('recognition limits must be positive and finite')
        self.temporary: bool = temporary
        self.timeout_s: float = recognition_timeout_s
        self.max_age_s: float = max_age_s

        self.episode_id: int = 0
        self.state: BehaviorState = BehaviorState.STANDBY
        self.canceled: bool = False
        self.targets: StandbySample | None = None
        self.failure: str = ''
        self.session: tuple[int, float] | None = None

    def start(self, episode_id: int) -> None:
        """새 작업에 이전 회차의 인식 결과나 시각을 재사용하지 않는다."""
        self.episode_id = episode_id
        self.state = BehaviorState.STANDBY
        self.canceled = False
        self.targets = None
        self.failure = ''
        self.session = None

    def request_cancel(self) -> None:
        """추가 상태 전이를 차단한다."""
        self.canceled = True

    def is_finished(self) -> bool:
        """정상 종료, 중단 또는 취소로 더 이상 전이할 수 없는지 확인한다."""
        return self.canceled or self.state in (BehaviorState.FINALIZE, BehaviorState.STOP)

    def _ready(self, sample: StandbySample | None) -> bool:
        if sample is None or sample.episode_id != self.episode_id:
            return False
        if (sample.generation <= 0 or not isfinite(sample.start_s)
                or not isfinite(sample.now_s) or sample.start_s < 0):
            return False
        current: tuple[int, float] = (sample.generation, sample.start_s)
        if self.session is None:
            self.session = current
        if current != self.session:
            self.failure = 'unexpected simulation reset'
        elif sample.now_s - sample.start_s >= self.timeout_s:
            self.failure = 'initial recognition timeout'
        elif sample.valid(self.max_age_s):
            self.targets = sample
            return True
        return False

    def step(self, sample: StandbySample | None = None,
             failure: str = '') -> tuple[BehaviorState, BehaviorState] | None:
        """S0에서는 중단을 우선하고 유효한 두 목표가 있을 때만 S1로 전이한다."""
        if self.is_finished():
            return None
        previous: BehaviorState = self.state
        if previous is BehaviorState.STANDBY and not self.temporary:
            self.failure = failure
            if not failure and self._ready(sample):
                self.state = BehaviorState.PRE_APPROACH
            elif self.failure:
                self.state = BehaviorState.STOP
            else:
                return None
        else:
            self.state = NEXT_STATE[previous]
        return previous, self.state
