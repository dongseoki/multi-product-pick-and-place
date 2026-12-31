"""한 회차의 정상 동작 순서를 관리한다."""

from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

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
        """이 관측으로 병을 집으러 출발해도 되는지 확인한다.

        로봇이 대기 자세에 멈췄는지, 영상이 이번 회차에 찍혔고 너무 오래되지 않았는지,
        두 목표의 수평 오차가 2 mm 이하인지 본다.

        Args:
            max_age_s: 영상을 찍은 뒤 지나도 되는 최대 시간(초). 예: `2.0`.

        Returns:
            조건을 모두 만족하면 `True`, 하나라도 어긋나면 `False`.
            예: 다른 조건을 만족하고 0.2초 전에 찍은 영상이면 `True`, 2.5초 전 영상이면 `False`다.
        """
        return (
            self.joints_ready and self.targets_valid
            and self.start_s < self.captured_s <= self.now_s
            and self.now_s - self.captured_s <= max_age_s
            and len(self.pick_m) == len(self.place_m) == 3
            and all(isfinite(x) for x in (*self.pick_m, *self.place_m))
            and 0 <= self.pick_error_m <= MAX_TARGET_ERROR_M
            and 0 <= self.place_error_m <= MAX_TARGET_ERROR_M
        )


@dataclass(frozen=True)
class ObserveStandbyCommand:
    """대기 자세에서 병목과 빈 칸을 관측하라는 외부 실행 명령."""

    episode_id: int


TaskCommand: TypeAlias = ObserveStandbyCommand


@dataclass(frozen=True)
class StepInput:
    """작업 관리자가 한 단계를 판단할 때 받는 최신 입력."""

    standby_sample: StandbySample | None = None
    failure: str = ''
    now_s: float | None = None
    goal_time_s: float | None = None


@dataclass(frozen=True)
class StepResult:
    """작업 관리자의 한 단계 판단 결과와 외부 실행 명령."""

    transition: tuple[BehaviorState, BehaviorState] | None = None
    command: TaskCommand | None = None


class TaskManager:
    """각 작업의 정상 전이와 취소 여부를 관리한다."""

    def __init__(self, *, temporary: bool = False, recognition_timeout_s: float = 3.0,
                 max_age_s: float = 2.0) -> None:
        """작업 순서를 관리할 준비를 한다.

        Args:
            temporary: 병을 찾지 않고 상태만 차례로 넘길지 여부.
                예: 시뮬레이터 없이 Action(ROS 2의 작업 요청·응답 통신)만 시험할 때 `True`다.
            recognition_timeout_s: 회차 시작 뒤 병과 빈 칸을 찾을 때까지 기다릴 시간(초). 예: `3.0`.
            max_age_s: 영상을 찍은 뒤 지나도 되는 최대 시간(초). 예: `2.0`.

        Raises:
            ValueError: 두 시간 중 하나라도 0 이하이거나 무한대처럼 셀 수 없는 값인 경우.
        """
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
        """새 작업을 S0(대기)부터 시작하고 이전 회차의 인식 결과와 시각을 지운다.

        Args:
            episode_id: 새로 시작할 회차 번호. 예: `1`.
        """
        self.episode_id = episode_id
        self.state = BehaviorState.STANDBY
        self.canceled = False
        self.targets = None
        self.failure = ''
        self.session = None

    def request_cancel(self) -> None:
        """작업을 취소해 더 이상 다음 상태로 넘어가지 않게 한다."""
        self.canceled = True

    def is_finished(self) -> bool:
        """정상 종료, 중단 또는 취소로 작업이 끝났는지 확인한다.

        Returns:
            더 진행할 상태가 없으면 `True`, 아직 작업 중이면 `False`.
            예: S10(`FINALIZE`)이면 `True`, S3(`GRASP`)이면 `False`다.
        """
        return self.canceled or self.state in (BehaviorState.FINALIZE, BehaviorState.STOP)

    def _ready(self, sample: StandbySample | None) -> bool:
        """관측이 이번 회차의 것이고 출발 조건을 만족하는지 확인한다.

        조건을 만족하면 두 목표를 `self.targets`에 저장한다. 기다려도 해결되지 않는 문제이면
        원인을 `self.failure`에 적는다.

        Args:
            sample: 카메라와 관절에서 얻은 관측. 예: 0.2초 전에 찍은 1번 회차의 `StandbySample`.
                아직 관측이 없으면 `None`이다.

        Returns:
            출발할 수 있으면 `True`, 더 기다리거나 중단해야 하면 `False`. 예: 관측이 `None`이면 `False`다.
        """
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

    def _is_recognition_timed_out(self, step_input: StepInput) -> bool:
        """시뮬레이션 시각 기준으로 초기 인식 제한시간이 지났는지 확인한다.

        Args:
            step_input: 현재 시뮬레이션 시각과 작업 수락 시각을 담은 입력.
                예: `StepInput(now_s=8.0, goal_time_s=5.0)`.

        Returns:
            제한시간에 도달했거나 넘겼으면 `True`, 아직 여유가 있거나 시각이 없으면 `False`.
            예: `timeout_s=3.0`일 때 `now_s=8.0`, 기준 시각 `5.0`이면 `True`다.
        """
        if step_input.now_s is None or not isfinite(step_input.now_s):
            return False
        bound_s: float | None = (
            self.session[1] if self.session is not None else step_input.goal_time_s
        )
        if bound_s is None or not isfinite(bound_s):
            return False
        return step_input.now_s - bound_s >= self.timeout_s

    def _step_standby(self, step_input: StepInput) -> StepResult:
        """S0(대기) 상태에서 관측 결과를 판단하고 전이 또는 재관측 명령을 결정한다.

        Args:
            step_input: 이번 주기에 도착한 대기 관측, 오류, 시각 정보.
                예: `StepInput(standby_sample=sample, now_s=10.5, goal_time_s=10.0)`.

        Returns:
            전이 결과와 필요 시 대기 관측 명령을 담은 `StepResult`.
            예: 아직 유효한 목표가 없으면 `command=ObserveStandbyCommand(episode_id=1)`이다.
        """
        if step_input.failure:
            self.failure = step_input.failure
            self.state = BehaviorState.STOP
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
        if self._is_recognition_timed_out(step_input):
            self.failure = 'initial recognition timeout'
            self.state = BehaviorState.STOP
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
        if self._ready(step_input.standby_sample):
            self.state = BehaviorState.PRE_APPROACH
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH))
        if self.failure:
            self.state = BehaviorState.STOP
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
        return StepResult(command=ObserveStandbyCommand(episode_id=self.episode_id))

    def step(self, step_input: StepInput | None = None) -> StepResult:
        """작업을 최대 한 상태만 앞으로 진행하고 필요한 외부 명령을 돌려준다.

        S0(대기)에서는 실패와 제한시간을 먼저 확인하고, 올바른 두 목표가 있을 때만 S1로 넘어간다.

        Args:
            step_input: 이번 주기의 관측, 오류, 시각 정보.
                예: `StepInput(standby_sample=sample)` 또는 입력이 없을 때 `None`이다.

        Returns:
            상태 전이와 외부 실행 명령을 담은 `StepResult`.
            예: 대기 중 두 목표를 찾으면
            `StepResult(transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH))`다.
        """
        if self.is_finished():
            return StepResult()
        current_input: StepInput = step_input if step_input is not None else StepInput()
        previous: BehaviorState = self.state
        if previous is BehaviorState.STANDBY and not self.temporary:
            return self._step_standby(current_input)
        self.state = NEXT_STATE[previous]
        return StepResult(transition=(previous, self.state))
