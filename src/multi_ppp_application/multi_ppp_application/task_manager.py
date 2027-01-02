"""한 회차의 정상 동작 순서와 S1 도달·중단 우선 전이를 관리한다."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite
from typing import TypeAlias

from .behavior_state import BehaviorState
from .planning_obstacles import ObstacleTarget, PLACED_BOTTLE_COUNT, is_box_in_belt
from .stop_tracker import (
    GRIPPER_TOLERANCE_RAD,
    MAX_CLOCK_SKEW_S,
    MAX_SAMPLE_AGE_S,
    OPEN_GRIPPER_RAD,
    STOP_SPEED_RAD_S,
)

MAX_TARGET_ERROR_M: float = 0.002  # 영상 검출에 배분한 수평 오차 한도(m)
# 6-4에서 확정한 S1 단일 지점 도달 허용 오차다.
S1_MAX_HORIZONTAL_M: float = 0.003  # 수평 오차 3 mm 이하
S1_MAX_VERTICAL_M: float = 0.005  # 수직 오차 5 mm 이하
S1_MAX_ROTATION_DEG: float = 5.0  # 방향 오차 5° 이하
DEFAULT_S1_TIMEOUT_S: float = 2.0  # 동작 설계 S1 예비 제한시간(시뮬레이션 초)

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


class S1Phase(Enum):
    """S1 상태 내부에서 접근 명령 발급 여부를 구분한다."""

    IDLE = auto()
    REQUESTED = auto()


class ApproachExecPhase(Enum):
    """외부 ROS 노드가 보고하는 S1 계획·실행 진행 단계."""

    PLANNING = auto()
    EXECUTING = auto()
    SUCCEEDED = auto()
    FAILED = auto()


@dataclass(frozen=True)
class StandbySample:
    """동일 회차의 고정 RGB 두 장에서 얻은 베이스 좌표계 목표와 장애물 추정값(m)."""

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
    box_center_m: tuple[float, float] | None = None
    placed_caps_xy_m: tuple[tuple[float, float], ...] = ()

    def valid(self, max_age_s: float) -> bool:
        """이 관측으로 충돌 장면을 만들고 병을 집으러 출발해도 되는지 확인한다.

        로봇이 대기 자세에 멈췄는지, 영상이 이번 회차에 찍혔고 너무 오래되지 않았는지,
        두 목표의 수평 오차가 2 mm 이하인지, 박스 중심과 놓인 병뚜껑 3개가 유효한지 본다.

        Args:
            max_age_s: 영상을 찍은 뒤 지나도 되는 최대 시간(초). 예: `2.0`.

        Returns:
            조건을 모두 만족하면 `True`, 하나라도 어긋나면 `False`.
            예: 다른 조건을 만족하고 0.2초 전에 찍은 영상이면 `True`, 박스 좌표가 없으면 `False`다.
        """
        obstacles_ok = (
            self.box_center_m is not None
            and is_box_in_belt(self.box_center_m)
            and len(self.placed_caps_xy_m) == PLACED_BOTTLE_COUNT
            and all(len(xy) == 2 and all(map(isfinite, xy)) for xy in self.placed_caps_xy_m)
        )
        return (
            self.joints_ready and self.targets_valid and obstacles_ok
            and self.start_s < self.captured_s <= self.now_s
            and self.now_s - self.captured_s <= max_age_s
            and len(self.pick_m) == len(self.place_m) == 3
            and all(isfinite(x) for x in (*self.pick_m, *self.place_m))
            and 0 <= self.pick_error_m <= MAX_TARGET_ERROR_M
            and 0 <= self.place_error_m <= MAX_TARGET_ERROR_M
        )

    def to_obstacle_targets(self) -> tuple[ObstacleTarget, ObstacleTarget]:
        """이번 관측을 장애물 생성과 MoveIt 계획에 넘길 한 쌍의 목표로 변환한다.

        Returns:
            `(투입부 목표, 배치부 목표)`. 예: `build_obstacles(*sample.to_obstacle_targets())`.
        """
        pick = ObstacleTarget(valid=self.targets_valid, position_m=self.pick_m)
        place = ObstacleTarget(
            valid=self.targets_valid,
            position_m=self.place_m,
            box_center_m=self.box_center_m,
            cap_centers_m=self.placed_caps_xy_m,
        )
        return pick, place


@dataclass(frozen=True)
class JointObservation:
    """실행 성공 뒤 최신 관절 표본으로 계산한 정지·열림·손끝 도달 측정치."""

    stamp_s: float
    gripper_rad: float
    max_speed_rad_s: float
    still_confirmed: bool
    horizontal_err_m: float
    vertical_err_m: float
    rotation_err_deg: float


@dataclass(frozen=True)
class ApproachFeedback:
    """ROS 작업 노드가 비동기 S1 계획·실행 상태를 매 주기에 전달하는 입력."""

    episode_id: int
    generation: int
    request_id: int
    phase: ApproachExecPhase
    error: str = ''
    joint_observation: JointObservation | None = None


@dataclass(frozen=True)
class ObserveStandbyCommand:
    """대기 자세에서 병목과 빈 칸을 관측하라는 외부 실행 명령."""

    episode_id: int


@dataclass(frozen=True)
class ApproachBottleCommand:
    """이번 회차 S1에서 장면 등록, 계획과 팔 접근을 한 번 수행하라는 명령."""

    episode_id: int
    generation: int
    request_id: int
    target: StandbySample


@dataclass(frozen=True)
class AbortMotionCommand:
    """진행 중인 S1 계획·실행을 취소하고 정지 확인 절차를 수행하라는 명령."""

    episode_id: int
    generation: int
    request_id: int
    reason: str


TaskCommand: TypeAlias = ObserveStandbyCommand | ApproachBottleCommand | AbortMotionCommand


@dataclass(frozen=True)
class StepInput:
    """작업 관리자가 한 단계를 판단할 때 받는 최신 입력."""

    standby_sample: StandbySample | None = None
    failure: str = ''
    now_s: float | None = None
    goal_time_s: float | None = None
    approach_feedback: ApproachFeedback | None = None
    prohibited_contact: bool = False
    prohibited_contact_detail: str = ''


@dataclass(frozen=True)
class StepResult:
    """작업 관리자의 한 단계 판단 결과와 외부 실행 명령."""

    transition: tuple[BehaviorState, BehaviorState] | None = None
    command: TaskCommand | None = None


class TaskManager:
    """각 작업의 정상 전이, S1 도달 판정과 중단 우선 규칙을 관리한다."""

    def __init__(
        self, *, temporary: bool = False, recognition_timeout_s: float = 3.0,
        max_age_s: float = 2.0, s1_approach_test: bool = False,
        s1_timeout_s: float = DEFAULT_S1_TIMEOUT_S,
    ) -> None:
        """작업 순서를 관리할 준비를 한다.

        Args:
            temporary: 병을 찾지 않고 상태만 차례로 넘길지 여부.
                예: 시뮬레이터 없이 Action만 시험할 때 `True`다.
            recognition_timeout_s: 회차 시작 뒤 병과 빈 칸을 찾을 때까지 기다릴 시간(초). 예: `3.0`.
            max_age_s: 영상을 찍은 뒤 지나도 되는 최대 시간(초). 예: `2.0`.
            s1_approach_test: 별도 S1 시험 모드(A안) 여부. `True`이면 S1 도달·정지 판정 후
                S2 진입에서 종료하며 하강과 S10 기록을 수행하지 않는다. 예: 기본값 `False`.
            s1_timeout_s: S1 진입부터 S2 전이까지의 시뮬레이션 제한시간(초). 예: `2.0`.

        Raises:
            ValueError: 제한시간 중 하나라도 0 이하이거나 유한하지 않은 경우.
        """
        if not all(isfinite(t) and t > 0 for t in (recognition_timeout_s, max_age_s, s1_timeout_s)):
            raise ValueError('timeouts and max_age_s must be positive and finite')
        self.temporary: bool = temporary
        self.timeout_s: float = recognition_timeout_s
        self.max_age_s: float = max_age_s
        self.s1_approach_test: bool = s1_approach_test
        self.s1_timeout_s: float = s1_timeout_s

        self.episode_id: int = 0
        self.state: BehaviorState = BehaviorState.STANDBY
        self.canceled: bool = False
        self.targets: StandbySample | None = None
        self.failure: str = ''
        self.session: tuple[int, float] | None = None
        self.s1_phase: S1Phase = S1Phase.IDLE
        self.s1_entered_s: float | None = None
        self.s1_request_id: int = 0

    def start(self, episode_id: int) -> None:
        """새 작업을 S0(대기)부터 시작하고 이전 회차의 인식 결과와 S1 상태를 지운다.

        Args:
            episode_id: 새로 시작할 회차 번호. 예: `1`.
        """
        self.episode_id = episode_id
        self.state = BehaviorState.STANDBY
        self.canceled = False
        self.targets = None
        self.failure = ''
        self.session = None
        self.s1_phase = S1Phase.IDLE
        self.s1_entered_s = None

    def request_cancel(self) -> None:
        """작업을 취소해 더 이상 다음 상태로 넘어가지 않게 한다."""
        self.canceled = True

    def is_finished(self) -> bool:
        """정상 종료, S1 시험 종료(S2 진입), 중단 또는 취소로 작업이 끝났는지 확인한다.

        Returns:
            더 진행할 상태가 없으면 `True`, 아직 작업 중이면 `False`.
            예: `s1_approach_test=True`에서 S2(`APPROACH`)에 진입하면 `True`다.
        """
        if self.canceled or self.state in (BehaviorState.FINALIZE, BehaviorState.STOP):
            return True
        return self.s1_approach_test and self.state is BehaviorState.APPROACH

    def _ready(self, sample: StandbySample | None) -> bool:
        """관측이 이번 회차의 것이고 출발 조건을 만족하는지 확인한다.

        Args:
            sample: 카메라와 관절에서 얻은 관측. 예: 1번 회차의 `StandbySample` 또는 `None`.

        Returns:
            출발할 수 있으면 `True`, 더 기다리거나 중단해야 하면 `False`. 예: `None`이면 `False`다.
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
            제한시간에 도달했거나 넘겼으면 `True`, 아니면 `False`. 예: 경과 3.0초면 `True`다.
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
            예: 유효 목표를 확보하면 `(S0, S1)` 전이를 돌려준다.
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
            assert self.targets is not None
            entered_s = self.targets.now_s
            if step_input.now_s is not None and isfinite(step_input.now_s):
                entered_s = max(entered_s, step_input.now_s)
            self.s1_entered_s = entered_s
            self.s1_phase = S1Phase.IDLE
            self.s1_request_id += 1
            self.state = BehaviorState.PRE_APPROACH
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH))
        if self.failure:
            self.state = BehaviorState.STOP
            return StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
        return StepResult(command=ObserveStandbyCommand(episode_id=self.episode_id))

    def _s1_abort_reason(self, step_input: StepInput) -> str:
        """S1에서 정상 전이보다 우선해 즉시 중단(S11)해야 할 사유가 있는지 검사한다.

        Args:
            step_input: 이번 주기의 시각, 금지 접촉, 외부 오류와 S1 피드백.
                예: `StepInput(now_s=12.6, prohibited_contact=True)`.

        Returns:
            중단 사유 문자열. 중단 사유가 없으면 빈 문자열 `''`이다.
            예: S1 2초가 지나면 `'S1 approach timeout'`이다.
        """
        if step_input.prohibited_contact:
            return step_input.prohibited_contact_detail or 'prohibited contact detected'
        if step_input.failure:
            return step_input.failure
        fb = step_input.approach_feedback
        if (fb is not None and fb.episode_id == self.episode_id
                and self.session is not None and fb.generation != self.session[0]):
            return 'unexpected simulation reset'
        if (step_input.now_s is not None and isfinite(step_input.now_s)
                and self.s1_entered_s is not None
                and step_input.now_s - self.s1_entered_s >= self.s1_timeout_s):
            return 'S1 approach timeout'
        if self._matches_s1_request(fb) and fb.phase is ApproachExecPhase.FAILED:
            return fb.error or 'S1 approach failed'
        return ''

    def _matches_s1_request(self, fb: ApproachFeedback | None) -> bool:
        """피드백이 현재 진행 중인 회차·세대·요청 번호와 정확히 일치하는지 확인한다.

        Args:
            fb: ROS 작업 노드가 전달한 S1 진행 피드백. 예: `ApproachFeedback(...)` 또는 `None`.

        Returns:
            현재 활성 요청과 일치하면 `True`, 이전 회차나 다른 요청이면 `False`.
        """
        if fb is None or self.session is None:
            return False
        return (
            fb.episode_id == self.episode_id
            and fb.generation == self.session[0]
            and fb.request_id == self.s1_request_id
        )

    @staticmethod
    def _s1_reached(obs: JointObservation | None, now_s: float | None) -> bool:
        """최신 관절 표본이 6-4 도달 기준, 7축 연속 정지, 그리퍼 열림을 모두 만족하는지 검사한다.

        Args:
            obs: 최신 관절 표본 기반 측정값. 예: `JointObservation(...)` 또는 `None`.
            now_s: 현재 시뮬레이션 시각(초). 예: `1.70`.

        Returns:
            모든 조건을 충족하면 `True`, 표본이 없거나 만료·미달이면 `False`.
            예: 표본 나이가 25 ms이면 `False`다.
        """
        if obs is None or now_s is None or not isfinite(now_s):
            return False
        values = (
            obs.stamp_s, obs.gripper_rad, obs.max_speed_rad_s,
            obs.horizontal_err_m, obs.vertical_err_m, obs.rotation_err_deg,
        )
        if not all(map(isfinite, values)):
            return False
        age_s = now_s - obs.stamp_s
        return (
            -MAX_CLOCK_SKEW_S <= age_s <= MAX_SAMPLE_AGE_S
            and obs.still_confirmed
            and obs.max_speed_rad_s <= STOP_SPEED_RAD_S
            and abs(obs.gripper_rad - OPEN_GRIPPER_RAD) <= GRIPPER_TOLERANCE_RAD
            and 0.0 <= obs.horizontal_err_m <= S1_MAX_HORIZONTAL_M
            and 0.0 <= obs.vertical_err_m <= S1_MAX_VERTICAL_M
            and 0.0 <= obs.rotation_err_deg <= S1_MAX_ROTATION_DEG
        )

    def _step_pre_approach(self, step_input: StepInput) -> StepResult:
        """S1(병목 근처 접근)에서 중단 우선 규칙, 명령 1회 발급, S2 도달 전이를 판단한다.

        Args:
            step_input: 이번 주기의 시각, 금지 접촉, S1 진행 피드백.
                예: `StepInput(now_s=11.3, approach_feedback=fb)`.

        Returns:
            전이 또는 외부 명령을 담은 `StepResult`.
            예: S1 첫 주기는 `ApproachBottleCommand`를 1회 반환하고, 도달 완료 시 `(S1, S2)`다.
        """
        assert self.targets is not None and self.session is not None
        generation = self.session[0]
        # 1. 중단 조건은 실행 성공·도달 완료와 동시에 발생해도 항상 S11이 우선한다.
        abort_reason = self._s1_abort_reason(step_input)
        if abort_reason:
            self.failure = abort_reason
            self.state = BehaviorState.STOP
            return StepResult(
                transition=(BehaviorState.PRE_APPROACH, BehaviorState.STOP),
                command=AbortMotionCommand(
                    self.episode_id, generation, self.s1_request_id, abort_reason,
                ),
            )
        # 2. 접근 명령은 S1 진입 직후 첫 주기에 딱 한 번만 발급해 중복 전송을 막는다.
        if self.s1_phase is S1Phase.IDLE:
            self.s1_phase = S1Phase.REQUESTED
            return StepResult(command=ApproachBottleCommand(
                self.episode_id, generation, self.s1_request_id, self.targets,
            ))
        # 3. 현재 요청의 실행 성공과 최신 관절 표본 기반 도달·정지·열림을 모두 확인해야 S2로 간다.
        fb = step_input.approach_feedback
        if (self._matches_s1_request(fb) and fb.phase is ApproachExecPhase.SUCCEEDED
                and self._s1_reached(fb.joint_observation, step_input.now_s)):
            self.state = BehaviorState.APPROACH
            return StepResult(transition=(BehaviorState.PRE_APPROACH, BehaviorState.APPROACH))
        return StepResult()

    def step(self, step_input: StepInput | None = None) -> StepResult:
        """작업을 최대 한 상태만 앞으로 진행하고 필요한 외부 명령을 돌려준다.

        Args:
            step_input: 이번 주기의 관측, 오류, 시각, S1 피드백 정보.
                예: `StepInput(standby_sample=sample)` 또는 입력이 없을 때 `None`이다.

        Returns:
            상태 전이와 외부 실행 명령을 담은 `StepResult`.
            예: 대기 중 유효 목표를 찾으면 `(S0, S1)` 전이를 반환한다.
        """
        if self.is_finished():
            return StepResult()
        current_input: StepInput = step_input if step_input is not None else StepInput()
        previous: BehaviorState = self.state
        if previous is BehaviorState.STANDBY and not self.temporary:
            return self._step_standby(current_input)
        if previous is BehaviorState.PRE_APPROACH and self.s1_approach_test and not self.temporary:
            return self._step_pre_approach(current_input)
        self.state = NEXT_STATE[previous]
        return StepResult(transition=(previous, self.state))
