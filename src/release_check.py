"""한 회차의 시험 측 물리 관측으로 해제와 안착을 판정한다."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite, sqrt
from typing import Literal

from src.judge import TrialResult

MAX_DROP_M = 0.005
Bounds = tuple[float, float, float, float]


def bottom_bounds(
    center_xy: tuple[float, float], axis: tuple[float, float, float], radius_m: float
) -> Bounds:
    """박스 좌표계의 밑면 중심과 병 단위축으로 원판 투영 경계를 구한다."""
    x, y = center_xy
    dx, dy = (radius_m * sqrt(1 - a * a) for a in axis[:2])
    return x - dx, x + dx, y - dy, y + dy


@dataclass(frozen=True, kw_only=True)
class TrialSample:
    """한 물리 스텝의 관측. open_applied는 정상 개방 명령 적용 이벤트다."""

    time_s: float
    state: str
    gripper_support: bool
    bottle_bottom_z: float
    bottom_bounds: Bounds
    floor_support: Literal["NONE", "TARGET", "OTHER"] = "NONE"
    open_applied: bool = False
    print_contact: bool = False
    neighboring_bottle_contact: bool = False
    box_wall_contact: bool = False


@dataclass(frozen=True)
class ReleaseSample:
    """최초 지지 소실 스텝에 고정한 해제 조건."""

    time_s: float
    state: str
    open_s: float | None
    gap_m: float
    inside: bool
    supported: bool


@dataclass(frozen=True)
class StepRecord:
    """스텝별 원본과 그 시점까지 확인한 관측값을 함께 보존한다."""

    sample: TrialSample
    gap_m: float
    inside: bool
    open_s: float | None
    release_s: float | None
    drop_m: float


class ReleaseKind(StrEnum):
    DIRECT = "direct"
    ALLOWED = "allowed"
    PROHIBITED = "prohibited"


def classify_release(sample: ReleaseSample) -> ReleaseKind:
    """해제 순간의 분류. 공중 해제는 이후 실제 하강량도 검사한다."""
    if sample.supported:
        return ReleaseKind.DIRECT
    if (
        sample.state == "S7"
        and sample.open_s is not None
        and sample.open_s < sample.time_s
        and sample.inside
        and 0 <= sample.gap_m <= MAX_DROP_M
    ):
        return ReleaseKind.ALLOWED
    return ReleaseKind.PROHIBITED


class ReleaseMonitor:
    """회차마다 새로 만들고 접근부터 복귀까지 매 물리 스텝 observe를 호출한다."""

    def __init__(self, *, target_bounds: Bounds, floor_z: float, support_timeout_s: float):
        """안착 경계와 지지 대기 제한을 설정하고 회차 관측 상태를 초기화한다."""
        if not isfinite(support_timeout_s) or support_timeout_s < 0:
            raise ValueError("첫 지지 대기 제한은 0 이상의 유한한 초 단위 값이어야 합니다.")
        self.target_bounds = target_bounds
        self.floor_z = floor_z
        self.support_timeout_s = support_timeout_s
        self.history: list[StepRecord] = []
        self.violations: set[str] = set()
        self.box_wall_contact = False
        self.release: ReleaseSample | None = None
        self.kind: ReleaseKind | None = None
        self.drop_m = 0.0
        self.first_support_s: float | None = None
        self.seat_failed = False
        self.seated = False
        self._lifted = False
        self._open_s: float | None = None

    @property
    def stopped(self) -> bool:
        """금지 사건이 기록되어 회차를 중단해야 하는지 반환한다."""
        return bool(self.violations)

    def observe(self, sample: TrialSample) -> bool:
        """금지 사건이면 True를 반환한다. 중단 스텝의 동시 위반까지 보존한다."""
        if self.stopped:
            return True
        if not isfinite(sample.time_s) or (
            self.history and sample.time_s <= self.history[-1].sample.time_s
        ):
            raise ValueError("회차의 관측 시각은 유한하고 순서대로 증가해야 합니다.")
        left, right, lower, upper = self.target_bounds
        x0, x1, y0, y1 = sample.bottom_bounds
        inside = left <= x0 <= x1 <= right and lower <= y0 <= y1 <= upper
        gap = sample.bottle_bottom_z - self.floor_z
        self.box_wall_contact |= sample.box_wall_contact
        if sample.print_contact:
            self.violations.add("R-01")
        if sample.neighboring_bottle_contact:
            self.violations.add("R-04")

        if self.release is None and sample.gripper_support:
            self._lifted |= sample.floor_support == "NONE"
            if sample.state != "S7":
                self._open_s = None
            elif self._lifted and sample.open_applied and self._open_s is None:
                self._open_s = sample.time_s
        elif self._lifted:
            self._observe_placement(sample, gap, inside)
        self.history.append(
            StepRecord(
                sample, gap, inside, self._open_s,
                self.release.time_s if self.release else None, self.drop_m,
            )
        )
        return self.stopped

    def _observe_placement(self, sample: TrialSample, gap: float, inside: bool) -> None:
        """해제 후 하강량, 목표 칸 지지 및 1초 안착 유지 조건을 갱신한다."""
        supported = sample.floor_support != "NONE"
        if self.release is None:
            self.release = ReleaseSample(
                sample.time_s, sample.state, self._open_s, gap, inside, supported
            )
            self.kind = classify_release(self.release)

        if self.first_support_s is None:
            self.drop_m = max(self.drop_m, self.release.gap_m - gap)
            if supported:
                self.first_support_s = sample.time_s
            if self.drop_m > MAX_DROP_M:
                self.kind = ReleaseKind.PROHIBITED
            if self.kind == ReleaseKind.PROHIBITED:
                self.violations.add("R-02")
                return
            if sample.time_s > self.release.time_s + self.support_timeout_s:
                self.seat_failed = True
            if self.first_support_s is None:
                return

        if self.seat_failed or self.seated:
            return
        if sample.floor_support != "TARGET" or not inside:
            self.seat_failed = True
        elif sample.time_s >= self.first_support_s + 1.0:
            self.seated = True

    def result(self, *, elapsed_s: float) -> TrialResult:
        """대기 자세로 복귀한 완료 회차만 기존 집계 형식으로 변환한다."""
        if self.stopped or not (self.seated or self.seat_failed):
            raise ValueError("중단 또는 관측 중인 회차는 완료 결과로 변환할 수 없습니다.")
        return TrialResult(
            print_contact=False,
            dropped=False,
            seated=self.seated,
            neighboring_bottle_contact=False,
            elapsed_s=elapsed_s,
        )
