"""한 회차의 시험 측 물리 관측으로 해제와 안착을 판정한다."""

import logging
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite, sqrt
from typing import Literal

from src.judge import TrialResult

logger = logging.getLogger(__name__)
MAX_DROP_M = 0.005
Bounds = tuple[float, float, float, float]


def projected_bottom_xy_bounds(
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

    def __init__(
        self, *, target_bounds: Bounds, floor_z: float, support_timeout_s: float,
        episode_id: int | str | None = None,
    ):
        """안착 경계와 지지 대기 제한을 설정하고 회차 관측 상태를 초기화한다."""
        if not isfinite(support_timeout_s) or support_timeout_s < 0:
            raise ValueError("첫 지지 대기 제한은 0 이상의 유한한 초 단위 값이어야 합니다.")
        self.episode_id = episode_id
        self.target_bounds = target_bounds
        self.floor_z = floor_z
        self.support_timeout_s = support_timeout_s
        self.history: list[StepRecord] = []
        self._state_since_s = 0.0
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

        # 병 밑면 전체가 목표 칸 안에 있는지 확인하고, 칸 바닥과의 수직 간격(m)을 구한다.
        left, right, lower, upper = self.target_bounds
        x0, x1, y0, y1 = sample.bottom_bounds
        inside = left <= x0 <= x1 <= right and lower <= y0 <= y1 <= upper
        gap = sample.bottle_bottom_z - self.floor_z

        if not self.history:
            self._state_since_s = sample.time_s
        elif self.history[-1].sample.state != sample.state:
            logger.info(
                "event=state_transition episode=%s from=%s to=%s sim_time_s=%.6f observed_s=%.6f",
                self.episode_id, self.history[-1].sample.state, sample.state, sample.time_s,
                sample.time_s - self._state_since_s,
            )
            self._state_since_s = sample.time_s

        # R 번호는 docs/requirements.md의 '요구사항 표'에 정의되어 있다.
        # R-06은 박스 벽에 한 번이라도 닿았는지 진단용으로만 기록한다.
        if sample.box_wall_contact and not self.box_wall_contact:
            self.box_wall_contact = True
            logger.info(
                "event=box_wall_contact episode=%s state=%s sim_time_s=%.6f",
                self.episode_id, sample.state, sample.time_s,
            )
        # R-01은 로봇팔이나 그리퍼가 대상 병 몸통(인쇄면)에 닿으면 위반이다.
        if sample.print_contact:
            self.violations.add("R-01")
        # R-04는 로봇팔·그리퍼 또는 대상 병이 이미 적재된 세 병 중 하나라도 건드리면 위반이다.
        if sample.neighboring_bottle_contact:
            self.violations.add("R-04")

        if self.release is None and sample.gripper_support:
            # 그리퍼로 병을 들어 올린 뒤에는 병이 다시 바닥에 닿아도 _lifted를 True로 유지한다.
            self._lifted |= sample.floor_support == "NONE"
            # R-02에서 공중 해제를 허용하려면 그리퍼 지지가 사라지기 전에 개방 명령이 적용돼야 한다.
            # S7(그리퍼 열기)에서 첫 명령 시각만 기록하고, S7을 벗어나면 지운다.
            if sample.state != "S7":
                self._open_s = None
            elif self._lifted and sample.open_applied and self._open_s is None:
                self._open_s = sample.time_s
        elif self._lifted:
            # 들어 올린 뒤 그리퍼 지지가 처음 사라진 순간이 실제 해제 시점이다.
            # 이때부터 금지 낙하(R-02)와 목표 칸에서의 연속 1초 안착(R-03)을 확인한다.
            self._observe_placement(sample, gap, inside)

        # 같은 스텝의 접촉과 낙하 위반을 모두 확인한 뒤 관측 기록을 남기고 중단 여부를 반환한다.
        self.history.append(
            StepRecord(
                sample, gap, inside, self._open_s,
                self.release.time_s if self.release else None, self.drop_m,
            )
        )
        if self.stopped:
            logger.error(
                "event=violation episode=%s state=%s sim_time_s=%.6f violations=%s "
                "gap_m=%.6f drop_m=%.6f box_wall_contact=%s",
                self.episode_id, sample.state, sample.time_s, ",".join(sorted(self.violations)),
                gap, self.drop_m, self.box_wall_contact,
            )
        return self.stopped

    def _observe_placement(self, sample: TrialSample, gap: float, inside: bool) -> None:
        """해제 후 하강량, 목표 칸 지지 및 1초 안착 유지 조건을 갱신한다."""
        # 판정 기준은 docs/requirements.md의 '해제와 안착의 판정 시점'을 따른다.
        # 다른 바닥(OTHER)이 병을 받쳐도 낙하는 끝난다. 목표 칸 안착 여부는 아래에서 따로 확인한다.
        supported = sample.floor_support != "NONE"
        if self.release is None:
            # 그리퍼 지지가 사라진 순간의 조건을 한 번만 저장하고 해제 유형을 분류한다.
            self.release = ReleaseSample(
                sample.time_s, sample.state, self._open_s, gap, inside, supported
            )
            self.kind = classify_release(self.release)
            logger.info(
                "event=release episode=%s state=%s sim_time_s=%.6f kind=%s "
                "gap_m=%.6f inside=%s open_s=%s floor_support=%s",
                self.episode_id, sample.state, sample.time_s, self.kind,
                gap, inside, self._open_s, sample.floor_support,
            )

        if self.first_support_s is None:
            # 해제 위치에서 가장 많이 내려간 거리를 첫 바닥 지지 스텝까지 기록한다.
            # 도중에 병이 다시 올라가도 이전에 관측한 최대 하강량은 유지한다.
            self.drop_m = max(self.drop_m, self.release.gap_m - gap)
            if supported:
                self.first_support_s = sample.time_s

            # R-02(금지 낙하)는 해제 순간의 간격과 실제 하강량을 각각 검사한다.
            # 처음에 허용한 해제도 실제로 5 mm를 넘게 떨어지면 금지 낙하로 바꾼다.
            if self.drop_m > MAX_DROP_M:
                self.kind = ReleaseKind.PROHIBITED
            if self.kind == ReleaseKind.PROHIBITED:
                self.violations.add("R-02")
                return

            # R-03(목표 칸 안착)은 해제 후 제한시간 안에 첫 바닥 지지를 받아야 한다.
            # 시간 초과로 안착에 실패해도 첫 지지까지는 매 스텝 낙하량을 계속 확인한다.
            if not self.seat_failed and sample.time_s > self.release.time_s + self.support_timeout_s:
                self.seat_failed = True
                logger.warning(
                    "event=seat_failed episode=%s state=%s sim_time_s=%.6f "
                    "reason=support_timeout limit_s=%s",
                    self.episode_id, sample.state, sample.time_s, self.support_timeout_s,
                )
            if self.first_support_s is None:
                return

        # 안착 결과가 확정되면 병이 다시 칸 안에 들어와도 타이머를 재시작하지 않는다.
        if self.seat_failed or self.seated:
            return
        # 해제 때 이미 바닥이 받치고 있었다면 첫 지지 시각은 해제 시각과 같다.
        # 첫 지지부터 1초 동안 목표 칸 바닥이 병을 받치고 밑면 전체가 칸 안에 있어야 한다.
        if sample.floor_support != "TARGET" or not inside:
            self.seat_failed = True
            logger.warning(
                "event=seat_failed episode=%s state=%s sim_time_s=%.6f "
                "floor_support=%s inside=%s",
                self.episode_id, sample.state, sample.time_s, sample.floor_support, inside,
            )
        elif sample.time_s >= self.first_support_s + 1.0:
            self.seated = True
            logger.info(
                "event=seated episode=%s state=%s sim_time_s=%.6f drop_m=%.6f",
                self.episode_id, sample.state, sample.time_s, self.drop_m,
            )

    def to_trial_result(self, *, elapsed_s: float) -> TrialResult:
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
