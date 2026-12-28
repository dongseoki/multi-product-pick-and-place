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
    """병 밑면 원판을 박스 XY축에 투영한 경계 사각형을 계산한다.

    Args:
        center_xy: 박스 좌표계에서 밑면 중심 (x, y)(m).
        axis: 박스 좌표계의 병 중심축 단위 벡터 (x, y, z). (0, 0, 1)이면
            병이 똑바로 선 상태다.
        radius_m: 밑면 원판 반지름(m).

    Returns:
        (x_min, x_max, y_min, y_max) 형식의 축 정렬 경계(m). 중심 (0, 0),
        수직축 (0, 0, 1), 반지름 0.03 m이면 (-0.03, 0.03, -0.03, 0.03)이다.

    함수 상세 설명:
        각 XY 반경은 radius_m * sqrt(1 - axis_component**2)로 계산한다.
        호출자는 axis가 정규화된 단위 벡터인지 보장해야 한다.
    """
    x, y = center_xy
    dx, dy = (radius_m * sqrt(1 - a * a) for a in axis[:2])
    return x - dx, x + dx, y - dy, y + dy


@dataclass(frozen=True, kw_only=True)
class TrialSample:
    """한 물리 스텝에서 해제 판정기가 사용하는 관측값 묶음.

    Attributes:
        time_s: 시뮬레이션 시각(초). 한 회차에서 유한하고 증가해야 한다.
        state: 당시 공정 상태 이름. 공중 개방 허용은 S7 상태에만 적용된다.
        gripper_support: 그 시각에 그리퍼가 병을 지지하는지 여부.
        bottle_bottom_z: 병 밑면의 월드 Z 좌표(m).
        bottom_bounds: 목표 칸 좌표계 밑면 경계 (xmin, xmax, ymin, ymax)(m).
        floor_support: 지지면. TARGET은 목표 칸, OTHER는 다른 면, NONE은 지지 없음.
        open_applied: 정상 개방 명령이 적용된 스텝인지 여부. 요청 시각이 아니라
            적용 시각을 기록한다.
        print_contact: 대상 병 인쇄면 접촉 여부.
        neighboring_bottle_contact: 이미 배치된 다른 병과 접촉했는지 여부.
        box_wall_contact: 박스 벽 접촉 여부. 진단용으로 누적한다.
    """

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
    """그리퍼 지지가 처음 사라진 스텝의 해제 조건 스냅샷.

    Attributes:
        time_s: 최초 지지 소실 시뮬레이션 시각(초).
        state: 해제 시점의 공정 상태.
        open_s: S7 개방 명령 적용 시각(초), 기록이 없으면 None.
        gap_m: 해제 순간 밑면과 목표 칸 바닥 사이 수직 간격(m).
        inside: 밑면 전체가 목표 칸 경계 안에 있었는지 여부.
        supported: 해제 순간 어떤 바닥이든 병을 받쳤는지 여부.
    """

    time_s: float
    state: str
    open_s: float | None
    gap_m: float
    inside: bool
    supported: bool


@dataclass(frozen=True)
class StepRecord:
    """원본 관측과 해당 스텝까지 계산된 해제 판정값을 보존한다.

    Attributes:
        sample: 해당 물리 스텝의 원본 TrialSample.
        gap_m: 목표 바닥과 병 밑면 사이 간격(m).
        inside: 밑면 전체가 목표 칸 안에 있는지 여부.
        open_s: 기록한 S7 개방 적용 시각(초), 없으면 None.
        release_s: 최초 지지 소실 시각(초), 아직 없으면 None.
        drop_m: 해제 뒤 이 스텝까지 관측한 최대 하강량(m).
    """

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
    """해제 순간 관측을 직접·허용·금지 해제로 분류한다.

    Args:
        sample: 최초 그리퍼 지지 소실 시점에 저장한 해제 조건.

    Returns:
        DIRECT는 이미 바닥 지지가 있는 해제, ALLOWED는 적격 S7 명령 뒤 목표
        안에서 0~5 mm 간격으로 발생한 해제, 나머지는 PROHIBITED다. gap_m이
        0.005 m인 순간 조건은 허용 경계다.

    함수 상세 설명:
        공중 해제가 순간 조건을 통과해도 이후 실제 최대 하강량이 5 mm를 넘으면
        ReleaseMonitor가 금지 해제로 바꾼다. 이 함수만으로 최종 낙하 판정은 끝나지 않는다.
    """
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
    """한 회차의 매 물리 스텝을 받아 해제·낙하·안착 조건을 추적한다.

    회차마다 새 인스턴스를 만들고 접근부터 복귀까지 시간순으로 observe를
    호출한다. 금지 위반이 기록되면 stopped가 참이 된다.

    Attributes:
        history: 수락한 스텝의 원본 관측과 누적 판정값.
        violations: 요구사항 위반 ID 집합(예: R-01).
        box_wall_contact: 박스 벽 접촉이 한 번이라도 있었는지 여부.
        release: 최초 그리퍼 지지 소실 스냅샷. 해제 전에는 None.
        kind: 현재 해제 분류. 해제 전에는 None이며 후속 낙하 초과로 바뀔 수 있다.
        drop_m: 해제 시점부터 관측한 최대 하강량(m).
        first_support_s: 최초 바닥 지지 시각(초), 아직 없으면 None.
        seat_failed: 안착 조건 실패 여부.
        seated: 목표 칸에서 1초 안착 조건을 완료했는지 여부.

    Example:
        ReleaseMonitor(target_bounds=(0, 0.1, 0, 0.1), floor_z=0.0,
        support_timeout_s=0.5, episode_id=7)처럼 회차별 판정기를 만들고
        매 스텝 monitor.observe(sample)을 호출한다.
    """

    def __init__(
        self, *, target_bounds: Bounds, floor_z: float, support_timeout_s: float,
        episode_id: int | str | None = None,
    ):
        """안착 경계와 첫 지지 제한 시간을 설정해 회차 상태를 초기화한다.

        Args:
            target_bounds: 목표 칸의 (xmin, xmax, ymin, ymax) 경계(m).
            floor_z: 목표 칸 바닥의 월드 Z 좌표(m).
            support_timeout_s: 해제 뒤 첫 바닥 지지를 기다릴 최대 시간(초).
                0이면 해제 시각보다 뒤인 첫 샘플부터 시간 초과 조건을 적용한다.
            episode_id: 로그에 기록할 회차 식별자. 정수, 문자열 또는 None.

        Raises:
            ValueError: support_timeout_s가 음수이거나 유한한 수가 아닌 경우.

        함수 상세 설명:
            인스턴스는 한 회차의 상태를 누적한다. 예를 들어 0.5초 제한은
            해제 뒤 첫 바닥 지지가 0.5초를 초과해 나타나면 안착 실패로 기록한다.
        """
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
        """금지 사건이 하나 이상 기록됐는지 반환한다.

        Returns:
            violations가 비어 있지 않으면 True. R-01이 기록된 뒤에는 이후
            observe 호출도 중단 상태를 반환한다.
        """
        return bool(self.violations)

    def observe(self, sample: TrialSample) -> bool:
        """한 물리 스텝을 이력에 추가하고 회차 중단 여부를 반환한다.

        Args:
            sample: 현재 스텝의 물리·공정 관측값. 시각은 유한해야 하며 직전
                수락 샘플보다 커야 한다.

        Returns:
            금지 위반이 있으면 True, 없으면 False. 인쇄면 접촉과 이웃 병 접촉이
            동시에 나면 R-01과 R-04를 모두 기록한 뒤 True를 반환한다.

        Raises:
            ValueError: 회차가 아직 중단되지 않았는데 시각이 유한하지 않거나
                이전 시각 이하인 경우.

        함수 상세 설명:
            밑면 전체가 target_bounds 안인지와 바닥 간격을 계산하고 상태 변경,
            접촉, 개방 명령 적용, 최초 지지 소실을 갱신한다. 위반 검사를 마친 뒤
            StepRecord를 남긴다. 이미 중단된 뒤에는 새 샘플을 기록하지 않고 True를
            바로 반환한다.
        """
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
        """해제 뒤 최대 하강, 첫 지지 제한과 목표 칸 안착을 갱신한다.

        Args:
            sample: 그리퍼 지지가 사라진 뒤 현재 스텝의 관측.
            gap: 현재 병 밑면과 목표 칸 바닥 간격(m).
            inside: 현재 밑면 전체가 목표 칸 경계 안인지 여부.

        함수 상세 설명:
            첫 호출에서 해제 스냅샷과 유형을 고정한다. 첫 바닥 지지 전까지 최대
            하강량을 누적하고 5 mm 초과 시 R-02를 기록한다. support_timeout_s를
            넘으면 첫 지지 대기 실패를 기록하지만 지지가 생길 때까지 낙하량을
            계속 확인한다. 목표 바닥 지지부터 밑면이 칸 안에 연속 1초 머물러야
            seated가 참이 된다.
        """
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
        """완료된 회차를 기존 판정 집계용 TrialResult로 변환한다.

        Args:
            elapsed_s: 회차 경과 시간(초). 호출자가 측정한 값을 결과에 넣는다.

        Returns:
            seated 결과와 경과 시간을 담은 TrialResult. 기존 결과에 중복 기록하지
            않도록 접촉·낙하 플래그는 False로 설정한다.

        Raises:
            ValueError: 회차가 금지 사건으로 중단됐거나, 안착 성공·실패가 아직
                확정되지 않은 경우.

        함수 상세 설명:
            성공과 실패 모두 안착 판정이 종결된 뒤 변환할 수 있다. seated가
            참이면 결과의 seated도 참이고, seat_failed가 참이면 거짓이다.
        """
        if self.stopped or not (self.seated or self.seat_failed):
            raise ValueError("중단 또는 관측 중인 회차는 완료 결과로 변환할 수 없습니다.")
        return TrialResult(
            print_contact=False,
            dropped=False,
            seated=self.seated,
            neighboring_bottle_contact=False,
            elapsed_s=elapsed_s,
        )
