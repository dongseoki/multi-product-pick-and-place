"""한 회차의 시험 측 물리 관측으로 해제와 안착을 판정한다."""

import logging
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite, sqrt
from typing import Literal

from src.judge import TrialResult

logger: logging.Logger = logging.getLogger(__name__)
# 병을 놓은 뒤 떨어져도 되는 가장 큰 높이(m). docs/requirements.md의 R-02 기준이다.
MAX_DROP_M: float = 0.005
# 병이 칸 안에 서 있어야 하는 시간(초). docs/requirements.md의 R-03 기준이다.
SEAT_DURATION_S: float = 1.0
# 그리퍼를 열어 병을 놓는 작업 단계
RELEASE_STATE: str = "S7"
# (x 최솟값, x 최댓값, y 최솟값, y 최댓값). 단위는 m다.
Bounds = tuple[float, float, float, float]


def projected_bottom_xy_bounds(
    center_xy: tuple[float, float], axis: tuple[float, float, float], radius_m: float
) -> Bounds:
    """기울어질 수 있는 병의 둥근 바닥이 위에서 봤을 때 차지하는 사각 범위를 구한다.

    Args:
        center_xy: 박스를 기준으로 잰 병 바닥 가운데의 `(x, y)` 위치(m). 예: `(0.035, 0.035)`.
        axis: 병이 서 있는 방향을 나타내는 길이 1의 `(x, y, z)`.
            예: `(0, 0, 1)`은 병이 똑바로 선 상태다.
        radius_m: 병 바닥의 반지름(m). 예: `0.025`는 2.5 cm다.

    Returns:
        `(x 최솟값, x 최댓값, y 최솟값, y 최댓값)`(m).
        예: 위의 예시 값을 넣으면 약 `(0.01, 0.06, 0.01, 0.06)`이다.

    Raises:
        ValueError: `axis`의 x나 y가 1보다 크거나 -1보다 작아 길이 1의 방향이 아닌 경우.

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
    """병을 놓은 방식. 바닥에 세운 뒤 놓기, 허용되는 공중 놓기, 금지되는 놓기로 나눈다."""

    DIRECT = "direct"
    ALLOWED = "allowed"
    PROHIBITED = "prohibited"


def classify_release(sample: ReleaseSample) -> ReleaseKind:
    """병을 놓은 순간의 상황을 보고 어떤 방식으로 놓았는지 분류한다.

    Args:
        sample: 그리퍼가 병을 놓은 순간의 기록.
            예: `ReleaseSample(2.0, "S7", 1.9, 0.002, True, False)`는 그리퍼를 연 지
            0.1초 뒤, 칸 안에서 2 mm 떠 있을 때 놓은 경우다.

    Returns:
        바닥에 닿은 채 놓았으면 `DIRECT`, 정해진 조건에 맞게 5 mm 이하 높이에서 놓았으면
        `ALLOWED`, 그 밖에는 `PROHIBITED`. 예: 위의 예시는 `ReleaseKind.ALLOWED`다.

    함수 상세 설명:
        공중 해제가 순간 조건을 통과해도 이후 실제 최대 하강량이 5 mm를 넘으면
        ReleaseMonitor가 금지 해제로 바꾼다. 이 함수만으로 최종 낙하 판정은 끝나지 않는다.
    """
    if sample.supported:
        return ReleaseKind.DIRECT
    if (
        sample.state == RELEASE_STATE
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
    ) -> None:
        """한 회차의 병 놓기를 판정할 준비를 한다.

        Args:
            target_bounds: 병을 놓을 칸의 `(x 최솟값, x 최댓값, y 최솟값, y 최댓값)`(m).
                예: `(0, 0.07, 0, 0.07)`은 한 변이 7 cm인 칸이다.
            floor_z: 칸 바닥의 높이(m). 예: `0.0`.
            support_timeout_s: 병을 놓은 뒤 바닥에 닿을 때까지 기다릴 가장 긴 시간(초). 예: `0.5`.
            episode_id: 로그에 적을 회차 번호나 이름. 필요 없으면 `None`. 예: `7`.

        Raises:
            ValueError: 기다릴 시간이 음수이거나 무한대처럼 셀 수 없는 값인 경우.

        함수 상세 설명:
            인스턴스는 한 회차의 상태를 누적한다. 예를 들어 0.5초 제한은
            해제 뒤 첫 바닥 지지가 0.5초를 초과해 나타나면 안착 실패로 기록한다.
        """
        if not isfinite(support_timeout_s) or support_timeout_s < 0:
            raise ValueError("첫 지지 대기 제한은 0 이상의 유한한 초 단위 값이어야 합니다.")
        self.episode_id: int | str | None = episode_id
        self.target_bounds: Bounds = target_bounds
        self.floor_z: float = floor_z
        self.support_timeout_s: float = support_timeout_s
        self.history: list[StepRecord] = []
        self._state_since_s: float = 0.0
        self.violations: set[str] = set()
        self.box_wall_contact: bool = False
        self.release: ReleaseSample | None = None
        self.kind: ReleaseKind | None = None
        self.drop_m: float = 0.0
        self.first_support_s: float | None = None
        self.seat_failed: bool = False
        self.seated: bool = False
        self._lifted: bool = False
        self._open_s: float | None = None

    @property
    def stopped(self) -> bool:
        """금지된 일이 생겨 회차를 멈춰야 하는지 알려 준다.

        Returns:
            위반이 하나라도 적혀 있으면 `True`, 없으면 `False`.
            예: `violations`가 `{"R-01"}`이면 `True`다.
        """
        return bool(self.violations)

    def observe(self, sample: TrialSample) -> bool:
        """지금 순간의 관측값 하나를 받아 기록하고, 회차를 멈춰야 하는지 알려 준다.

        Args:
            sample: 지금 순간의 관측값. 시각은 바로 전 관측값보다 늦어야 한다.
                예: `TrialSample(time_s=1.0, state="S6", gripper_support=True,
                bottle_bottom_z=0.002, bottom_bounds=(0.01, 0.06, 0.01, 0.06))`.

        Returns:
            금지된 일이 생겼으면 `True`, 아니면 `False`. 예: 위의 예시만 넣으면 `False`다.

        Raises:
            ValueError: 시각이 셀 수 없는 값이거나 바로 전 관측값보다 늦지 않은 경우.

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
        x_min, x_max, y_min, y_max = sample.bottom_bounds
        inside = left <= x_min <= x_max <= right and lower <= y_min <= y_max <= upper
        gap_m = sample.bottle_bottom_z - self.floor_z

        # 공정 상태와 접촉을 먼저 기록한다.
        self._track_state_change(sample)
        self._record_contacts(sample)

        # 놓기 전에는 들어 올림과 개방 명령을, 놓은 뒤에는 낙하와 안착을 확인한다.
        if self.release is None and sample.gripper_support:
            self._track_lift_and_opening(sample)
        elif self._lifted:
            self._observe_placement(sample, gap_m, inside)

        # 같은 스텝의 접촉과 낙하 위반을 모두 확인한 뒤 관측 기록을 남기고 중단 여부를 반환한다.
        self.history.append(
            StepRecord(
                sample, gap_m, inside, self._open_s,
                self.release.time_s if self.release else None, self.drop_m,
            )
        )
        if self.stopped:
            logger.error(
                "event=violation episode=%s state=%s sim_time_s=%.6f violations=%s "
                "gap_m=%.6f drop_m=%.6f box_wall_contact=%s",
                self.episode_id, sample.state, sample.time_s, ",".join(sorted(self.violations)),
                gap_m, self.drop_m, self.box_wall_contact,
            )
        return self.stopped

    def _track_state_change(self, sample: TrialSample) -> None:
        """작업 단계가 바뀌었으면 이전 단계에 머문 시간을 로그에 남긴다.

        Args:
            sample: 지금 순간의 관측값. 예: `state`가 `"S6"`에서 `"S7"`로 바뀐 첫 관측값.
        """
        if not self.history:
            self._state_since_s = sample.time_s
            return
        previous_state = self.history[-1].sample.state
        if previous_state == sample.state:
            return
        logger.info(
            "event=state_transition episode=%s from=%s to=%s sim_time_s=%.6f observed_s=%.6f",
            self.episode_id, previous_state, sample.state, sample.time_s,
            sample.time_s - self._state_since_s,
        )
        self._state_since_s = sample.time_s

    def _record_contacts(self, sample: TrialSample) -> None:
        """닿으면 안 되는 곳에 닿았는지 확인해 위반 번호를 적는다.

        R 번호는 docs/requirements.md의 '요구사항 표'에 정의되어 있다.

        Args:
            sample: 지금 순간의 관측값. 예: `print_contact`가 `True`이면 `"R-01"`이 적힌다.
        """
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

    def _track_lift_and_opening(self, sample: TrialSample) -> None:
        """그리퍼가 병을 잡고 있는 동안 병을 들어 올렸는지, 언제 열기 시작했는지 기억한다.

        Args:
            sample: 그리퍼가 병을 받치고 있는 순간의 관측값.
                예: `floor_support`가 `"NONE"`이면 병이 공중에 떠 있다.
        """
        # 그리퍼로 병을 들어 올린 뒤에는 병이 다시 바닥에 닿아도 _lifted를 True로 유지한다.
        self._lifted |= sample.floor_support == "NONE"
        # R-02에서 공중 해제를 허용하려면 그리퍼 지지가 사라지기 전에 개방 명령이 적용돼야 한다.
        # S7(그리퍼 열기)에서 첫 명령 시각만 기록하고, S7을 벗어나면 지운다.
        if sample.state != RELEASE_STATE:
            self._open_s = None
        elif self._lifted and sample.open_applied and self._open_s is None:
            self._open_s = sample.time_s

    def _observe_placement(self, sample: TrialSample, gap_m: float, inside: bool) -> None:
        """그리퍼가 병을 놓은 뒤 떨어진 높이와 칸에 안정적으로 섰는지를 확인한다.

        Args:
            sample: 병을 들어 올렸다가 놓은 뒤의 관측값.
                예: `gripper_support`가 `False`로 바뀐 첫 관측값.
            gap_m: 병 바닥과 칸 바닥 사이의 높이(m). 예: `0.002`는 2 mm 떠 있다는 뜻이다.
            inside: 병 바닥 전체가 칸 안에 있으면 `True`. 예: 가장자리가 벽을 넘으면 `False`다.

        함수 상세 설명:
            첫 호출에서 해제 스냅샷과 유형을 고정한다. 첫 바닥 지지 전까지 최대
            하강량을 누적하고 5 mm 초과 시 R-02를 기록한다. support_timeout_s를
            넘으면 첫 지지 대기 실패를 기록하지만 지지가 생길 때까지 낙하량을
            계속 확인한다. 목표 바닥 지지부터 밑면이 칸 안에 연속 1초 머물러야
            seated가 참이 된다.
        """
        # 판정 기준은 docs/requirements.md의 '해제와 안착의 판정 시점'을 따른다.
        if self.release is None:
            self._record_release(sample, gap_m, inside)
        if self.first_support_s is None:
            self._track_drop(sample, gap_m)
            if self.kind == ReleaseKind.PROHIBITED or self.first_support_s is None:
                return
        self._track_seating(sample, inside)

    def _record_release(self, sample: TrialSample, gap_m: float, inside: bool) -> None:
        """그리퍼가 병을 놓은 순간의 상황을 저장하고 허용되는 놓기인지 분류한다.

        Args:
            sample: 병을 놓은 순간의 관측값. 예: `gripper_support`가 `False`로 바뀐 첫 관측값.
            gap_m: 놓은 순간 병 바닥과 칸 바닥 사이의 높이(m). 예: `0.002`.
            inside: 놓은 순간 병 바닥 전체가 칸 안에 있었으면 `True`. 예: `True`.
        """
        self.release = ReleaseSample(
            sample.time_s, sample.state, self._open_s, gap_m, inside,
            supported=sample.floor_support != "NONE",
        )
        self.kind = classify_release(self.release)
        logger.info(
            "event=release episode=%s state=%s sim_time_s=%.6f kind=%s "
            "gap_m=%.6f inside=%s open_s=%s floor_support=%s",
            self.episode_id, sample.state, sample.time_s, self.kind,
            gap_m, inside, self._open_s, sample.floor_support,
        )

    def _track_drop(self, sample: TrialSample, gap_m: float) -> None:
        """병이 처음 바닥에 닿을 때까지 얼마나 떨어졌는지와 걸린 시간을 확인한다.

        Args:
            sample: 아직 바닥에 닿은 적이 없는 병의 관측값.
                예: `floor_support`가 `"TARGET"`이면 지금 칸 바닥에 닿았다.
            gap_m: 지금 병 바닥과 칸 바닥 사이의 높이(m). 예: 놓을 때 `0.003`이었고 지금
                `0.001`이면 2 mm 떨어진 것이다.
        """
        # 해제 위치에서 가장 많이 내려간 거리를 첫 바닥 지지 스텝까지 기록한다.
        # 도중에 병이 다시 올라가도 이전에 관측한 최대 하강량은 유지한다.
        self.drop_m = max(self.drop_m, self.release.gap_m - gap_m)
        # 다른 바닥(OTHER)이 병을 받쳐도 낙하는 끝난다. 목표 칸 안착 여부는 따로 확인한다.
        if sample.floor_support != "NONE":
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

    def _track_seating(self, sample: TrialSample, inside: bool) -> None:
        """병이 칸 안에 1초 동안 안정적으로 서 있는지 확인한다.

        Args:
            sample: 병이 바닥에 한 번 이상 닿은 뒤의 관측값.
                예: `floor_support`가 `"TARGET"`이면 목표 칸이 병을 받치고 있다.
            inside: 병 바닥 전체가 칸 안에 있으면 `True`. 예: 한순간이라도 `False`이면 실패다.
        """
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
        elif sample.time_s >= self.first_support_s + SEAT_DURATION_S:
            self.seated = True
            logger.info(
                "event=seated episode=%s state=%s sim_time_s=%.6f drop_m=%.6f",
                self.episode_id, sample.state, sample.time_s, self.drop_m,
            )

    def to_trial_result(self, *, elapsed_s: float) -> TrialResult:
        """판정이 끝난 회차를 전체 결과 집계에 쓰는 형식으로 바꾼다.

        Args:
            elapsed_s: 회차에 걸린 시간(초). 예: `4.5`.

        Returns:
            안착 성공 여부와 걸린 시간을 담은 `TrialResult`.
            예: 칸에 잘 세웠으면 `seated`가 `True`이고 `elapsed_s`는 `4.5`다.

        Raises:
            ValueError: 금지된 일이 생겨 멈췄거나 아직 안착 결과가 나오지 않은 경우.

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
