"""관절 표본이 들어올 때마다 7축 연속 정지와 최신 관측 유효성을 추적한다."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .arm_kinematics import ARM_JOINTS

GRIPPER_JOINT: str = 'gripper_controller'
ALL_JOINTS: tuple[str, ...] = (*ARM_JOINTS, GRIPPER_JOINT)

# 6-5-3-D·E 및 6-5-4 설계에서 확정한 관측·정지 판정 상수다.
STOP_SPEED_RAD_S: float = 0.01  # 7축 모두 이 속도 이하일 때 정지로 본다(rad/s).
STILL_DURATION_S: float = 0.2  # 정지가 연속 유지돼야 하는 최소 시간(s).
MAX_SAMPLE_GAP_S: float = 0.012  # 250 Hz 세 주기(12 ms)를 넘는 공백은 연속 관측으로 인정하지 않는다.
MAX_SAMPLE_AGE_S: float = 0.020  # 250 Hz 다섯 주기(20 ms)보다 오래된 표본은 만료로 본다.
MAX_CLOCK_SKEW_S: float = 0.012  # /joint_states가 /clock보다 최대 3주기(12 ms) 먼저 도착하는 지터 허용치.
OPEN_GRIPPER_RAD: float = 0.15  # S1 그리퍼 열림 목표 각도(rad).
GRIPPER_TOLERANCE_RAD: float = 0.001  # S1 그리퍼 열림 허용 오차(rad).
START_ANGLE_TOLERANCE_RAD: float = 0.001  # 실행 전송 직전 시작 관절각 허용 차이(rad).
TIME_ROUNDOFF_S: float = 1e-9  # 초 단위 부동소수점 뺄셈 반올림 오차 허용치(1 ns).


@dataclass(frozen=True)
class JointSnapshot:
    """특정 시뮬레이션 시각의 팔 6축·그리퍼 각도(rad)와 7축 최대 속력(rad/s)."""

    stamp_s: float
    arm_rad: tuple[float, ...]
    gripper_rad: float
    max_speed_rad_s: float


def extract_seven_joints(
    names: list[str] | tuple[str, ...],
    positions: list[float] | tuple[float, ...],
    velocities: list[float] | tuple[float, ...],
) -> tuple[tuple[float, ...], float, float] | None:
    """관절 상태 메시지에서 팔 6축과 그리퍼 1축의 각도 및 최대 속력을 추출한다.

    Args:
        names: 관절 이름 목록. 예: `JointState.name`.
        positions: 관절 각도(rad) 목록. 예: `JointState.position`.
        velocities: 관절 각속도(rad/s) 목록. 예: `JointState.velocity`.

    Returns:
        `(팔 6축 각도, 그리퍼 각도, 7축 최대 속력)`. 필요한 관절이 빠졌거나
        길이가 맞지 않거나 유한하지 않은 값이 있으면 `None`을 돌려준다.
        예: 모두 정지해 있으면 세 번째 값은 `0.0`이다.
    """
    if len(names) != len(positions) or len(names) != len(velocities):
        return None
    pos_map = dict(zip(names, positions, strict=True))
    vel_map = dict(zip(names, velocities, strict=True))
    if not all(name in pos_map for name in ALL_JOINTS):
        return None
    ordered_pos = tuple(float(pos_map[name]) for name in ALL_JOINTS)
    ordered_vel = tuple(float(vel_map[name]) for name in ALL_JOINTS)
    if not all(map(math.isfinite, (*ordered_pos, *ordered_vel))):
        return None
    max_speed = max(abs(speed) for speed in ordered_vel)
    return ordered_pos[:6], ordered_pos[6], max_speed


class StopTracker:
    """250 Hz 관절 표본마다 속도와 표본 간격을 검사해 7축 0.2초 연속 정지를 판정한다.

    20 ms 주기 함수에서 마지막 표본만 읽으면 그 사이의 짧은 움직임이나 표본 공백을
    놓칠 수 있으므로, 관절 구독 콜백에서 매 표본마다 `update()`를 호출한다.
    """

    def __init__(self) -> None:
        """최신 표본과 연속 정지 구간 추적 상태를 초기화한다."""
        self.latest: JointSnapshot | None = None
        self.after_s: float | None = None
        self.window_start_s: float | None = None
        self.previous_s: float | None = None
        self.still_confirmed: bool = False
        self.still_duration_s: float = 0.0

    def reset_window(self) -> None:
        """최신 관절 표본은 유지한 채 연속 정지 구간 감시만 끈다."""
        self.after_s = None
        self.window_start_s = None
        self.previous_s = None
        self.still_confirmed = False
        self.still_duration_s = 0.0

    def start_window(self, after_s: float) -> None:
        """지정한 시뮬레이션 시각 이후 새로 들어오는 표본만으로 0.2초 정지를 세기 시작한다.

        Args:
            after_s: 액션 종료가 확인된 시뮬레이션 시각(초). 예: `1.500`.

        Raises:
            ValueError: 시각이 유한하지 않거나 음수인 경우.
        """
        if not math.isfinite(after_s) or after_s < 0.0:
            raise ValueError(f'invalid stop window start time: {after_s}')
        self.after_s = after_s
        self.window_start_s = None
        self.previous_s = after_s
        self.still_confirmed = False
        self.still_duration_s = 0.0

    def update(self, stamp_s: float, arm_rad: tuple[float, ...],
               gripper_rad: float, max_speed_rad_s: float) -> None:
        """새로 도착한 7축 관절 표본 하나를 반영해 최신 상태와 정지 연속 시간을 갱신한다.

        Args:
            stamp_s: 표본의 시뮬레이션 시각(초). 예: `1.504`.
            arm_rad: 팔 6축 각도(rad). 예: `(1.366, -0.326, 1.802, 1.626, -1.776, -3.102)`.
            gripper_rad: 그리퍼 각도(rad). 예: `0.15`.
            max_speed_rad_s: 7축 각속도 절댓값의 최댓값(rad/s). 예: `0.0002`.
        """
        if (not math.isfinite(stamp_s) or stamp_s < 0.0
                or len(arm_rad) != len(ARM_JOINTS)
                or not all(map(math.isfinite, (*arm_rad, gripper_rad, max_speed_rad_s)))):
            return
        if self.latest is not None and stamp_s < self.latest.stamp_s:
            return
        self.latest = JointSnapshot(stamp_s, arm_rad, gripper_rad, max_speed_rad_s)

        if self.after_s is None or stamp_s <= self.after_s:
            return
        # 한 축이라도 속도 기준을 넘으면 연속 정지 판정을 처음부터 다시 시작한다.
        if max_speed_rad_s > STOP_SPEED_RAD_S:
            self.window_start_s = None
            self.still_confirmed = False
            self.still_duration_s = 0.0
            self.previous_s = stamp_s
            return
        gap_s = stamp_s - self.previous_s if self.previous_s is not None else 0.0
        if self.window_start_s is None or not 0.0 < gap_s <= MAX_SAMPLE_GAP_S + TIME_ROUNDOFF_S:
            self.window_start_s = stamp_s
            self.still_duration_s = 0.0
            self.still_confirmed = False
        else:
            self.still_duration_s = stamp_s - self.window_start_s
            if self.still_duration_s + TIME_ROUNDOFF_S >= STILL_DURATION_S:
                self.still_confirmed = True
        self.previous_s = stamp_s

    def fresh_snapshot(self, now_s: float) -> JointSnapshot | None:
        """현재 시각 기준으로 나이 제한(20 ms) 안에 있는 최신 표본만 돌려준다.

        Args:
            now_s: 현재 시뮬레이션 시각(초). 예: `1.708`.

        Returns:
            유효한 최신 `JointSnapshot`. 표본이 없거나 만료·역행이면 `None`이다.
            예: `1.704`초 표본을 `1.708`초에 읽으면 나이가 4 ms이므로 반환한다.
        """
        if self.latest is None or not math.isfinite(now_s):
            return None
        age_s = now_s - self.latest.stamp_s
        if not -MAX_CLOCK_SKEW_S - TIME_ROUNDOFF_S <= age_s <= MAX_SAMPLE_AGE_S + TIME_ROUNDOFF_S:
            return None
        return self.latest
