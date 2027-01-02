"""250 Hz 관절 표본별 7축 연속 정지 추적과 표본 공백·만료 판정을 검증한다."""

import pytest

from src.multi_ppp_application.multi_ppp_application.arm_kinematics import ARM_JOINTS
from src.multi_ppp_application.multi_ppp_application.stop_tracker import (
    ALL_JOINTS,
    OPEN_GRIPPER_RAD,
    StopTracker,
    extract_seven_joints,
)

STANDBY_RAD: tuple[float, ...] = (
    1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357,
)


def test_stop_tracker_confirms_continuous_still_window() -> None:
    """액션 종료 이후 4 ms 간격으로 7축 모두 0.01 rad/s 이하를 0.2초 유지하면 정지를 확정한다."""
    # Given: 1.000초 이후부터 연속 정지를 추적하는 StopTracker 준비
    tracker = StopTracker()
    tracker.start_window(1.000)

    # When: 1.004초부터 1.204초까지 4 ms 간격으로 7축 정지 표본 전달
    for step in range(1, 52):
        tracker.update(1.000 + step * 0.004, STANDBY_RAD, OPEN_GRIPPER_RAD, 0.002)

    # Then: 0.2초 이상 연속 정지가 확정되고 20 ms 이내 표본이 신선하게 반환됨
    assert tracker.still_confirmed
    assert tracker.still_duration_s >= 0.2 - 1e-9
    fresh = tracker.fresh_snapshot(1.220)
    assert fresh is not None and fresh.stamp_s == pytest.approx(1.204)
    assert tracker.fresh_snapshot(1.225) is None


@pytest.mark.parametrize('disturbance', ['brief_spike', 'sample_gap'])
def test_stop_tracker_restarts_on_brief_motion_or_gap(disturbance: str) -> None:
    """20 ms 주기 사이의 짧은 속도 이탈이나 12 ms 초과 표본 공백이 생기면 정지 창을 재시작한다."""
    # Given: 0.000초부터 연속 정지를 감시하는 StopTracker 준비
    tracker = StopTracker()
    tracker.start_window(0.0)

    # When: 0.196초에 짧은 움직임(0.011 rad/s) 또는 16 ms 표본 공백을 주입한 뒤 0.204초까지 진행
    for ms in range(4, 205, 4):
        if disturbance == 'sample_gap' and 184 <= ms <= 196:
            continue
        speed = 0.011 if (disturbance == 'brief_spike' and ms == 196) else 0.0
        tracker.update(ms * 1e-3, STANDBY_RAD, OPEN_GRIPPER_RAD, speed)

    # Then: 0.204초 시점에는 아직 0.2초 연속 정지가 확정되지 않아야 함
    assert not tracker.still_confirmed

    # When: 방해 이후 0.404초까지 추가 정지 표본 전달
    for ms in range(208, 405, 4):
        tracker.update(ms * 1e-3, STANDBY_RAD, OPEN_GRIPPER_RAD, 0.0)

    # Then: 재시작 이후 온전한 0.2초 연속 정지가 채워져야 확정됨
    assert tracker.still_confirmed
    assert tracker.still_duration_s >= 0.2 - 1e-9


def test_extract_seven_joints_validates_names_and_finiteness() -> None:
    """관절 이름 누락이나 NaN이 섞인 메시지는 거부하고 정상 7축은 정렬해 반환한다."""
    # Given: 순서가 뒤섞인 정상 7축 관절 데이터와 비정상 데이터 준비
    reversed_names = list(reversed(ALL_JOINTS))
    positions = [OPEN_GRIPPER_RAD, *reversed(STANDBY_RAD)]
    velocities = [0.005, 0.0, 0.0, -0.008, 0.0, 0.0, 0.0]

    # When: 정상 메시지, 관절 누락 메시지, NaN 포함 메시지를 각각 추출
    ok = extract_seven_joints(reversed_names, positions, velocities)
    missing = extract_seven_joints(list(ARM_JOINTS), list(STANDBY_RAD), [0.0] * 6)
    bad_nan = extract_seven_joints(list(ALL_JOINTS), [*STANDBY_RAD, float('nan')], [0.0] * 7)

    # Then: 정상 7축만 ARM_JOINTS + 그리퍼 순서로 반환되고 나머지는 None
    assert ok is not None
    arm_rad, gripper_rad, peak = ok
    assert arm_rad == STANDBY_RAD
    assert gripper_rad == OPEN_GRIPPER_RAD
    assert peak == pytest.approx(0.008)
    assert missing is None
    assert bad_nan is None
