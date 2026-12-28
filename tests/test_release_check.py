"""T-01~04, T-06 독립 검증기에 물리 스텝 관측을 순서대로 입력한다."""

import pytest

from src.judge import judge_trial_batch
from src.release_check import ReleaseKind, ReleaseMonitor, TrialSample, projected_bottom_xy_bounds


def sample(t, z=0.003, **kwargs):
    """지정한 시각과 조건을 담은 시험용 물리 관측을 만든다."""
    return TrialSample(time_s=t, bottle_bottom_z=z, **{
        "state": "S7", "gripper_support": False,
        "bottom_bounds": projected_bottom_xy_bounds((0.035, 0.035), (0, 0, 1), 0.025),
        **kwargs,
    })


def monitor(**kwargs):
    """초기 관측을 입력한 회차 해제·안착 감시기를 반환한다."""
    check = ReleaseMonitor(
        target_bounds=(0.0025, 0.0675, 0.0025, 0.0675),
        floor_z=0, support_timeout_s=0.125,
    )
    check.observe(sample(0, gripper_support=True, **{"open_applied": True, **kwargs}))
    return check


@pytest.mark.parametrize("gap", [0, 0.003, 0.005])
def test_one_second_from_target_support(gap):
    """“test one second from target support” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1, gap, floor_support="NONE" if gap else "TARGET"))
    start = 1.0625 if gap else 1
    if gap:
        assert check.kind == ReleaseKind.ALLOWED
        check.observe(sample(start, 0, floor_support="TARGET", state="S8"))
    else:
        assert check.kind == ReleaseKind.DIRECT
    assert check.release.open_s == 0
    assert check.release.time_s == 1
    assert check.release.gap_m == gap
    assert check.drop_m == gap
    assert check.first_support_s == start
    check.observe(sample(start + 0.999, 0, floor_support="TARGET"))
    assert not check.seated
    check.observe(sample(start + 1, 0, floor_support="TARGET"))
    assert check.seated and not check.stopped
    assert not check.box_wall_contact
    assert judge_trial_batch([check.to_trial_result(elapsed_s=4)] * 10)


def test_excess_release_gap_stops_trial():
    """해제 간격이 5 mm를 넘으면 회차가 즉시 중단된다."""
    check = monitor()
    check.observe(sample(1, 0.00501))
    assert check.stopped and check.kind == ReleaseKind.PROHIBITED


@pytest.mark.parametrize("support", ["NONE", "TARGET"])
def test_excess_descent_even_on_landing(support):
    """“test excess descent even on landing” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1, 0.005))
    check.observe(sample(1.03, -0.00001, state="S8", floor_support=support))
    assert check.drop_m == pytest.approx(0.00501)
    assert check.kind == ReleaseKind.PROHIBITED and check.stopped


OUTSIDE = projected_bottom_xy_bounds((0.043, 0.035), (0, 0, 1), 0.025)


def test_projected_disk():
    """“test projected disk” 조건에서 기대하는 동작을 확인한다."""
    assert projected_bottom_xy_bounds((0.043, 0.035), (0.6, 0, 0.8), 0.025) == pytest.approx(
        (0.023, 0.063, 0.010, 0.060)
    )
    check = monitor()
    check.observe(sample(1, 0.002, bottom_bounds=OUTSIDE))
    assert not check.release.inside
    assert check.stopped


@pytest.mark.parametrize("state,opening", [("S5", False), ("S7", False), ("S7", True)])
def test_loss_before_or_simultaneous_with_command(state, opening):
    """“test loss before or simultaneous with command” 조건에서 기대하는 동작을 확인한다."""
    check = monitor(open_applied=False)
    check.observe(sample(1, 0.001, state=state, open_applied=opening))
    assert check.stopped
    check.observe(sample(1.01, 0, open_applied=True, floor_support="TARGET"))
    assert check.kind == ReleaseKind.PROHIBITED
    assert check.history[-1].sample.time_s == 1


@pytest.mark.parametrize("event,reason", [
    ("print_contact", "R-01"), ("neighboring_bottle_contact", "R-04")
])
def test_contact_during_allowed_drop(event, reason):
    """“test contact during allowed drop” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.01, 0.002, **{event: True}))
    assert check.stopped and check.violations == {reason}
    assert check.kind == ReleaseKind.ALLOWED
    with pytest.raises(ValueError):
        check.to_trial_result(elapsed_s=4)


def test_first_sample_records_both_contact_violations():
    """첫 관측에서 발생한 인쇄면과 기존 병 접촉을 모두 기록한다."""
    check = monitor(print_contact=True, neighboring_bottle_contact=True)
    assert check.violations == {"R-01", "R-04"}


@pytest.mark.parametrize("loss", [
    {"floor_support": "NONE"}, {"floor_support": "TARGET", "bottom_bounds": OUTSIDE}
])
def test_seating_failure_is_permanent(loss):
    """“test seating failure is permanent” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.05, 0, floor_support="TARGET"))
    check.observe(sample(1.5, 0, **loss))
    check.observe(sample(2, 0, floor_support="TARGET"))
    check.observe(sample(3, 0, floor_support="TARGET"))
    assert check.seat_failed and not check.seated and not check.stopped


def test_late_support_and_wall_contact():
    """“test late support and wall contact” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1, box_wall_contact=True))
    check.observe(sample(1.126, 0, floor_support="TARGET"))
    check.observe(sample(2.126, 0, floor_support="TARGET"))
    assert check.seat_failed and not check.seated
    assert check.box_wall_contact and not check.stopped


def test_timeout_does_not_disable_drop_monitoring():
    """“test timeout does not disable drop monitoring” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.13))
    assert check.seat_failed
    check.observe(sample(1.14, -0.003))
    assert check.stopped


def test_direct_misplacement_is_not_a_drop():
    """“test direct misplacement is not a drop” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1, 0, floor_support="OTHER"))
    assert check.seat_failed and not check.stopped
    assert not check.to_trial_result(elapsed_s=4).dropped


def test_contacts_after_seating_still_stop_trial():
    """“test contacts after seating still stop trial” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1, 0, floor_support="TARGET"))
    check.observe(sample(2, 0, floor_support="TARGET"))
    assert check.seated
    should_stop = check.observe(sample(3, 0, state="S9", print_contact=True))
    assert should_stop
    assert check.violations == {"R-01"}


def test_simultaneous_violations_and_step_history():
    """“test simultaneous violations and step history” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    should_stop = check.observe(sample(1, 0.006, print_contact=True, neighboring_bottle_contact=True))
    assert should_stop
    assert check.violations == {"R-01", "R-02", "R-04"}
    before, loss = check.history
    assert before.release_s is None and loss.release_s == 1
    assert loss.open_s == 0 and loss.inside and loss.gap_m == 0.006


def test_support_at_timeout_and_wall_contact():
    """“test support at timeout and wall contact” 조건에서 기대하는 동작을 확인한다."""
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.125, 0, floor_support="TARGET", box_wall_contact=True))
    check.observe(sample(2.125, 0, floor_support="TARGET"))
    assert check.seated and check.box_wall_contact and not check.stopped


def test_log_only_observed_changes(caplog):
    """접촉과 안착이 여러 스텝 지속되어도 사건마다 한 줄만 기록한다."""
    caplog.set_level("INFO", logger="src.release_check")
    check = ReleaseMonitor(
        target_bounds=(0, 0.07, 0, 0.07), floor_z=0, support_timeout_s=0.125,
        episode_id=8,
    )
    check.observe(sample(0, gripper_support=True, open_applied=True))
    for t in (1, 1.001, 2, 2.001):
        check.observe(sample(t, 0, state="S8", floor_support="TARGET", box_wall_contact=True))
    assert check.seated
    for event in ("state_transition", "box_wall_contact", "release", "seated"):
        message, = [m for m in caplog.messages if f"event={event}" in m]
        assert "episode=8" in message and "sim_time_s=" in message
    assert "from=S7 to=S8" in caplog.text
    assert len(caplog.records) == 4


def test_log_all_stop_reasons_once(caplog):
    """중단 스텝의 모든 위반과 실제 낙하량을 같은 오류에 남긴다."""
    check = monitor()
    check.observe(sample(1))
    for t in (1.1, 1.2):
        should_stop = check.observe(sample(t, -0.003, print_contact=True, neighboring_bottle_contact=True))
        assert should_stop
    error, = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert "R-01,R-02,R-04" in error and "drop_m=0.006" in error
    assert "state=S7" in error and "sim_time_s=1.1" in error


def test_log_support_timeout_once(caplog):
    """바닥 지지 없이 계속되어도 안착 실패는 처음에만 기록한다."""
    check = monitor()
    for t in (1, 1.2, 1.3):
        check.observe(sample(t))
    warning, = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "support_timeout" in warning


def test_transition_duration_uses_first_observation(caplog):
    """상태를 관측한 기간은 첫 관측 시각부터 다음 상태 관측까지다."""
    caplog.set_level("INFO", logger="src.release_check")
    check = ReleaseMonitor(target_bounds=(0, 0.07, 0, 0.07), floor_z=0, support_timeout_s=0.1)
    for t, state in [(5, "S1"), (5.1, "S1"), (5.25, "S2"), (5.75, "S3")]:
        check.observe(sample(t, state=state))
    first, second = caplog.messages
    assert "observed_s=0.25" in first and "observed_s=0.50" in second
