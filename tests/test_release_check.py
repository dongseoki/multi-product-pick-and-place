"""T-01~04, T-06 독립 검증기에 물리 스텝 관측을 순서대로 입력한다."""

import pytest

from src.judge import judge_trial_batch
from src.release_check import ReleaseKind, ReleaseMonitor, TrialSample, projected_bottom_xy_bounds


def sample(t, z=0.003, **kwargs):
    """시각과 바닥 높이, 기본 S7 상태를 가진 시험용 물리 관측을 만든다.

    기본 병 바닥은 z=0.003 m이고, 목표 중심은 (0.035, 0.035) m이며 반지름은
    0.025 m다. kwargs로 지지 상태나 접촉 여부 등 특정 조건만 덮어쓸 수 있다.
    """
    return TrialSample(time_s=t, bottle_bottom_z=z, **{
        "state": "S7", "gripper_support": False,
        "bottom_bounds": projected_bottom_xy_bounds((0.035, 0.035), (0, 0, 1), 0.025),
        **kwargs,
    })


def monitor(**kwargs):
    """목표 사각형과 125 ms 제한을 설정하고 시작 관측을 넣은 감시기를 만든다.

    목표 범위는 x,y 각각 0.0025~0.0675 m다. t=0에서 그리퍼 지지 중이며
    열기 명령이 적용된 상태를 입력해 이후 관측으로 해제 과정을 검사한다.
    kwargs는 이 시작 관측의 기본값을 바꾼다.
    """
    check = ReleaseMonitor(
        target_bounds=(0.0025, 0.0675, 0.0025, 0.0675),
        floor_z=0, support_timeout_s=0.125,
    )
    check.observe(sample(0, gripper_support=True, **{"open_applied": True, **kwargs}))
    return check


@pytest.mark.parametrize("gap", [0, 0.003, 0.005])
def test_one_second_from_target_support(gap):
    """직접 안착하거나 허용된 해제 뒤 1초 연속 지지되면 안착으로 판정한다.

    gap이 0이면 목표 바닥 지지가 해제 시점에 이미 있어 DIRECT로 기록된다.
    3 mm와 5 mm 간격은 허용 범위라 ALLOWED가 되고, 62.5 ms 뒤 목표 지지를 시작한다.
    첫 지지 시각부터 0.999초에서는 미완료, 정확히 1초에서는 안착이어야 한다.
    """
    # Given: 열기 명령이 적용된 초기 감시기와 해제 간격(gap) 조건 준비
    check = monitor()
    start = 1.0625 if gap else 1

    # When: 해제 관측과 첫 목표 바닥 지지 관측을 순서대로 입력
    check.observe(sample(1, gap, floor_support="NONE" if gap else "TARGET"))
    if gap:
        assert check.kind == ReleaseKind.ALLOWED
        check.observe(sample(start, 0, floor_support="TARGET", state="S8"))
    else:
        assert check.kind == ReleaseKind.DIRECT

    # Then: 해제 시점·간격·낙하량·최초 지지 시각이 정확히 기록됨
    assert check.release.open_s == 0
    assert check.release.time_s == 1
    assert check.release.gap_m == gap
    assert check.drop_m == gap
    assert check.first_support_s == start

    # When: 목표 바닥 지지 0.999초 시점 관측 입력
    check.observe(sample(start + 0.999, 0, floor_support="TARGET"))

    # Then: 1초 미만이므로 아직 안착 미완료
    assert not check.seated

    # When: 목표 바닥 지지 정확히 1초 시점 관측 입력
    check.observe(sample(start + 1, 0, floor_support="TARGET"))

    # Then: 중단·벽 접촉 없이 안착 완료되며 10회 배치 판정도 통과
    assert check.seated and not check.stopped
    assert not check.box_wall_contact
    assert judge_trial_batch([check.to_trial_result(elapsed_s=4)] * 10)


def test_excess_release_gap_stops_trial():
    """해제 간격이 5 mm를 넘으면 회차가 즉시 중단된다."""
    # Given: 초기 해제 감시기 준비
    check = monitor()

    # When: 허용치(5 mm)를 초과하는 5.01 mm 간격으로 해제 관측 입력
    check.observe(sample(1, 0.00501))

    # Then: 금지 해제로 판정되고 회차가 즉시 중단됨
    assert check.stopped and check.kind == ReleaseKind.PROHIBITED


@pytest.mark.parametrize("support", ["NONE", "TARGET"])
def test_excess_descent_even_on_landing(support):
    """목표 바닥에 닿아도 허용한 5 mm보다 더 내려간 병은 즉시 금지 판정한다.

    5 mm 간격으로 해제한 뒤 0.00001 m 더 낮은 바닥 높이를 관측한다.
    floor_support가 NONE이거나 TARGET이어도 실제 낙하량은 5.01 mm라 중단되어야 한다.
    """
    # Given: 5 mm 간격으로 허용 해제된 감시기 상태 준비
    check = monitor()
    check.observe(sample(1, 0.005))

    # When: 바닥 높이 -0.00001 m(누적 낙하량 5.01 mm) 관측 입력
    check.observe(sample(1.03, -0.00001, state="S8", floor_support=support))

    # Then: 지지 여부와 무관하게 금지 해제로 판정되고 회차가 중단됨
    assert check.drop_m == pytest.approx(0.00501)
    assert check.kind == ReleaseKind.PROHIBITED and check.stopped


OUTSIDE = projected_bottom_xy_bounds((0.043, 0.035), (0, 0, 1), 0.025)


def test_projected_disk():
    """기울어진 원형 병 바닥의 XY 투영 경계와 목표 밖 배치를 검사한다.

    반지름 25 mm, 축 (0.6, 0, 0.8)인 바닥 원의 투영 경계는
    (x: 0.023~0.063 m, y: 0.010~0.060 m)여야 한다. 중심 x=0.043 m인
    OUTSIDE 경계는 목표 영역을 벗어나므로 해제 위치 밖으로 판정하고 중단한다.
    """
    # Given: 기울어진 바닥 원 파라미터와 초기 해제 감시기 준비
    check = monitor()

    # When: 기울어진 원형 바닥의 XY 투영 경계 계산 및 목표 밖 경계 해제 관측 입력
    projected = projected_bottom_xy_bounds((0.043, 0.035), (0.6, 0, 0.8), 0.025)
    check.observe(sample(1, 0.002, bottom_bounds=OUTSIDE))

    # Then: 투영 경계가 이론값과 일치하며 목표 밖 해제는 즉시 중단됨
    assert projected == pytest.approx((0.023, 0.063, 0.010, 0.060))
    assert not check.release.inside
    assert check.stopped


@pytest.mark.parametrize("state,opening", [("S5", False), ("S7", False), ("S7", True)])
def test_loss_before_or_simultaneous_with_command(state, opening):
    """그리퍼 지지 상실이 열기 명령보다 먼저이거나 같은 관측이면 회차를 중단한다.

    S5에서 명령 전 상실, S7에서 명령 전 상실, S7에서 명령과 동시 상실을 각각 확인한다.
    이후 열기 명령과 목표 지지가 들어와도 최초 상실 관측 시각 1초가 기록으로 유지된다.
    """
    # Given: 열기 명령이 아직 적용되지 않은 초기 감시기 준비
    check = monitor(open_applied=False)

    # When: 열기 명령 전 또는 동시에 그리퍼 지지 상실 관측을 입력하고 후속 정상 관측을 추가
    check.observe(sample(1, 0.001, state=state, open_applied=opening))
    stopped_on_loss = check.stopped
    check.observe(sample(1.01, 0, open_applied=True, floor_support="TARGET"))

    # Then: 최초 상실 시점에 중단·금지 해제로 확정되며 후속 관측은 이력을 덮어쓰지 않음
    assert stopped_on_loss
    assert check.kind == ReleaseKind.PROHIBITED
    assert check.history[-1].sample.time_s == 1


@pytest.mark.parametrize("event,reason", [
    ("print_contact", "R-01"), ("neighboring_bottle_contact", "R-04")
])
def test_contact_during_allowed_drop(event, reason):
    """허용 낙하 중 인쇄면 또는 이웃 병 접촉은 해당 위반으로 중단한다.

    두 접촉 입력을 따로 시험해 각각 R-01 또는 R-04가 기록되는지 확인한다.
    해제 자체는 ALLOWED여도 위반이 생긴 회차 결과는 정상 결과로 변환할 수 없다.
    """
    # Given: 허용 간격(3 mm)으로 해제된 감시기 상태 준비
    check = monitor()
    check.observe(sample(1))

    # When: 허용 낙하 도중 금지 접촉 사건 관측 입력
    check.observe(sample(1.01, 0.002, **{event: True}))

    # Then: 해당 위반 코드와 함께 중단되며 정상 TrialResult 변환 시 ValueError 발생
    assert check.stopped and check.violations == {reason}
    assert check.kind == ReleaseKind.ALLOWED
    with pytest.raises(ValueError):
        check.to_trial_result(elapsed_s=4)


def test_first_sample_records_both_contact_violations():
    """첫 관측에서 발생한 인쇄면과 기존 병 접촉을 모두 기록한다."""
    # Given: 인쇄면 접촉과 이웃 병 접촉이 동시에 발생한 시작 관측 조건 준비
    first_contacts = {"print_contact": True, "neighboring_bottle_contact": True}

    # When: 시작 관측을 포함해 감시기 초기화 실행
    check = monitor(**first_contacts)

    # Then: R-01과 R-04 위반이 모두 기록됨
    assert check.violations == {"R-01", "R-04"}


@pytest.mark.parametrize("loss", [
    {"floor_support": "NONE"}, {"floor_support": "TARGET", "bottom_bounds": OUTSIDE}
])
def test_seating_failure_is_permanent(loss):
    """안착 후 지지를 잃거나 목표 경계를 벗어나면 뒤에 다시 닿아도 실패를 유지한다.

    지지 없음 또는 목표 밖 경계라는 두 실패 원인을 각각 확인한다. 이후 t=2초와
    3초에 목표 지지가 돌아와도 seat_failed는 유지되고 seated로 바뀌지 않는다.
    """
    # Given: 허용 해제 후 목표 바닥 지지를 시작한 감시기 준비
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.05, 0, floor_support="TARGET"))

    # When: 중간에 지지 상실 또는 경계 이탈이 발생한 뒤 목표 지지가 복구되는 관측 입력
    check.observe(sample(1.5, 0, **loss))
    check.observe(sample(2, 0, floor_support="TARGET"))
    check.observe(sample(3, 0, floor_support="TARGET"))

    # Then: 회차 중단은 아니지만 안착 실패가 영구 유지되고 안착 완료로 바뀌지 않음
    assert check.seat_failed and not check.seated and not check.stopped


def test_late_support_and_wall_contact():
    """125 ms 제한 뒤 처음 지지되면 안착 실패이며 벽 접촉 기록은 유지한다.

    해제 후 126 ms에 목표 지지가 시작되므로 제한을 넘는다. 이후 1초 동안 지지해도
    안착 성공으로 바뀌지 않으며, 벽 접촉은 회차 중단 없이 별도로 기록된다.
    """
    # Given: 125 ms 지지 제한을 가진 초기 감시기 준비
    check = monitor()

    # When: 벽 접촉과 함께 해제한 뒤 126 ms 이후에 1초간 목표 지지 관측 입력
    check.observe(sample(1, box_wall_contact=True))
    check.observe(sample(1.126, 0, floor_support="TARGET"))
    check.observe(sample(2.126, 0, floor_support="TARGET"))

    # Then: 안착 실패로 유지되고 벽 접촉은 회차 중단 없이 진단 기록으로 남음
    assert check.seat_failed and not check.seated
    assert check.box_wall_contact and not check.stopped


def test_timeout_does_not_disable_drop_monitoring():
    """지지 제한 시간을 넘긴 뒤에도 낙하량 감시를 계속해 과도한 낙하를 중단한다.

    t=1.13에서 125 ms 제한을 넘겨 안착 실패가 되지만, t=1.14에 바닥 높이가
    -0.003 m로 내려가면 해제 기준 낙하량이 한도를 넘으므로 회차를 중단해야 한다.
    """
    # Given: 해제 후 125 ms 제한을 초과해 안착 실패 상태가 된 감시기 준비
    check = monitor()
    check.observe(sample(1))
    check.observe(sample(1.13))
    assert check.seat_failed

    # When: 이후 허용 낙하량을 넘는 z=-0.003 m 관측 입력
    check.observe(sample(1.14, -0.003))

    # Then: 낙하 감시가 계속 동작해 회차를 중단함
    assert check.stopped


def test_direct_misplacement_is_not_a_drop():
    """해제 순간 다른 바닥에 놓인 병은 낙하로 세지 않고 안착 실패 처리한다.

    gap이 0이어도 floor_support가 OTHER이면 목표 안착이 아니다. 회차는 중단되지
    않지만 생성된 결과의 dropped 값은 거짓이어야 한다.
    """
    # Given: 초기 해제 감시기 준비
    check = monitor()

    # When: 간격 0 m로 목표가 아닌 다른 바닥(OTHER)에 해제되는 관측 입력
    check.observe(sample(1, 0, floor_support="OTHER"))
    result = check.to_trial_result(elapsed_s=4)

    # Then: 회차 중단 없이 안착 실패로 기록되며 낙하(dropped)는 거짓
    assert check.seat_failed and not check.stopped
    assert not result.dropped


def test_contacts_after_seating_still_stop_trial():
    """1초 안착 판정 뒤 발생한 인쇄면 접촉도 회차를 중단한다.

    t=1초부터 목표 지지가 이어져 t=2초에 seated가 된 뒤, t=3초 S9에서
    인쇄면 접촉을 입력한다. observe는 중단을 반환하고 R-01을 기록해야 한다.
    """
    # Given: 1초 연속 목표 지지로 안착 완료(seated)된 감시기 상태 준비
    check = monitor()
    check.observe(sample(1, 0, floor_support="TARGET"))
    check.observe(sample(2, 0, floor_support="TARGET"))
    assert check.seated

    # When: 안착 이후 S9 상태에서 인쇄면 접촉 관측 입력
    should_stop = check.observe(sample(3, 0, state="S9", print_contact=True))

    # Then: 즉시 중단 신호를 반환하고 R-01 위반을 기록함
    assert should_stop
    assert check.violations == {"R-01"}


def test_simultaneous_violations_and_step_history():
    """한 관측에서 겹친 위반을 모두 기록하고 직전·현재 스텝 이력을 보존한다.

    6 mm 해제 간격 초과와 인쇄면·이웃 병 접촉이 동시에 발생하므로 R-02, R-01,
    R-04가 모두 남아야 한다. 현재 스텝에는 해제 시각 1초와 6 mm 간격이 기록된다.
    """
    # Given: 초기 해제 감시기 준비
    check = monitor()

    # When: 6 mm 간격 초과와 인쇄면·이웃 병 접촉이 동시에 포함된 관측 입력
    should_stop = check.observe(
        sample(1, 0.006, print_contact=True, neighboring_bottle_contact=True)
    )

    # Then: 세 위반(R-01, R-02, R-04)이 모두 기록되고 직전·현재 스텝 이력이 보존됨
    assert should_stop
    assert check.violations == {"R-01", "R-02", "R-04"}
    before, loss = check.history
    assert before.release_s is None and loss.release_s == 1
    assert loss.open_s == 0 and loss.inside and loss.gap_m == 0.006


def test_support_at_timeout_and_wall_contact():
    """제한 시각과 정확히 같은 순간의 목표 지지는 허용하고 벽 접촉도 기록한다.

    제한은 125 ms이며 목표 지지는 해제 t=1초에서 정확히 1.125초에 시작한다.
    1초간 계속 지지하면 안착되고, 벽 접촉이 있어도 이 시험의 중단 조건은 아니다.
    """
    # Given: 125 ms 지지 제한을 가진 초기 감시기 준비
    check = monitor()

    # When: 해제 후 정확히 125 ms 시점에 벽 접촉과 함께 목표 지지를 시작해 1초간 유지
    check.observe(sample(1))
    check.observe(sample(1.125, 0, floor_support="TARGET", box_wall_contact=True))
    check.observe(sample(2.125, 0, floor_support="TARGET"))

    # Then: 중단 없이 안착 성공 및 벽 접촉 진단 기록이 유지됨
    assert check.seated and check.box_wall_contact and not check.stopped


def test_log_only_observed_changes(caplog):
    """접촉과 안착이 여러 스텝 지속되어도 사건마다 한 줄만 기록한다."""
    # Given: episode_id=8 감시기와 INFO 로그 수집기 준비
    caplog.set_level("INFO", logger="src.release_check")
    check = ReleaseMonitor(
        target_bounds=(0, 0.07, 0, 0.07), floor_z=0, support_timeout_s=0.125,
        episode_id=8,
    )
    check.observe(sample(0, gripper_support=True, open_applied=True))

    # When: S8 전이·벽 접촉·해제·안착이 반복되는 4개 시점의 관측 입력
    for t in (1, 1.001, 2, 2.001):
        check.observe(sample(t, 0, state="S8", floor_support="TARGET", box_wall_contact=True))

    # Then: 안착 완료되며 4종류 이벤트가 중복 없이 정확히 1줄씩만 기록됨
    assert check.seated
    for event in ("state_transition", "box_wall_contact", "release", "seated"):
        message, = [m for m in caplog.messages if f"event={event}" in m]
        assert "episode=8" in message and "sim_time_s=" in message
    assert "from=S7 to=S8" in caplog.text
    assert len(caplog.records) == 4


def test_log_all_stop_reasons_once(caplog):
    """중단 스텝의 모든 위반과 실제 낙하량을 같은 오류에 남긴다."""
    # Given: 허용 간격으로 해제된 감시기 상태 준비
    check = monitor()
    check.observe(sample(1))

    # When: 과도한 낙하와 인쇄면·이웃 병 접촉이 겹친 스텝을 두 시점 연속 입력
    stop_results = [
        check.observe(sample(t, -0.003, print_contact=True, neighboring_bottle_contact=True))
        for t in (1.1, 1.2)
    ]

    # Then: 두 호출 모두 중단을 반환하며 최초 위반 스텝의 모든 사유가 ERROR 1건에 기록됨
    assert all(stop_results)
    error, = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert "R-01,R-02,R-04" in error and "drop_m=0.006" in error
    assert "state=S7" in error and "sim_time_s=1.1" in error


def test_log_support_timeout_once(caplog):
    """바닥 지지 없이 계속되어도 안착 실패는 처음에만 기록한다."""
    # Given: 초기 해제 감시기 준비
    check = monitor()

    # When: 지지 제한 시간을 넘긴 뒤에도 지지 없는 관측을 반복 입력
    for t in (1, 1.2, 1.3):
        check.observe(sample(t))

    # Then: support_timeout 경고 로그가 최초 1회만 기록됨
    warning, = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "support_timeout" in warning


def test_transition_duration_uses_first_observation(caplog):
    """상태 지속 시간은 반복 관측 시각이 아니라 그 상태의 첫 관측부터 계산한다.

    S1은 t=5초에 처음 관측되고 t=5.25초에 S2로 바뀌므로 0.25초다.
    S2는 t=5.25초부터 t=5.75초까지여서 다음 전이 로그에는 0.50초가 기록된다.
    """
    # Given: INFO 로그 수집기와 초기 감시기 준비
    caplog.set_level("INFO", logger="src.release_check")
    check = ReleaseMonitor(target_bounds=(0, 0.07, 0, 0.07), floor_z=0, support_timeout_s=0.1)

    # When: S1 반복 관측 후 S2, S3으로 전이되는 시퀀스 입력
    for t, state in [(5, "S1"), (5.1, "S1"), (5.25, "S2"), (5.75, "S3")]:
        check.observe(sample(t, state=state))

    # Then: 첫 전이는 0.25초, 두 번째 전이는 0.50초로 최초 관측 시각 기준 지속 시간이 기록됨
    first, second = caplog.messages
    assert "observed_s=0.25" in first and "observed_s=0.50" in second
