"""D03 회차 집계 규칙을 가상의 관측 결과로 검증한다."""

from dataclasses import replace

import pytest

from src.judge import TrialResult, judge_cycle_time, judge_trial_batch
from src.release_check import ReleaseMonitor, TrialSample

SUCCESS = TrialResult(
    print_contact=False,
    dropped=False,
    seated=True,
    neighboring_bottle_contact=False,
    elapsed_s=8.4,
)


def test_nine_seated_pass():
    """T-03: 금지 사건 없이 정확히 9회 안착하면 합격한다."""
    # Given: 금지 사건 없이 9회 안착, 1회 미안착인 10회 관측 결과 준비
    trials = [SUCCESS] * 9 + [replace(SUCCESS, seated=False)]

    # When: 10회 회차 배치 판정 실행
    passed = judge_trial_batch(trials)

    # Then: 안착 9회 이상 기준을 만족하므로 합격
    assert passed


def test_eight_seated_fail():
    """T-03: 금지 사건이 없어도 안착이 8회면 불합격한다."""
    # Given: 금지 사건 없이 8회 안착, 2회 미안착인 10회 관측 결과 준비
    trials = [SUCCESS] * 8 + [replace(SUCCESS, seated=False)] * 2

    # When: 10회 회차 배치 판정 실행
    passed = judge_trial_batch(trials)

    # Then: 안착 9회 미만이라 불합격
    assert not passed


@pytest.mark.parametrize(
    "event",
    [
        pytest.param("print_contact", id="T-01"),
        pytest.param("dropped", id="T-02"),
        pytest.param("neighboring_bottle_contact", id="T-04"),
    ],
)
def test_prohibited_event_fails_even_if_all_bottles_seated(event):
    """T-01·T-02·T-04: 모두 안착해도 금지 사건이 한 번이면 불합격한다."""
    # Given: 10회 모두 안착했지만 마지막 회차에 금지 사건이 발생한 결과 준비
    trials = [SUCCESS] * 9 + [replace(SUCCESS, **{event: True})]

    # When: 10회 회차 배치 판정 실행
    passed = judge_trial_batch(trials)

    # Then: 금지 사건이 1회 이상 존재하므로 불합격
    assert not passed


@pytest.mark.parametrize("count", [0, 9, 11])
def test_requires_exactly_ten_trials(count):
    """D03 시험 조건: 관측 기록이 정확히 10개일 때만 합격할 수 있다."""
    # Given: 회차 수가 10개가 아닌 성공 관측 목록 준비
    trials = [SUCCESS] * count

    # When: 회차 배치 판정 실행
    passed = judge_trial_batch(trials)

    # Then: 정확히 10회가 아니므로 불합격
    assert not passed


def test_cycle_time_is_judged_separately():
    """T-05: 상한 이하는 달성이고, 초과해도 전체 합격 기준은 유지된다."""
    # Given: 사이클타임 상한(8.4초)을 넘긴 8.5초 회차 결과 준비
    slow_trial = replace(SUCCESS, elapsed_s=8.5)
    trials = [SUCCESS] * 9 + [slow_trial]

    # When: 개별 사이클타임 판정과 10회 전체 배치 판정 실행
    fast_met = judge_cycle_time(SUCCESS, limit_s=8.4)
    slow_met = judge_cycle_time(slow_trial, limit_s=8.4)
    batch_passed = judge_trial_batch(trials)

    # Then: 상한 이하는 달성, 초과는 미달이며 전체 배치는 합격 유지
    assert fast_met is True
    assert slow_met is False
    assert batch_passed


def test_cycle_time_without_limit_is_unevaluated():
    """T-05: 사이클타임 상한을 정하기 전에는 시간 목표를 판정하지 않는다."""
    # Given: 사이클타임 상한이 지정되지 않은 성공 회차 결과 준비
    trial = SUCCESS

    # When: 상한 없이 사이클타임 판정 실행
    met = judge_cycle_time(trial)

    # Then: 판정하지 않고 None을 반환
    assert met is None


def test_allowed_drop_without_seating_counts_as_one_miss():
    """허용 낙하 후 안착에 실패한 회차는 금지 낙하가 아니라 미안착 1회로 집계한다."""
    # Given: 100 ms 지지 제한을 가진 해제 감시기와 허용 낙하 뒤 미안착 관측 시퀀스 준비
    check = ReleaseMonitor(
        target_bounds=(-0.03, 0.03, -0.03, 0.03), floor_z=0, support_timeout_s=0.1
    )
    held = TrialSample(
        time_s=0, state="S7", gripper_support=True, open_applied=True,
        bottle_bottom_z=0.005, bottom_bounds=(-0.025, 0.025, -0.025, 0.025),
    )
    released = replace(held, time_s=0.01, gripper_support=False, open_applied=False)

    # When: 해제 후 잠시 지지되었다가 지지 상실로 끝난 관측을 입력하고 회차·배치 판정 실행
    check.observe(held)
    check.observe(released)
    check.observe(replace(released, time_s=0.05, floor_support="TARGET", bottle_bottom_z=0))
    check.observe(replace(released, time_s=0.1))
    miss = check.to_trial_result(elapsed_s=4)
    one_miss_passed = judge_trial_batch([SUCCESS] * 9 + [miss])
    two_misses_passed = judge_trial_batch([SUCCESS] * 8 + [miss] * 2)

    # Then: 금지 낙하가 아닌 미안착으로 기록되어 1회 포함은 합격, 2회 포함은 불합격
    assert not miss.dropped and not miss.seated
    assert one_miss_passed
    assert not two_misses_passed


def test_judgment_log_includes_counts(caplog):
    """최종 판정에 안착 횟수와 금지 사건 유무를 함께 기록한다."""
    # Given: 10회 중 1회에 낙하 금지 사건이 포함된 관측 결과 준비
    trials = [SUCCESS] * 9 + [replace(SUCCESS, dropped=True)]

    # When: INFO 로그 수집 상태에서 배치 판정 실행
    with caplog.at_level("INFO", logger=judge_trial_batch.__module__):
        passed = judge_trial_batch(trials)

    # Then: 불합격을 반환하고 요약 로그에 안착 수·금지 사건 유무·판정 결과가 남음
    assert not passed
    summary, = caplog.messages
    assert "seated=10" in summary and "prohibited=True" in summary
    assert "passed=False" in summary
