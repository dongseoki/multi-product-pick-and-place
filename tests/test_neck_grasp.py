"""병목 파지 시험과 경로 검사가 공유하는 접촉 분류 규칙."""

import pytest

from check_neck_grasp import Trial, is_finger_neck_contact, replay_index


@pytest.mark.parametrize("link", ["gripper_left1", "gripper_right1"])
def test_finger_neck_contact_counts_only_toward_grip(link):
    """지정 손가락의 병목 접촉은 부수·금지 접촉 목록에서 제외한다."""
    # Given: 빈 접촉 기록 객체 준비
    trial = Trial()

    # When: 지정 손가락과 병목 간 접촉 판별 및 기록 실행
    matched = is_finger_neck_contact("bottle_neck", link)
    is_finger_on_neck = trial.record_contact("bottle_neck", link, 0.1)

    # Then: 유효한 병목 파지 접촉으로 분류되고 부수·금지 접촉에는 남지 않음
    assert matched
    assert is_finger_on_neck
    assert not trial.allowed_secondary and not trial.forbidden


@pytest.mark.parametrize("part, link, allowed", [
    ("bottle_cap", "gripper_left1", True),
    ("bottle_shoulder", "gripper_right3", True),
    ("bottle_neck", "gripper_left2", False),
    ("bottle_body", "gripper_right1", False),
    ("bottle_cap", "gripper_base", False),
])
def test_other_contacts_keep_first_time_in_correct_category(part, link, allowed):
    """같은 접촉을 반복 관측해도 해당 분류에 최초 시각만 남긴다."""
    # Given: 빈 접촉 기록 객체와 병목 파지 외 접촉 쌍 준비
    trial = Trial()

    # When: 병목 접촉 여부 판별 후 동일 접촉을 0.1초, 0.2초에 반복 기록
    matched = is_finger_neck_contact(part, link)
    recorded_results = [trial.record_contact(part, link, time) for time in (0.1, 0.2)]

    # Then: 병목 파지 접촉이 아니며 허용 여부에 맞는 분류에 최초 시각(0.1초)만 저장
    assert not matched
    assert not any(recorded_results)
    expected = {(part, link): 0.1}
    assert trial.allowed_secondary == (expected if allowed else {})
    assert trial.forbidden == ({} if allowed else expected)


@pytest.mark.parametrize("changes, passed", [
    ({}, True),
    ({"forbidden": {("bottle_body", "gripper_left1"): 0.5}}, False),
    ({"two_finger_hold": 9}, False),
    ({"support_hold_steps": 1}, False),
    ({"hold_lift_m": 0.019}, False),
    ({"hold_steps": 0, "two_finger_hold": 0}, False),
])
def test_trial_passes_only_when_every_condition_holds(changes: dict[str, object], passed: bool) -> None:
    """유지 구간의 조건을 하나라도 어기면 파지 시험을 실패로 판정한다."""
    # Given: 모든 조건을 만족하는 기록에서 한 가지만 바꾼 시험 기록
    values: dict[str, object] = {
        "hold_lift_m": 0.020, "hold_steps": 10, "two_finger_hold": 10, "support_hold_steps": 0,
    }
    trial = Trial(**(values | changes))

    # When: 최종 판정 확인
    result = trial.passed

    # Then: 모든 조건을 만족한 기록만 통과
    assert result is passed


@pytest.mark.parametrize("elapsed_s, index", [(0.0, 0), (1.0, 0), (5.0, 100), (12.0, 230), (17.2, 100)])
def test_replay_pauses_slows_down_and_repeats(elapsed_s: float, index: int) -> None:
    """재생은 처음과 끝에서 멈추고 4배 느리게 진행한 뒤 12.2초마다 되풀이한다."""
    # Given: 10 ms 간격으로 기록한 2.3초짜리 시험의 장면 231개
    frame_count = 231

    # When: 재생을 시작하고 지난 시간에 맞는 장면 번호 계산
    result = replay_index(elapsed_s, frame_count)

    # Then: 멈춤, 느린 재생, 반복을 반영한 장면 번호가 나옴
    assert result == index
