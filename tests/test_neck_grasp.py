"""병목 파지 시험과 경로 검사가 공유하는 접촉 분류 규칙."""

import pytest

from check_neck_grasp import Trial, is_finger_neck_contact


@pytest.mark.parametrize("link", ["gripper_left1", "gripper_right1"])
def test_finger_neck_contact_counts_only_toward_grip(link):
    """지정 손가락의 병목 접촉은 부수·금지 접촉 목록에서 제외한다."""
    trial = Trial()
    assert is_finger_neck_contact("bottle_neck", link)
    is_finger_on_neck = trial.record_contact("bottle_neck", link, 0.1)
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
    trial = Trial()
    assert not is_finger_neck_contact(part, link)
    for time in (0.1, 0.2):
        is_finger_on_neck = trial.record_contact(part, link, time)
        assert not is_finger_on_neck
    expected = {(part, link): 0.1}
    assert trial.allowed_secondary == (expected if allowed else {})
    assert trial.forbidden == ({} if allowed else expected)
