"""한 회차의 정상 상태 전이와 취소를 검증한다."""

from src.multi_ppp_application.multi_ppp_application.task_manager import TaskManager


def test_normal_transitions():
    """연속된 두 회차에서 S0부터 S10까지 순서대로 전이되고 완료 후 더 진행되지 않는다."""
    # Given: 초기 상태의 작업 관리자 준비
    manager = TaskManager()

    for episode in (1, 2):
        # Given: 해당 회차 시작
        manager.start(episode)

        # When: S0에서 S10까지 10회 상태 전이 실행
        transitions = []
        finished_before_steps = []
        for _ in range(10):
            finished_before_steps.append(manager.is_finished())
            previous, current = manager.step()
            transitions.append((previous.value, current.value))
        extra_step = manager.step()

        # Then: 각 단계가 순서대로 전이되고 완료 이후 추가 스텝은 None을 반환
        assert not any(finished_before_steps)
        assert transitions == [(f"S{state}", f"S{state + 1}") for state in range(10)]
        assert manager.is_finished()
        assert extra_step is None


def test_cancel_prevents_next_step():
    """취소 요청 후에는 현재 상태에서 멈추고 새 회차를 시작하면 S0부터 다시 전이한다."""
    # Given: 1회차를 시작해 S1까지 한 번 전이한 작업 관리자 준비
    manager = TaskManager()
    manager.start(1)
    manager.step()

    # When: 취소를 요청한 뒤 스텝을 시도
    manager.request_cancel()
    step_after_cancel = manager.step()

    # Then: 추가 전이가 차단되고 현재 상태는 S1에 머무름
    assert step_after_cancel is None
    assert manager.state.value == "S1"

    # When: 2회차를 새로 시작해 첫 스텝 실행
    manager.start(2)
    restarted_transition = manager.step()

    # Then: 새 회차는 S0에서 정상적으로 다시 전이
    assert restarted_transition[0].value == "S0"
