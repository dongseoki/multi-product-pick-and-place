"""한 회차의 정상 상태 전이와 취소를 검증한다."""

from src.multi_ppp_application.multi_ppp_application.task_manager import TaskManager


def test_normal_transitions():
    manager = TaskManager()
    for episode in (1, 2):
        manager.start(episode)
        for state in range(10):
            assert not manager.is_finished()
            previous, current = manager.step()
            assert (previous.value, current.value) == (f"S{state}", f"S{state + 1}")
        assert manager.is_finished()
        assert manager.step() is None


def test_cancel_prevents_next_step():
    manager = TaskManager()
    manager.start(1)
    manager.step()
    manager.request_cancel()
    assert manager.step() is None
    assert manager.state.value == "S1"
    manager.start(2)
    assert manager.step()[0].value == "S0"
