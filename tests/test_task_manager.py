"""한 회차의 정상 상태 전이와 회차 ID를 검증한다."""

from src.multi_ppp_application.multi_ppp_application.task_manager import TaskManager


def test_normal_transitions(episode_log):
    """S0에서 출발해 S10에 진입한 뒤 추가 전이 없이 반환한다."""
    TaskManager().execute(episode_id=7)

    assert episode_log.messages == [
        f"episode=7 from=S{state} to=S{state + 1}" for state in range(10)
    ]
