"""회차 ID 부여와 작업 실행 순서를 검증한다."""

import logging

from src.multi_ppp_application.multi_ppp_application.episode_manager import EpisodeManager


class RecordingTaskManager:
    def execute(self, episode_id):
        logging.info("execute episode=%s", episode_id)


def test_run_all_calls_task_once_between_boundaries(episode_log):
    """요청한 회차 수만큼 시작과 종료 사이에 작업을 한 번씩 실행한다."""
    manager = EpisodeManager(environment=None, task_manager=RecordingTaskManager())
    manager.run_all(episode_count=2)

    assert episode_log.messages == [
        "episode=1 start",
        "execute episode=1",
        "episode=1 end",
        "episode=2 start",
        "execute episode=2",
        "episode=2 end",
    ]
