import logging

logger = logging.getLogger(__name__)


class EpisodeManager:
    """회차 ID를 부여하고 각 회차의 시작과 종료를 관리한다."""

    def __init__(self, environment, task_manager):
        """회차 실행에 사용할 환경과 작업 관리자를 보관한다."""
        self.environment = environment
        self.task_manager = task_manager

    def run_all(self, episode_count: int) -> None:
        """1번부터 지정한 회차 수만큼 순차 실행한다."""
        for episode_id in range(1, episode_count + 1):
            self.run(episode_id)

    def run(self, episode_id: int = 1) -> None:
        """지정한 회차에 작업 관리자를 한 번 호출한다."""
        logger.info('episode=%s start', episode_id)
        self.task_manager.execute(episode_id)
        logger.info('episode=%s end', episode_id)
