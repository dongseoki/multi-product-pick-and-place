"""임시 회차를 실행하는 ROS 2 콘솔 진입점."""

from .episode_manager import EpisodeManager
from .logging_config import setup_logging
from .task_manager import TaskManager


def main() -> None:
    """작업 관리자를 연결하고 환경 초기화 없이 임시 회차를 10회 실행한다."""
    setup_logging()
    manager = EpisodeManager(environment=None, task_manager=TaskManager())
    manager.run_all(episode_count=10)
