"""임시 회차를 실행하는 ROS 2 콘솔 진입점."""

from .episode_manager import EpisodeManager
from .logging_config import setup_logging


def main() -> None:
    """로깅을 설정하고 환경과 작업 관리자를 연결하기 전 임시 회차를 한 번 실행한다."""
    setup_logging()
    manager = EpisodeManager(environment=None, task_manager=None)
    manager.run()
