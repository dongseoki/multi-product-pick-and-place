"""회차 실행기의 ROS 2 진입점."""

import rclpy
from rclpy.executors import ExternalShutdownException

from .episode_manager_node import EpisodeManagerNode
from .logging_config import setup_logging


def main(args: list[str] | None = None) -> int:
    """회차 실행을 마치면 서버를 유지한 채 클라이언트만 종료한다."""
    setup_logging()
    rclpy.init(args=args)
    node = EpisodeManagerNode()
    try:
        node.start()
        rclpy.spin_until_future_complete(node, node.completion)
        return node.completion.result() if node.completion.done() else 1
    except (KeyboardInterrupt, ExternalShutdownException):
        return 1
    finally:
        if node.observer:
            node.observer.close()
        node.client.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
