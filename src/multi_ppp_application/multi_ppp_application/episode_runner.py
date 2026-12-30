"""회차 실행기의 ROS 2 진입점."""

import rclpy
from rclpy.executors import ExternalShutdownException

from .episode_manager_node import EpisodeManagerNode
from .logging_config import setup_logging


def main(args: list[str] | None = None) -> int:
    """회차 실행기를 켜고 모든 회차가 끝날 때까지 기다린다.

    끝나도 작업 서버는 켜 둔 채 이 프로그램만 종료한다.

    Args:
        args: ROS 2에 넘길 명령줄 인자. 예: `['--ros-args', '-p', 'episode_count:=1']`.
            `None`이면 실제로 입력한 명령줄 인자를 쓴다.

    Returns:
        프로그램 종료 코드. 예: 판정과 기록까지 마치면 `0`, 중간에 멈추면 `1`이다.

    Raises:
        SystemExit: 환경변수 `PPP_LOG_LEVEL`에 정해지지 않은 이름을 넣은 경우.
        ValueError: 회차 수나 제한 시간 같은 설정값이 올바르지 않은 경우.
    """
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
