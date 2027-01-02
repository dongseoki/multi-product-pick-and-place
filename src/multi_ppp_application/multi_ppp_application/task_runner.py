"""작업 서버의 ROS 2 실행 진입점."""

import rclpy
from rclpy.executors import ExternalShutdownException

from .task_manager_node import TaskManagerNode


def main(args: list[str] | None = None) -> None:
    """작업 서버를 켜고 종료 신호를 받을 때까지 작업 요청을 기다린다.

    회차 실행기가 끝난 뒤에도 계속 켜져 있다.

    Args:
        args: ROS 2에 넘길 명령줄 인자. 예: `['--ros-args', '-p', 'require_observation:=true']`.
            `None`이면 실제로 입력한 명령줄 인자를 쓴다.

    Raises:
        ValueError: 진행 주기나 인식 제한 시간 설정이 올바르지 않은 경우.
    """
    rclpy.init(args=args)
    node = TaskManagerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.server.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
