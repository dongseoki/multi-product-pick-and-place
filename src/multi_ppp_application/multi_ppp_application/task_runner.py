"""작업 서버의 ROS 2 실행 진입점."""

import rclpy
from rclpy.executors import ExternalShutdownException

from .task_manager_node import TaskManagerNode


def main(args=None):
    """회차 실행기가 종료된 뒤에도 작업 요청을 기다린다."""
    rclpy.init(args=args)
    node = TaskManagerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.server.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
