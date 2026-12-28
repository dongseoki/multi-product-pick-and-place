"""상시 작업 서버와 10회 실행기를 각각 독립 프로세스로 실행한다."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """실행기가 종료되어도 작업 서버는 다음 요청을 기다린다."""
    return LaunchDescription([
        Node(package='multi_ppp_application', executable='task_runner', output='screen'),
        Node(package='multi_ppp_application', executable='episode_runner', output='screen'),
    ])
