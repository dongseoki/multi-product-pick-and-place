from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.substitutions import ExecutableInPackage


def generate_launch_description():
    """설치된 회차 실행 파일을 별도 프로세스로 시작한다."""
    runner = ExecutableInPackage(
        package='multi_ppp_application', executable='episode_runner',
    )
    return LaunchDescription([
        ExecuteProcess(cmd=[runner], output='screen'),
    ])
