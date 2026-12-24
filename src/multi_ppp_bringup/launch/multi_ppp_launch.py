from launch import LaunchDescription
from launch.actions import LogInfo

def generate_launch_description():
    """bringup 시작 메시지를 출력하는 ROS 2 launch 설명을 생성한다."""
    return LaunchDescription([
        LogInfo(msg="Launching multi PPP bringup started..."),
    ])