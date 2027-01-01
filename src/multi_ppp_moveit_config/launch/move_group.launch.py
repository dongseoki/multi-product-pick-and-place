"""v0 로봇의 경로 계획 서버만 시작한다."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro
import yaml


def generate_launch_description() -> LaunchDescription:
    """기존 로봇 모델에 팔의 계획 설정을 더하고 궤적 실행은 차단한다.

    Returns:
        ROS 2가 시작할 노드 목록. 예: 계획 서버 `move_group` 한 개만 들어 있다.

    Raises:
        PackageNotFoundError: 설치된 로봇 모델이나 설정 패키지를 찾을 수 없는 경우.
        OSError: 설치된 설정 파일을 읽을 수 없는 경우.
        xacro.XacroException: 로봇 설명 파일을 펼치지 못한 경우.
        yaml.YAMLError: 계획 설정 파일의 YAML 문법이 잘못된 경우.
    """
    # 시뮬레이터와 같은 링크, 관절과 파지 중심을 사용한다.
    bringup = Path(get_package_share_directory("multi_ppp_bringup"))
    config = Path(get_package_share_directory("multi_ppp_moveit_config")) / "config"
    urdf: str = xacro.process_file(str(bringup / "config" / "v0.urdf.xacro")).toxml()
    srdf = (config / "multi_ppp_v0.srdf").read_text(encoding="utf-8")

    # 팔의 관절 한도와 역기구학 설정을 MoveIt이 읽는 이름으로 전달한다.
    parameters: dict[str, object] = {
        "robot_description": ParameterValue(urdf, value_type=str),
        "robot_description_semantic": ParameterValue(srdf, value_type=str),
        "robot_description_planning": yaml.safe_load((config / "joint_limits.yaml").read_text()),
        "robot_description_kinematics": yaml.safe_load((config / "kinematics.yaml").read_text()),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": yaml.safe_load((config / "ompl_planning.yaml").read_text()),
        "allow_trajectory_execution": False,
        "moveit_manage_controllers": False,
        "disable_capabilities": (
            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupExecuteService"
        ),
    }
    # Jazzy의 MoveIt 2.12.4에서 종료 시 발생한 오류를 피하기 위해 이 프로세스가
    # 끝날 때까지 플러그인을 유지한다. 재현 기록은 docs/docker-validation.md 참조.
    prefix = Path(get_package_prefix("moveit_ros_move_group"))
    plugin = prefix / "lib" / "libmoveit_move_group_default_capabilities.so"
    preload = os.environ.get("LD_PRELOAD", "")
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        additional_env={"LD_PRELOAD": f"{plugin}:{preload}" if preload else str(plugin)},
        parameters=[parameters],
    )
    return LaunchDescription([move_group])
