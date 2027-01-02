"""v0 로봇의 경로 계획 서버를 시작하고 요청한 경우에만 MuJoCo 실행을 연결한다."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro
import yaml


def move_group_nodes(context: LaunchContext) -> list[Node]:
    """계획 전용 또는 MuJoCo 실행용 설정으로 MoveIt 서버를 만든다.

    Args:
        context: 실행 옵션이 담긴 런처 환경. 예: `allow_trajectory_execution:=true`를 받은 환경.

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
    execute = IfCondition(LaunchConfiguration("allow_trajectory_execution")).evaluate(context)
    parameters: dict[str, object] = {
        "robot_description": ParameterValue(urdf, value_type=str),
        "robot_description_semantic": ParameterValue(srdf, value_type=str),
        "robot_description_planning": yaml.safe_load((config / "joint_limits.yaml").read_text()),
        "robot_description_kinematics": yaml.safe_load((config / "kinematics.yaml").read_text()),
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": yaml.safe_load((config / "ompl_planning.yaml").read_text()),
        "allow_trajectory_execution": execute,
        "use_sim_time": execute,
        "moveit_manage_controllers": False,
    }

    # 실제 제어기는 bringup이 켠다. 계획 시험에서는 실행 요청을 받을 통로도 열지 않는다.
    if execute:
        parameters.update(yaml.safe_load((config / "moveit_controllers.yaml").read_text()))
    else:
        parameters["disable_capabilities"] = (
            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupExecuteService"
        )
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
    return [move_group]


def generate_launch_description() -> LaunchDescription:
    """실행을 명시적으로 허용할 때만 MuJoCo 제어기와 연결한다.

    Returns:
        실행 옵션과 서버 생성 절차. 예: 옵션을 생략하면 계획만 허용한다.
    """
    return LaunchDescription([
        DeclareLaunchArgument("allow_trajectory_execution", default_value="false",
                              choices=["true", "false"]),
        OpaqueFunction(function=move_group_nodes),
    ])
