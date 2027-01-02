"""v0 MuJoCo 장면, ROS 2 제어기와 회차 실행 프로그램을 함께 켠다."""

from math import isfinite
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.conditions import IfCondition
from launch.logging import launch_config
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from multi_ppp_application.layout_generator import prepare_scene


def launch_setup(context: LaunchContext) -> list[Node]:
    """입력한 설정으로 장면을 만들고 실행할 프로그램 목록을 준비한다.

    Args:
        context: `ros2 launch` 명령에 입력한 설정값이 담긴 객체.
            예: `headless:=true`를 입력했다면 그 값이 들어 있다.

    Returns:
        실행할 ROS 2 노드(통신에 참여하는 프로그램 단위) 목록.
        예: 기본값은 시뮬레이터 쪽 5개와 작업·회차 실행기 2개다.

    Raises:
        ValueError: 회차 간격이 음수이거나, 시뮬레이션 배속이 0 이하이거나, 시드·회차 번호·
            배치표가 올바르지 않은 경우.
        FileNotFoundError: 다시 쓸 배치표 파일이 없는 경우.
    """
    share = Path(get_package_share_directory('multi_ppp_bringup'))
    # 회차 수와 시간 설정을 읽고, 쓸 수 없는 값이면 아무것도 켜기 전에 멈춘다.
    first = int(LaunchConfiguration('start_episode_id').perform(context))
    count = int(LaunchConfiguration('episode_count').perform(context))
    interval = float(LaunchConfiguration('episode_interval_s').perform(context))
    if not isfinite(interval) or interval < 0:
        raise ValueError('episode_interval_s must be finite and nonnegative')
    speed: float = float(LaunchConfiguration('sim_speed_factor').perform(context))
    if not isfinite(speed) or speed <= 0:
        raise ValueError('sim_speed_factor must be finite and positive')
    # 회차별 물체 배치를 정하고 이번 실행에 쓸 MuJoCo 장면 파일을 만든다.
    run_dir = Path(launch_config.log_dir).resolve() / 'batch'
    scene = prepare_scene(
        share / 'scenes' / 'v0.xml', run_dir,
        int(LaunchConfiguration('seed').perform(context)), first, count,
        LaunchConfiguration('layouts_file').perform(context),
    )
    # ROS 로봇 설명 파일: 링크·관절 구조를 정의하며 Xacro로 처리합니다.
    description_file = share / 'config' / 'v0.urdf.xacro'
    headless = LaunchConfiguration('headless').perform(context)

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'), ' ', str(description_file),
            ' mujoco_model:=', str(scene), ' headless:=', headless,
            ' sim_speed_factor:=', str(speed),
            ' auto_register_cameras:=', LaunchConfiguration('publish_camera_topics'),
        ]),
        value_type=str,
    )

    simulation: list[Node] = simulation_nodes(share, robot_description)
    # 단독 제어기 시험에서는 자동 초기화와 작업 요청을 시작하지 않는다.
    if IfCondition(LaunchConfiguration('simulation_only')).evaluate(context):
        return simulation
    # 작업 노드는 관측을 요구하며 회차 노드만 예정 배치표를 읽는다.
    return [
        *simulation,
        Node(
            package='multi_ppp_application',
            executable='task_runner',
            output='screen',
            parameters=[{
                'require_observation': True,
                'use_sim_time': True,
                'recognition_timeout_s': ParameterValue(
                    LaunchConfiguration('recognition_timeout_s'), value_type=float),
                'max_frame_age_s': ParameterValue(
                    LaunchConfiguration('max_frame_age_s'), value_type=float),
            }],
        ),
        Node(
            package='multi_ppp_application',
            executable='episode_runner',
            output='screen',
            parameters=[{
                'episode_count': count,
                'start_episode_id': first,
                'episode_interval_s': interval,
                'layouts_file': str(run_dir / 'layouts.csv'),
            }],
        ),
    ]


def simulation_nodes(share: Path, robot_description: ParameterValue) -> list[Node]:
    """시뮬레이터와 관절 상태 발행기, 팔·그리퍼 제어기를 켜는 노드 목록을 만든다.

    Args:
        share: `multi_ppp_bringup` 패키지의 설치 폴더.
            예: `Path('install/multi_ppp_bringup/share/multi_ppp_bringup')`.
        robot_description: 로봇의 링크와 관절 구조를 적은 설명.
            예: `v0.urdf.xacro`를 처리해 얻은 XML 문자열.

    Returns:
        실행할 노드 목록. 예: 로봇 설명 발행기와 시뮬레이터에 구동용 노드 3개를 더해 모두 5개다.
    """
    # 동일한 로봇 설명을 발행하고 제어 노드에 전달한다.
    controllers_file = share / 'config' / 'controllers.yaml'
    controller_parameters = ParameterFile(str(controllers_file), allow_substs=True)
    description_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )
    control_node = Node(
        package='mujoco_ros2_control',
        executable='ros2_control_node',
        output='screen',
        emulate_tty=True,
        parameters=[
            {'use_sim_time': True},
            controller_parameters,
            str(share / 'config' / 'standby.yaml'),
        ],
        on_exit=Shutdown(),
    )
    # 관절 상태 발행기와 서로 다른 축을 맡는 두 제어기를 활성화한다.
    spawners: list[Node] = [
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=[
                name, '--controller-manager', '/controller_manager',
                '--param-file', str(controllers_file),
            ],
            output='screen',
        )
        for name in ('joint_state_broadcaster', 'arm_trajectory_controller', 'gripper_position_controller')
    ]

    return [description_node, control_node, *spawners]


def generate_launch_description() -> LaunchDescription:
    """`ros2 launch`가 받을 수 있는 설정과 실행할 일을 정한다.

    모든 회차가 끝나도 MuJoCo 시뮬레이터는 계속 켜 둔다.

    Returns:
        설정 목록과 실행 내용을 담은 설명서.
        예: 아무것도 입력하지 않으면 `episode_count`는 `10`, `seed`는 `42`다.
    """
    return LaunchDescription([
        DeclareLaunchArgument(
            'headless', default_value='false',
            description='Run MuJoCo without opening its viewer',
        ),
        DeclareLaunchArgument(
            'episode_count', default_value='10',
            description='Number of temporary episodes to run',
        ),
        DeclareLaunchArgument('simulation_only', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('sim_speed_factor', default_value='1.0',
                              description='Simulation seconds per wall second'),
        DeclareLaunchArgument('publish_camera_topics', default_value='false'),
        DeclareLaunchArgument('recognition_timeout_s', default_value='3.0'),
        DeclareLaunchArgument('max_frame_age_s', default_value='2.0'),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('start_episode_id', default_value='1'),
        DeclareLaunchArgument('episode_interval_s', default_value='0.0',
                              description='Wall seconds between completed and next episode'),
        DeclareLaunchArgument('layouts_file', default_value='',
                              description='Replay saved layouts.csv instead of generating XY'),
        OpaqueFunction(function=launch_setup),
    ])
