"""Launch the v0 MuJoCo scene, ROS 2 controllers, and episode workers."""

from math import isfinite
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.logging import launch_config
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from multi_ppp_application.layout_generator import prepare_scene


def launch_setup(context: LaunchContext) -> list[Node]:
    """Build nodes with installed scene and controller configuration paths."""
    share = Path(get_package_share_directory('multi_ppp_bringup'))
    # MuJoCo 장면 파일: 월드, 환경, 물체와 로봇 배치를 정의합니다.
    first = int(LaunchConfiguration('start_episode_id').perform(context))
    count = int(LaunchConfiguration('episode_count').perform(context))
    interval = float(LaunchConfiguration('episode_interval_s').perform(context))
    if not isfinite(interval) or interval < 0:
        raise ValueError('episode_interval_s must be finite and nonnegative')
    speed: float = float(LaunchConfiguration('sim_speed_factor').perform(context))
    if not isfinite(speed) or speed <= 0:
        raise ValueError('sim_speed_factor must be finite and positive')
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
    """Start the v0 simulator and both ROS controllers."""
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
    # 관절 관측과 7축 위치 제어기를 활성화한다.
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
        for name in ('joint_state_broadcaster', 'arm_position_controller')
    ]

    return [description_node, control_node, *spawners]


def generate_launch_description() -> LaunchDescription:
    """Keep MuJoCo alive after the temporary ten-episode batch ends."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'headless', default_value='false',
            description='Run MuJoCo without opening its viewer',
        ),
        DeclareLaunchArgument(
            'episode_count', default_value='10',
            description='Number of temporary episodes to run',
        ),
        DeclareLaunchArgument('sim_speed_factor', default_value='1.0',
                              description='Simulation seconds per wall second'),
        DeclareLaunchArgument('publish_camera_topics', default_value='false'),
        DeclareLaunchArgument('recognition_timeout_s', default_value='3.0'),
        DeclareLaunchArgument('max_frame_age_s', default_value='1.0'),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('start_episode_id', default_value='1'),
        DeclareLaunchArgument('episode_interval_s', default_value='0.0',
                              description='Wall seconds between completed and next episode'),
        DeclareLaunchArgument('layouts_file', default_value='',
                              description='Replay saved layouts.csv instead of generating XY'),
        OpaqueFunction(function=launch_setup),
    ])
