"""설치된 v0 MoveIt 계획 서버의 설정과 종료를 이동 명령 없이 검사한다."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import pytest

if shutil.which("ros2") is None:
    pytest.skip("ROS 2 환경 필요", allow_module_level=True)

import rclpy
from moveit_msgs.msg import MotionPlanResponse, MoveItErrorCodes, PlanningSceneComponents, RobotState
from moveit_msgs.srv import (
    ApplyPlanningScene, GetGroupUrdf, GetPlanningScene, GetPositionFK, GetPositionIK,
    GetStateValidity, QueryPlannerInterfaces,
)
from rclpy.action import get_action_names_and_types
from rclpy.node import Node
from rclpy.parameter import parameter_value_to_python
from rclpy.parameter_client import AsyncParameterClient
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from src.multi_ppp_application.multi_ppp_application.planning_obstacles import (
    Obstacle, build_obstacles,
)
from src.multi_ppp_application.multi_ppp_application.planning_scene import planning_scene_diff
from src.multi_ppp_application.multi_ppp_application.s1_planning import (
    S1Planner, _check_points, _checked_path,
)

if TYPE_CHECKING:
    from src.vision_targets import Target

# 6-5-1에서 확인한 팔의 관절 순서와 대기 자세다.
ARM_JOINTS: tuple[str, ...] = (
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
)
STANDBY_RAD: tuple[float, ...] = (
    1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357,
)
OPEN_RAD: float = 0.15

# P1-C1의 병목 중심에서 월드 +Z로 45 mm 위가 S1 접근 목표다. 시험 비교에만 쓴다.
P1_NECK_M: tuple[float, float, float] = (0.18399984, -0.07437967, 0.118)
APPROACH_HEIGHT_M: float = 0.045
TARGET_M: np.ndarray = np.add(P1_NECK_M, (0.0, 0.0, APPROACH_HEIGHT_M))
# 롤·피치·요 (0°, 0°, −90°)를 나타내는 회전 행렬이다.
TARGET_ROTATION: np.ndarray = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# 6-5-2-D에서 합의한 역기구학 검산 기준이다. S1의 이동 허용 오차와는 다르다.
MAX_POSITION_ERROR_MM: float = 0.1
MAX_ROTATION_ERROR_DEG: float = 0.1
# KDL은 같은 시작 자세에서도 가끔 실패한다. 기본 0.05초 대신 1초를 주고 세 번까지 푼다.
IK_TIMEOUT_S: int = 1
IK_ATTEMPTS: int = 3
MUJOCO_PYTHON: Path = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"


@pytest.fixture(scope="module")
def planning_client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Node]:
    """격리된 ROS 환경에서 서버를 시작하고 시험 후 자식 프로세스의 종료까지 확인한다.

    Args:
        tmp_path_factory: pytest가 제공하는 임시 폴더 생성기. 예: pytest의 tmp_path_factory.

    Yields:
        서버에 질의할 ROS 노드. 예: 이름이 check_move_group인 노드.

    Raises:
        OSError: 시험 로그를 열거나 ROS 런처를 실행할 수 없는 경우.
        AssertionError: 계획 서버가 준비되지 않거나 비정상 종료한 경우.
        subprocess.TimeoutExpired: 종료 신호를 보낸 뒤에도 런처가 계속 실행되는 경우.
    """
    # 기존 회차 시험이 쓰는 도메인 20~89와 겹치지 않도록 분리한다.
    folder: Path = tmp_path_factory.mktemp("move_group")
    log = folder / "launch.log"
    with pytest.MonkeyPatch.context() as env, log.open("w") as output:
        env.setenv("ROS_DOMAIN_ID", str(90 + os.getpid() % 10))
        env.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        command = ["ros2", "launch", "multi_ppp_moveit_config", "move_group.launch.py"]
        server = subprocess.Popen(command, cwd=folder, stdout=output, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            rclpy.init()
            node = rclpy.create_node("check_move_group")
            try:
                query = node.create_client(QueryPlannerInterfaces, "/query_planner_interface")
                assert query.wait_for_service(timeout_sec=20), log.read_text()
                yield node
            finally:
                node.destroy_node()
                rclpy.shutdown()
        finally:
            # 런처 자체가 0을 반환해도 move_group에서 종료 오류가 날 수 있다.
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
                raise
        result = log.read_text()
        assert server.returncode == 0 and "process has finished cleanly" in result, result
        assert "kinematics.kdl_kinematics_plugin" in result, result


def test_arm_model_and_planner(planning_client: Node) -> None:
    """MoveIt이 팔 6축과 고정 TCP를 읽고 OMPL의 RRTConnect를 제공하는지 확인한다."""
    # Given: 서버가 제공하는 그룹 모델과 플래너 조회 서비스를 준비한다.
    model = planning_client.create_client(GetGroupUrdf, "/get_urdf")
    query = planning_client.create_client(QueryPlannerInterfaces, "/query_planner_interface")
    assert model.wait_for_service(timeout_sec=5)
    assert query.wait_for_service(timeout_sec=5)

    # When: 파일 대신 실행 중인 서버에 arm 그룹과 플래너 목록을 요청한다.
    group = model.call_async(GetGroupUrdf.Request(group_name="arm"))
    planners = query.call_async(QueryPlannerInterfaces.Request())
    for future in (group, planners):
        rclpy.spin_until_future_complete(planning_client, future, timeout_sec=5)
        assert future.done()

    # Then: 그리퍼 구동축은 제외되며 목표 링크가 파지 중심까지 이어진다.
    robot = ET.fromstring(group.result().urdf_string)
    active = {j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"}
    assert active == set(ARM_JOINTS)
    assert robot.find("link[@name='base']") is not None
    assert robot.find("joint[@type='fixed']/child[@link='gripper_tcp']") is not None
    assert any(p.name == "OMPL" and "arm[RRTConnect]" in p.planner_ids
               for p in planners.result().planner_interfaces)


def test_planning_limits_and_execution(planning_client: Node) -> None:
    """팔의 공통 한도와 KDL 설정이 적용되고 궤적 실행은 차단되는지 확인한다."""
    # Given: S1의 요청 배율을 곱하기 전 공통 한도를 사용한다.
    expected: dict[str, str | bool | float] = {
        "allow_trajectory_execution": False,
        "moveit_manage_controllers": False,
        "robot_description_kinematics.arm.kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
        "ompl.arm.default_planner_config": "RRTConnect",
        "ompl.planner_configs.RRTConnect.type": "geometric::RRTConnect",
    }
    for joint in ARM_JOINTS:
        prefix = f"robot_description_planning.joint_limits.{joint}"
        expected[f"{prefix}.has_velocity_limits"] = True
        expected[f"{prefix}.max_velocity"] = 2.618
        expected[f"{prefix}.has_acceleration_limits"] = True
        expected[f"{prefix}.max_acceleration"] = 3.491

    # When: 서버가 실제로 받은 매개변수와 ROS 액션 목록을 조회한다.
    client = AsyncParameterClient(planning_client, "/move_group")
    assert client.wait_for_services(timeout_sec=5)
    response = client.get_parameters(list(expected))
    rclpy.spin_until_future_complete(planning_client, response, timeout_sec=5)
    assert response.done()
    actions = dict(get_action_names_and_types(planning_client))

    # Then: 공통 한도와 설정이 일치하고 독립 실행 액션이 없다.
    for name, value in zip(expected, response.result().values, strict=True):
        assert parameter_value_to_python(value) == expected[name], name
    assert "/move_action" in actions
    assert "/execute_trajectory" not in actions


@pytest.mark.parametrize("angle_rad, valid", [(0.15, True), (-0.2, False)])
def test_standby_self_collision(planning_client: Node, angle_rad: float, valid: bool) -> None:
    """열린 대기 자세는 유효하고 양쪽 손가락 구동부 사이의 메시 겹침은 검출한다."""
    # Given: 팔은 대기 자세로 두고 그리퍼 각도만 바꾼다.
    client = planning_client.create_client(GetStateValidity, "/check_state_validity")
    assert client.wait_for_service(timeout_sec=5)
    request = GetStateValidity.Request()
    joints = request.robot_state.joint_state
    joints.name = [*ARM_JOINTS, "gripper_controller"]
    joints.position = [*STANDBY_RAD, angle_rad]

    # When: 로봇에 명령을 보내지 않고 충돌 여부만 질의한다.
    response = client.call_async(request)
    rclpy.spin_until_future_complete(planning_client, response, timeout_sec=5)
    assert response.done()

    # Then: 같은 손가락의 연결부만 제외하고 좌우 사이의 충돌은 유지한다.
    state: GetStateValidity.Response = response.result()
    assert state.valid == valid, state.contacts
    if not valid:
        assert any({c.contact_body_1, c.contact_body_2} == {"gripper_left3", "gripper_right3"}
                   for c in state.contacts)


def solve_approach(node: Node, lower_m: float = 0.0, avoid_collisions: bool = True) -> RobotState:
    """대기 자세에서 시작해 P1-C1 접근 목표에 맞는 관절각을 구한다(역기구학).

    Args:
        node: 계획 서버에 질의할 ROS 노드. 예: `planning_client` 픽스처가 만든 노드.
        lower_m: 접근 목표에서 아래로 내릴 거리(m). 예: `0.045`는 S2의 파지 높이다.
        avoid_collisions: 충돌하는 해를 버릴지 여부. 예: 일부러 부딪힐 때는 `False`다.

    Returns:
        그리퍼 각도까지 담긴 로봇 상태. 예: 첫 번째 팔 관절은 약 `1.366` rad다.

    Raises:
        AssertionError: 서비스가 없거나 정해진 횟수 안에 해를 찾지 못한 경우.
    """
    client = node.create_client(GetPositionIK, "/compute_ik")
    assert client.wait_for_service(timeout_sec=5)
    request = GetPositionIK.Request()
    query = request.ik_request
    query.group_name = "arm"
    query.avoid_collisions = avoid_collisions
    query.timeout.sec = IK_TIMEOUT_S
    query.robot_state.joint_state.name = [*ARM_JOINTS, "gripper_controller"]
    query.robot_state.joint_state.position = [*STANDBY_RAD, OPEN_RAD]
    query.pose_stamped.header.frame_id = "base"
    pose = query.pose_stamped.pose
    pose.position.x, pose.position.y, pose.position.z = map(float, TARGET_M)
    pose.position.z -= lower_m
    pose.orientation.z, pose.orientation.w = -math.sqrt(0.5), math.sqrt(0.5)

    for _ in range(IK_ATTEMPTS):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5)
        assert future.done()
        if future.result().error_code.val == 1:
            return future.result().solution
    pytest.fail(f"역기구학을 {IK_ATTEMPTS}번 모두 풀지 못함")


def moveit_tcp_pose(node: Node, state: RobotState) -> tuple[np.ndarray, np.ndarray]:
    """MoveIt의 순기구학으로 관절각에서 손끝 자세를 구한다.

    Args:
        node: 계획 서버에 질의할 ROS 노드. 예: `planning_client` 픽스처가 만든 노드.
        state: 관절각이 담긴 로봇 상태. 예: `solve_approach()`의 반환값.

    Returns:
        `(위치, 방향)`. 위치는 `base` 기준 `[x, y, z]`(m), 방향은 3×3 회전 행렬이다.
        예: P1-C1 접근 자세의 위치는 약 `[0.184, -0.074, 0.163]`이다.

    Raises:
        AssertionError: 서비스가 없거나 제한시간 안에 응답하지 않은 경우.
    """
    client = node.create_client(GetPositionFK, "/compute_fk")
    assert client.wait_for_service(timeout_sec=5)
    request = GetPositionFK.Request(fk_link_names=["gripper_tcp"], robot_state=state)
    request.header.frame_id = "base"
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5)
    assert future.done()
    pose = future.result().pose_stamped[0].pose
    q = pose.orientation
    # 단위 사원수(회전을 나타내는 숫자 4개)를 회전 행렬로 바꾼다.
    v = np.array([q.x, q.y, q.z])
    cross = np.array([[0, -q.z, q.y], [q.z, 0, -q.x], [-q.y, q.x, 0]])
    rotation = (q.w**2 - v @ v) * np.eye(3) + 2 * np.outer(v, v) + 2 * q.w * cross
    return np.array([pose.position.x, pose.position.y, pose.position.z]), rotation


def assert_reaches_target(position_m: np.ndarray, rotation: np.ndarray) -> None:
    """손끝 자세가 접근 목표와 합의한 오차 안에서 일치하는지 확인한다.

    Args:
        position_m: 손끝의 `[x, y, z]` 위치(m). 예: `np.array([0.184, -0.0744, 0.163])`.
        rotation: 손끝 방향을 나타내는 3×3 회전 행렬. 예: `TARGET_ROTATION`.

    Raises:
        AssertionError: 위치가 0.1 mm 또는 방향이 0.1°보다 많이 벗어난 경우.
    """
    error_mm = 1000 * np.linalg.norm(position_m - TARGET_M)
    # 두 방향 사이의 최소 회전각이다. 작은 각도에서도 정확하도록 행렬 차이로 구한다.
    half_sine = np.linalg.norm(rotation - TARGET_ROTATION) / (2 * math.sqrt(2))
    error_deg = math.degrees(2 * math.asin(min(1.0, half_sine)))
    assert error_mm <= MAX_POSITION_ERROR_MM
    assert error_deg <= MAX_ROTATION_ERROR_DEG


def test_approach_inverse_kinematics(planning_client: Node) -> None:
    """P1-C1 접근 목표의 역기구학 해가 MoveIt과 MuJoCo 양쪽에서 목표 자세로 돌아온다."""
    if not MUJOCO_PYTHON.exists():
        pytest.skip("MuJoCo 대조에 uv sync로 만든 .venv 필요")
    # Given: 서버가 쓰는 팔 관절의 위치 한도를 읽는다.
    model = planning_client.create_client(GetGroupUrdf, "/get_urdf")
    assert model.wait_for_service(timeout_sec=5)
    group = model.call_async(GetGroupUrdf.Request(group_name="arm"))
    rclpy.spin_until_future_complete(planning_client, group, timeout_sec=5)
    robot = ET.fromstring(group.result().urdf_string)

    # When: 자체 충돌이 없는 해를 구하고 MuJoCo에서도 같은 관절각의 손끝을 계산한다.
    state = solve_approach(planning_client)
    angles_rad = dict(zip(state.joint_state.name, state.joint_state.position, strict=True))
    arm_rad = [angles_rad[name] for name in ARM_JOINTS]
    script = MUJOCO_PYTHON.parents[2] / "scripts" / "print_tcp_pose.py"
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    command = [str(MUJOCO_PYTHON), str(script), "--", *map(str, arm_rad)]
    output = subprocess.run(command, env=env, capture_output=True, text=True, check=True, timeout=30)
    mujoco_pose = json.loads(output.stdout)

    # Then: 팔은 한도 안에 있고 그리퍼는 열려 있으며 두 모델의 손끝이 목표와 일치한다.
    for name, angle_rad in zip(ARM_JOINTS, arm_rad, strict=True):
        limit = robot.find(f"joint[@name='{name}']/limit")
        assert limit is not None
        assert float(limit.attrib["lower"]) <= angle_rad <= float(limit.attrib["upper"]), name
    assert angles_rad["gripper_controller"] == pytest.approx(OPEN_RAD)
    assert_reaches_target(*moveit_tcp_pose(planning_client, state))
    assert_reaches_target(np.array(mujoco_pose["position_m"]), np.array(mujoco_pose["rotation"]))


@pytest.fixture(scope="module")
def camera_targets() -> tuple[Target, Target]:
    """P1-C1 장면을 촬영하고 같은 두 영상에서 목표와 주변 물체의 위치를 구한다.

    Returns:
        집을 병과 배치부의 추정값 쌍. 예: 첫 항목의 병목 높이는 0.118 m다.

    Raises:
        ValueError: 시험 장면이나 보정 정보가 잘못된 경우.
    """
    packages = sorted(MUJOCO_PYTHON.parents[1].glob("lib/python*/site-packages"))
    if not packages:
        pytest.skip("촬영에 uv sync로 만든 .venv 필요")
    # 작업 노드의 open_camera()처럼 ROS 환경에 MuJoCo 패키지 경로를 덧붙인다.
    sys.path.append(str(packages[0]))
    os.environ.setdefault("MUJOCO_GL", "egl")
    from test_planning_obstacles import estimate, make_scene, take_photos

    from src.calibration import Calibration

    model, data = make_scene(0)
    return estimate(take_photos(model, data), Calibration(model))


@pytest.fixture(scope="module")
def obstacles(camera_targets: tuple[Target, Target]) -> list[Obstacle]:
    """촬영 결과로 경로를 계획할 때 피해야 하는 물체를 만든다.

    Args:
        camera_targets: 투입부와 배치부의 영상 추정값. 예: `camera_targets` 픽스처의 결과.

    Returns:
        안전 여유를 더한 장애물 20개. 예: 마지막 항목은 집을 병의 병목이다.

    Raises:
        ValueError: 영상에서 물체를 찾을 수 없거나 박스가 벨트 밖에 있는 경우.
    """
    return build_obstacles(*camera_targets)


def register(node: Node, items: list[Obstacle]) -> GetPlanningScene.Response:
    """계획 서버의 장애물을 모두 바꾸고, 서버에 실제로 등록된 결과를 다시 읽는다.

    Args:
        node: 계획 서버에 질의할 ROS 노드. 예: `planning_client` 픽스처가 만든 노드.
        items: 새로 등록할 장애물. 예: 빈 목록을 넣으면 모두 지운다.

    Returns:
        서버가 알려 준 계획 환경. 예: 20개를 넣으면 등록된 물체도 20개다.

    Raises:
        AssertionError: 서비스가 없거나 서버가 등록을 거부한 경우.
    """
    read = node.create_client(GetPlanningScene, "/get_planning_scene")
    apply = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    assert read.wait_for_service(timeout_sec=5) and apply.wait_for_service(timeout_sec=5)
    parts = PlanningSceneComponents
    request = GetPlanningScene.Request()
    request.components.components = (
        parts.ALLOWED_COLLISION_MATRIX | parts.WORLD_OBJECT_NAMES | parts.WORLD_OBJECT_GEOMETRY)
    current = read.call_async(request)
    rclpy.spin_until_future_complete(node, current, timeout_sec=5)
    diff = planning_scene_diff(items, current.result().scene)
    applied = apply.call_async(ApplyPlanningScene.Request(scene=diff))
    rclpy.spin_until_future_complete(node, applied, timeout_sec=5)
    assert applied.result().success
    after = read.call_async(request)
    rclpy.spin_until_future_complete(node, after, timeout_sec=5)
    return after.result()


def check_state(node: Node, state: RobotState) -> GetStateValidity.Response:
    """로봇에 명령을 보내지 않고 한 자세의 충돌 여부만 묻는다.

    Args:
        node: 계획 서버에 질의할 ROS 노드. 예: `planning_client` 픽스처가 만든 노드.
        state: 관절각이 담긴 로봇 상태. 예: `solve_approach()`의 반환값.

    Returns:
        충돌 여부와 닿은 물체 쌍. 예: 충돌이 없으면 `valid`가 `True`다.

    Raises:
        AssertionError: 서비스가 없거나 제한시간 안에 응답하지 않은 경우.
    """
    client = node.create_client(GetStateValidity, "/check_state_validity")
    assert client.wait_for_service(timeout_sec=5)
    future = client.call_async(GetStateValidity.Request(robot_state=state))
    rclpy.spin_until_future_complete(node, future, timeout_sec=5)
    assert future.done()
    return future.result()


def test_registered_obstacles_keep_start_and_goal_free(
    planning_client: Node, obstacles: list[Obstacle],
) -> None:
    """추정한 장애물이 그대로 등록되고, 대기 자세와 P1-C1 접근 자세는 충돌이 없다."""
    # Given: 대기 자세와, 회차가 바뀐 상황을 만들기 위한 이전 장애물을 준비한다.
    standby = RobotState()
    standby.joint_state.name = [*ARM_JOINTS, "gripper_controller"]
    standby.joint_state.position = [*STANDBY_RAD, OPEN_RAD]
    old = Obstacle("old_episode", obstacles[0].shape, (0.1, 0.1, 0.1), (0.3, 0.3, 0.3))
    register(planning_client, [old])

    # When: 이번 회차의 장애물로 바꾸고 두 자세의 충돌을 확인한다.
    scene = register(planning_client, obstacles).scene
    states = [standby, solve_approach(planning_client)]
    results = [check_state(planning_client, state) for state in states]

    # Then: 이전 장애물은 사라지고 이름, 위치, 크기가 일치하며 두 자세가 모두 유효하다.
    registered = {item.id: item for item in scene.world.collision_objects}
    assert set(registered) == {item.name for item in obstacles}
    for item in obstacles:
        center = registered[item.name].pose.position
        assert (center.x, center.y, center.z) == pytest.approx(item.center_m)
        assert list(registered[item.name].primitives[0].dimensions) == pytest.approx(item.size_m)
    assert all(result.valid for result in results), [result.contacts for result in results]


def test_pose_inside_bottle_is_rejected(planning_client: Node, obstacles: list[Obstacle]) -> None:
    """병 몸통과 겹치는 자세는 충돌로 잡히고, 그 병만 지우면 통과한다."""
    # Given: 손끝을 병목보다 40 mm 아래로 내려 몸통과 겹치는 자세를 일부러 만든다.
    state = solve_approach(planning_client, lower_m=0.085, avoid_collisions=False)

    # When: 같은 자세를 병이 있을 때와 집을 병만 지웠을 때 각각 확인한다.
    register(planning_client, obstacles)
    blocked = check_state(planning_client, state)
    register(planning_client, [item for item in obstacles if not item.name.startswith("target_")])
    cleared = check_state(planning_client, state)

    # Then: 충돌 원인은 집을 병이며 다른 물체 때문에 걸린 것이 아니다.
    touched = {name for c in blocked.contacts for name in (c.contact_body_1, c.contact_body_2)}
    assert not blocked.valid
    assert "target_body" in touched
    assert cleared.valid, cleared.contacts


def test_s1_camera_path(planning_client: Node, camera_targets: tuple[Target, Target],
                        obstacles: list[Obstacle]) -> None:
    """같은 영상에서 얻은 장애물과 목표로 열린 대기 자세부터 S1 접근 경로를 구한다."""
    # Given: 이번 회차의 카메라 추정값으로 장애물과 목표를 준비한다.
    register(planning_client, obstacles)
    pick, place = camera_targets
    planner = S1Planner(planning_client)

    # When: 실제 이동 명령 없이 팔 경로만 요청한다.
    path = planner.plan_approach(pick, place, STANDBY_RAD, 2.0)

    # Then: 대기 자세에서 시작하고 열린 채로 추정한 병목 위에 도착한다.
    assert tuple(path.joint_names) == ARM_JOINTS
    assert path.points[0].positions == pytest.approx(STANDBY_RAD)
    end = RobotState()
    end.joint_state.name = [*ARM_JOINTS, "gripper_controller"]
    end.joint_state.position = [*path.points[-1].positions, OPEN_RAD]
    position, rotation = moveit_tcp_pose(planning_client, end)
    expected_m = np.add(pick.position_m, (0.0, 0.0, APPROACH_HEIGHT_M))
    error_mm = 1000 * np.linalg.norm(position - expected_m)
    half_sine = np.linalg.norm(rotation - TARGET_ROTATION) / (2 * math.sqrt(2))
    error_deg = math.degrees(2 * math.asin(min(1.0, half_sine)))
    print(f"goal_m={expected_m} error_mm={error_mm:.6f} error_deg={error_deg:.6f}")
    assert error_mm <= MAX_POSITION_ERROR_MM
    assert error_deg <= MAX_ROTATION_ERROR_DEG
    assert "/execute_trajectory" not in dict(get_action_names_and_types(planning_client))


def test_s1_rejects_previous_scene(planning_client: Node, camera_targets: tuple[Target, Target],
                                   obstacles: list[Obstacle]) -> None:
    """이전 회차의 장애물이 남아 있으면 새 병 위치로 경로를 만들지 않는다."""
    # Given: 이전 사진의 장면을 등록하고 새 사진에서는 병이 10 mm 움직였다고 가정한다.
    register(planning_client, obstacles)
    pick, place = camera_targets
    x, y, z = pick.position_m
    moved = replace(pick, position_m=(x + 0.010, y, z))
    planner = S1Planner(planning_client)

    # When: 장면을 갱신하지 않은 상태에서 새 목표를 요청한다.
    with pytest.raises(RuntimeError) as error:
        planner.plan_approach(moved, place, STANDBY_RAD, 2.0)

    # Then: 경로 대신 어느 장애물이 다른지 알려 준다.
    assert "planning scene mismatch: target_body" in str(error.value)


def test_s1_unreachable_goal(planning_client: Node, camera_targets: tuple[Target, Target]) -> None:
    """팔이 닿지 않는 목표에서 KDL이 세 번 실패하면 궤적을 반환하지 않는다."""
    # Given: 병을 팔의 길이보다 먼 2 m 지점으로 옮긴 가상의 관측을 등록한다.
    pick, place = camera_targets
    far = replace(pick, position_m=(2.0, *pick.position_m[1:]))
    register(planning_client, build_obstacles(far, place))
    planner = S1Planner(planning_client)

    # When: 잘못된 위치에 대한 계획을 요청한다.
    with pytest.raises(RuntimeError) as error:
        planner.plan_approach(far, place, STANDBY_RAD, 2.0)

    # Then: 해를 찾지 못한 오류와 시도 횟수를 남기며 중단한다.
    assert "IK failed: code=-31 attempts=3" in str(error.value)


def test_s1_expired_deadline(planning_client: Node, camera_targets: tuple[Target, Target]) -> None:
    """남은 시간이 없으면 서비스를 요청하기 전에 중단한다."""
    # Given: 이번 회차의 계획 시간을 모두 썼다고 가정한다.
    planner = S1Planner(planning_client)

    # When: 남은 시간이 0초인 계획을 요청한다.
    with pytest.raises(TimeoutError) as error:
        planner.plan_approach(*camera_targets, STANDBY_RAD, 0.0)

    # Then: 계획에 쓸 시간이 없다는 원인을 보고한다.
    assert "deadline exceeded" in str(error.value)


@pytest.mark.parametrize("case", ["failure", "gripper"])
def test_s1_rejects_unsafe_response(case: str) -> None:
    """계획 실패 응답이나 닫힌 그리퍼로 출발하는 응답에서 궤적을 꺼내지 않는다."""
    # Given: 팔 각도는 맞지만 계획이 실패했거나 그리퍼가 닫혀 있는 응답을 만든다.
    result = MotionPlanResponse()
    result.error_code.val = MoveItErrorCodes.SUCCESS
    result.trajectory_start.joint_state.name = [*ARM_JOINTS, "gripper_controller"]
    result.trajectory_start.joint_state.position = [*STANDBY_RAD, -0.2]
    if case == "failure":
        result.error_code.val = MoveItErrorCodes.PLANNING_FAILED

    # When: 궤적을 꺼내기 전에 시작 상태를 확인한다.
    with pytest.raises(RuntimeError) as error:
        _checked_path(result, STANDBY_RAD)

    # Then: 각 실패에 맞는 원인을 보고한다.
    expected = "planning failed" if case == "failure" else "gripper_controller"
    assert expected in str(error.value)


@pytest.mark.parametrize("field, value, reason", [
    ("positions", 10.0, "position limit"),
    ("velocities", 1.31, "motion limit"),
    ("accelerations", 1.746, "motion limit"),
    ("positions", float("nan"), "position limit"),
])
def test_s1_rejects_bad_waypoint(planning_client: Node, field: str, value: float, reason: str) -> None:
    """관절값이 한도를 넘거나 숫자가 아닌 중간점 하나만 있어도 경로 전체를 거부한다."""
    # Given: 실제 관절 한도와 대기 자세를 바탕으로 단순한 세 점을 만든다.
    model = planning_client.create_client(GetGroupUrdf, "/get_urdf")
    assert model.wait_for_service(timeout_sec=5)
    group = model.call_async(GetGroupUrdf.Request(group_name="arm"))
    rclpy.spin_until_future_complete(planning_client, group, timeout_sec=5)
    assert group.done()
    path = JointTrajectory(joint_names=list(ARM_JOINTS))
    for second in range(3):
        point = JointTrajectoryPoint(positions=list(STANDBY_RAD), velocities=[0.0] * 6,
                                     accelerations=[0.0] * 6)
        point.time_from_start.sec = second
        path.points.append(point)
    getattr(path.points[1], field)[0] = value

    # When: 첫 번째 축의 중간점만 바꾼 궤적을 검사한다.
    with pytest.raises(ValueError) as error:
        _check_points(path, STANDBY_RAD, group.result().urdf_string)

    # Then: 중간점의 오류가 경로 거부 원인으로 남는다.
    assert f"{reason} at point 1" in str(error.value)
