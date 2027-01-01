"""설치된 v0 MoveIt 계획 서버의 설정과 종료를 이동 명령 없이 검사한다."""

from collections.abc import Iterator
import os
from pathlib import Path
import shutil
import signal
import subprocess
from xml.etree import ElementTree as ET

import pytest

if shutil.which("ros2") is None:
    pytest.skip("ROS 2 환경 필요", allow_module_level=True)

import rclpy
from moveit_msgs.srv import GetGroupUrdf, GetStateValidity, QueryPlannerInterfaces
from rclpy.action import get_action_names_and_types
from rclpy.node import Node
from rclpy.parameter import parameter_value_to_python
from rclpy.parameter_client import AsyncParameterClient

# 6-5-1에서 확인한 팔의 관절 순서와 대기 자세다.
ARM_JOINTS: tuple[str, ...] = (
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
)
STANDBY_RAD: tuple[float, ...] = (
    1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357,
)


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
