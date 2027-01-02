"""격리된 MuJoCo에서 대기 자세를 바꾸지 않고 MoveIt 실행 연결을 확인한다."""

from collections.abc import Iterator
from pathlib import Path
import os
import shutil
from time import monotonic
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pytest

if shutil.which("ros2") is None:
    pytest.skip("ROS 2 환경 필요", allow_module_level=True)

from action_msgs.msg import GoalInfo, GoalStatus, GoalStatusArray
from action_msgs.srv import CancelGoal
from moveit_msgs.action import ExecuteTrajectory
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers, SwitchController
from moveit_msgs.msg import MoveItErrorCodes, PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data
from rclpy.task import Future
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from multi_ppp_application import arm_execution
from multi_ppp_application.arm_execution import ARM_CONTROLLER, ArmExecution
from multi_ppp_application.layout_generator import layout_bounds
from multi_ppp_application.simulation_environment import SimulationEnvironment
from test_episode_runner import process, wait_for
from test_moveit_config import ARM_JOINTS, OPEN_RAD, STANDBY_RAD

# S0에서 합의한 대기 및 정지 판정과 C 단계의 제자리 궤적 길이다.
HOLD_NS: int = 500_000_000
ANGLE_TOLERANCE_RAD: float = 0.001
STOP_SPEED_RAD_S: float = 0.01
GRIPPER: str = "gripper_controller"


@pytest.fixture
def simulation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
               request: pytest.FixtureRequest) -> Iterator[Node]:
    """자동 작업 없이 MuJoCo와 실행을 허용한 MoveIt을 같은 ROS 도메인에서 시작한다.

    Args:
        tmp_path: 시험별 로그 폴더. 예: pytest의 임시 경로.
        monkeypatch: 환경 변수를 시험 뒤 복원하는 도구. 예: pytest의 monkeypatch.
        request: 시험이 지정한 배치. 예: 간접 매개변수 "P1-C1"이면 두 영역의 최솟값을 쓴다.

    Yields:
        이 시험에만 연결된 노드. 예: 이름이 check_arm_execution인 노드.

    Raises:
        OSError: 실행 파일이나 로그를 열지 못한 경우.
        AssertionError: MuJoCo의 제어기가 활성화되지 않은 경우.
        ET.ParseError: 장면 XML을 읽을 수 없는 경우.
        ValueError: 배치 범위를 계산할 수 없는 경우.
    """
    # 다른 시험과 통신하거나 자동 회차가 시작되지 않게 격리한다.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", str(100 + os.getpid() % 10))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros"))
    bringup = ["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
               "simulation_only:=true", "headless:=true", "episode_count:=1"]
    # P1-C1 배치표는 장면을 만들 때만 사용한다. 계획에는 이번 회차의 영상을 쓴다.
    if hasattr(request, "param"):
        assert request.param == "P1-C1"
        scene = Path(__file__).resolve().parents[1] / "scenes/v0.xml"
        lower, _ = layout_bounds(ET.parse(scene).getroot())
        replay = tmp_path / "p1-c1.csv"
        replay.write_text("episode_id,pickup_x,pickup_y,box_x,box_y\n1," +
                          ",".join(map(str, lower)) + "\n")
        bringup.append(f"layouts_file:={replay}")
    # 제어기 활성화를 확인한 다음에만 MoveIt 실행 서버를 시작한다.
    moveit = ["ros2", "launch", "multi_ppp_moveit_config", "move_group.launch.py",
              "allow_trajectory_execution:=true"]
    log = tmp_path / "simulation.log"
    with process(bringup, log) as simulator:
        for name in (ARM_CONTROLLER, "gripper_position_controller", "joint_state_broadcaster"):
            wait_for(simulator, log, f"Configured and activated {name}")
        with process(moveit, tmp_path / "moveit.log"):
            rclpy.init()
            node = rclpy.create_node("check_arm_execution")
            try:
                yield node
            finally:
                node.destroy_node()
                rclpy.shutdown()


def wait_result(node: Node, future: Future) -> object:
    """통신이 멈추더라도 시험이 끝나도록 응답을 제한된 시간 동안만 기다린다.

    Args:
        node: 시험 노드. 예: simulation 픽스처의 반환값.
        future: 응답이 들어올 자리. 예: 팔 실행 요청의 결과.

    Returns:
        요청의 응답. 예: 실행 성공이면 1이다.

    Raises:
        AssertionError: 10초 안에 응답이 오지 않은 경우.
        RuntimeError: 요청이 실패한 경우.
        TimeoutError: 실행기가 먼저 시간 초과를 알린 경우.
    """
    rclpy.spin_until_future_complete(node, future, timeout_sec=10)
    assert future.done()
    return future.result()


def prepare_standby(node: Node, folder: Path) -> None:
    """활성 제어기의 담당 축을 확인한 뒤 실제 S0 초기화 절차로 대기시킨다.

    Args:
        node: 시험 노드. 예: simulation 픽스처의 반환값.
        folder: 런처 로그의 상위 경로. 예: pytest가 만든 tmp_path.

    Raises:
        AssertionError: 연결이나 담당 축, 초기화 검증이 실패한 경우.
        RuntimeError: 초기화 서비스 호출이 실패한 경우.
        OSError: 배치표를 읽지 못한 경우.
        ValueError: 배치표 형식이 잘못된 경우.
    """
    layouts = list(folder.rglob("batch/layouts.csv"))
    assert len(layouts) == 1, layouts
    env = SimulationEnvironment(node, str(layouts[0]))
    deadline_s = monotonic() + 10
    while not env.connected() and monotonic() < deadline_s:
        rclpy.spin_once(node, timeout_sec=0.05)
    assert env.connected()
    response: ListControllers.Response = wait_result(
        node, env.controllers.call_async(ListControllers.Request()))
    active = {c.name: set(c.claimed_interfaces) for c in response.controller if c.state == "active"}
    assert active[ARM_CONTROLLER] == {name + "/position" for name in ARM_JOINTS}
    assert active["gripper_position_controller"] == {GRIPPER + "/position"}
    assert "arm_position_controller" not in active
    executor = rclpy.get_global_executor()
    assert wait_result(node, executor.create_task(env.prepare(1)))


def wait_for_moveit_standby(node: Node) -> None:
    """서버가 켜지고 나서 MoveIt에도 대기 자세가 반영될 때까지 기다린다.

    Args:
        node: 관절 상태를 조회할 노드. 예: simulation 픽스처의 반환값.

    Raises:
        AssertionError: 조회할 수 없거나 제한시간 안에 대기 자세가 반영되지 않은 경우.
        ValueError: 관절 이름과 위치 개수가 다른 경우.
        RuntimeError: 상태 조회가 실패한 경우.
    """
    scene = node.create_client(GetPlanningScene, "/get_planning_scene")
    assert scene.wait_for_service(timeout_sec=5)
    request = GetPlanningScene.Request()
    request.components.components = PlanningSceneComponents.ROBOT_STATE
    expected = dict(zip((*ARM_JOINTS, GRIPPER), (*STANDBY_RAD, OPEN_RAD), strict=True))
    deadline_s = monotonic() + 5
    while monotonic() < deadline_s:
        reply: GetPlanningScene.Response = wait_result(node, scene.call_async(request))
        state = reply.scene.robot_state.joint_state
        angles = dict(zip(state.name, state.position, strict=True))
        if all(angles.get(name) == pytest.approx(angle, abs=ANGLE_TOLERANCE_RAD)
               for name, angle in expected.items()):
            return
        rclpy.spin_once(node, timeout_sec=0.05)
    raise AssertionError("MoveIt has not received the standby angles")


def ready_execution(node: Node, samples: list[JointState]) -> ArmExecution:
    """두 액션 통로와 대기 자세를 확인하고 실행 직전의 정지 표본을 모은다.

    Args:
        node: 실행할 시험 노드. 예: simulation 픽스처의 반환값.
        samples: 관절 각도(rad)와 속도(rad/s)를 받을 목록. 예: 빈 리스트.

    Returns:
        검증한 궤적을 한 번만 보낼 실행기. 예: ArmExecution 객체.

    Raises:
        AssertionError: 서버, 관절 상태 또는 연속 정지 구간을 확인하지 못한 경우.
        RuntimeError: 상태 조회가 실패한 경우.
        KeyError: 표본에 필요한 관절이 빠진 경우.
        ValueError: 관절 이름과 상태 개수가 다른 경우.
    """
    execution = ArmExecution(node)
    assert execution.client.wait_for_server(timeout_sec=20)
    wait_for_moveit_standby(node)
    # MoveIt 서버가 먼저 열릴 수 있으므로 팔 제어기 쪽도 별도로 조회한다. 목표는 보내지 않는다.
    probe = ActionClient(node, FollowJointTrajectory, f"/{ARM_CONTROLLER}/follow_joint_trajectory")
    try:
        assert probe.wait_for_server(timeout_sec=5)
    finally:
        probe.destroy()

    # 실행할 궤적 길이만큼 정지 상태가 지속되는지 먼저 확인한다.
    node.create_subscription(JointState, "/joint_states", samples.append, qos_profile_sensor_data)
    deadline_s = monotonic() + 5
    while monotonic() < deadline_s:
        rclpy.spin_once(node, timeout_sec=0.05)
        if len(samples) >= 2:
            first, last = samples[0].header.stamp, samples[-1].header.stamp
            span_ns = (last.sec - first.sec) * 10**9 + last.nanosec - first.nanosec
            if span_ns >= HOLD_NS:
                break
    check_hold(samples)
    return execution


def hold_path(sample: JointState) -> JointTrajectory:
    """실제로 읽은 대기 각도를 시작점과 끝점에 그대로 넣는다.

    Args:
        sample: 관절 이름별 각도(rad), 속도(rad/s)가 있는 표본. 예: /joint_states 메시지.

    Returns:
        제자리 궤적. 예: 두 점의 간격은 0.5초다.

    Raises:
        KeyError: 팔 관절 중 하나라도 빠진 경우.
        ValueError: 관절 이름과 위치의 수가 다른 경우.
        AssertionError: 시작점이 대기 자세에서 벗어난 경우.
    """
    positions = dict(zip(sample.name, sample.position, strict=True))
    angles = [positions[name] for name in ARM_JOINTS]
    assert angles == pytest.approx(STANDBY_RAD, abs=ANGLE_TOLERANCE_RAD)
    assert positions[GRIPPER] == pytest.approx(OPEN_RAD, abs=ANGLE_TOLERANCE_RAD)
    path = JointTrajectory(joint_names=list(ARM_JOINTS))
    for ns in (0, HOLD_NS):
        point = JointTrajectoryPoint(positions=angles, velocities=[0.0] * 6)
        point.time_from_start.nanosec = ns
        path.points.append(point)
    return path


def check_hold(samples: list[JointState]) -> None:
    """실행 구간에서 팔과 그리퍼가 대기 상태를 벗어나지 않았는지 확인한다.

    Args:
        samples: 시간순 관절 위치와 속도 표본. 예: /joint_states 메시지들의 목록.

    Raises:
        AssertionError: 표본이 부족하거나 자세 또는 속도가 허용 범위를 넘은 경우.
        KeyError: 필요한 관절 이름이 빠진 경우.
        ValueError: 이름과 각도 또는 속도 개수가 맞지 않는 경우.
    """
    stamps = [s.header.stamp.sec * 10**9 + s.header.stamp.nanosec for s in samples]
    assert len(stamps) > 1 and stamps[-1] - stamps[0] >= HOLD_NS
    expected = dict(zip((*ARM_JOINTS, GRIPPER), (*STANDBY_RAD, OPEN_RAD), strict=True))
    max_error_rad = max_speed_rad_s = 0.0
    for sample in samples:
        positions = dict(zip(sample.name, sample.position, strict=True))
        speeds = dict(zip(sample.name, sample.velocity, strict=True))
        for name, target in expected.items():
            assert abs(positions[name] - target) <= ANGLE_TOLERANCE_RAD
            assert abs(speeds[name]) <= STOP_SPEED_RAD_S
            max_error_rad = max(max_error_rad, abs(positions[name] - target))
            max_speed_rad_s = max(max_speed_rad_s, abs(speeds[name]))
    print(f"samples={len(stamps)} span_s={(stamps[-1] - stamps[0]) * 1e-9:.3f} "
          f"max_error_rad={max_error_rad:.8f} max_speed_rad_s={max_speed_rad_s:.8f}")


def test_moveit_holds_arm(simulation: Node, tmp_path: Path) -> None:
    """대기 궤적이 실제 팔 제어기까지 전달되며 실행 중 그리퍼도 열린 채로 정지한다."""
    # Given: 같은 시뮬레이션에서 대기 자세와 팔 액션의 상태를 관측한다.
    node = simulation
    prepare_standby(node, tmp_path)
    samples: list[JointState] = []
    execution = ready_execution(node, samples)
    statuses: list[GoalStatusArray] = []
    node.create_subscription(GoalStatusArray, f"/{ARM_CONTROLLER}/follow_joint_trajectory/_action/status",
                             statuses.append, qos_profile_action_status_default)
    path = hold_path(samples[-1])
    samples.clear()

    # When: MoveIt에 0.5초 동안 같은 각도를 유지하는 궤적을 한 번만 보낸다.
    result = wait_result(node, execution.send(path))
    after = len(samples)
    deadline_s = monotonic() + 2
    while len(samples) < after + 10 and monotonic() < deadline_s:
        rclpy.spin_once(node, timeout_sec=0.05)

    # Then: 서버와 제어기가 모두 성공했고, 종료 후에도 팔과 그리퍼가 움직이지 않았다.
    assert result == MoveItErrorCodes.SUCCESS
    assert len(samples) >= after + 10
    assert any(item.status == GoalStatus.STATUS_SUCCEEDED
               for message in statuses for item in message.status_list)
    check_hold(samples)


def test_inactive_arm_fails(simulation: Node, tmp_path: Path) -> None:
    """팔 제어기를 끄면 같은 대기 궤적도 MoveIt이 성공으로 보고하지 않는다."""
    # Given: 대기 자세를 확인하고 팔 제어기만 비활성화한다.
    node = simulation
    prepare_standby(node, tmp_path)
    samples: list[JointState] = []
    execution = ready_execution(node, samples)
    path = hold_path(samples[-1])
    switch = node.create_client(SwitchController, "/controller_manager/switch_controller")
    assert switch.wait_for_service(timeout_sec=5)
    request = SwitchController.Request(deactivate_controllers=[ARM_CONTROLLER],
                                       strictness=SwitchController.Request.STRICT)
    response: SwitchController.Response = wait_result(node, switch.call_async(request))
    assert response.ok

    # When: 꺼진 팔 제어기로 제자리 궤적을 요청한다.
    result = execution.send(path)

    # Then: 실행 실패를 전달하고 같은 실행기로 재전송하지 않는다.
    with pytest.raises(RuntimeError, match="arm execution failed"):
        wait_result(node, result)
    assert "Controller is not running" in (tmp_path / "simulation.log").read_text()
    with pytest.raises(RuntimeError, match="already requested"):
        execution.send(path)


@pytest.mark.parametrize("late", [False, True])
def test_timeout_cancels_once(monkeypatch: pytest.MonkeyPatch, late: bool) -> None:
    """수락이 시간 초과 전이나 후에 도착해도 취소는 한 번만 요청하고 재전송을 막는다."""
    # Given: 응답이 오는 시점을 직접 정할 수 있게 통신과 시계를 대신한다.
    node = Mock()
    client = Mock()
    handle = Mock(accepted=True)
    acceptance: Future = Future()
    client.send_goal_async.return_value = acceptance
    monkeypatch.setattr(arm_execution, "ActionClient", Mock(return_value=client))
    execution = ArmExecution(node)
    path = JointTrajectory(joint_names=list(ARM_JOINTS), points=[JointTrajectoryPoint()])
    result = execution.send(path)
    if not late:
        acceptance.set_result(handle)

    # When: 실제 시간을 기다리지 않고 등록된 시간 초과 함수를 호출한다.
    timeout_s, on_timeout = node.create_timer.call_args.args
    on_timeout()
    if late:
        acceptance.set_result(handle)

    # Then: 뒤늦은 수락도 앞서 내린 실패 판정을 바꾸지 못한다.
    assert timeout_s == 5.0
    with pytest.raises(TimeoutError):
        result.result()
    handle.cancel_goal_async.assert_called_once_with()
    with pytest.raises(RuntimeError, match="already requested"):
        execution.send(path)
    client.send_goal_async.assert_called_once()


@pytest.mark.parametrize("case", [
    "late_acceptance", "late_success", "rejected", "missing", "wrong_id", "wrong_controller",
    "direct_interruption", "already_completed", "zero_id",
])
def test_cancel_protocol(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """요청 번호, 수락·종료 순서와 취소 응답이 달라도 정상 실행과 중단을 구분한다."""
    # Given: MoveIt과 팔 제어기의 서로 다른 목표 번호와 응답 순서를 시험에서 정한다.
    node, client = Mock(), Mock()
    moveit, controller = GoalInfo(), GoalInfo()
    moveit.goal_id.uuid[0] = 1
    controller.goal_id.uuid[0] = 2
    goal_id = bytes(controller.goal_id.uuid)
    handle = Mock(accepted=True, goal_id=moveit.goal_id)
    accepted, ack, direct, terminal = Future(), Future(), Future(), Future()
    client.send_goal_async.return_value = accepted
    handle.cancel_goal_async.return_value = ack
    handle.get_result_async.return_value = terminal
    node.create_client.return_value.call_async.return_value = direct
    monkeypatch.setattr(arm_execution, "ActionClient", Mock(return_value=client))
    execution = ArmExecution(node)
    path = JointTrajectory(joint_names=list(ARM_JOINTS), points=[JointTrajectoryPoint()])
    result = execution.send(path)
    if case != "late_acceptance":
        accepted.set_result(handle)

    # When: 중복 취소를 시도하고 취소 접수보다 종료 응답을 먼저 전달한다.
    if case == "zero_id":
        with pytest.raises(ValueError):
            execution.cancel(bytes(16))
        execution.controller_cancel.call_async.assert_not_called()
    targeted = case in ("wrong_controller", "direct_interruption", "already_completed")
    stopped = execution.cancel(goal_id if targeted else None)
    assert execution.cancel() is stopped
    if case == "late_acceptance":
        accepted.set_result(handle)
    reply = ExecuteTrajectory.Impl.GetResultService.Response()
    success = case in ("late_success", "already_completed")
    reply.status = GoalStatus.STATUS_ABORTED if targeted else GoalStatus.STATUS_CANCELED
    if success:
        reply.status = GoalStatus.STATUS_SUCCEEDED
    reply.result.error_code.val = MoveItErrorCodes.SUCCESS if success else MoveItErrorCodes.PREEMPTED
    terminal.set_result(reply)
    assert not stopped.done()
    deliver_cancel(case, execution, ack, direct, moveit, controller)

    # Then: 성공 회신이 늦게 와도 중단한 실행은 성공하지 않고 취소 요청도 한 번만 보낸다.
    handle.cancel_goal_async.assert_called_once_with()
    with pytest.raises(RuntimeError, match="interrupted"):
        result.result()
    assert stopped.done()
    if case in ("late_acceptance", "direct_interruption", "zero_id"):
        assert stopped.result() == (reply.status, MoveItErrorCodes.PREEMPTED)
    else:
        with pytest.raises(TimeoutError if case == "missing" else RuntimeError):
            stopped.result()


def deliver_cancel(case: str, execution: ArmExecution, ack: Future, direct: Future,
                   moveit: GoalInfo, controller: GoalInfo) -> None:
    """모의 취소 요청에 응답하거나 시간 초과를 일으킨다.

    Args:
        case: 재현할 상황. 예: "missing"은 응답 유실이다.
        execution: 시험 중인 실행기. 예: ArmExecution으로 만든 객체.
        ack: MoveIt 취소 응답을 넣을 자리. 예: 아직 비어 있는 Future().
        direct: 제어기 취소 응답을 넣을 자리. 예: 아직 비어 있는 Future().
        moveit: MoveIt 목표 정보. 예: 번호 첫 바이트가 1인 GoalInfo.
        controller: 제어기 목표 정보. 예: 번호 첫 바이트가 2인 GoalInfo.

    Raises:
        AssertionError: 단일 목표의 취소 요청 형식이나 시간 한도가 잘못된 경우.
    """
    if case == "missing":
        limit_s, expire = execution.node.create_timer.call_args.args
        assert limit_s == 2.0
        expire()
        ack.set_result(CancelGoal.Response(goals_canceling=[moveit]))
    elif case == "rejected":
        ack.set_result(CancelGoal.Response(return_code=CancelGoal.Response.ERROR_REJECTED))
    elif execution.controller_goal_id is not None:
        sent: CancelGoal.Request = execution.controller_cancel.call_async.call_args.args[0]
        assert sent.goal_info.goal_id == controller.goal_id
        assert sent.goal_info.stamp.sec == sent.goal_info.stamp.nanosec == 0
        ack.set_result(CancelGoal.Response(return_code=CancelGoal.Response.ERROR_GOAL_TERMINATED))
        direct.set_result(CancelGoal.Response(
            goals_canceling=[moveit if case == "wrong_controller" else controller]))
    else:
        ack.set_result(CancelGoal.Response(goals_canceling=[controller if case == "wrong_id" else moveit]))
