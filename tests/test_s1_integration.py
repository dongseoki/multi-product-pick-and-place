"""6-5-4 상태 전이 통합, 금지 접촉 구분, 이동 중 취소와 필수 고장 주입을 검증한다."""

from __future__ import annotations

from concurrent.futures import Future as ThreadFuture
from dataclasses import replace
from pathlib import Path
import re
import shutil
from time import monotonic
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import numpy as np
import pytest

if shutil.which('ros2') is None:
    pytest.skip('ROS 2 환경 필요', allow_module_level=True)

from action_msgs.msg import GoalStatus, GoalStatusArray
from multi_ppp_interfaces.action import ExecuteTask
from multi_ppp_interfaces.msg import ProhibitedContact
from multi_ppp_interfaces.srv import CaptureScene, ObserveStandby
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data
from rclpy.task import Future
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from multi_ppp_application.arm_execution import ARM_CONTROLLER, CANCEL_TIMEOUT_S
from multi_ppp_application.behavior_state import BehaviorState
from multi_ppp_application.layout_generator import layout_bounds
from multi_ppp_application.planning_worker import PlanOutcome
from multi_ppp_application.simulation_environment import SimulationEnvironment
from multi_ppp_application.stop_tracker import ALL_JOINTS, OPEN_GRIPPER_RAD, STOP_SPEED_RAD_S
from multi_ppp_application.task_manager import StandbySample
from multi_ppp_application.task_manager_node import TaskManagerNode
from test_arm_execution import prepare_standby, ready_execution, simulation, wait_result
from test_episode_runner import isolated_domain, process, wait_for
from test_moveit_config import ARM_JOINTS, STANDBY_RAD
from test_s1_execution import snapshot

# 6-5-4-B 이후 유효한 기본 대기 관측 표본이다.
VALID_SAMPLE: StandbySample = StandbySample(
    1, 1, 10.0, 10.5, 10.25, True, True,
    (0.184, -0.074, 0.118), (0.077, 0.148, 0.123), 0.001, 0.001,
    box_center_m=(0.043, 0.183),
    placed_caps_xy_m=((0.008, 0.218), (0.078, 0.218), (0.008, 0.148)),
)


def _write_p1_c1_layout(path: Path) -> Path:
    """P1-C1 단일 회차 배치표 CSV 파일을 생성한다."""
    scene = Path(__file__).resolve().parents[1] / 'scenes' / 'v0.xml'
    lower, _ = layout_bounds(ET.parse(scene).getroot())
    csv_path = path / 'p1_c1.csv'
    csv_path.write_text(
        'episode_id,pickup_x,pickup_y,box_x,box_y\n1,' + ','.join(map(str, lower)) + '\n',
    )
    return csv_path


def _make_s1_node(monkeypatch: pytest.MonkeyPatch, s1_timeout_s: float = 2.0) -> TaskManagerNode:
    """PlanningWorker를 모킹한 격리 S1 시험 모드 TaskManagerNode를 생성한다."""
    worker = Mock()
    worker.is_busy.return_value = False
    monkeypatch.setattr(
        'multi_ppp_application.task_manager_node.PlanningWorker',
        Mock(return_value=worker),
    )
    params = [
        Parameter('require_observation', Parameter.Type.BOOL, True),
        Parameter('s1_approach_test', Parameter.Type.BOOL, True),
        Parameter('s1_timeout_s', Parameter.Type.DOUBLE, s1_timeout_s),
    ]
    orig_init = Node.__init__

    def _patched_init(self_node: Node, name: str, **kwargs: object) -> None:
        kwargs['parameter_overrides'] = params
        orig_init(self_node, name, **kwargs)

    monkeypatch.setattr(Node, '__init__', _patched_init)
    try:
        return TaskManagerNode()
    finally:
        monkeypatch.setattr(Node, '__init__', orig_init)


def _feed_still_joints(node: TaskManagerNode, start_s: float, count: int = 55) -> None:
    """4 ms 간격으로 7축 정지 관절 표본을 노드에 전달한다."""
    for idx in range(count):
        t = start_s + idx * 0.004
        msg = JointState(
            name=list(ALL_JOINTS),
            position=[*STANDBY_RAD, OPEN_GRIPPER_RAD],
            velocity=[0.0] * len(ALL_JOINTS),
        )
        msg.header.stamp.sec = int(t)
        msg.header.stamp.nanosec = int(round((t - int(t)) * 1e9))
        node._on_joint_state(msg)


def _set_sim_clock(node: TaskManagerNode, monkeypatch: pytest.MonkeyPatch, now_s: float) -> None:
    """노드의 시뮬레이션 시계 반환값을 지정 시각(초)으로 고정한다."""
    clock = Mock(ros_time_is_active=True)
    clock.now.return_value.nanoseconds = int(round(now_s * 1e9))
    monkeypatch.setattr(node, 'get_clock', lambda: clock)


def _enter_s1_on_node(node: TaskManagerNode, monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Future]:
    """TaskManagerNode를 S0에서 유효 관측으로 S1에 진입시킨다."""
    node.manager.start(1)
    node._reset_s1_state()
    node.goal_time_s = 10.0
    node.camera = Mock()
    node.camera.service_is_ready.return_value = True
    response = ObserveStandby.Response(
        episode_id=1, generation=1, start_s=10.0, now_s=10.5, captured_s=10.25,
        joints_ready=True, targets_valid=True,
        pick_m=list(VALID_SAMPLE.pick_m), place_m=list(VALID_SAMPLE.place_m),
        pick_error_m=0.001, place_error_m=0.001,
        box_center_m=list(VALID_SAMPLE.box_center_m),
        placed_caps_xy_m=[c for xy in VALID_SAMPLE.placed_caps_xy_m for c in xy],
    )
    pending: Future = Future()
    pending.set_result(response)
    node.pending = pending
    _set_sim_clock(node, monkeypatch, 10.5)
    _feed_still_joints(node, 10.48, count=6)
    goal = Mock(is_cancel_requested=False)
    done: Future = Future()
    node._tick(goal, done)
    assert node.manager.state is BehaviorState.PRE_APPROACH
    return goal, done


def test_p1_c1_s1_approach_reaches_s2(tmp_path: Path) -> None:
    """별도 S1 시험 모드에서 P1-C1 한 회차가 S0->S1->S2 전이 후 하강 없이 종료한다."""
    # Given: P1-C1 배치표와 별도 S1 시험 모드 런치 명령 준비
    layout = _write_p1_c1_layout(tmp_path)
    log_path = tmp_path / 's1_launch.log'
    command = [
        'ros2', 'launch', 'multi_ppp_bringup', 'multi_ppp_launch.py',
        'headless:=true', 'episode_count:=1', 's1_approach_test:=true',
        'sim_speed_factor:=0.5', f'layouts_file:={layout}',
    ]

    # When: 통합 런치를 실행하고 S1 시험 완료 이벤트를 기다림
    with process(command, log_path) as child:
        wait_for(child, log_path, 'event=s1_test_completed')
        output = log_path.read_text()

    # Then: 명령 1회·전송 1회·S2 진입 1회·하강 0회·S10 미기록·금지 접촉 0회 및 6-4 기준 충족
    assert 'episode=1 from=S0 to=S1' in output, output
    assert 'episode=1 from=S1 to=S2' in output, output
    assert 'from=S2 to=S3' not in output, output
    assert 'to=S10' not in output and 'event=batch_completed' not in output, output
    assert 'event=s1_test_completed trial_id=1 final_state=S2 prohibited_contact=False' in output
    assert output.count('event=s1_trajectory_sent') == 1, output
    assert 'commands=1 sends=1' in output, output

    metrics_match = re.search(
        r'event=s1_reached_metrics horiz_mm=([\d.]+) vert_mm=([\d.]+) '
        r'rot_deg=([\d.]+) gripper_rad=([\d.]+) peak_rad_s=([\d.]+) still_s=([\d.]+)',
        output,
    )
    assert metrics_match is not None, output
    horiz_mm, vert_mm, rot_deg, gripper_rad, peak_rad_s, still_s = map(float, metrics_match.groups())
    s1_match = re.search(r'event=s2_entered .*? s1_elapsed_sim_s=([\d.]+)', output)
    assert s1_match is not None, output
    s1_elapsed_s = float(s1_match.group(1))
    print(
        f'P1-C1 S1 integration: s1_elapsed_sim_s={s1_elapsed_s:.6f} '
        f'horiz_mm={horiz_mm:.6f} vert_mm={vert_mm:.6f} rot_deg={rot_deg:.6f} '
        f'gripper_rad={gripper_rad:.6f} peak_rad_s={peak_rad_s:.6f} still_s={still_s:.6f}'
    )
    assert horiz_mm <= 3.0 and vert_mm <= 5.0 and rot_deg <= 5.0
    assert abs(gripper_rad - OPEN_GRIPPER_RAD) <= 0.001
    assert peak_rad_s <= STOP_SPEED_RAD_S and still_s >= 0.2
    assert s1_elapsed_s <= 2.0


@pytest.mark.parametrize('simulation', ['P1-C1'], indirect=True)
def test_p1_c1_s1_cancel_confirms_stop_and_pause(simulation: Node, tmp_path: Path) -> None:
    """실제 MuJoCo P1-C1 이동 중 ExecuteTask 취소 시 실제 2초 안에 7축 정지와 물리 일시정지를 확인한다."""
    # Given: 격리된 MuJoCo+MoveIt 위에 카메라를 먼저 로딩한 뒤 S0 초기화를 수행한다.
    node = simulation
    layouts = list(tmp_path.rglob('batch/layouts.csv'))
    assert len(layouts) == 1
    env = SimulationEnvironment(node, str(layouts[0]))

    from multi_ppp_application.standby_observer import StandbyObserver

    observer = StandbyObserver(node, env)
    deadline = monotonic() + 30.0
    while not (observer.ready() and env.connected()) and monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    assert observer.ready() and env.connected()
    assert wait_result(node, rclpy.get_global_executor().create_task(env.prepare(1)))
    assert env.observation is not None
    expected_generation = env.observation.generation
    observer.episode = 1

    samples: list[JointState] = []
    node.create_subscription(JointState, '/joint_states', samples.append, qos_profile_sensor_data)
    statuses: list[GoalStatusArray] = []
    node.create_subscription(
        GoalStatusArray, f'/{ARM_CONTROLLER}/follow_joint_trajectory/_action/status',
        statuses.append, qos_profile_action_status_default,
    )

    # 별도 프로세스로 S1 시험 모드 task_runner를 띄워 ExecuteTask Action 전체 경로를 검증한다.
    # simulation 픽스처는 기본 배속(1.0)이므로 CPU EGL 렌더링 지연을 피할 관측 여유를 준다.
    server_log = tmp_path / 'task_runner_cancel.log'
    cmd = [
        'ros2', 'run', 'multi_ppp_application', 'task_runner', '--ros-args',
        '-p', 'require_observation:=true', '-p', 'use_sim_time:=true',
        '-p', 's1_approach_test:=true', '-p', 's1_timeout_s:=4.0',
        '-p', 'max_frame_age_s:=4.0', '-p', 'recognition_timeout_s:=8.0',
    ]
    client = ActionClient(node, ExecuteTask, 'execute_task')
    try:
        with process(cmd, server_log):
            assert client.wait_for_server(timeout_sec=10)
            feedbacks: list[tuple[str, str]] = []
            send_future = client.send_goal_async(
                ExecuteTask.Goal(episode_id=1),
                feedback_callback=lambda m: feedbacks.append(
                    (m.feedback.previous_state, m.feedback.current_state)),
            )
            goal_handle = wait_result(node, send_future)
            assert goal_handle.accepted
            result_future = goal_handle.get_result_async()

            # When: 팔 제어기가 실제 실행 중이고 팔이 움직이기 시작하면 ExecuteTask 취소 요청
            move_deadline = monotonic() + 15.0
            canceled_sent = False
            cancel_begin_s = 0.0
            while monotonic() < move_deadline and not result_future.done():
                rclpy.spin_once(node, timeout_sec=0.01)
                if not canceled_sent and statuses and statuses[-1].status_list:
                    active = [s for s in statuses[-1].status_list
                              if s.status == GoalStatus.STATUS_EXECUTING]
                    if active and samples:
                        vel = [abs(v) for v in samples[-1].velocity[:6]]
                        if max(vel) > STOP_SPEED_RAD_S:
                            cancel_begin_s = monotonic()
                            cancel_ack = goal_handle.cancel_goal_async()
                            canceled_sent = True
            assert canceled_sent, server_log.read_text()
            wait_result(node, cancel_ack)
            final = wait_result(node, result_future)

            # 회차 관리자 역할로 남은 마감 시간 안에 MuJoCo 일시정지와 동일 세대 시각 불변 확인
            shared_deadline = min(
                cancel_begin_s + CANCEL_TIMEOUT_S,
                monotonic() + max(0.0, final.result.stop_deadline_remaining_s),
            )
            paused_frame = wait_result(
                node,
                rclpy.get_global_executor().create_task(
                    env.pause_and_verify(expected_generation, shared_deadline)),
            )
            wall_s = monotonic() - cancel_begin_s

        # Then: 실제 2초 이내 취소·7축 정지·물리 일시정지가 모두 확인되고 S2 진입은 차단됨
        assert final.status == GoalStatus.STATUS_CANCELED
        assert final.result.stop_confirmed is True
        assert wall_s <= CANCEL_TIMEOUT_S
        assert paused_frame.generation == expected_generation and not paused_frame.prohibited_contact
        assert ('S1', 'S2') not in feedbacks and ('S2', 'S3') not in feedbacks
        print(f'S1 integrated cancel: wall_s={wall_s:.4f} paused_s={paused_frame.time_s:.4f}')
    finally:
        observer.close()
        client.destroy()


@pytest.mark.parametrize('simulation', ['P1-C1'], indirect=True)
def test_standby_monitor_distinguishes_prohibited_contact(simulation: Node, tmp_path: Path) -> None:
    """물리 플러그인이 무접촉 대기, 대상 병 몸통 금지 접촉과 토픽 알림을 정확히 구분·보존한다."""
    # Given: 격리 MuJoCo 장면에서 P1-C1 대기 상태를 초기화하고 금지 접촉 토픽을 구독
    node = simulation
    prepare_standby(node, tmp_path)
    alerts: list[ProhibitedContact] = []
    node.create_subscription(ProhibitedContact, '/simulation/prohibited_contact', alerts.append, 10)
    samples: list[JointState] = []
    ready_execution(node, samples)

    # When: 대기 상태에서 스냅샷과 50 Hz 금지 접촉 알림을 확인
    deadline = monotonic() + 2.0
    while not alerts and monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
    clean_frame = snapshot(node)

    # Then: 대기 상태에서는 금지 접촉과 박스 벽 접촉이 모두 False
    assert alerts and alerts[-1].generation == 1 and not alerts[-1].prohibited_contact
    assert not clean_frame.prohibited_contact
    assert not clean_frame.print_contact
    assert not clean_frame.neighboring_bottle_contact
    assert not clean_frame.box_wall_contact

    # Given: 손가락이 대상 병 몸통(bottle_body)에 닿도록 병 쪽으로 내려가는 짧은 궤적 준비
    from test_moveit_config import solve_approach

    collide_state = solve_approach(node, lower_m=0.085, avoid_collisions=False)
    angles_map = dict(zip(collide_state.joint_state.name, collide_state.joint_state.position, strict=True))
    goal_rad = [angles_map[name] for name in ARM_JOINTS]
    start_map = dict(zip(samples[-1].name, samples[-1].position, strict=True))
    start_rad = [start_map[name] for name in ARM_JOINTS]
    path = JointTrajectory(joint_names=list(ARM_JOINTS))
    p0 = JointTrajectoryPoint(positions=start_rad, velocities=[0.0] * 6)
    p1 = JointTrajectoryPoint(positions=goal_rad, velocities=[0.0] * 6)
    p1.time_from_start.nanosec = 500_000_000
    path.points = [p0, p1]
    arm_pub = node.create_publisher(JointTrajectory, f'/{ARM_CONTROLLER}/joint_trajectory', 1)
    pub_deadline = monotonic() + 5.0
    while arm_pub.get_subscription_count() == 0 and monotonic() < pub_deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
    assert arm_pub.get_subscription_count() > 0

    # When: 병 몸통과 겹치는 위치로 팔을 이동시켜 실제 물리 접촉을 유발
    arm_pub.publish(path)
    hit_deadline = monotonic() + 5.0
    while monotonic() < hit_deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
        if any(a.generation == 1 and a.prohibited_contact for a in alerts):
            break
    hit_frame = snapshot(node)
    hit_alerts = [a for a in alerts if a.generation == 1 and a.prohibited_contact]

    # Then: PRINT 금지 접촉과 최초 세대·시각·접촉쌍(bottle_body 포함)이 보존되고 박스 벽 접촉과 구분됨
    assert hit_alerts, 'expected prohibited contact alert on bottle_body hit'
    assert hit_frame.prohibited_contact and hit_frame.print_contact
    assert not hit_frame.box_wall_contact
    assert hit_frame.first_prohibited_generation == 1
    assert hit_frame.first_prohibited_reason == 'PRINT'
    assert 'bottle_body' in (hit_frame.first_prohibited_geom_1, hit_frame.first_prohibited_geom_2)
    assert hit_alerts[-1].reason == 'PRINT'
    assert hit_alerts[-1].first_time_s == pytest.approx(hit_frame.first_prohibited_time_s)


@pytest.mark.parametrize('failure_case', [
    'ik_failure', 'plan_failure', 'stale_plan', 'prohibited_contact', 'missing_joints_timeout',
])
def test_s1_node_fault_injection_cases(monkeypatch: pytest.MonkeyPatch, failure_case: str) -> None:
    """TaskManagerNode가 IK·계획 실패, 지연 계획, 금지 접촉, 관절 누락 시간 초과를 모두 차단한다."""
    # Given: S1에 진입한 격리 TaskManagerNode와 모의 계획 Future 준비
    rclpy.init()
    node = _make_s1_node(monkeypatch, s1_timeout_s=2.0)
    try:
        plan_future: ThreadFuture[PlanOutcome] = ThreadFuture()
        node.planning_worker.submit.return_value = plan_future
        goal, done = _enter_s1_on_node(node, monkeypatch)

        # S1 첫 주기에 계획 워커로 접근 명령이 1회 제출된다.
        _set_sim_clock(node, monkeypatch, 10.52)
        node._tick(goal, done)
        assert node.s1_command_count == 1
        assert node.s1_send_count == 0

        # When: 각 고장 조건을 주입하고 주기를 진행
        if failure_case == 'ik_failure':
            _feed_still_joints(node, 10.78, count=6)
            plan_future.set_result(PlanOutcome(1, 1, 1, error='IK failed: code=-31 attempts=3'))
            _set_sim_clock(node, monkeypatch, 10.80)
            node._tick(goal, done)
            # Then: 궤적 전송 0회로 즉시 S11 중단 및 정지 확인 완료
            assert done.done() and node.manager.state is BehaviorState.STOP
            assert 'IK failed' in node.manager.failure
            assert node.s1_send_count == 0 and node.stop_confirmed
        elif failure_case == 'plan_failure':
            _feed_still_joints(node, 10.78, count=6)
            plan_future.set_result(PlanOutcome(1, 1, 1, error='planning failed: code=-1'))
            _set_sim_clock(node, monkeypatch, 10.80)
            node._tick(goal, done)
            assert done.done() and node.manager.state is BehaviorState.STOP
            assert 'planning failed' in node.manager.failure
            assert node.s1_send_count == 0 and node.stop_confirmed
        elif failure_case == 'stale_plan':
            # 이전 회차(episode_id=0, request_id=0)의 지연 계획 응답 도착
            dummy_path = JointTrajectory(joint_names=list(ARM_JOINTS), points=[
                JointTrajectoryPoint(positions=list(STANDBY_RAD)),
            ])
            plan_future.set_result(PlanOutcome(0, 0, 1, path=dummy_path))
            _set_sim_clock(node, monkeypatch, 10.80)
            node._tick(goal, done)
            # Then: 이전 회차 결과는 폐기되어 전송 0회, S2 전이 차단
            assert node.s1_send_count == 0
            assert node.manager.state is BehaviorState.PRE_APPROACH
        elif failure_case == 'prohibited_contact':
            # 실행 성공 + 도달·정지 완료와 같은 세대의 금지 접촉이 동시에 도착
            node.s1_exec_state = node.s1_exec_state.__class__.SUCCEEDED
            node.kinematics = Mock()
            node.kinematics.tcp_pose.return_value = (
                np.array([0.184, -0.074, 0.163]),
                np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            )
            node.stop_tracker.start_window(10.50)
            _feed_still_joints(node, 10.504, count=55)
            node._on_prohibited_contact(ProhibitedContact(
                generation=1, prohibited_contact=True, first_time_s=10.70,
                reason='PRINT', geom_1='gripper_left1', geom_2='bottle_body',
            ))
            _set_sim_clock(node, monkeypatch, 10.72)
            node._tick(goal, done)
            # Then: S2 대신 S11 중단 우선
            assert done.done() and node.manager.state is BehaviorState.STOP
            assert 'PRINT' in node.manager.failure
            assert node.stop_confirmed
        elif failure_case == 'missing_joints_timeout':
            # 실행 성공했으나 최신 관절 표본이 20 ms를 초과해 만료된 상태
            node.s1_exec_state = node.s1_exec_state.__class__.SUCCEEDED
            node.kinematics = Mock()
            node.kinematics.tcp_pose.return_value = (
                np.array([0.184, -0.074, 0.163]),
                np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            )
            node.stop_tracker.start_window(10.50)
            _feed_still_joints(node, 10.504, count=55)
            # 마지막 표본 10.720초 대비 10.800초(나이 80 ms > 20 ms) -> 전이 보류
            _set_sim_clock(node, monkeypatch, 10.80)
            node._tick(goal, done)
            assert not done.done() and node.manager.state is BehaviorState.PRE_APPROACH
            # 12.50초(S1 2.0초 초과) -> S11 중단
            _set_sim_clock(node, monkeypatch, 12.50)
            node._tick(goal, done)
            assert node.manager.state is BehaviorState.STOP
            assert node.manager.failure == 'S1 approach timeout'
    finally:
        node.close()
        node.server.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
