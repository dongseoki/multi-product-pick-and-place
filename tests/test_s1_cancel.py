"""격리된 P1-C1에서 팔이 움직이는 동안 취소하고 실제 정지와 물리 일시정지를 확인한다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from time import monotonic
from unittest.mock import Mock

import numpy as np
import pytest

if shutil.which("ros2") is None:
    pytest.skip("ROS 2 환경 필요", allow_module_level=True)

from action_msgs.msg import GoalStatus, GoalStatusArray
from mujoco_ros2_control_msgs.srv import SetPause
from multi_ppp_interfaces.srv import CaptureScene
import rclpy
from rclpy.client import Client
from rclpy.node import Node
from rclpy.qos import qos_profile_action_status_default
from rclpy.task import Future
from sensor_msgs.msg import JointState

from multi_ppp_application.arm_execution import ARM_CONTROLLER, CANCEL_TIMEOUT_S, ArmExecution
from test_arm_execution import ANGLE_TOLERANCE_RAD, OPEN_RAD, STOP_SPEED_RAD_S, simulation
from test_s1_execution import (
    MAX_GAP_S, STILL_S, collect_stop, measure, ordered, prepare_approach, stamp_s,
)

STATUS_TOPIC: str = f"/{ARM_CONTROLLER}/follow_joint_trajectory/_action/status"
MAX_AGE_S: float = 0.020  # 250 Hz 제어 주기 다섯 번
PAUSE_CHECK_S: float = 0.050  # 물리 시각이 멈췄는지 두 번 읽는 사이의 실제 시간


def remaining(deadline_s: float) -> float:
    """취소와 정지 확인에 공통으로 쓸 남은 시간을 계산한다.

    Args:
        deadline_s: 실제 시계의 마감 시각(초). 예: 실행기의 cancel_deadline_s.

    Returns:
        남은 시간(초). 예: 2초 중 0.3초가 지나면 약 1.7이다.

    Raises:
        TimeoutError: 마감 시각에 도달한 경우.
    """
    left_s = deadline_s - monotonic()
    if left_s <= 0:
        raise TimeoutError("stop unconfirmed")
    return left_s


def receive(node: Node, future: Future, deadline_s: float) -> object:
    """정지 확인의 전체 시간 한도 안에서만 응답을 기다린다.

    Args:
        node: 시험 노드. 예: simulation이 만든 노드.
        future: 요청한 응답. 예: SetPause의 비동기 응답.
        deadline_s: 실제 마감 시각(초). 예: 실행기의 cancel_deadline_s.

    Returns:
        응답 내용. 예: 물리 일시정지 성공 시 success가 참인 응답.

    Raises:
        TimeoutError: 마감 시각까지 결과를 얻지 못한 경우.
        RuntimeError: 통신 또는 취소가 실패한 경우.
    """
    rclpy.spin_until_future_complete(node, future, timeout_sec=remaining(deadline_s))
    if not future.done():
        raise TimeoutError("missing response during stop")
    remaining(deadline_s)
    return future.result()


def midpoint(node: Node, samples: list[JointState], statuses: list[GoalStatusArray],
             duration_s: float) -> bytes:
    """이번 제어기 목표가 실행 중이고 팔이 움직이는 중간 시점까지 기다린다.

    Args:
        node: 격리된 시험 노드. 예: simulation의 노드.
        samples: 실제 관절 상태 목록. 예: 전송 직전 표본부터의 목록.
        statuses: 제어기 상태 메시지 목록. 예: 이번 시험에서 구독한 액션 상태.
        duration_s: 계획한 궤적 길이(초). 예: 약 0.566.

    Returns:
        팔 제어기의 실행 목표 번호. 예: 이번 실행에만 쓰는 16바이트 값.

    Raises:
        AssertionError: 활성 목표를 하나로 정할 수 없거나 도중 취소 기회를 놓친 경우.
        ValueError: 표본에서 관절을 찾지 못한 경우.
        IndexError: 표본이 불완전한 경우.
    """
    deadline_s = monotonic() + 5.0
    while monotonic() < deadline_s:
        rclpy.spin_once(node, timeout_sec=0.01)
        if not statuses or not statuses[-1].status_list:
            continue
        goal, = statuses[-1].status_list
        if goal.status != GoalStatus.STATUS_EXECUTING:
            continue
        start = goal.goal_info.stamp
        elapsed_s = stamp_s(samples[-1]) - (start.sec + start.nanosec * 1e-9)
        if elapsed_s >= duration_s / 2:
            assert elapsed_s < duration_s
            assert max(abs(ordered(samples[-1])[1][:6])) > STOP_SPEED_RAD_S
            return bytes(goal.goal_info.goal_id.uuid)
    raise AssertionError("no active controller goal during motion")


def pause_and_check(node: Node, pause: Client, capture: Client,
                    deadline_s: float) -> CaptureScene.Response:
    """관절 정지 후 일시정지를 요청하고 같은 회차의 물리 시계가 멈췄는지 확인한다.

    Args:
        node: 시험 노드. 예: simulation이 만든 노드.
        pause: 물리 진행 제어 서비스. 예: set_pause 클라이언트.
        capture: 물리 상태 조회 서비스. 예: capture_scene 클라이언트.
        deadline_s: 실제 마감 시각(초). 예: 실행기의 cancel_deadline_s.

    Returns:
        멈춘 장면. 예: 첫 회차에서는 generation이 1이다.

    Raises:
        TimeoutError: 전체 정지 확인 한도를 넘긴 경우.
        RuntimeError: 통신에 실패한 경우.
        AssertionError: 일시정지가 거절됐거나 시간이 계속 흐르거나 세대가 달라진 경우.
    """
    pending = pause.call_async(SetPause.Request(paused=True))
    reply: SetPause.Response = receive(node, pending, deadline_s)
    assert reply.success, reply.message
    first: CaptureScene.Response = receive(node, capture.call_async(CaptureScene.Request()), deadline_s)
    until_s = monotonic() + PAUSE_CHECK_S
    while monotonic() < until_s:
        rclpy.spin_once(node, timeout_sec=min(0.01, remaining(deadline_s)))
    last: CaptureScene.Response = receive(node, capture.call_async(CaptureScene.Request()), deadline_s)
    assert first.generation == last.generation == 1 and first.time_s == last.time_s
    return last


def confirm_cancel(node: Node, execution: ArmExecution, samples: list[JointState],
                   statuses: list[GoalStatusArray], goal_id: bytes,
                   capture: Client, pause: Client) -> tuple[int, int, CaptureScene.Response]:
    """MoveIt과 제어기가 모두 종료된 뒤 관절과 물리 시계의 정지를 확인한다.

    Args:
        node: 시험용 노드. 예: simulation의 반환값.
        execution: 팔 실행기. 예: prepare_approach의 첫 반환값.
        samples: 관절 상태 목록. 예: 전송 직전부터 모은 /joint_states.
        statuses: 팔 제어기 상태 목록. 예: 실행 중에 받은 GoalStatusArray 목록.
        goal_id: 취소할 팔 목표 번호. 예: midpoint로 확인한 번호.
        capture: 장면 조회 클라이언트. 예: /simulation/capture_scene 연결.
        pause: 일시정지 클라이언트. 예: set_pause 연결.

    Returns:
        액션 종료 확인 직후와 연속 정지 시작의 표본 번호, 일시정지한 장면.
        예: 마지막 항목은 generation이 1인 첫 회차의 장면이다.

    Raises:
        RuntimeError: 취소 요청이나 통신이 실패한 경우.
        TimeoutError: 취소, 관절 정지 또는 물리 일시정지를 확인하지 못한 경우.
        AssertionError: 종료 대상, 종료 상태나 관절 표본이 잘못된 경우.
        ValueError: 관절 이름이 없는 경우.
        IndexError: 표본이 불완전한 경우.
    """
    try:
        canceled = execution.cancel(goal_id)
        deadline_s = execution.cancel_deadline_s
        # MoveIt과 팔 제어기는 서로 다른 목표 번호를 쓰므로 각각 대조한다.
        receive(node, canceled, deadline_s)
        while True:
            goal, = statuses[-1].status_list
            assert bytes(goal.goal_info.goal_id.uuid) == goal_id
            if goal.status == GoalStatus.STATUS_CANCELED:
                break
            assert goal.status in (GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)
            rclpy.spin_once(node, timeout_sec=min(remaining(deadline_s), 0.01))
        after: CaptureScene.Response = receive(node, capture.call_async(CaptureScene.Request()), deadline_s)
        assert after.generation == 1
        ended = len(samples) - 1
        # 물리 시간을 계속 흘려 실제로 멈추는지 먼저 확인한다.
        first = collect_stop(node, samples, after.time_s, deadline_s)
        stopped = len(samples)
        frame = pause_and_check(node, pause, capture, deadline_s)
        assert -1e-8 <= frame.time_s - stamp_s(samples[stopped - 1]) <= MAX_AGE_S
        del samples[stopped:]
        return ended, first, frame
    except Exception:
        node.get_logger().error("stop unconfirmed, requesting pause and blocking the next trial")
        pause.call_async(SetPause.Request(paused=True))
        raise


@pytest.mark.parametrize("simulation", ["P1-C1"], indirect=True)
def test_cancel_moving_arm(simulation: Node, tmp_path: Path) -> None:
    """P1-C1로 이동하던 팔을 취소하고 실제 2초 안에 제어기 종료, 7축 정지, 일시정지를 확인한다."""
    # Given: 같은 회차 영상으로 계획하고 팔 제어기 상태와 물리 시각을 읽을 준비를 한다.
    node = simulation
    samples: list[JointState] = []
    statuses: list[GoalStatusArray] = []
    node.create_subscription(GoalStatusArray, STATUS_TOPIC, statuses.append, qos_profile_action_status_default)
    capture = node.create_client(CaptureScene, "/simulation/capture_scene")
    pause = node.create_client(SetPause, "/mujoco_ros2_control_node/set_pause")
    execution, camera, path, goal_m, _ = prepare_approach(node, tmp_path, samples)
    assert execution.controller_cancel.service_is_ready()
    assert capture.service_is_ready() and pause.service_is_ready()
    end = path.points[-1].time_from_start
    duration_s = end.sec + end.nanosec * 1e-9
    samples[:] = samples[-1:]

    # When: 실행 중간에 취소하고 전체 확인에 같은 마감 시각을 쓴다.
    result = execution.send(path)
    goal_id = midpoint(node, samples, statuses, duration_s)
    cancel_index = len(samples) - 1
    begin_s = monotonic()
    ended, first, frame = confirm_cancel(node, execution, samples, statuses, goal_id, capture, pause)
    wall_s = monotonic() - begin_s

    # Then: 누적 이동량과 최대 이탈을 기록하고 정상 종점 도달과 구분한다.
    trace = measure(camera, samples, tmp_path / "trace.csv")
    xyz_mm = trace[cancel_index:, 1:4] * 1000
    distance_mm = np.linalg.norm(xyz_mm[-1] - goal_m * 1000)
    metrics = dict(wall_s=wall_s, duration_s=duration_s, cancel_index=cancel_index, ended_index=ended,
                   moveit_cancel_code=execution.moveit_cancel_code, controller_canceled=True,
                   still_index=first, paused_s=frame.time_s, terminal=execution.terminal,
                   extra_mm=np.linalg.norm(np.diff(xyz_mm, axis=0), axis=1).sum(),
                   max_drift_mm=max(np.linalg.norm(xyz_mm - xyz_mm[0], axis=1)),
                   remaining_mm=distance_mm, still_s=trace[-1, 0] - trace[first, 0],
                   still_peak_rad_s=max(trace[first:, 5]), robot_contact_steps=frame.robot_contact_steps)
    print(json.dumps(metrics))
    (tmp_path / "cancel.json").write_text(json.dumps(metrics, indent=2))
    assert wall_s <= CANCEL_TIMEOUT_S and frame.robot_contact_steps == 0
    assert result.done() and isinstance(result.exception(), RuntimeError)
    assert metrics["still_s"] >= STILL_S and metrics["still_peak_rad_s"] <= STOP_SPEED_RAD_S
    assert np.all(np.diff(trace[:, 0]) > 0) and max(np.diff(trace[first:, 0])) <= MAX_GAP_S
    assert max(abs(trace[:, 12] - OPEN_RAD)) <= ANGLE_TOLERANCE_RAD
    assert np.linalg.norm(xyz_mm[-1, :2] - goal_m[:2] * 1000) > 3.0  # 수평 목표 허용 범위에 도달하기 전 취소했는지 확인한다.
    with pytest.raises(RuntimeError, match="already requested"):
        execution.send(path)


@pytest.mark.parametrize("failure", ["rejected", "running", "reset", "timeout"])
def test_pause_unconfirmed(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """일시정지 거부, 시계 진행, 다른 회차 응답과 시간 초과는 일시정지 확인으로 인정하지 않는다."""
    # Given: 일시정지 서비스와 두 장면의 응답을 준비한다.
    one = CaptureScene.Response(time_s=1.0, generation=1)
    two = CaptureScene.Response(time_s=1.1 if failure == "running" else 1.0,
                                generation=2 if failure == "reset" else 1)
    replies = [SetPause.Response(success=failure != "rejected"), one, two]
    monkeypatch.setattr("test_s1_cancel.receive", Mock(side_effect=replies))
    monkeypatch.setattr(rclpy, "spin_once", Mock())
    # When: 공동 마감 시각을 넘기거나 일시정지를 입증할 수 없는 응답을 받는다.
    deadline_s = monotonic() + (0.0 if failure == "timeout" else 2.0)
    # Then: 어떤 실패도 확인 완료로 반환하지 않는다.
    with pytest.raises(TimeoutError if failure == "timeout" else AssertionError):
        pause_and_check(Mock(), Mock(), Mock(), deadline_s)
