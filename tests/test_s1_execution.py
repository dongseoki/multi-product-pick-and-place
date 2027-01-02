"""MuJoCo P1-C1 한 회차에서 영상으로 계획한 S1 접근만 실행하고 도달과 정지를 측정한다."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
from time import monotonic
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

if shutil.which("ros2") is None:
    pytest.skip("ROS 2 환경 필요", allow_module_level=True)

from moveit_msgs.msg import MoveItErrorCodes
from multi_ppp_interfaces.srv import CaptureScene
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from multi_ppp_application.arm_execution import ArmExecution
from multi_ppp_application.standby_observer import open_camera
from test_arm_execution import (
    ANGLE_TOLERANCE_RAD, GRIPPER, STOP_SPEED_RAD_S, prepare_standby, ready_execution,
    simulation, wait_result,
)
from test_moveit_config import (
    APPROACH_HEIGHT_M, ARM_JOINTS, OPEN_RAD, STANDBY_RAD, TARGET_ROTATION,
    S1Planner, build_obstacles, register,
)

if TYPE_CHECKING:
    from multi_ppp_application.perception import VirtualCamera

# 6-4의 판정 기준과 S0의 관절 속도 기준을 사용한다. 정지 지속 시간은 D의 측정 조건이다.
STILL_S: float = 0.2
MAX_GAP_S: float = 0.012  # 250 Hz 세 주기보다 긴 공백은 연속 관측으로 세지 않는다.
FRAME_AGE_S: float = 2.0  # 기본 S0 영상 유효 시간
PLANNING_S: float = 2.0  # F의 계획·검사 한도(실제 초)
JOINTS: tuple[str, ...] = (*ARM_JOINTS, GRIPPER)
# v0.urdf.xacro의 gripper_base 기준 파지 중심. 물체 좌표는 사용하지 않는다.
TCP_OFFSET_M: np.ndarray = np.array([-0.00062, 0.054, -0.0085])


def snapshot(node: Node) -> CaptureScene.Response:
    """이번 회차의 물리 시각과 누적 접촉 기록이 들어 있는 장면을 읽는다.

    Args:
        node: 시험용 ROS 노드. 예: simulation 픽스처의 노드.

    Returns:
        동일한 한 스텝의 상태. 예: 첫 리셋 이후 generation이 1인 응답.

    Raises:
        AssertionError: 서비스가 준비되지 않거나 회차가 바뀐 경우.
        RuntimeError: 장면 조회가 실패한 경우.
    """
    client = node.create_client(CaptureScene, "/simulation/capture_scene")
    try:
        assert client.wait_for_service(timeout_sec=5)
        frame: CaptureScene.Response = wait_result(node, client.call_async(CaptureScene.Request()))
        assert frame.generation == 1
        return frame
    finally:
        node.destroy_client(client)


def stamp_s(sample: JointState) -> float:
    """관절 상태의 시뮬레이션 시각을 초로 바꾼다.

    Args:
        sample: ROS 관절 상태. 예: /joint_states에서 받은 한 표본.

    Returns:
        측정 시각(초). 예: 1초와 4000000 ns는 1.004초다.
    """
    return sample.header.stamp.sec + sample.header.stamp.nanosec * 1e-9


def ordered(sample: JointState) -> tuple[np.ndarray, np.ndarray]:
    """관절 상태를 팔 6축과 그리퍼 순서로 정렬한다.

    Args:
        sample: 관절 이름과 각도, 속도 표본. 예: 대기 중인 /joint_states 메시지.

    Returns:
        각도(rad)와 속도(rad/s) 두 배열. 예: 열린 그리퍼의 마지막 각도는 0.15다.

    Raises:
        ValueError: 필요한 관절이 하나라도 없는 경우.
        IndexError: 각도나 속도 개수가 부족한 경우.
        AssertionError: 숫자가 유효하지 않은 경우.
    """
    indices = [sample.name.index(name) for name in JOINTS]
    angles = np.asarray(sample.position)[indices]
    speeds = np.asarray(sample.velocity)[indices]
    assert np.isfinite(angles).all() and np.isfinite(speeds).all()
    return angles, speeds


def collect_stop(node: Node, samples: list[JointState], after_s: float,
                 deadline_s: float | None = None) -> int:
    """실행 결과 이후 모든 관절이 연속으로 느려진 구간을 추가로 수집한다.

    Args:
        node: 시험 노드. 예: simulation이 만든 노드.
        samples: 시각순 관절 상태를 받는 목록. 예: 실행 중 수집한 /joint_states 목록.
        after_s: 실행 결과 직후 읽은 물리 시각(초). 예: 설명용 값 1.5.
        deadline_s: 실제 시계의 마감 시각(초). 예: 취소 시 실행기의 cancel_deadline_s.

    Returns:
        연속 정지 구간의 첫 표본 번호. 예: 150이면 앞의 150개는 제외한다.

    Raises:
        TimeoutError: 정지 구간을 확인하지 못한 경우.
        ValueError: 관절 이름이 없는 경우.
        IndexError: 관절 표본이 불완전한 경우.
        AssertionError: 관절값이 유효하지 않은 경우.
    """
    first: int | None = None
    previous_s = after_s
    if deadline_s is None:
        deadline_s = monotonic() + 3.0  # 정상 이동 시험의 실제 시간 한도
    while monotonic() < deadline_s:
        count = len(samples)
        rclpy.spin_once(node, timeout_sec=0.02)
        if len(samples) == count:
            continue
        now_s = stamp_s(samples[-1])
        if now_s <= after_s:
            continue
        _, speeds = ordered(samples[-1])
        if np.max(np.abs(speeds)) > STOP_SPEED_RAD_S:
            first = None
        elif first is None or not 0 < now_s - previous_s <= MAX_GAP_S:
            first = len(samples) - 1
        elif now_s - stamp_s(samples[first]) >= STILL_S:
            return first
        previous_s = now_s
    raise TimeoutError("no continuous stop after the action result")


def measure(camera: VirtualCamera, samples: list[JointState],
            output: Path) -> np.ndarray:
    """관절 표본을 손끝 위치와 방향으로 바꾸고 원래 관절값과 함께 저장한다.

    Args:
        camera: 이번 회차의 모델을 가진 가상 카메라. 예: open_camera가 만든 객체.
        samples: 실행 직전부터 정지까지의 관절 표본. 예: 시각순 /joint_states 목록.
        output: 기록 파일 경로. 예: tmp_path / 'trace.csv'.

    Returns:
        한 행이 시각(초), 손끝 x·y·z(m), 방향 오차(도), 최대 관절 속력(rad/s),
        7축 각도(rad), 7축 속도(rad/s)인 배열. 예: 100개 표본이면 100행 20열이다.

    Raises:
        OSError: 기록 파일을 쓸 수 없는 경우.
        KeyError: 팔 관절이나 그리퍼 기준 링크가 없는 경우.
        ValueError: 필요한 관절 이름이 빠진 경우.
        IndexError: 관절 표본이 불완전한 경우.
        AssertionError: 관절 표본이 유효하지 않은 경우.
    """
    import mujoco as mj

    # 실제 관절각만 사용해 링크의 위치와 방향을 계산한다. 물리 시간은 진행하지 않는다.
    model, data = camera.model, camera.data
    addresses = [model.joint(name).qposadr[0] for name in JOINTS]
    hand = data.body("gripper_base")
    rows: list[list[float]] = []
    for sample in samples:
        angles, speeds = ordered(sample)
        data.qpos[addresses] = angles
        mj.mj_kinematics(model, data)
        rotation = hand.xmat.reshape(3, 3)
        tcp_m = hand.xpos + rotation @ TCP_OFFSET_M
        cosine = (np.trace(TARGET_ROTATION.T @ rotation) - 1) / 2
        angle_deg = math.degrees(math.acos(np.clip(cosine, -1, 1)))
        rows.append([stamp_s(sample), *tcp_m, angle_deg, max(abs(speeds)), *angles, *speeds])

    # 표본을 다시 분석할 수 있도록 관절 이름과 단위를 함께 기록한다.
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "x_m", "y_m", "z_m", "angle_deg", "peak_rad_s",
                         *[name + "_rad" for name in JOINTS], *[name + "_rad_s" for name in JOINTS]])
        writer.writerows(rows)
    return np.asarray(rows)


def score_bottle(camera: VirtualCamera, frame: CaptureScene.Response) -> np.ndarray:
    """실행을 끝낸 뒤 채점용으로만 실제 병목의 위치를 계산한다.

    Args:
        camera: 실행한 장면과 같은 모델을 가진 카메라. 예: open_camera의 결과.
        frame: 정지 확인 후의 장면. 예: snapshot의 마지막 응답.

    Returns:
        병목 중심의 월드 좌표(x, y, z, m). 예: P1은 약 [0.184, -0.074, 0.118]이다.

    Raises:
        KeyError: 모델에 병목 중심 표식이 없는 경우.
        ValueError: 모델과 표본의 관절 개수가 다른 경우.
    """
    import mujoco as mj

    camera.data.qpos[:] = frame.qpos
    mj.mj_forward(camera.model, camera.data)
    return camera.data.site("bottle_target_neck_center").xpos.copy()


def report(trace: np.ndarray, path: JointTrajectory, goal_m: np.ndarray,
           response_s: float, frame: CaptureScene.Response, first: int) -> dict[str, float]:
    """계획한 시간과 실제 이동 구간, 마지막 목표 오차를 따로 계산한다.

    Args:
        trace: 시각, 손끝, 속도, 관절각과 관절 속도 배열. 예: measure의 반환값.
        path: 보낸 팔 궤적. 예: S1Planner가 검증한 접근 궤적.
        goal_m: base 기준 손끝 목표 x, y, z(m). 예: 약 [0.184, -0.074, 0.163].
        response_s: 실행 결과 직후의 시뮬레이션 시각(초). 예: 설명용 값 1.5.
        frame: 마지막 접촉 집계가 있는 장면. 예: 정지 확인 직후 snapshot의 결과.
        first: 연속 정지가 시작된 행 번호. 예: collect_stop의 반환값.

    Returns:
        단위가 표시된 측정값 사전. 예: 접촉 없이 접근하면 robot_contact_steps는 0이다.

    Raises:
        AssertionError: 움직인 표본 또는 응답 이후 표본이 없는 경우.
    """
    end = path.points[-1]
    moving = trace[trace[:, 5] > STOP_SPEED_RAD_S]
    after = trace[trace[:, 0] > response_s]
    assert len(moving) and len(after)
    error_mm = (trace[-1, 1:4] - goal_m) * 1000
    window = trace[first:]
    return {
        "planned_s": end.time_from_start.sec + end.time_from_start.nanosec * 1e-9,
        "moving_span_s": moving[-1, 0] - moving[0, 0],
        "request_to_result_sample_s": response_s - trace[0, 0],
        "result_to_check_s": trace[-1, 0] - response_s,
        "horizontal_mm": math.hypot(*error_mm[:2]),
        "height_mm": abs(error_mm[2]),
        "angle_deg": trace[-1, 4],
        "joint_error_rad": max(abs(trace[-1, 6:12] - end.positions)),
        "gripper_error_rad": max(abs(trace[:, 12] - OPEN_RAD)),
        "peak_rad_s": max(trace[:, 5]),
        "after_result_peak_rad_s": max(after[:, 5]),
        "still_s": window[-1, 0] - window[0, 0],
        "still_peak_rad_s": max(window[:, 5]),
        "still_path_mm": sum(np.linalg.norm(np.diff(window[:, 1:4], axis=0), axis=1)) * 1000,
        "still_drift_mm": max(np.linalg.norm(window[:, 1:4] - window[0, 1:4], axis=1)) * 1000,
        "contact_steps": frame.contact_steps,
        "robot_contact_steps": frame.robot_contact_steps,
        "max_gap_s": max(np.diff(trace[:, 0])),
    }


def prepare_approach(node: Node, tmp_path: Path, samples: list[JointState]) -> tuple[
        ArmExecution, VirtualCamera, JointTrajectory, np.ndarray, float]:
    """정상 이동과 도중 취소 시험에 같은 영상 기반 접근 절차를 적용한다.

    Args:
        node: 시험 노드. 예: simulation 픽스처에서 받은 노드.
        tmp_path: 실행용 장면이 있는 시험 폴더. 예: pytest의 tmp_path.
        samples: 관절 각도와 속도 표본을 받을 목록. 예: 빈 리스트.

    Returns:
        실행기, 손끝 계산용 모델을 가진 카메라, 궤적, 목표 XYZ(m), 계획 소요 시간(초).
        예: P1-C1에서는 약 [0.184, -0.074, 0.163] m 위로 접근한다.

    Raises:
        AssertionError: 관측이나 시작 상태가 유효하지 않은 경우.
        StopIteration: 실행용 장면이 없는 경우.
        OSError: 모델이나 배치표를 읽을 수 없는 경우.
        ValueError: 장면이나 목표가 잘못된 경우.
        RuntimeError: 초기화나 경로 검사가 실패한 경우.
        TimeoutError: 계획 제한시간을 넘긴 경우.
        KeyError: 필요한 관절이나 모델 정보가 없는 경우.
        IndexError: 표본에 관절 정보가 부족한 경우.
    """
    # 초기화한 장면에서 두 카메라의 같은 시각 영상을 얻는다.
    prepare_standby(node, tmp_path)
    execution = ready_execution(node, samples)
    camera = open_camera(next(tmp_path.rglob("batch/v0.xml")))
    try:
        frame = snapshot(node)
        estimate = camera.observe(frame, 1, np.array([*STANDBY_RAD, OPEN_RAD]))
    finally:
        camera.close()
    assert estimate.joints_ready and estimate.pick.valid and estimate.place.valid
    assert 0 <= snapshot(node).time_s - estimate.captured_s <= FRAME_AGE_S
    goal_m = np.add(estimate.pick.position_m, (0, 0, APPROACH_HEIGHT_M))

    # 같은 영상으로 만든 장면과 최신 대기 관절각을 사용해 경로를 검사한다.
    register(node, build_obstacles(estimate.pick, estimate.place))
    start, _ = ordered(samples[-1])
    begin_s = monotonic()
    path = S1Planner(node).plan_approach(estimate.pick, estimate.place, tuple(start[:6]), PLANNING_S)
    plan_wall_s = monotonic() - begin_s
    before = snapshot(node)
    assert before.robot_contact_steps == 0
    actual, speeds = ordered(samples[-1])
    assert actual == pytest.approx([*path.points[0].positions, OPEN_RAD], abs=ANGLE_TOLERANCE_RAD)
    assert max(abs(speeds)) <= STOP_SPEED_RAD_S

    return execution, camera, path, goal_m, plan_wall_s


@pytest.mark.parametrize("simulation", ["P1-C1"], indirect=True)
def test_p1_c1_approach(simulation: Node, tmp_path: Path) -> None:
    """이번 회차의 RGB로 P1-C1에 한 번 접근하고 실제 도달, 열림, 무접촉과 정지를 확인한다."""
    # Given: 초기화한 장면에서 두 카메라의 같은 시각 영상을 얻는다.
    node = simulation
    samples: list[JointState] = []
    execution, camera, path, goal_m, plan_wall_s = prepare_approach(node, tmp_path, samples)

    # When: 팔에 한 번만 보내고 성공 응답 뒤의 관절 상태도 계속 기록한다.
    samples[:] = samples[-1:]
    result = wait_result(node, execution.send(path))
    response_s = snapshot(node).time_s
    first = collect_stop(node, samples, response_s)
    final = snapshot(node)
    # Then: 채점 단계에 들어온 뒤에만 병목의 정답 좌표를 읽어 두 종류의 오차를 기록한다.
    trace = measure(camera, samples, tmp_path / "trace.csv")
    metrics = report(trace, path, goal_m, response_s, final, first)
    bottle_m = score_bottle(camera, final)
    metrics["bottle_xy_mm"] = math.dist(bottle_m[:2], trace[-1, 1:3]) * 1000
    metrics["camera_xy_mm"] = math.dist(bottle_m[:2], goal_m[:2]) * 1000
    metrics["plan_wall_s"] = plan_wall_s
    print(json.dumps(metrics, indent=2))
    (tmp_path / "result.json").write_text(json.dumps(
        dict(metrics, goal_m=goal_m.tolist(), result=result, sample_count=len(trace),
             still_first_index=first, result_sample_s=response_s, bottle_m=bottle_m.tolist(),
             final_command_rad=list(path.points[-1].positions)), indent=2))

    # Then: S2로 내려가지 않고 실제 관절과 손끝이 도달하고 멈췄는지 판정한다.
    assert result == MoveItErrorCodes.SUCCESS
    assert final.contact_steps > 0 and final.robot_contact_steps == 0
    assert metrics["gripper_error_rad"] <= ANGLE_TOLERANCE_RAD
    assert metrics["horizontal_mm"] <= 3 and metrics["height_mm"] <= 5
    assert metrics["angle_deg"] <= 5
    assert np.all(np.diff(trace[:, 0]) > 0) and metrics["max_gap_s"] <= MAX_GAP_S
    assert trace[first, 0] > response_s and metrics["still_s"] >= STILL_S
    assert metrics["still_peak_rad_s"] <= STOP_SPEED_RAD_S


@pytest.mark.parametrize("break_at", ["arm", "gripper", "gap"])
def test_stop_window_restarts(monkeypatch: pytest.MonkeyPatch, break_at: str) -> None:
    """0.2초 직전에 한 축이 움직이거나 표본이 끊기면 정지 시간을 처음부터 다시 센다."""
    # Given: 4 ms 간격의 모의 표본 중 196 ms에서 정지 판정을 방해한다.
    stream: list[JointState] = []
    for ms in range(4, 421, 4):
        if break_at == "gap" and 184 <= ms <= 196:
            continue
        speeds = [0.0] * len(JOINTS)
        if ms == 196:
            speeds[-1 if break_at == "gripper" else 0] = -0.011
        sample = JointState(name=list(JOINTS), position=[*STANDBY_RAD, OPEN_RAD], velocity=speeds)
        sample.header.stamp.nanosec = ms * 1_000_000
        stream.append(sample)
    samples: list[JointState] = []

    def receive(node: Node, timeout_sec: float) -> None:
        """실제 통신 대신 준비한 표본을 한 개씩 전달한다.

        Args:
            node: 시험용 노드. 예: Mock으로 만든 대역.
            timeout_sec: 통신 대기 한도(초). 예: 0.02.

        Raises:
            IndexError: 모의 표본을 모두 사용한 경우.
        """
        samples.append(stream[len(samples)])

    monkeypatch.setattr(rclpy, "spin_once", receive)

    # When: 성공 응답 이후 정지 판정을 기다린다.
    first = collect_stop(Mock(), samples, 0.0)

    # Then: 빠진 구간이나 움직임 이후 첫 표본에서 다시 0.2초 이상 관측한다.
    assert stamp_s(samples[first]) == pytest.approx(0.2)
    assert stamp_s(samples[-1]) >= 0.4
