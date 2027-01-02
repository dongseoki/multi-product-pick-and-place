"""S1 병목 위 접근 목표와 그리퍼 열림 조건을 정의하고 공통 계획기로 궤적을 구한다."""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING

from geometry_msgs.msg import Pose
from moveit_msgs.msg import MotionPlanResponse
from rclpy.executors import Executor
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory

from .arm_kinematics import ARM_JOINTS
from .motion_planning import (
    IK_ATTEMPTS,
    IK_TIMEOUT_S,
    LIMIT_ROUNDOFF,
    MotionLimits,
    MotionPlanner,
    check_plan_response,
    check_trajectory_points,
)
from .planning_obstacles import build_obstacles
from .planning_scene import FRAME_ID

if TYPE_CHECKING:
    from src.vision_targets import Target

OPEN_RAD: float = 0.15  # S1 접근 동안 유지하는 그리퍼 열림 각도(rad)
APPROACH_M: float = 0.045  # 동작 설계 S1의 병목 위 접근 거리(m)
SCALE: float = 0.5  # 6-5-2-B에서 확정한 S1 속도·가속도 배율
S1_LIMITS: MotionLimits = MotionLimits(SCALE)
SPEED_RAD_S: float = S1_LIMITS.speed_rad_s
ACCEL_RAD_S2: float = S1_LIMITS.accel_rad_s2
YAW_MINUS_90_Z: float = -math.sqrt(0.5)
YAW_MINUS_90_W: float = math.sqrt(0.5)


def approach_goal_pose(pick_position_m: tuple[float, float, float]) -> Pose:
    """병목 추정 좌표에서 월드 +Z로 45 mm 위, 요각 -90°인 S1 접근 목표 자세를 만든다.

    Args:
        pick_position_m: `base` 기준 병목 중심 `(x, y, z)`(m). 예: `(0.184, -0.0744, 0.118)`.

    Returns:
        `base` 기준 S1 접근 목표 `Pose`. 예: `z`는 `0.163` m이고 요각은 `-90°`다.

    Raises:
        ValueError: 좌표가 3개가 아니거나 유한한 숫자가 아닌 경우.
    """
    if len(pick_position_m) != 3 or not all(map(math.isfinite, pick_position_m)):
        raise ValueError('invalid S1 pick position')
    goal = Pose()
    goal.position.x = float(pick_position_m[0])
    goal.position.y = float(pick_position_m[1])
    goal.position.z = float(pick_position_m[2]) + APPROACH_M
    goal.orientation.z = YAW_MINUS_90_Z
    goal.orientation.w = YAW_MINUS_90_W
    return goal


def _checked_path(result: MotionPlanResponse, start_rad: tuple[float, ...]) -> JointTrajectory:
    """S1의 열린 그리퍼 조건으로 계획 응답의 시작 자세를 검사한다.

    Args:
        result: MoveIt 계획 응답. 예: `/plan_kinematic_path` 응답의 `motion_plan_response`.
        start_rad: 대기 자세 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.

    Returns:
        검증된 팔 궤적. 예: 관절 이름은 `ARM_JOINTS` 순서다.

    Raises:
        RuntimeError: 계획 실패 또는 시작 상태·그리퍼 각도가 다른 경우.
        ValueError: 시작 관절 각도가 잘못된 경우.
    """
    return check_plan_response(result, start_rad, OPEN_RAD)


def _check_points(path: JointTrajectory, start_rad: tuple[float, ...], urdf: str) -> float:
    """S1의 0.5배 속도·가속도 한도와 URDF 범위로 궤적 경유점을 검사한다.

    Args:
        path: 팔 6축 궤적. 예: MoveIt 응답의 `trajectory.joint_trajectory`.
        start_rad: 대기 자세 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.
        urdf: 로봇 URDF XML 문자열. 예: `/get_urdf` 응답의 `urdf_string`.

    Returns:
        예상 이동시간(초). 예: 563 ms이면 `0.563`이다.

    Raises:
        ValueError: 시작점, 시각, 위치·속도·가속도 한도가 잘못된 경우.
    """
    return check_trajectory_points(path, start_rad, urdf, S1_LIMITS)


class S1Planner:
    """S1 전용 목표(병목 +Z 45 mm, 요 -90°, 그리퍼 열림)로 공통 계획기를 호출한다."""

    def __init__(self, node: Node, executor: Executor | None = None) -> None:
        """전용 ROS 노드 위에 공통 MoveIt 계획기를 준비한다.

        Args:
            node: 다른 곳에서 콜백을 처리하고 있지 않은 ROS 노드. 예: `planning_client`.
            executor: 별도 스레드에서 사용할 전용 ROS 실행기. 예: `SingleThreadedExecutor()`.
        """
        self.node: Node = node
        self.planner: MotionPlanner = MotionPlanner(node, executor=executor)
        self.last_metrics: dict[str, float] = {}

    def plan_approach(
        self, pick: Target, place: Target, start_rad: tuple[float, ...], timeout_s: float, *,
        apply_scene: bool = False, cancel_event: threading.Event | None = None,
    ) -> JointTrajectory:
        """이번 회차의 열린 대기 자세부터 병목 위까지 검사를 통과한 팔 궤적만 돌려준다.

        Args:
            pick: 투입부 영상에서 찾은 병목 추정값. 예: `estimate_pick()` 결과.
            place: 같은 회차의 박스와 빈 칸 추정값. 예: `estimate_place()` 결과.
            start_rad: 제어기 순서의 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
            timeout_s: 계획과 검사에 쓸 실제 시간(초). 예: `2.0`.
            apply_scene: `True`이면 이번 영상의 장애물 20개를 먼저 등록한 뒤 확인하고,
                `False`이면 이미 등록된 장면과 대조한다. 예: 통합 실행은 `True`.
            cancel_event: 계획 중 중단 요청을 알리는 신호. 예: `None` 또는 `threading.Event()`.

        Returns:
            검사를 통과한 팔 6축 궤적. 예: 첫 점 위치는 `start_rad`와 같다.

        Raises:
            InterruptedError: 계획 중 중단 신호가 들어온 경우.
            ValueError: 추정값, 시작 관절각 또는 궤적 값이 잘못된 경우.
            TimeoutError: 계획이나 검사 중 제한시간을 넘긴 경우.
            RuntimeError: 장면 불일치, 통신 오류, IK·계획 실패, 충돌 또는 손끝 오차가 있는 경우.
        """
        # 같은 영상으로 만든 장애물과 `base` 좌표계 병목 추정치만 허용한다.
        if (pick.frame_id != FRAME_ID or place.frame_id != FRAME_ID
                or pick.position_m is None or not all(map(math.isfinite, pick.position_m))):
            raise ValueError('invalid S1 target frame or position')
        obstacles = build_obstacles(pick, place)
        goal = approach_goal_pose(pick.position_m)
        path, metrics = self.planner.plan_pose(
            start_rad, OPEN_RAD, goal, obstacles, S1_LIMITS, timeout_s,
            apply_scene=apply_scene, cancel_event=cancel_event,
        )
        self.last_metrics = metrics
        return path


__all__ = [
    'ACCEL_RAD_S2',
    'APPROACH_M',
    'ARM_JOINTS',
    'IK_ATTEMPTS',
    'IK_TIMEOUT_S',
    'LIMIT_ROUNDOFF',
    'OPEN_RAD',
    'S1_LIMITS',
    'S1Planner',
    'SCALE',
    'SPEED_RAD_S',
    '_check_points',
    '_checked_path',
    'approach_goal_pose',
]
