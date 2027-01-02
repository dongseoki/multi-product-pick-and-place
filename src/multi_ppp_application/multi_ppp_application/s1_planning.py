"""S1의 팔 경로를 전용 ROS 노드에서 요청하고 검사한다. 이동 명령은 보내지 않는다."""

from __future__ import annotations

import math
from time import monotonic
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    Constraints, JointConstraint, MotionPlanResponse, MoveItErrorCodes, PlanningSceneComponents,
    RobotState,
)
from moveit_msgs.srv import (
    GetGroupUrdf, GetMotionPlan, GetPlanningScene, GetPositionFK, GetPositionIK, GetStateValidity,
)
import numpy as np
import rclpy
from rclpy.client import Client
from rclpy.duration import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory

from .planning_obstacles import Obstacle, build_obstacles
from .planning_scene import FRAME_ID, collision_object

if TYPE_CHECKING:
    from src.vision_targets import Target

# controllers.yaml의 팔 관절 순서. 그리퍼는 계획 그룹 밖에서 열린 상태를 유지한다.
ARM_JOINTS: tuple[str, ...] = (
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
)
OPEN_RAD: float = 0.15
APPROACH_M: float = 0.045  # 동작 설계 S1의 병목 위 접근 거리
SCALE: float = 0.5  # 6-5-2-B의 속도와 가속도 배율
SPEED_RAD_S: float = 2.618 * SCALE
ACCEL_RAD_S2: float = 3.491 * SCALE
LIMIT_ROUNDOFF: float = 1e-9  # 속도(rad/s)와 가속도(rad/s²)의 부동소수점 반올림 오차 허용치
IK_TIMEOUT_S: float = 0.05  # kinematics.yaml 기본값
IK_ATTEMPTS: int = 3  # D의 최대 시도 횟수 유지
GOAL_TOLERANCE_RAD: float = 1e-5  # D의 손끝 검산 오차보다 작도록 목표 관절각을 좁게 지정
# 250 Hz에서 최대 속도로 한 주기 동안 움직이는 각도 이내로 충돌 검사를 세분한다.
CHECK_STEP_RAD: float = SPEED_RAD_S / 250
START_TOLERANCE_RAD: float = 1e-8  # 시작각을 소수점 8자리까지 기록한 대기 자세와 대조
TCP_TOLERANCE_M: float = 0.0001  # D의 계산 검산 기준 0.1 mm
TCP_TOLERANCE_RAD: float = math.radians(0.1)


def _remaining(deadline_s: float) -> float:
    """계획과 검증에 남은 실제 시간을 구한다.

    Args:
        deadline_s: 거꾸로 가지 않는 시계로 정한 마감 시각(초). 예: `monotonic() + 2.0`.

    Returns:
        남은 초. 예: 마감 0.5초 전이면 약 `0.5`다.

    Raises:
        TimeoutError: 마감 시각을 지났거나 유효한 시각이 아닌 경우.
    """
    remaining_s = deadline_s - monotonic()
    if not math.isfinite(remaining_s) or remaining_s <= 0:
        raise TimeoutError("S1 planning deadline exceeded")
    return remaining_s


def _arm_state(angles_rad: tuple[float, ...]) -> RobotState:
    """팔의 관절각에 열린 그리퍼를 더해 충돌을 검사할 자세를 만든다.

    Args:
        angles_rad: 제어기 순서의 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.

    Returns:
        일곱 관절의 상태. 예: 마지막 관절각은 `0.15` rad다.

    Raises:
        ValueError: 유한한 각도 6개가 아닌 경우.
    """
    if len(angles_rad) != len(ARM_JOINTS) or not all(map(math.isfinite, angles_rad)):
        raise ValueError("invalid arm angles")
    state = RobotState()
    state.joint_state.name = [*ARM_JOINTS, "gripper_controller"]
    state.joint_state.position = [*angles_rad, OPEN_RAD]
    return state


def _plan_request(start: RobotState, solution: RobotState, remaining_s: float) -> GetMotionPlan.Request:
    """역기구학으로 구한 각도까지 팔만 움직이는 경로를 요청한다.

    Args:
        start: 그리퍼가 열린 시작 자세. 예: `_arm_state(STANDBY_RAD)`.
        solution: 손끝을 목표에 놓는 관절각. 예: `/compute_ik` 응답의 solution.
        remaining_s: 계획에 쓸 수 있는 최대 시간(초). 예: `1.5`.

    Returns:
        경로 계획 서비스 요청. 예: 계획 그룹은 `arm`이다.

    Raises:
        ValueError: 관절 정보가 불완전하거나 그리퍼가 닫힌 경우.
    """
    joints = solution.joint_state
    angles = dict(zip(joints.name, joints.position, strict=True))
    if (not set(ARM_JOINTS) <= angles.keys() or angles.get("gripper_controller") != OPEN_RAD
            or not all(map(math.isfinite, angles.values()))):
        raise ValueError("incomplete IK solution or gripper changed")
    goal = Constraints()
    for name in ARM_JOINTS:
        goal.joint_constraints.append(JointConstraint(
            joint_name=name, position=angles[name], weight=1.0,
            tolerance_above=GOAL_TOLERANCE_RAD, tolerance_below=GOAL_TOLERANCE_RAD))
    request = GetMotionPlan.Request()
    plan = request.motion_plan_request
    plan.group_name, plan.pipeline_id, plan.planner_id = "arm", "ompl", "RRTConnect"
    plan.start_state, plan.goal_constraints = start, [goal]
    plan.num_planning_attempts = 1
    plan.allowed_planning_time = remaining_s
    plan.max_velocity_scaling_factor = SCALE
    plan.max_acceleration_scaling_factor = SCALE
    return request


def _checked_path(result: MotionPlanResponse, start_rad: tuple[float, ...]) -> JointTrajectory:
    """서버가 열린 대기 자세에서 팔만 움직이도록 계획했는지 확인한다.

    Args:
        result: MoveIt 계획 결과. 예: `/plan_kinematic_path` 응답의 motion_plan_response.
        start_rad: 대기 자세의 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.

    Returns:
        팔 궤적. 예: 관절 이름은 `ARM_JOINTS`와 같은 순서다.

    Raises:
        RuntimeError: 계획이 실패하거나 다른 시작 자세 또는 다른 축을 사용한 경우.
        ValueError: 시작 관절 이름과 각도의 개수가 다른 경우.
    """
    if result.error_code.val != MoveItErrorCodes.SUCCESS:
        raise RuntimeError(f"planning failed: code={result.error_code.val}")
    if result.trajectory.multi_dof_joint_trajectory.points:
        raise RuntimeError("unexpected mobile base trajectory")
    joints = result.trajectory_start.joint_state
    angles = dict(zip(joints.name, joints.position, strict=True))
    initial = _arm_state(start_rad).joint_state
    for name, expected in zip(initial.name, initial.position, strict=True):
        if name not in angles or not math.isclose(
                angles[name], expected, rel_tol=0, abs_tol=START_TOLERANCE_RAD):
            raise RuntimeError(f"unexpected start state: {name}")
    return result.trajectory.joint_trajectory


def _check_points(path: JointTrajectory, start_rad: tuple[float, ...], urdf: str) -> float:
    """궤적의 시작점, 시각, 관절각과 속도 및 가속도를 검사한다.

    Args:
        path: 팔 관절별 시간표가 있는 궤적. 예: MoveIt 응답의 `trajectory.joint_trajectory`.
        start_rad: 대기 자세의 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.
        urdf: 로봇의 관절 범위가 적힌 XML 문자열. 예: `/get_urdf` 응답의 urdf_string.

    Returns:
        마지막 점까지의 예상 이동시간(초). 예: 600 ms이면 `0.6`이다.

    Raises:
        ValueError: 궤적이 불완전하거나 시작점, 시각 또는 관절 한도가 잘못된 경우.
        ET.ParseError: 로봇 모델을 읽을 수 없는 경우.
        KeyError: 관절 한도의 상한이나 하한이 빠진 경우.
    """
    # 관절 순서를 고정해 다른 축의 한도와 비교하는 실수를 막는다.
    if tuple(path.joint_names) != ARM_JOINTS or len(path.points) < 2:
        raise ValueError("invalid arm trajectory")
    robot = ET.fromstring(urdf)
    limits = [robot.find(f"joint[@name='{name}']/limit") for name in ARM_JOINTS]
    bounds = [(float(item.attrib["lower"]), float(item.attrib["upper"]))
              for item in limits if item is not None]
    if len(bounds) != len(ARM_JOINTS):
        raise ValueError("missing joint limits")

    # 시작점부터 마지막 점까지 시각이 증가하고 모든 값이 한도 안에 있어야 한다.
    previous_s = -1.0
    for index, point in enumerate(path.points):
        time_s = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
        if index == 0 and (time_s != 0 or not np.allclose(
                point.positions, start_rad, rtol=0, atol=START_TOLERANCE_RAD)):
            raise ValueError("trajectory start mismatch")
        if time_s <= previous_s:
            raise ValueError("invalid trajectory time")
        previous_s = time_s
        for (low, high), angle, speed, accel in zip(
                bounds, point.positions, point.velocities, point.accelerations, strict=True):
            if not low <= angle <= high:
                raise ValueError(f"position limit at point {index}: {angle}")
            if not (abs(speed) <= SPEED_RAD_S + LIMIT_ROUNDOFF
                    and abs(accel) <= ACCEL_RAD_S2 + LIMIT_ROUNDOFF):
                raise ValueError(f"motion limit at point {index}: {speed}, {accel}")
    return previous_s


class S1Planner:
    """전용 노드에서 MoveIt 서비스 연결을 재사용해 한 회차씩 계획한다."""

    def __init__(self, node: Node) -> None:
        """실행 기능이 없는 계획과 검사 서비스에 연결한다.

        Args:
            node: 다른 곳에서 콜백을 처리하고 있지 않은 ROS 노드. 예: 시험의 `planning_client`.
        """
        self.node: Node = node
        self.scene: Client = node.create_client(GetPlanningScene, "/get_planning_scene")
        self.ik: Client = node.create_client(GetPositionIK, "/compute_ik")
        self.plan: Client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.model: Client = node.create_client(GetGroupUrdf, "/get_urdf")
        self.validity: Client = node.create_client(GetStateValidity, "/check_state_validity")
        self.fk: Client = node.create_client(GetPositionFK, "/compute_fk")

    def _call(self, client: Client, request: object, deadline_s: float) -> object:
        """모든 요청이 하나의 마감 시각을 지키도록 응답을 기다린다.

        Args:
            client: MoveIt 서비스 연결. 예: `self.ik`.
            request: 해당 서비스가 받는 요청. 예: `GetPositionIK.Request()`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.

        Returns:
            요청한 서비스의 응답. 예: `GetPositionIK.Response` 객체.

        Raises:
            TimeoutError: 서비스가 없거나 응답이 늦은 경우.
            RuntimeError: ROS 통신이 중단된 경우.
        """
        if not client.wait_for_service(timeout_sec=_remaining(deadline_s)):
            raise TimeoutError(client.srv_name)
        wait_s = _remaining(deadline_s)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=wait_s)
        if not future.done():
            future.cancel()
            raise TimeoutError(client.srv_name)
        _remaining(deadline_s)
        return future.result()

    def _check_scene(self, items: list[Obstacle], deadline_s: float) -> None:
        """이번 사진에서 만든 장애물이 서버에 그대로 등록됐는지 확인한다.

        Args:
            items: 등록한 장애물의 목록. 예: `build_obstacles(pick, place)`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.

        Raises:
            TimeoutError: 확인할 시간이 부족한 경우.
            RuntimeError: 통신이 끊기거나 장애물 위치 또는 크기가 다른 경우.
        """
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        reply: GetPlanningScene.Response = self._call(self.scene, request, deadline_s)
        world = {item.id: item for item in reply.scene.world.collision_objects}
        for item in items:
            actual = world.get(item.name)
            expected = collision_object(item)
            if (actual is None or actual.header.frame_id != FRAME_ID or actual.pose != expected.pose
                    or actual.primitives != expected.primitives
                    or actual.primitive_poses != expected.primitive_poses):
                raise RuntimeError(f"planning scene mismatch: {item.name}")

    def _solve(self, start: RobotState, goal: Pose, deadline_s: float) -> RobotState:
        """손끝 목표에서 관절각을 구하고 KDL이 해를 못 찾을 때만 짧게 다시 푼다.

        Args:
            start: 열린 대기 자세. 예: `_arm_state(STANDBY_RAD)`.
            goal: base 기준 손끝 목표 자세. 예: 병목 위 45 mm의 자세.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.

        Returns:
            팔과 그리퍼의 목표 관절각. 예: `/compute_ik` 응답의 solution.

        Raises:
            TimeoutError: 응답을 기다릴 시간이 부족한 경우.
            RuntimeError: 통신이나 역기구학 계산이 실패한 경우.
        """
        request = GetPositionIK.Request()
        query = request.ik_request
        query.group_name, query.ik_link_name = "arm", "gripper_tcp"
        query.robot_state, query.avoid_collisions = start, True
        query.pose_stamped.header.frame_id = FRAME_ID
        query.pose_stamped.pose = goal
        for attempt in range(1, IK_ATTEMPTS + 1):
            timeout_s = min(IK_TIMEOUT_S, _remaining(deadline_s))
            query.timeout = Duration(seconds=timeout_s).to_msg()
            reply: GetPositionIK.Response = self._call(self.ik, request, deadline_s)
            code = reply.error_code.val
            if code == MoveItErrorCodes.SUCCESS:
                self.node.get_logger().info(f"event=s1_ik attempts={attempt}")
                return reply.solution
            if code != MoveItErrorCodes.NO_IK_SOLUTION:
                break
        raise RuntimeError(f"IK failed: code={code} attempts={attempt}")

    def _check_collisions(self, path: JointTrajectory, deadline_s: float) -> RobotState:
        """궤적의 각 점과 그 사이를 잘게 나눈 자세에서 그리퍼까지 충돌을 검사한다.

        Args:
            path: 팔 6축의 궤적. 예: MoveIt 응답의 `trajectory.joint_trajectory`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.

        Returns:
            마지막 자세. 예: 열린 그리퍼와 접근 목표의 팔 각도를 담은 상태.

        Raises:
            TimeoutError: 확인할 시간이 부족한 경우.
            RuntimeError: 통신이 끊기거나 유효하지 않은 자세를 발견한 경우.
            ValueError: 팔 관절각이 잘못된 경우.
        """
        previous = np.asarray(path.points[0].positions)
        for point in path.points:
            current = np.asarray(point.positions)
            delta = current - previous
            steps = max(1, math.ceil(np.max(np.abs(delta)) / CHECK_STEP_RAD))
            for index in range(1, steps + 1):
                state = _arm_state(tuple(previous + delta * (index / steps)))
                query = GetStateValidity.Request(robot_state=state)
                reply: GetStateValidity.Response = self._call(self.validity, query, deadline_s)
                if not reply.valid:
                    raise RuntimeError(f"invalid S1 path: {reply.contacts}")
            previous = current
        return state

    def _check_goal(self, end: RobotState, goal: Pose, deadline_s: float) -> None:
        """마지막 관절각으로 계산한 손끝 위치와 방향을 카메라 목표와 비교한다.

        Args:
            end: 마지막 관절 상태. 예: `_check_collisions`가 돌려준 자세.
            goal: base 기준 손끝 목표. 예: 병목 위 45 mm, 요각 −90°인 자세.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.

        Raises:
            TimeoutError: 확인할 시간이 부족한 경우.
            RuntimeError: 통신이나 손끝 계산이 실패하거나 목표 오차를 넘은 경우.
        """
        query = GetPositionFK.Request(robot_state=end, fk_link_names=["gripper_tcp"])
        query.header.frame_id = FRAME_ID
        reply: GetPositionFK.Response = self._call(self.fk, query, deadline_s)
        if reply.error_code.val != MoveItErrorCodes.SUCCESS or len(reply.pose_stamped) != 1:
            raise RuntimeError("FK failed")
        actual = reply.pose_stamped[0].pose
        pos, target = actual.position, goal.position
        error_m = math.dist((pos.x, pos.y, pos.z), (target.x, target.y, target.z))
        # 회전을 나타내는 네 수 중 목표의 x와 y는 0이다. 부호가 반대여도 같은 회전이다.
        rotation = actual.orientation
        cosine = abs(rotation.z * goal.orientation.z + rotation.w * goal.orientation.w)
        if not (error_m <= TCP_TOLERANCE_M and math.cos(TCP_TOLERANCE_RAD / 2) <= cosine <= 1 + 1e-12):
            raise RuntimeError(f"TCP mismatch: error_m={error_m} cosine={cosine}")

    def plan_approach(self, pick: Target, place: Target, start_rad: tuple[float, ...],
                      timeout_s: float) -> JointTrajectory:
        """이번 회차의 열린 대기 자세부터 병목 위까지 검사를 통과한 팔 궤적만 돌려준다.

        Args:
            pick: 투입부 영상에서 찾은 병목. 예: `estimate_pick`의 결과.
            place: 같은 회차의 박스와 빈 칸 추정값. 예: `estimate_place`의 결과.
            start_rad: 제어기 순서대로 읽은 대기 자세의 팔 6축 각도(rad). 예: 시험의 `STANDBY_RAD`.
            timeout_s: 계획과 검사에 쓸 실제 시간(초). 예: 단독 시험에서는 `2.0`이다.

        Returns:
            각 시각의 팔 각도, 속도, 가속도. 예: 첫 점의 위치는 `start_rad`와 같다.

        Raises:
            ValueError: 추정값, 시작 관절각 또는 궤적의 값이 잘못된 경우.
            TimeoutError: 계획이나 검사 중 제한시간을 넘긴 경우.
            RuntimeError: 장면 불일치, 통신 오류, 계산 실패, 충돌 또는 손끝 오차가 있는 경우.
            ET.ParseError: 로봇 모델을 읽을 수 없는 경우.
            KeyError: 로봇 모델의 관절 한도가 빠진 경우.
        """
        # 같은 영상으로 등록한 장면에서만 접근한다. v0에서는 base와 월드의 축이 같다.
        deadline_s = monotonic() + timeout_s
        if (pick.frame_id != FRAME_ID or place.frame_id != FRAME_ID
                or pick.position_m is None or not all(map(math.isfinite, pick.position_m))):
            raise ValueError("invalid S1 target frame or position")
        self._check_scene(build_obstacles(pick, place), deadline_s)
        start = _arm_state(start_rad)
        goal = Pose()
        goal.position.x, goal.position.y, goal.position.z = pick.position_m
        goal.position.z += APPROACH_M
        goal.orientation.z, goal.orientation.w = -math.sqrt(0.5), math.sqrt(0.5)

        # 역기구학과 경로 요청의 실제 소요 시간을 궤적의 예상 이동시간과 따로 잰다.
        begin_s = monotonic()
        solution = self._solve(start, goal, deadline_s)
        request = _plan_request(start, solution, _remaining(deadline_s))
        reply: GetMotionPlan.Response = self._call(self.plan, request, deadline_s)
        elapsed_s = monotonic() - begin_s
        result: MotionPlanResponse = reply.motion_plan_response

        # 서버의 성공 응답도 시작 상태와 각 경유점, 마지막 손끝을 다시 확인한다.
        path = _checked_path(result, start_rad)
        model: GetGroupUrdf.Response = self._call(
            self.model, GetGroupUrdf.Request(group_name="arm"), deadline_s)
        motion_s = _check_points(path, start_rad, model.urdf_string)
        end = self._check_collisions(path, deadline_s)
        self._check_goal(end, goal, deadline_s)
        _remaining(deadline_s)
        self.node.get_logger().info(
            f"event=s1_planned ik_and_plan_s={elapsed_s:.6f} planner_s={result.planning_time:.6f} "
            f"motion_s={motion_s:.6f} points={len(path.points)}")
        return path
