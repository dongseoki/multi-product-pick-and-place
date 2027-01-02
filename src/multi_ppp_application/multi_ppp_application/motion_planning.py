"""MoveIt 2 계획 서비스 호출, 장면 동기화, 역기구학 재시도 및 궤적 검증을 공통으로 제공한다."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from time import monotonic
from xml.etree import ElementTree as ET

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    Constraints, JointConstraint, MotionPlanResponse, MoveItErrorCodes, PlanningSceneComponents,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene, GetGroupUrdf, GetMotionPlan, GetPlanningScene, GetPositionFK,
    GetPositionIK, GetStateValidity,
)
import numpy as np
import rclpy
from rclpy.client import Client
from rclpy.duration import Duration
from rclpy.executors import Executor
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory

from .arm_kinematics import ARM_JOINTS
from .planning_obstacles import Obstacle
from .planning_scene import FRAME_ID, collision_object, planning_scene_diff

GRIPPER_JOINT: str = 'gripper_controller'
# 6-5-2-B에서 확정한 가상 로봇 팔 6축의 공통 속도·가속도 한도다.
BASE_SPEED_RAD_S: float = 2.618
BASE_ACCEL_RAD_S2: float = 3.491
LIMIT_ROUNDOFF: float = 1e-9  # 속도(rad/s)와 가속도(rad/s²)의 부동소수점 반올림 오차 허용치
IK_TIMEOUT_S: float = 0.05  # kinematics.yaml 기본값
IK_ATTEMPTS: int = 3  # 6-5-2-D에서 합의한 KDL 최대 시도 횟수
GOAL_TOLERANCE_RAD: float = 1e-5  # 계산 검산 오차보다 작도록 목표 관절각을 좁게 지정
START_TOLERANCE_RAD: float = 1e-8  # 시작각 대조 허용치
TCP_TOLERANCE_M: float = 0.0001  # 계획 결과 순기구학 검산 기준 0.1 mm
TCP_TOLERANCE_RAD: float = math.radians(0.1)
CONTROL_HZ: float = 250.0  # 제어기 주기(250 Hz)
CANCEL_POLL_S: float = 0.05  # 계획 스레드에서 취소 신호를 확인할 최대 대기 조각(초)
MAX_OMPL_PLAN_TIME_S: float = 1.0  # 단일 구간 RRTConnect 경로 탐색·단순화 시간 상한(초)
COLLISION_BATCH_SIZE: int = 4  # ROS 2 서비스 기본 큐 깊이(10) 이내로 동시 충돌 검사 요청 제한


@dataclass(frozen=True)
class MotionLimits:
    """단계별 속도·가속도 배율과 이에 따른 팔 관절 한도를 묶는다."""

    scale: float

    def __post_init__(self) -> None:
        """배율이 (0, 1] 범위의 유한한 실수인지 확인한다.

        Raises:
            ValueError: 배율이 0 이하이거나 1을 초과하거나 유한하지 않은 경우.
        """
        if not math.isfinite(self.scale) or not 0.0 < self.scale <= 1.0:
            raise ValueError(f'motion scale must be in (0, 1]: {self.scale}')

    @property
    def speed_rad_s(self) -> float:
        """이 배율을 적용한 최대 관절 각속도(rad/s)를 반환한다.

        Returns:
            최대 각속도(rad/s). 예: `scale=0.5`이면 `1.309`다.
        """
        return BASE_SPEED_RAD_S * self.scale

    @property
    def accel_rad_s2(self) -> float:
        """이 배율을 적용한 최대 관절 각가속도(rad/s²)를 반환한다.

        Returns:
            최대 각가속도(rad/s²). 예: `scale=0.5`이면 `1.7455`다.
        """
        return BASE_ACCEL_RAD_S2 * self.scale

    @property
    def check_step_rad(self) -> float:
        """250 Hz 한 주기 최대 이동 각도 이내의 이산 충돌 검사 간격(rad)을 반환한다.

        Returns:
            관절 검사 간격(rad). 예: `scale=0.5`이면 약 `0.005236` rad다.
        """
        return self.speed_rad_s / CONTROL_HZ


def _remaining(deadline_s: float, cancel_event: threading.Event | None = None) -> float:
    """계획과 검증에 남은 실제 시간을 구하고 취소 신호가 왔으면 즉시 중단한다.

    Args:
        deadline_s: 거꾸로 가지 않는 시계로 정한 마감 시각(초). 예: `monotonic() + 2.0`.
        cancel_event: 외부에서 계획 중단을 알리는 신호. 예: 취소 시 `set()`되는 `Event`.

    Returns:
        남은 초. 예: 마감 0.5초 전이면 약 `0.5`다.

    Raises:
        InterruptedError: 계획 중단 신호가 설정된 경우.
        TimeoutError: 마감 시각을 지났거나 유효한 시각이 아닌 경우.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError('motion planning canceled')
    remaining_s = deadline_s - monotonic()
    if not math.isfinite(remaining_s) or remaining_s <= 0:
        raise TimeoutError('motion planning deadline exceeded')
    return remaining_s


def build_robot_state(angles_rad: tuple[float, ...], gripper_rad: float) -> RobotState:
    """팔 6축 각도와 그리퍼 각도를 합쳐 MoveIt 검사용 로봇 상태를 만든다.

    Args:
        angles_rad: 제어기 순서의 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
        gripper_rad: 그리퍼 구동 관절 각도(rad). 예: 열림 상태 `0.15`.

    Returns:
        일곱 관절이 담긴 `RobotState`. 예: 마지막 관절각은 `0.15` rad다.

    Raises:
        ValueError: 유한한 팔 각도 6개나 유한한 그리퍼 각도가 아닌 경우.
    """
    if (len(angles_rad) != len(ARM_JOINTS) or not all(map(math.isfinite, angles_rad))
            or not math.isfinite(gripper_rad)):
        raise ValueError('invalid arm or gripper angles')
    state = RobotState()
    state.joint_state.name = [*ARM_JOINTS, GRIPPER_JOINT]
    state.joint_state.position = [*angles_rad, gripper_rad]
    return state


def build_plan_request(
    start: RobotState, solution: RobotState, gripper_rad: float,
    limits: MotionLimits, remaining_s: float,
) -> GetMotionPlan.Request:
    """역기구학 해까지 팔 6축만 움직이는 OMPL RRTConnect 경로 요청을 만든다.

    Args:
        start: 시작 관절 상태. 예: `build_robot_state(standby_rad, 0.15)`.
        solution: 목표 관절각이 담긴 역기구학 결과. 예: `/compute_ik` 응답의 `solution`.
        gripper_rad: 유지해야 할 그리퍼 각도(rad). 예: `0.15`.
        limits: 이 동작에 적용할 속도·가속도 배율. 예: `MotionLimits(0.5)`.
        remaining_s: 계획에 쓸 수 있는 최대 시간(초). 예: `1.5`.

    Returns:
        `/plan_kinematic_path` 서비스 요청. 예: 그룹은 `'arm'`, 플래너는 `'RRTConnect'`다.

    Raises:
        ValueError: 팔 관절이 빠졌거나 그리퍼 각도가 달라졌거나 유한하지 않은 값이 있는 경우.
    """
    joints = solution.joint_state
    angles = dict(zip(joints.name, joints.position, strict=True))
    if (not set(ARM_JOINTS) <= angles.keys()
            or not math.isclose(angles.get(GRIPPER_JOINT, math.nan), gripper_rad,
                                rel_tol=0.0, abs_tol=START_TOLERANCE_RAD)
            or not all(map(math.isfinite, angles.values()))):
        raise ValueError('incomplete IK solution or gripper changed')
    goal = Constraints()
    for name in ARM_JOINTS:
        goal.joint_constraints.append(JointConstraint(
            joint_name=name, position=angles[name], weight=1.0,
            tolerance_above=GOAL_TOLERANCE_RAD, tolerance_below=GOAL_TOLERANCE_RAD))
    request = GetMotionPlan.Request()
    plan = request.motion_plan_request
    plan.group_name, plan.pipeline_id, plan.planner_id = 'arm', 'ompl', 'RRTConnect'
    plan.start_state, plan.goal_constraints = start, [goal]
    plan.num_planning_attempts = 1
    plan.allowed_planning_time = min(remaining_s, MAX_OMPL_PLAN_TIME_S)
    plan.max_velocity_scaling_factor = limits.scale
    plan.max_acceleration_scaling_factor = limits.scale
    return request


def check_plan_response(
    result: MotionPlanResponse, start_rad: tuple[float, ...], gripper_rad: float,
) -> JointTrajectory:
    """MoveIt 계획 응답의 성공 여부와 시작 자세(그리퍼 포함)를 검사해 팔 궤적을 꺼낸다.

    Args:
        result: MoveIt 계획 응답. 예: `/plan_kinematic_path` 응답의 `motion_plan_response`.
        start_rad: 시작 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
        gripper_rad: 유지할 그리퍼 각도(rad). 예: `0.15`.

    Returns:
        검증된 팔 궤적. 예: 관절 이름은 `ARM_JOINTS` 순서다.

    Raises:
        RuntimeError: 계획이 실패하거나 예상과 다른 시작 자세 또는 모바일 베이스 궤적인 경우.
        ValueError: 관절 이름과 각도의 개수가 다르거나 잘못된 시작 각도인 경우.
    """
    if result.error_code.val != MoveItErrorCodes.SUCCESS:
        raise RuntimeError(f'planning failed: code={result.error_code.val}')
    if result.trajectory.multi_dof_joint_trajectory.points:
        raise RuntimeError('unexpected mobile base trajectory')
    joints = result.trajectory_start.joint_state
    angles = dict(zip(joints.name, joints.position, strict=True))
    initial = build_robot_state(start_rad, gripper_rad).joint_state
    for name, expected in zip(initial.name, initial.position, strict=True):
        if name not in angles or not math.isclose(
                angles[name], expected, rel_tol=0.0, abs_tol=START_TOLERANCE_RAD):
            raise RuntimeError(f'unexpected start state: {name}')
    return result.trajectory.joint_trajectory


def check_trajectory_points(
    path: JointTrajectory, start_rad: tuple[float, ...], urdf: str, limits: MotionLimits,
) -> float:
    """궤적의 시작점, 시각 단조 증가, URDF 관절 범위 및 속도·가속도 한도를 검사한다.

    Args:
        path: 팔 관절 시간표가 담긴 궤적. 예: MoveIt 응답의 `trajectory.joint_trajectory`.
        start_rad: 시작 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
        urdf: 관절 범위가 적힌 URDF XML 문자열. 예: `/get_urdf` 응답의 `urdf_string`.
        limits: 적용할 속도·가속도 한도. 예: `MotionLimits(0.5)`.

    Returns:
        마지막 경유점까지의 예상 이동시간(초). 예: 563 ms이면 `0.563`이다.

    Raises:
        ValueError: 관절 순서, 점 개수, 시작점, 시각, 위치·속도·가속도 한도가 잘못된 경우.
        ET.ParseError: 로봇 URDF를 해석할 수 없는 경우.
        KeyError: 관절 한도의 `lower`나 `upper` 속성이 빠진 경우.
    """
    # 관절 순서를 고정해 다른 축의 한도와 비교하는 실수를 막는다.
    if tuple(path.joint_names) != ARM_JOINTS or len(path.points) < 2:
        raise ValueError('invalid arm trajectory')
    robot = ET.fromstring(urdf)
    limit_nodes = [robot.find(f"joint[@name='{name}']/limit") for name in ARM_JOINTS]
    bounds = [(float(item.attrib['lower']), float(item.attrib['upper']))
              for item in limit_nodes if item is not None]
    if len(bounds) != len(ARM_JOINTS):
        raise ValueError('missing joint limits')

    # 시작점부터 마지막 점까지 시각이 증가하고 모든 축이 한도 안에 있어야 한다.
    previous_s = -1.0
    max_speed = limits.speed_rad_s + LIMIT_ROUNDOFF
    max_accel = limits.accel_rad_s2 + LIMIT_ROUNDOFF
    for index, point in enumerate(path.points):
        time_s = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
        if index == 0 and (time_s != 0 or not np.allclose(
                point.positions, start_rad, rtol=0.0, atol=START_TOLERANCE_RAD)):
            raise ValueError('trajectory start mismatch')
        if time_s <= previous_s:
            raise ValueError('invalid trajectory time')
        previous_s = time_s
        for (low, high), angle, speed, accel in zip(
                bounds, point.positions, point.velocities, point.accelerations, strict=True):
            if not low <= angle <= high:
                raise ValueError(f'position limit at point {index}: {angle}')
            if not (abs(speed) <= max_speed and abs(accel) <= max_accel):
                raise ValueError(f'motion limit at point {index}: {speed}, {accel}')
    return previous_s


class MotionPlanner:
    """전용 ROS 노드에서 MoveIt 장면 동기화, 역기구학, 경로 계획과 검증을 수행한다."""

    def __init__(self, node: Node, executor: Executor | None = None) -> None:
        """실행 권한이 없는 MoveIt 계획·장면·검증 서비스 클라이언트를 연다.

        Args:
            node: 다른 곳에서 콜백을 처리하고 있지 않은 전용 ROS 노드. 예: `planning_client`.
            executor: 이 노드만 전담해 돌릴 ROS 실행기. 별도 스레드에서 메인 스레드의
                전역 실행기와 충돌하지 않게 할 때 지정한다. 예: `SingleThreadedExecutor()`.
        """
        self.node: Node = node
        self.executor: Executor | None = executor
        self.scene: Client = node.create_client(GetPlanningScene, '/get_planning_scene')
        self.apply_scene: Client = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.ik: Client = node.create_client(GetPositionIK, '/compute_ik')
        self.plan: Client = node.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.model: Client = node.create_client(GetGroupUrdf, '/get_urdf')
        self.validity: Client = node.create_client(GetStateValidity, '/check_state_validity')
        self.fk: Client = node.create_client(GetPositionFK, '/compute_fk')
        self._urdf_cache: str | None = None

    def _spin_once(self, timeout_s: float) -> None:
        """지정된 전용 실행기 또는 기본 실행기로 노드의 콜백을 한 번 처리한다.

        Args:
            timeout_s: 최대 대기 시간(초). 예: `0.02`.
        """
        if self.executor is not None:
            self.executor.spin_once(timeout_sec=timeout_s)
        else:
            rclpy.spin_once(self.node, timeout_sec=timeout_s)

    def _call(self, client: Client, request: object, deadline_s: float,
              cancel_event: threading.Event | None = None) -> object:
        """공통 마감 시각과 취소 신호를 지키며 MoveIt 서비스 응답을 기다린다.

        Args:
            client: 호출할 MoveIt 서비스 클라이언트. 예: `self.ik`.
            request: 서비스 요청 메시지. 예: `GetPositionIK.Request()`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: 계획 중단 시 `set()`되는 `Event`.

        Returns:
            서비스 응답 객체. 예: `GetPositionIK.Response`.

        Raises:
            InterruptedError: 대기 중 취소 신호가 설정된 경우.
            TimeoutError: 서비스가 준비되지 않았거나 응답이 늦은 경우.
        """
        # 서비스 준비 대기도 취소 신호를 주기적으로 확인하며 마감 시각을 넘기지 않는다.
        while not client.service_is_ready():
            slice_s = min(CANCEL_POLL_S, _remaining(deadline_s, cancel_event))
            client.wait_for_service(timeout_sec=slice_s)
        future = client.call_async(request)
        while not future.done():
            slice_s = min(CANCEL_POLL_S, _remaining(deadline_s, cancel_event))
            if self.executor is not None:
                self.executor.spin_until_future_complete(future, timeout_sec=slice_s)
            else:
                rclpy.spin_until_future_complete(self.node, future, timeout_sec=slice_s)
        if not future.done():
            future.cancel()
            raise TimeoutError(client.srv_name)
        _remaining(deadline_s, cancel_event)
        return future.result()

    def get_arm_urdf(self, deadline_s: float,
                     cancel_event: threading.Event | None = None) -> str:
        """`arm` 그룹의 URDF XML 문자열을 조회하고 이후 호출에서는 캐시를 재사용한다.

        Args:
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Returns:
            `arm` 그룹 URDF XML 문자열. 예: `<robot ...>...</robot>`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 제한시간 안에 응답을 받지 못한 경우.
        """
        if self._urdf_cache is None:
            reply: GetGroupUrdf.Response = self._call(
                self.model, GetGroupUrdf.Request(group_name='arm'), deadline_s, cancel_event,
            )
            self._urdf_cache = reply.urdf_string
        return self._urdf_cache

    def wait_for_robot_state(
        self, expected_arm_rad: tuple[float, ...], expected_gripper_rad: float,
        tolerance_rad: float, deadline_s: float,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """MoveIt 서버가 기대한 현재 관절 각도를 반영했는지 확인한다.

        Args:
            expected_arm_rad: 기대하는 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
            expected_gripper_rad: 기대하는 그리퍼 각도(rad). 예: `0.15`.
            tolerance_rad: 각 관절의 허용 차이(rad). 예: `0.001`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 마감 시각까지 MoveIt 로봇 상태가 일치하지 않은 경우.
        """
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ROBOT_STATE
        expected = dict(zip((*ARM_JOINTS, GRIPPER_JOINT),
                            (*expected_arm_rad, expected_gripper_rad), strict=True))
        while True:
            reply: GetPlanningScene.Response = self._call(
                self.scene, request, deadline_s, cancel_event,
            )
            state = reply.scene.robot_state.joint_state
            angles = dict(zip(state.name, state.position, strict=True))
            if all(name in angles and abs(angles[name] - target) <= tolerance_rad
                   for name, target in expected.items()):
                return
            _remaining(deadline_s, cancel_event)
            self._spin_once(min(0.02, _remaining(deadline_s, cancel_event)))

    def apply_and_verify_scene(
        self, items: list[Obstacle], deadline_s: float,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """이번 회차 장애물을 MoveIt에 등록하고 서버에서 다시 읽어 일치 여부를 검증한다.

        Args:
            items: 등록할 장애물 목록. 예: `build_obstacles(pick, place)`의 20개.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 제한시간 안에 등록이나 재확인을 마치지 못한 경우.
            RuntimeError: 서버가 장면 적용을 거부하거나 재조회 결과가 일치하지 않은 경우.
        """
        parts = PlanningSceneComponents
        read_req = GetPlanningScene.Request()
        read_req.components.components = (
            parts.ALLOWED_COLLISION_MATRIX | parts.WORLD_OBJECT_NAMES | parts.WORLD_OBJECT_GEOMETRY
        )
        current: GetPlanningScene.Response = self._call(
            self.scene, read_req, deadline_s, cancel_event,
        )
        diff = planning_scene_diff(items, current.scene)
        applied: ApplyPlanningScene.Response = self._call(
            self.apply_scene, ApplyPlanningScene.Request(scene=diff), deadline_s, cancel_event,
        )
        if not applied.success:
            raise RuntimeError('MoveIt rejected planning scene update')
        self.check_scene(items, deadline_s, cancel_event)

    def check_scene(self, items: list[Obstacle], deadline_s: float,
                    cancel_event: threading.Event | None = None) -> None:
        """등록된 장애물 이름·좌표계·자세·크기가 이번 회차 목록과 일치하는지 확인한다.

        Args:
            items: 기대하는 장애물 목록. 예: `build_obstacles(pick, place)`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 확인할 시간이 부족한 경우.
            RuntimeError: 장애물이 누락되거나 잔여 물체가 있거나 형상·위치가 다른 경우.
        """
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        reply: GetPlanningScene.Response = self._call(
            self.scene, request, deadline_s, cancel_event,
        )
        world = {item.id: item for item in reply.scene.world.collision_objects}
        for item in items:
            actual = world.get(item.name)
            expected = collision_object(item)
            if (actual is None or actual.header.frame_id != FRAME_ID or actual.pose != expected.pose
                    or actual.primitives != expected.primitives
                    or actual.primitive_poses != expected.primitive_poses):
                raise RuntimeError(f'planning scene mismatch: {item.name}')

    def _solve_ik(self, start: RobotState, goal: Pose, deadline_s: float,
                  cancel_event: threading.Event | None = None) -> RobotState:
        """손끝 목표 자세의 역기구학을 풀고 KDL 해 미발견 시에만 최대 3회 재시도한다.

        Args:
            start: 시작 로봇 상태. 예: `build_robot_state(standby_rad, 0.15)`.
            goal: `base` 기준 손끝 목표 자세. 예: 병목 위 45 mm, 요 -90°.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Returns:
            팔과 그리퍼의 목표 관절 상태. 예: `/compute_ik` 응답의 `solution`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 남은 시간이 부족한 경우.
            RuntimeError: 역기구학 풀이가 최종 실패한 경우.
        """
        request = GetPositionIK.Request()
        query = request.ik_request
        query.group_name, query.ik_link_name = 'arm', 'gripper_tcp'
        query.robot_state, query.avoid_collisions = start, True
        query.pose_stamped.header.frame_id = FRAME_ID
        query.pose_stamped.pose = goal
        code = MoveItErrorCodes.FAILURE
        for attempt in range(1, IK_ATTEMPTS + 1):
            timeout_s = min(IK_TIMEOUT_S, _remaining(deadline_s, cancel_event))
            query.timeout = Duration(seconds=timeout_s).to_msg()
            reply: GetPositionIK.Response = self._call(self.ik, request, deadline_s, cancel_event)
            code = reply.error_code.val
            if code == MoveItErrorCodes.SUCCESS:
                self.node.get_logger().info(f'event=s1_ik attempts={attempt}')
                return reply.solution
            if code != MoveItErrorCodes.NO_IK_SOLUTION:
                break
        raise RuntimeError(f'IK failed: code={code} attempts={attempt}')

    def _check_collisions(
        self, path: JointTrajectory, gripper_rad: float, limits: MotionLimits,
        deadline_s: float, cancel_event: threading.Event | None = None,
    ) -> RobotState:
        """궤적의 각 점과 그 사이를 제어 주기 폭 이내로 나눈 자세에서 충돌을 검사한다.

        Args:
            path: 팔 6축 궤적. 예: MoveIt 응답의 `trajectory.joint_trajectory`.
            gripper_rad: 유지하는 그리퍼 각도(rad). 예: `0.15`.
            limits: 검사 간격 계산에 쓸 속도 한도. 예: `MotionLimits(0.5)`.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Returns:
            마지막 경유점의 7축 로봇 상태. 예: 접근 자세의 `RobotState`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 제한시간 안에 충돌 검사를 마치지 못한 경우.
            RuntimeError: 한 자세라도 충돌 또는 무효로 판정된 경우.
        """
        # 1. 모든 이산 검사 자세를 먼저 구성한다(250 Hz 한 주기 최대 이동 각도 이내 간격 유지).
        previous = np.asarray(path.points[0].positions)
        states: list[RobotState] = []
        for point in path.points:
            current = np.asarray(point.positions)
            delta = current - previous
            steps = max(1, math.ceil(float(np.max(np.abs(delta))) / limits.check_step_rad))
            for index in range(1, steps + 1):
                states.append(build_robot_state(
                    tuple(previous + delta * (index / steps)), gripper_rad,
                ))
            previous = current

        # 2. 서비스 준비를 한 번 확인한 뒤 서비스 큐 깊이(10) 이내 청크로 안전하게 검사한다.
        while not self.validity.service_is_ready():
            slice_s = min(CANCEL_POLL_S, _remaining(deadline_s, cancel_event))
            self.validity.wait_for_service(timeout_sec=slice_s)
        for offset in range(0, len(states), COLLISION_BATCH_SIZE):
            chunk = states[offset:offset + COLLISION_BATCH_SIZE]
            futures = [
                self.validity.call_async(GetStateValidity.Request(robot_state=state))
                for state in chunk
            ]
            try:
                for future in futures:
                    while not future.done():
                        slice_s = min(CANCEL_POLL_S, _remaining(deadline_s, cancel_event))
                        if self.executor is not None:
                            self.executor.spin_until_future_complete(future, timeout_sec=slice_s)
                        else:
                            rclpy.spin_until_future_complete(self.node, future, timeout_sec=slice_s)
                    reply: GetStateValidity.Response = future.result()
                    if not reply.valid:
                        raise RuntimeError(f'invalid path collision: {reply.contacts}')
            except Exception:
                for pending in futures:
                    if not pending.done():
                        pending.cancel()
                raise
        _remaining(deadline_s, cancel_event)
        return states[-1]

    def _check_goal_fk(self, end: RobotState, goal: Pose, deadline_s: float,
                       cancel_event: threading.Event | None = None) -> None:
        """마지막 자세의 MoveIt 순기구학 손끝이 목표 위치·방향과 0.1 mm, 0.1° 이내인지 확인한다.

        Args:
            end: 마지막 경유점의 로봇 상태. 예: `_check_collisions()` 반환값.
            goal: `base` 기준 목표 손끝 자세. 예: 병목 위 45 mm, 요 -90°.
            deadline_s: 실제 시간 기준 마감 시각(초). 예: `monotonic() + 2.0`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Raises:
            InterruptedError: 취소 신호가 설정된 경우.
            TimeoutError: 제한시간을 넘긴 경우.
            RuntimeError: FK 계산이 실패했거나 손끝 위치·방향 오차가 한도를 넘은 경우.
        """
        query = GetPositionFK.Request(robot_state=end, fk_link_names=['gripper_tcp'])
        query.header.frame_id = FRAME_ID
        reply: GetPositionFK.Response = self._call(self.fk, query, deadline_s, cancel_event)
        if reply.error_code.val != MoveItErrorCodes.SUCCESS or len(reply.pose_stamped) != 1:
            raise RuntimeError('FK failed')
        actual = reply.pose_stamped[0].pose
        pos, target = actual.position, goal.position
        error_m = math.dist((pos.x, pos.y, pos.z), (target.x, target.y, target.z))
        # 두 단위 쿼터니언의 내적 절댓값으로 목표 방향과의 회전각을 확인한다.
        q1, q2 = actual.orientation, goal.orientation
        cosine = abs(q1.x * q2.x + q1.y * q2.y + q1.z * q2.z + q1.w * q2.w)
        if not (error_m <= TCP_TOLERANCE_M and math.cos(TCP_TOLERANCE_RAD / 2) <= cosine <= 1 + 1e-12):
            raise RuntimeError(f'TCP mismatch: error_m={error_m} cosine={cosine}')

    def plan_pose(
        self, start_rad: tuple[float, ...], gripper_rad: float, goal: Pose,
        obstacles: list[Obstacle], limits: MotionLimits, timeout_s: float, *,
        apply_scene: bool = False, cancel_event: threading.Event | None = None,
    ) -> tuple[JointTrajectory, dict[str, float]]:
        """장면 확인 뒤 시작 자세에서 목표 손끝 자세까지 검증된 팔 궤적을 구한다.

        Args:
            start_rad: 시작 팔 6축 각도(rad). 예: 대기 자세 6축 튜플.
            gripper_rad: 유지할 그리퍼 각도(rad). 예: `0.15`.
            goal: `base` 기준 목표 손끝 자세. 예: 병목 위 45 mm, 요 -90°.
            obstacles: 회피할 장애물 목록. 예: `build_obstacles(pick, place)` 20개.
            limits: 이 동작의 속도·가속도 한도. 예: `MotionLimits(0.5)`.
            timeout_s: 전체 계획·검증에 허용할 실제 시간(초). 예: `2.0`.
            apply_scene: `True`이면 장애물을 먼저 서버에 등록한 뒤 확인하고,
                `False`이면 이미 등록된 장면과 일치하는지만 검사한다. 예: 통합 실행은 `True`.
            cancel_event: 외부 취소 신호. 예: `None` 또는 `threading.Event()`.

        Returns:
            `(검증된 팔 궤적, 단계별 소요 시간 사전)`.
            예: 사전에는 `scene_s`, `ik_and_plan_s`, `planner_s`, `verify_s`, `motion_s`가 들어 있다.

        Raises:
            InterruptedError: 계획 중 취소 신호가 설정된 경우.
            ValueError: 시작 각도나 궤적 값이 잘못된 경우.
            TimeoutError: 제한시간을 넘긴 경우.
            RuntimeError: 장면 불일치, IK 실패, 계획 실패, 충돌 또는 FK 오차가 있는 경우.
        """
        deadline_s = monotonic() + timeout_s
        # 1. 이번 회차 장애물을 서버에 동기화하거나 일치 여부를 먼저 확인한다.
        scene_begin_s = monotonic()
        if apply_scene:
            self.apply_and_verify_scene(obstacles, deadline_s, cancel_event)
        else:
            self.check_scene(obstacles, deadline_s, cancel_event)
        scene_s = monotonic() - scene_begin_s

        # 2. 역기구학과 OMPL RRTConnect 경로 계획을 수행한다.
        start = build_robot_state(start_rad, gripper_rad)
        plan_begin_s = monotonic()
        solution = self._solve_ik(start, goal, deadline_s, cancel_event)
        request = build_plan_request(start, solution, gripper_rad, limits,
                                     _remaining(deadline_s, cancel_event))
        reply: GetMotionPlan.Response = self._call(self.plan, request, deadline_s, cancel_event)
        ik_and_plan_s = monotonic() - plan_begin_s
        result: MotionPlanResponse = reply.motion_plan_response

        # 3. 시작 상태, 관절 위치·속도·가속도 한도, 이산 충돌, 마지막 손끝 FK를 모두 재확인한다.
        verify_begin_s = monotonic()
        path = check_plan_response(result, start_rad, gripper_rad)
        urdf = self.get_arm_urdf(deadline_s, cancel_event)
        motion_s = check_trajectory_points(path, start_rad, urdf, limits)
        end = self._check_collisions(path, gripper_rad, limits, deadline_s, cancel_event)
        self._check_goal_fk(end, goal, deadline_s, cancel_event)
        verify_s = monotonic() - verify_begin_s
        _remaining(deadline_s, cancel_event)

        metrics: dict[str, float] = {
            'scene_s': scene_s,
            'ik_and_plan_s': ik_and_plan_s,
            'planner_s': float(result.planning_time),
            'verify_s': verify_s,
            'motion_s': motion_s,
            'points': float(len(path.points)),
        }
        self.node.get_logger().info(
            f"event=s1_planned scene_s={scene_s:.6f} ik_and_plan_s={ik_and_plan_s:.6f} "
            f"planner_s={result.planning_time:.6f} verify_s={verify_s:.6f} "
            f"motion_s={motion_s:.6f} points={len(path.points)}"
        )
        return path, metrics
