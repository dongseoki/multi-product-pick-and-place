"""한 번에 한 작업을 처리하는 ExecuteTask 서버와 S1 비동기 계획·실행·취소 어댑터."""

from __future__ import annotations

from concurrent.futures import Future as ThreadFuture
from enum import Enum, auto
import math
from time import monotonic

from action_msgs.msg import GoalStatus, GoalStatusArray
from multi_ppp_interfaces.action import ExecuteTask
from multi_ppp_interfaces.msg import ProhibitedContact
from multi_ppp_interfaces.srv import ObserveStandby
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.client import Client
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_action_status_default,
)
from rclpy.task import Future
from rclpy.timer import Timer
from sensor_msgs.msg import JointState

from .arm_execution import ARM_CONTROLLER, CANCEL_TIMEOUT_S, ArmExecution
from .arm_kinematics import ArmKinematics, S1_TARGET_ROTATION, pose_errors
from .behavior_state import BehaviorState
from .planning_worker import PlanOutcome, PlanningWorker
from .s1_planning import APPROACH_M
from .stop_tracker import (
    GRIPPER_TOLERANCE_RAD,
    OPEN_GRIPPER_RAD,
    START_ANGLE_TOLERANCE_RAD,
    STOP_SPEED_RAD_S,
    StopTracker,
    extract_seven_joints,
)
from .task_manager import (
    AbortMotionCommand,
    ApproachBottleCommand,
    ApproachExecPhase,
    ApproachFeedback,
    DEFAULT_S1_TIMEOUT_S,
    JointObservation,
    ObserveStandbyCommand,
    StandbySample,
    StepInput,
    StepResult,
    TaskCommand,
    TaskManager,
)

CONTROLLER_STATUS_TOPIC: str = f'/{ARM_CONTROLLER}/follow_joint_trajectory/_action/status'
PROHIBITED_CONTACT_TOPIC: str = '/simulation/prohibited_contact'
# 250 Hz 관절 표본이 일시 부하 시 밀려 유실되지 않도록 200 ms(50개) 깊이 버퍼를 사용한다.
JOINT_STATES_QOS: QoSProfile = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=50,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)
# 계획 워커의 실제 시간 안전 상한. S1 시뮬레이션 2.0초 제한은 TaskManager가 별도로 감시한다.
PLAN_WALL_TIMEOUT_S: float = 3.0


class _S1ExecState(Enum):
    """작업 노드가 추적하는 S1 계획·실행 어댑터의 현재 상태."""

    IDLE = auto()
    WAITING_START_JOINTS = auto()
    PLANNING = auto()
    WAITING_EXEC_JOINTS = auto()
    EXECUTING = auto()
    SUCCEEDED = auto()
    FAILED = auto()


class _StopState(Enum):
    """S1 중단 또는 외부 취소 시 액션 종료와 7축 정지 확인 진행 단계."""

    NONE = auto()
    CANCELING_ACTION = auto()
    WAITING_STILL = auto()
    DONE = auto()


def sample_from_response(data: ObserveStandby.Response, now_s: float) -> StandbySample:
    """ROS 관측 응답을 작업 관리자가 쓰는 `StandbySample`로 바꾼다.

    응답에는 시뮬레이터 정답 좌표가 없고, 누락된 장애물 좌표는 0으로 채우지 않는다.

    Args:
        data: 관측 서비스의 응답. 예: 1번 회차의 `ObserveStandby.Response`.
        now_s: 응답을 받은 시뮬레이션 시각(초). 예: `0.8`.

    Returns:
        목표·장애물·시각을 담은 관측값. 예: 박스 좌표가 비었으면 `box_center_m`은 `None`이다.
    """
    box_center: tuple[float, float] | None = (
        (float(data.box_center_m[0]), float(data.box_center_m[1]))
        if len(data.box_center_m) == 2 else None
    )
    placed_caps: tuple[tuple[float, float], ...] = (
        tuple(
            (float(data.placed_caps_xy_m[i]), float(data.placed_caps_xy_m[i + 1]))
            for i in range(0, 6, 2)
        )
        if len(data.placed_caps_xy_m) == 6 else ()
    )
    return StandbySample(
        data.episode_id, data.generation, data.start_s, max(data.now_s, now_s),
        data.captured_s,
        data.joints_ready, data.targets_valid, tuple(data.pick_m), tuple(data.place_m),
        data.pick_error_m, data.place_error_m,
        box_center_m=box_center,
        placed_caps_xy_m=placed_caps,
    )


class TaskManagerNode(Node):
    """단일 스레드에서 20 ms 주기와 취소를 처리하고, S1 계획만 전용 스레드에 위임한다."""

    def __init__(self) -> None:
        """설정을 읽고 작업 서버와 필요 시 S1 관측·계획·실행 어댑터를 준비한다.

        Raises:
            ValueError: 진행 주기나 제한시간 설정이 0 이하이거나 유한하지 않은 경우.
        """
        super().__init__('task_manager')
        required: bool = self.declare_parameter('require_observation', False).value
        self.s1_approach_test: bool = self.declare_parameter('s1_approach_test', False).value
        s1_timeout_s: float = self.declare_parameter('s1_timeout_s', DEFAULT_S1_TIMEOUT_S).value
        self.manager: TaskManager = TaskManager(
            temporary=not required,
            recognition_timeout_s=self.declare_parameter('recognition_timeout_s', 3.0).value,
            max_age_s=self.declare_parameter('max_frame_age_s', 2.0).value,
            s1_approach_test=self.s1_approach_test,
            s1_timeout_s=s1_timeout_s,
        )
        self.camera: Client | None = (
            self.create_client(ObserveStandby, '/standby/observe') if required else None)
        self.steady_clock: Clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.period: float = self.declare_parameter('step_period_s', 0.02).value
        if self.period <= 0:
            raise ValueError('step_period_s must be positive')

        # 기본 작업 실행 상태
        self.goal_time_s: float = 0.0
        self.busy: bool = False
        self.pending: Future | None = None
        self.command_failure: str = ''

        # S1 전용 관측·계획·실행·중단 상태 (모든 인스턴스 변수를 __init__에서 선언)
        self.stop_tracker: StopTracker = StopTracker()
        self.kinematics: ArmKinematics | None = None
        self.planning_worker: PlanningWorker | None = None
        self.latest_contact: ProhibitedContact | None = None
        self.seen_controller_goal_ids: set[bytes] = set()
        self.known_controller_goal_ids: set[bytes] = set()
        self.controller_goal_id: bytes | None = None
        self.controller_goal_status: int | None = None

        self.s1_exec_state: _S1ExecState = _S1ExecState.IDLE
        self.s1_request_key: tuple[int, int, int] | None = None
        self.s1_pending_command: ApproachBottleCommand | None = None
        self.s1_pending_outcome: PlanOutcome | None = None
        self.s1_goal_pos_m: tuple[float, float, float] | None = None
        self.s1_error: str = ''
        self.plan_future: ThreadFuture[PlanOutcome] | None = None
        self.execution: ArmExecution | None = None
        self.exec_future: Future | None = None
        self.s1_command_count: int = 0
        self.s1_send_count: int = 0
        self.s1_result_logged: bool = False

        self.stop_state: _StopState = _StopState.NONE
        self.stop_deadline_s: float | None = None
        self.stop_confirmed: bool = False
        self.cancel_future: Future | None = None

        if self.s1_approach_test:
            use_sim = bool(self.get_parameter('use_sim_time').value)
            self.planning_worker = PlanningWorker(use_sim_time=use_sim)
            self.create_subscription(
                JointState, '/joint_states', self._on_joint_state, JOINT_STATES_QOS,
            )
            self.create_subscription(
                GoalStatusArray, CONTROLLER_STATUS_TOPIC,
                self._on_controller_status, qos_profile_action_status_default,
            )
            self.create_subscription(
                ProhibitedContact, PROHIBITED_CONTACT_TOPIC,
                self._on_prohibited_contact, 10,
            )

        self.server: ActionServer = ActionServer(
            self, ExecuteTask, 'execute_task', self.execute_callback,
            goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
        )

    def close(self) -> None:
        """계획 전용 스레드와 전용 노드를 정리한다."""
        if self.planning_worker is not None:
            self.planning_worker.close()

    def _sim_now_s(self) -> float | None:
        """시뮬레이션 시계가 활성화된 경우 현재 시뮬레이션 시각(초)을 반환한다.

        Returns:
            시뮬레이션 시각(초). 시뮬레이션 시계가 꺼져 있으면 `None`이다.
            예: `1.520`.
        """
        clock: Clock = self.get_clock()
        return clock.now().nanoseconds * 1e-9 if clock.ros_time_is_active else None

    def _on_joint_state(self, msg: JointState) -> None:
        """250 Hz 관절 표본이 도착할 때마다 7축 속도와 연속 정지 시간을 즉시 갱신한다.

        Args:
            msg: `/joint_states`에서 받은 관절 상태 메시지. 예: 7축 위치·속도 포함 메시지.
        """
        extracted = extract_seven_joints(msg.name, msg.position, msg.velocity)
        if extracted is None:
            return
        arm_rad, gripper_rad, max_speed = extracted
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.stop_tracker.update(stamp_s, arm_rad, gripper_rad, max_speed)

    def _on_controller_status(self, msg: GoalStatusArray) -> None:
        """팔 제어기의 활성 목표 UUID와 취소 종료 상태를 추적한다.

        Args:
            msg: 팔 궤적 제어기의 액션 상태 배열. 예: `GoalStatusArray`.
        """
        for item in msg.status_list:
            uuid = bytes(item.goal_info.goal_id.uuid)
            self.known_controller_goal_ids.add(uuid)
            if self.controller_goal_id is None and self.s1_exec_state is _S1ExecState.EXECUTING:
                if (uuid not in self.seen_controller_goal_ids
                        and item.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING)):
                    self.controller_goal_id = uuid
                    self.controller_goal_status = item.status
            elif uuid == self.controller_goal_id:
                self.controller_goal_status = item.status

    def _on_prohibited_contact(self, msg: ProhibitedContact) -> None:
        """시뮬레이터 플러그인이 발행한 금지 접촉 알림만 저장한다(정답 좌표 없음).

        Args:
            msg: 세대와 최초 금지 접촉 정보가 담긴 알림. 예: `ProhibitedContact`.
        """
        self.latest_contact = msg

    def _reset_s1_state(self) -> None:
        """새 회차 시작 또는 종료 정리 시 S1 실행·중단 상태를 초기화한다."""
        if self.planning_worker is not None:
            self.planning_worker.cancel_active()
        self.stop_tracker.reset_window()
        self.s1_exec_state = _S1ExecState.IDLE
        self.s1_request_key = None
        self.s1_pending_command = None
        self.s1_pending_outcome = None
        self.s1_goal_pos_m = None
        self.s1_error = ''
        self.plan_future = None
        self.execution = None
        self.exec_future = None
        self.controller_goal_id = None
        self.controller_goal_status = None
        self.seen_controller_goal_ids = set()
        self.s1_command_count = 0
        self.s1_send_count = 0
        self.s1_result_logged = False
        self.stop_state = _StopState.NONE
        self.stop_deadline_s = None
        self.stop_confirmed = False
        self.cancel_future = None

    def on_goal(self, request: ExecuteTask.Goal) -> GoalResponse:
        """새 작업 요청을 받을지 정한다. 이전 계획 스레드가 남아 있으면 거절한다.

        Args:
            request: 실행할 회차 번호가 담긴 요청. 예: `ExecuteTask.Goal(episode_id=1)`.

        Returns:
            수락하면 `GoalResponse.ACCEPT`, 거절하면 `GoalResponse.REJECT`.
            예: 이전 회차 계획이 아직 정리 중이면 `GoalResponse.REJECT`다.
        """
        if self.busy or request.episode_id == 0:
            return GoalResponse.REJECT
        if self.camera is not None and not self.camera.service_is_ready():
            return GoalResponse.REJECT
        if self.planning_worker is not None and self.planning_worker.is_busy():
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def _report(self, goal: ServerGoalHandle, previous: BehaviorState,
                current: BehaviorState) -> None:
        """상태 전이를 액션 피드백으로 알리고 핵심 전환 로그를 남긴다.

        Args:
            goal: 진행 중인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.
            previous: 바뀌기 전 상태. 예: `BehaviorState.PRE_APPROACH`(S1).
            current: 바뀐 뒤 상태. 예: `BehaviorState.APPROACH`(S2).
        """
        goal.publish_feedback(ExecuteTask.Feedback(
            previous_state=previous.value, current_state=current.value,
        ))
        t: StandbySample | None = self.manager.targets
        if current is BehaviorState.PRE_APPROACH and t is not None:
            self.get_logger().info(
                f'event=targets_ready trial_id={t.episode_id} generation={t.generation} '
                f't_start_s={t.start_s:.6f} captured_s={t.captured_s:.6f} now_s={t.now_s:.6f} '
                f'pick_m={t.pick_m} place_m={t.place_m} '
                f'pick_error_m={t.pick_error_m:.6f} place_error_m={t.place_error_m:.6f}')
        elif current is BehaviorState.APPROACH and t is not None:
            now_s = self._sim_now_s()
            entered_s = self.manager.s1_entered_s
            s1_elapsed_s = (now_s - entered_s) if (now_s is not None and entered_s is not None) else -1.0
            self.get_logger().info(
                f'event=s2_entered trial_id={t.episode_id} generation={t.generation} '
                f's1_elapsed_sim_s={s1_elapsed_s:.6f} commands={self.s1_command_count} '
                f'sends={self.s1_send_count} still_s={self.stop_tracker.still_duration_s:.6f}')

    def _poll_observation(self, sim_now_s: float | None) -> tuple[StandbySample | None, str]:
        """이미 보낸 대기 관측 요청의 응답이나 직전 명령 오류를 비동기로 확인한다.

        Args:
            sim_now_s: 시뮬레이션 시계가 켜져 있을 때의 현재 시각(초). 예: `0.8`.

        Returns:
            `(관측값, 실패 원인)`. 아직 답이 없으면 `(None, '')`이다.
        """
        if self.command_failure:
            failure: str = self.command_failure
            self.command_failure = ''
            return None, failure
        if self.pending is None:
            return None, ''
        if self.camera is None or not self.camera.service_is_ready():
            self.pending.cancel()
            self.pending = None
            return None, 'observation service unavailable'
        if not self.pending.done():
            return None, ''
        try:
            response: ObserveStandby.Response = self.pending.result()
            self.pending = None
            sample_now_s: float = sim_now_s if sim_now_s is not None else response.now_s
            return sample_from_response(response, sample_now_s), response.failure
        except Exception as error:
            self.pending = None
            return None, f'observation failed: {error}'

    def _prohibited_contact_status(self) -> tuple[bool, str]:
        """현재 회차 세대에서 금지 접촉이 발생했는지 확인한다.

        Returns:
            `(금지 접촉 발생 여부, 상세 사유 문자열)`.
            예: 현재 세대에서 병 몸통에 닿았으면 `(True, 'PRINT:link<->bottle_body@1.200s')`다.
        """
        msg = self.latest_contact
        session = self.manager.session
        if msg is None or session is None or msg.generation != session[0] or not msg.prohibited_contact:
            return False, ''
        detail = f'{msg.reason}:{msg.geom_1}<->{msg.geom_2}@{msg.first_time_s:.3f}s'
        return True, detail

    def _try_send_planned_path(self, outcome: PlanOutcome, sim_now_s: float | None) -> None:
        """계획 완료 시 회차·세대·요청 번호·최신 관절·남은 시간을 재확인한 뒤 1회만 전송한다.

        Args:
            outcome: 계획 스레드가 돌려준 결과. 예: `PlanOutcome(...)`.
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.20`.
        """
        # 1. 이전 요청의 지연 결과이거나 중단 상태이면 실행하지 않고 폐기한다.
        key = (outcome.episode_id, outcome.generation, outcome.request_id)
        if key != self.s1_request_key or outcome.canceled or self.stop_state is not _StopState.NONE:
            return
        if outcome.error or outcome.path is None:
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = outcome.error or 'empty planned path'
            return
        # 2. 금지 접촉, 남은 시간, 최신 관절 표본, 시작점 일치, 그리퍼 열림, 정지를 재검증한다.
        prohibited, detail = self._prohibited_contact_status()
        if prohibited:
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = detail
            return
        if (sim_now_s is None or self.manager.s1_entered_s is None
                or sim_now_s - self.manager.s1_entered_s >= self.manager.s1_timeout_s):
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = 'S1 approach timeout before execution'
            return
        snap = self.stop_tracker.fresh_snapshot(sim_now_s)
        if snap is None:
            # 일시적인 토픽 도착 지연이면 즉시 실패시키지 않고 신선한 표본이 올 때까지 보류한다.
            self.s1_pending_outcome = outcome
            self.s1_exec_state = _S1ExecState.WAITING_EXEC_JOINTS
            return
        self.s1_pending_outcome = None
        start_positions = outcome.path.points[0].positions
        start_err = max(abs(a - b) for a, b in zip(snap.arm_rad, start_positions, strict=True))
        if (start_err > START_ANGLE_TOLERANCE_RAD
                or abs(snap.gripper_rad - OPEN_GRIPPER_RAD) > GRIPPER_TOLERANCE_RAD
                or snap.max_speed_rad_s > STOP_SPEED_RAD_S):
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = 'start state drifted before execution'
            return
        # 3. 순기구학 계산기를 준비하고 팔 실행기로 궤적을 한 번만 전송한다.
        if self.kinematics is None and outcome.urdf_xml:
            self.kinematics = ArmKinematics.from_urdf(outcome.urdf_xml)
        try:
            self.seen_controller_goal_ids = set(self.known_controller_goal_ids)
            self.controller_goal_id = None
            self.controller_goal_status = None
            self.execution = ArmExecution(self)
            self.exec_future = self.execution.send(outcome.path)
            self.s1_exec_state = _S1ExecState.EXECUTING
            self.s1_send_count += 1
            self.get_logger().info(
                f'event=s1_trajectory_sent trial_id={outcome.episode_id} '
                f'request_id={outcome.request_id} send_count={self.s1_send_count} '
                f'sim_now_s={sim_now_s:.6f}')
        except Exception as error:
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = str(error) or 'arm execution send failed'

    def _poll_s1_feedback(self, sim_now_s: float | None) -> ApproachFeedback | None:
        """비동기 계획·실행 Future와 최신 관절 표본을 읽어 `ApproachFeedback`으로 정리한다.

        Args:
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.70`.

        Returns:
            활성 S1 요청이 있으면 `ApproachFeedback`, 없으면 `None`.
        """
        if not self.s1_approach_test or self.s1_request_key is None:
            return None
        if (self.s1_exec_state is _S1ExecState.WAITING_START_JOINTS
                and self.s1_pending_command is not None):
            self._try_submit_s1_plan(self.s1_pending_command, sim_now_s)
        if self.s1_exec_state is _S1ExecState.PLANNING and self.plan_future is not None:
            if self.plan_future.done():
                outcome = self.plan_future.result()
                self.plan_future = None
                self._try_send_planned_path(outcome, sim_now_s)
        if (self.s1_exec_state is _S1ExecState.WAITING_EXEC_JOINTS
                and self.s1_pending_outcome is not None):
            self._try_send_planned_path(self.s1_pending_outcome, sim_now_s)
        if self.s1_exec_state is _S1ExecState.EXECUTING and self.exec_future is not None:
            if self.exec_future.done():
                exc = self.exec_future.exception()
                if exc is not None:
                    self.s1_exec_state = _S1ExecState.FAILED
                    self.s1_error = str(exc) or exc.__class__.__name__
                else:
                    self.s1_exec_state = _S1ExecState.SUCCEEDED
                    latest_s = self.stop_tracker.latest.stamp_s if self.stop_tracker.latest else 0.0
                    after_s = max(sim_now_s or 0.0, latest_s)
                    self.stop_tracker.start_window(after_s)
        joint_obs = self._build_joint_observation(sim_now_s)
        phase_map = {
            _S1ExecState.WAITING_START_JOINTS: ApproachExecPhase.PLANNING,
            _S1ExecState.PLANNING: ApproachExecPhase.PLANNING,
            _S1ExecState.WAITING_EXEC_JOINTS: ApproachExecPhase.PLANNING,
            _S1ExecState.EXECUTING: ApproachExecPhase.EXECUTING,
            _S1ExecState.SUCCEEDED: ApproachExecPhase.SUCCEEDED,
            _S1ExecState.FAILED: ApproachExecPhase.FAILED,
        }
        if self.s1_exec_state not in phase_map:
            return None
        episode_id, generation, request_id = self.s1_request_key
        return ApproachFeedback(
            episode_id=episode_id, generation=generation, request_id=request_id,
            phase=phase_map[self.s1_exec_state], error=self.s1_error,
            joint_observation=joint_obs,
        )

    def _build_joint_observation(self, sim_now_s: float | None) -> JointObservation | None:
        """실행 성공 뒤 최신 관절 표본으로 순기구학 도달 오차와 정지 상태를 계산한다.

        Args:
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.70`.

        Returns:
            관절 표본이 신선하고 순기구학 계산이 가능하면 `JointObservation`, 아니면 `None`.
        """
        if (self.s1_exec_state is not _S1ExecState.SUCCEEDED or sim_now_s is None
                or self.kinematics is None or self.s1_goal_pos_m is None):
            return None
        snap = self.stop_tracker.fresh_snapshot(sim_now_s)
        if snap is None:
            return None
        pos_m, rot = self.kinematics.tcp_pose(snap.arm_rad)
        horiz_m, vert_m, rot_deg = pose_errors(pos_m, rot, self.s1_goal_pos_m, S1_TARGET_ROTATION)
        if self.stop_tracker.still_confirmed and not self.s1_result_logged:
            self.s1_result_logged = True
            self.get_logger().info(
                f'event=s1_reached_metrics horiz_mm={horiz_m * 1000:.6f} '
                f'vert_mm={vert_m * 1000:.6f} rot_deg={rot_deg:.6f} '
                f'gripper_rad={snap.gripper_rad:.6f} peak_rad_s={snap.max_speed_rad_s:.6f} '
                f'still_s={self.stop_tracker.still_duration_s:.6f}')
        return JointObservation(
            stamp_s=snap.stamp_s,
            gripper_rad=snap.gripper_rad,
            max_speed_rad_s=snap.max_speed_rad_s,
            still_confirmed=self.stop_tracker.still_confirmed,
            horizontal_err_m=horiz_m,
            vertical_err_m=vert_m,
            rotation_err_deg=rot_deg,
        )

    def _collect_input(self) -> StepInput:
        """작업 관리자의 한 단계 판단에 필요한 최신 입력을 모은다.

        Returns:
            대기 관측, 외부 오류, 시각, S1 피드백과 금지 접촉 여부를 담은 `StepInput`.
        """
        sim_now_s = self._sim_now_s()
        sample, failure = self._poll_observation(sim_now_s)
        approach_fb = self._poll_s1_feedback(sim_now_s)
        prohibited, detail = self._prohibited_contact_status()
        return StepInput(
            standby_sample=sample,
            failure=failure,
            now_s=sim_now_s,
            goal_time_s=self.goal_time_s,
            approach_feedback=approach_fb,
            prohibited_contact=prohibited,
            prohibited_contact_detail=detail,
        )

    def _try_submit_s1_plan(
        self, command: ApproachBottleCommand, sim_now_s: float | None,
    ) -> None:
        """신선한 대기 관절 표본이 확보됐을 때 계획 전용 스레드에 한 번만 제출한다.

        Args:
            command: 작업 관리자가 발급한 S1 접근 명령. 예: `ApproachBottleCommand(...)`.
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `5.23`.
        """
        if self.planning_worker is None:
            return
        snap = self.stop_tracker.fresh_snapshot(sim_now_s) if sim_now_s is not None else None
        if snap is None:
            # 관절 표본이 일시적으로 밀렸으면 보류한다. 계속 누락되면 S1 2초 제한이 S11로 중단한다.
            self.s1_pending_command = command
            self.s1_exec_state = _S1ExecState.WAITING_START_JOINTS
            return
        self.s1_pending_command = None
        if abs(snap.gripper_rad - OPEN_GRIPPER_RAD) > GRIPPER_TOLERANCE_RAD:
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = 'gripper not open at S1 start'
            return
        try:
            self.plan_future = self.planning_worker.submit(
                command.request_id, command.episode_id, command.generation,
                command.target, snap.arm_rad, PLAN_WALL_TIMEOUT_S,
            )
            self.s1_exec_state = _S1ExecState.PLANNING
        except Exception as error:
            self.s1_exec_state = _S1ExecState.FAILED
            self.s1_error = str(error) or 'failed to submit S1 plan'

    def _start_s1_approach(self, command: ApproachBottleCommand) -> None:
        """S1 접근 명령을 받아 최신 대기 관절각으로 계획 전용 스레드에 한 번만 제출한다.

        Args:
            command: 작업 관리자가 발급한 S1 접근 명령. 예: `ApproachBottleCommand(...)`.
        """
        if self.s1_exec_state is not _S1ExecState.IDLE or self.planning_worker is None:
            return
        self.s1_command_count += 1
        self.s1_request_key = (command.episode_id, command.generation, command.request_id)
        px, py, pz = command.target.pick_m
        self.s1_goal_pos_m = (px, py, pz + APPROACH_M)
        self._try_submit_s1_plan(command, self._sim_now_s())

    def _begin_stop(self, reason: str, sim_now_s: float | None, done: Future) -> None:
        """중단 또는 취소 감지 시 계획 폐기, 팔 단일 목표 취소와 정지 확인 절차를 시작한다.

        Args:
            reason: 중단 사유 문자열. 예: `'canceled'` 또는 `'S1 approach timeout'`.
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.30`.
            done: 정지 확인 완료 시 결과를 채울 신호. 예: `Future()`.
        """
        if self.stop_state is not _StopState.NONE:
            return
        self.stop_deadline_s = monotonic() + CANCEL_TIMEOUT_S
        if self.planning_worker is not None:
            self.planning_worker.cancel_active()
        self.plan_future = None
        self.get_logger().info(f'event=s1_stop_started reason={reason}')

        # 팔 실행 중이면 MoveIt과 팔 제어기의 활성 목표 UUID에 단일 취소를 함께 보낸다.
        if self.execution is not None and not self.execution.result.done():
            try:
                self.cancel_future = self.execution.cancel(self.controller_goal_id)
                self.stop_state = _StopState.CANCELING_ACTION
                return
            except Exception as error:
                self.get_logger().error(f'event=s1_cancel_failed error={error}')
                self.stop_confirmed = False
                self.stop_state = _StopState.DONE
                done.set_result(True)
                return

        # 팔에 궤적을 보낸 적이 없고 최신 표본이 정지 상태면 즉시 정지 확인 완료로 본다.
        snap = self.stop_tracker.fresh_snapshot(sim_now_s) if sim_now_s is not None else None
        if self.execution is None and snap is not None and snap.max_speed_rad_s <= STOP_SPEED_RAD_S:
            self.stop_confirmed = True
            self.stop_state = _StopState.DONE
            done.set_result(True)
            return
        # 이미 실행이 끝난 직후 중단됐거나 관절이 움직이고 있으면 7축 0.2초 연속 정지를 확인한다.
        if self.stop_tracker.still_confirmed and snap is not None:
            self.stop_confirmed = True
            self.stop_state = _StopState.DONE
            done.set_result(True)
            return
        if self.stop_tracker.after_s is None:
            latest_s = self.stop_tracker.latest.stamp_s if self.stop_tracker.latest else 0.0
            self.stop_tracker.start_window(max(sim_now_s or 0.0, latest_s))
        self.stop_state = _StopState.WAITING_STILL

    def _poll_stop(self, sim_now_s: float | None, done: Future) -> None:
        """중단 확인 한도(실제 2.0초) 안에서 액션 종료와 7축 0.2초 연속 정지를 추적한다.

        Args:
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.55`.
            done: 확인이 끝나면 `True`를 넣을 신호. 예: `Future()`.
        """
        if done.done() or self.stop_deadline_s is None:
            return
        if monotonic() >= self.stop_deadline_s:
            self.stop_confirmed = False
            self.stop_state = _StopState.DONE
            done.set_result(True)
            return
        if self.stop_state is _StopState.CANCELING_ACTION:
            if self.cancel_future is None or not self.cancel_future.done():
                return
            if self.cancel_future.exception() is not None:
                self.stop_confirmed = False
                self.stop_state = _StopState.DONE
                done.set_result(True)
                return
            if (self.controller_goal_id is not None
                    and self.controller_goal_status != GoalStatus.STATUS_CANCELED):
                return
            # 두 액션 종료 확인 이후 새로 들어오는 표본만으로 0.2초 정지를 센다.
            latest_s = self.stop_tracker.latest.stamp_s if self.stop_tracker.latest else 0.0
            self.stop_tracker.start_window(max(sim_now_s or 0.0, latest_s))
            self.stop_state = _StopState.WAITING_STILL
            return
        if self.stop_state is _StopState.WAITING_STILL:
            snap = self.stop_tracker.fresh_snapshot(sim_now_s) if sim_now_s is not None else None
            if self.stop_tracker.still_confirmed and snap is not None:
                self.stop_confirmed = True
                self.stop_state = _StopState.DONE
                done.set_result(True)

    def _execute(self, command: TaskCommand, sim_now_s: float | None, done: Future) -> None:
        """작업 관리자가 결정한 외부 실행 명령을 ROS 통신으로 수행한다.

        Args:
            command: 작업 관리자가 돌려준 실행 명령. 예: `ObserveStandbyCommand(episode_id=1)`.
            sim_now_s: 현재 시뮬레이션 시각(초). 예: `1.20`.
            done: 중단 완료 시 결과를 채울 신호. 예: `Future()`.
        """
        if isinstance(command, ObserveStandbyCommand):
            if self.camera is None or not self.camera.service_is_ready():
                self.command_failure = 'observation service unavailable'
                return
            if self.pending is not None:
                return
            try:
                request = ObserveStandby.Request(episode_id=command.episode_id)
                self.pending = self.camera.call_async(request)
            except Exception as error:
                self.command_failure = f'observation failed: {error}'
        elif isinstance(command, ApproachBottleCommand):
            self._start_s1_approach(command)
        elif isinstance(command, AbortMotionCommand):
            self._begin_stop(command.reason, sim_now_s, done)

    def _tick(self, goal: ServerGoalHandle, done: Future) -> None:
        """일정한 주기(20 ms)마다 취소·중단·관측·상태 전이를 비동기로 처리한다.

        Args:
            goal: 진행 중인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.
            done: 작업이 끝났음을 알리는 신호. 예: 완료 시 `True`를 넣는 `Future()`.
        """
        if done.done():
            return
        sim_now_s = self._sim_now_s()
        # 이미 중단 절차에 들어간 뒤에는 액션 종료와 7축 정지 확인만 이어간다.
        if self.stop_state is not _StopState.NONE:
            self._poll_stop(sim_now_s, done)
            return
        if goal.is_cancel_requested:
            self.manager.request_cancel()
            if self.s1_approach_test:
                self._begin_stop('canceled', sim_now_s, done)
            else:
                done.set_result(True)
            return

        step_input: StepInput = self._collect_input()
        result: StepResult = self.manager.step(step_input)
        if result.transition:
            self._report(goal, *result.transition)
        elif step_input.standby_sample and step_input.standby_sample.captured_s > 0:
            sample: StandbySample = step_input.standby_sample
            self.get_logger().info(
                f'event=reobserve trial_id={sample.episode_id} '
                f'age_s={sample.now_s - sample.captured_s:.3f} '
                f'joints_ready={sample.joints_ready} targets_valid={sample.targets_valid}')
        if result.command is not None:
            self._execute(result.command, sim_now_s, done)
        if (self.s1_approach_test and self.manager.state is BehaviorState.STOP
                and self.stop_state is _StopState.NONE):
            self._begin_stop(self.manager.failure or 'stopped', sim_now_s, done)
        if self.manager.is_finished() and self.stop_state is _StopState.NONE:
            done.set_result(True)

    async def execute_callback(self, goal: ServerGoalHandle) -> ExecuteTask.Result:
        """작업 하나를 끝까지 실행하고 정지 확인 여부를 포함한 결과를 돌려준다.

        Args:
            goal: 받아들인 작업 요청. 예: 1번 회차의 `ServerGoalHandle`.

        Returns:
            최종 상태, 사유, 정지 확인 여부와 남은 취소 마감 시간(초).
            예: S1 시험 성공 시 `final_state='S2'`, `message='s1_approach_reached'`다.
        """
        self.manager.start(goal.request.episode_id)
        self._reset_s1_state()
        self.goal_time_s = self.get_clock().now().nanoseconds * 1e-9
        self.command_failure = ''
        done: Future = Future()
        timer: Timer = self.create_timer(
            self.period, lambda: self._tick(goal, done), clock=self.steady_clock)

        message: str
        try:
            await done
            remaining_s = (
                max(0.0, self.stop_deadline_s - monotonic())
                if self.stop_deadline_s is not None else 0.0
            )
            if goal.is_cancel_requested:
                goal.canceled()
                message = 'canceled'
            elif self.manager.state is BehaviorState.STOP:
                goal.abort()
                message = self.manager.failure
            else:
                goal.succeed()
                message = (
                    's1_approach_reached'
                    if self.s1_approach_test and self.manager.state is BehaviorState.APPROACH
                    else 'completed'
                )
            return ExecuteTask.Result(
                final_state=self.manager.state.value,
                message=message,
                stop_confirmed=self.stop_confirmed,
                stop_deadline_remaining_s=remaining_s,
            )
        finally:
            if self.pending is not None:
                self.pending.cancel()
                self.pending = None
            if self.planning_worker is not None:
                self.planning_worker.cancel_active()
            self.command_failure = ''
            self.destroy_timer(timer)
            self.busy = False
