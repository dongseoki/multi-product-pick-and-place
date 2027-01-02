"""단일 계획 스레드와 전용 ROS 노드에서 MoveIt 장면 등록과 경로 계획만 비동기로 수행한다."""

from __future__ import annotations

from concurrent.futures import Future as ThreadFuture, ThreadPoolExecutor
from dataclasses import dataclass
import threading
from time import monotonic
from typing import TYPE_CHECKING

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from trajectory_msgs.msg import JointTrajectory

from .s1_planning import OPEN_RAD, S1Planner
from .stop_tracker import START_ANGLE_TOLERANCE_RAD

if TYPE_CHECKING:
    from .task_manager import StandbySample


@dataclass(frozen=True)
class PlanOutcome:
    """계획 스레드가 작업 노드 메인 스레드로 돌려주는 회차별 계획 결과."""

    request_id: int
    episode_id: int
    generation: int
    path: JointTrajectory | None = None
    urdf_xml: str = ''
    metrics: dict[str, float] | None = None
    error: str = ''
    canceled: bool = False


class PlanningWorker:
    """팔 실행 권한 없이 전용 스레드 1개와 전용 노드에서 MoveIt 장면 등록·계획을 처리한다."""

    def __init__(self, node_name: str = 'task_manager_planner',
                 use_sim_time: bool = True) -> None:
        """전용 스레드 풀과 취소 신호 상태를 초기화한다.

        Args:
            node_name: 계획 전용 ROS 노드 이름. 예: `'task_manager_planner'`.
            use_sim_time: 시뮬레이션 시계 사용 여부. 예: MuJoCo 통합에서는 `True`다.
        """
        self._node_name: str = node_name
        self._use_sim_time: bool = use_sim_time
        self._executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1)
        self._ros_executor: SingleThreadedExecutor | None = None
        self._node: Node | None = None
        self._planner: S1Planner | None = None
        self._active: ThreadFuture[PlanOutcome] | None = None
        self._cancel_event: threading.Event | None = None
        self._closed: bool = False
        # S1 진입 뒤 노드 생성·서비스 탐색 지연이 발생하지 않도록 워커 스레드에서 미리 준비한다.
        self._executor.submit(self._ensure_planner)

    def _ensure_planner(self) -> S1Planner:
        """계획 전용 스레드 안에서 전용 ROS 노드와 `S1Planner`를 한 번만 만든다.

        Returns:
            준비된 `S1Planner`. 예: MoveIt 서비스 클라이언트가 연결된 계획기.
        """
        if self._planner is None:
            params = [Parameter('use_sim_time', Parameter.Type.BOOL, self._use_sim_time)]
            self._node = rclpy.create_node(self._node_name, parameter_overrides=params)
            self._ros_executor = SingleThreadedExecutor()
            self._ros_executor.add_node(self._node)
            self._planner = S1Planner(self._node, executor=self._ros_executor)
        return self._planner

    def is_busy(self) -> bool:
        """이전 요청의 장면 등록 또는 계획이 아직 스레드에서 실행 중인지 확인한다.

        Returns:
            아직 실행 중이면 `True`, 비어 있으면 `False`.
            예: 이전 회차 취소 직후 정리 중이면 `True`다.
        """
        return self._active is not None and not self._active.done()

    def submit(
        self, request_id: int, episode_id: int, generation: int,
        sample: StandbySample, start_rad: tuple[float, ...], wall_timeout_s: float,
    ) -> ThreadFuture[PlanOutcome]:
        """한 회차의 장애물 등록·검증과 S1 경로 계획을 백그라운드 스레드에 요청한다.

        Args:
            request_id: 작업 관리자가 발급한 단조 증가 요청 번호. 예: `1`.
            episode_id: 회차 번호. 예: `1`.
            generation: 시뮬레이션 리셋 세대 번호. 예: `1`.
            sample: 이번 회차의 유효한 대기 관측값. 예: `StandbySample(...)`.
            start_rad: 최신 대기 자세의 팔 6축 각도(rad). 예: 6개 실수 튜플.
            wall_timeout_s: 계획·장면 등록에 쓸 실제 시간 상한(초). 예: `2.0`.

        Returns:
            완료 시 `PlanOutcome`을 담는 `ThreadFuture`.

        Raises:
            RuntimeError: 이미 다른 계획이 실행 중이거나 워커가 닫힌 경우.
        """
        if self._closed or self.is_busy():
            raise RuntimeError('planning worker is busy or closed')
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        future = self._executor.submit(
            self._run_plan, request_id, episode_id, generation,
            sample, start_rad, wall_timeout_s, cancel_event,
        )
        self._active = future
        return future

    def _run_plan(
        self, request_id: int, episode_id: int, generation: int,
        sample: StandbySample, start_rad: tuple[float, ...],
        wall_timeout_s: float, cancel_event: threading.Event,
    ) -> PlanOutcome:
        """계획 전용 스레드에서 MoveIt 상태 확인, 장면 등록, 경로 계획과 검증을 수행한다.

        Args:
            request_id: 요청 번호. 예: `1`.
            episode_id: 회차 번호. 예: `1`.
            generation: 리셋 세대 번호. 예: `1`.
            sample: 이번 회차 대기 관측값. 예: `StandbySample(...)`.
            start_rad: 시작 팔 6축 각도(rad). 예: 6개 실수 튜플.
            wall_timeout_s: 실제 시간 한도(초). 예: `2.0`.
            cancel_event: 메인 스레드가 중단 시 설정하는 신호. 예: `threading.Event()`.

        Returns:
            성공한 궤적·URDF·계측값 또는 실패·취소 사유를 담은 `PlanOutcome`.
        """
        try:
            planner = self._ensure_planner()
            deadline_s = monotonic() + wall_timeout_s
            # 1. MoveIt 내부 로봇 상태가 최신 대기 각도를 수신했는지 먼저 확인한다.
            planner.planner.wait_for_robot_state(
                start_rad, OPEN_RAD, START_ANGLE_TOLERANCE_RAD, deadline_s, cancel_event,
            )
            # 2. 이번 영상의 장애물 20개를 등록·재확인한 뒤 S1 접근 경로를 계획·검증한다.
            pick, place = sample.to_obstacle_targets()
            remaining_s = max(0.0, deadline_s - monotonic())
            path = planner.plan_approach(
                pick, place, start_rad, remaining_s,
                apply_scene=True, cancel_event=cancel_event,
            )
            urdf_xml = planner.planner.get_arm_urdf(deadline_s, cancel_event)
            return PlanOutcome(
                request_id=request_id, episode_id=episode_id, generation=generation,
                path=path, urdf_xml=urdf_xml, metrics=dict(planner.last_metrics),
            )
        except InterruptedError:
            return PlanOutcome(
                request_id=request_id, episode_id=episode_id, generation=generation,
                error='planning canceled', canceled=True,
            )
        except Exception as error:
            return PlanOutcome(
                request_id=request_id, episode_id=episode_id, generation=generation,
                error=str(error) or error.__class__.__name__,
            )

    def cancel_active(self) -> None:
        """실행 중인 계획에 중단 신호를 보낸다. 결과는 메인 스레드에서 폐기한다."""
        if self._cancel_event is not None:
            self._cancel_event.set()

    def close(self) -> None:
        """진행 중 계획을 중단하고 전용 ROS 노드와 워커 스레드를 안전하게 정리한다."""
        if self._closed:
            return
        self._closed = True
        self.cancel_active()
        if self._active is not None:
            try:
                self._active.result(timeout=3.0)
            except Exception:
                pass
        # 전용 ROS 노드는 생성한 스레드에서 정리한다.
        def _destroy_node() -> None:
            if self._ros_executor is not None and self._node is not None:
                self._ros_executor.remove_node(self._node)
                self._ros_executor.shutdown()
                self._ros_executor = None
            if self._node is not None:
                self._node.destroy_node()
                self._node = None
                self._planner = None

        try:
            self._executor.submit(_destroy_node).result(timeout=2.0)
        except Exception:
            pass
        self._executor.shutdown(wait=True)
