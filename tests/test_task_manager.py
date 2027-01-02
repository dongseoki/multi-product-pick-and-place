"""한 회차의 정상 상태 전이와 취소를 검증한다."""

from dataclasses import replace

import pytest

from src.multi_ppp_application.multi_ppp_application.behavior_state import BehaviorState
from src.multi_ppp_application.multi_ppp_application.task_manager import (
    AbortMotionCommand,
    ApproachBottleCommand,
    ApproachExecPhase,
    ApproachFeedback,
    JointObservation,
    ObserveStandbyCommand,
    StandbySample,
    StepInput,
    StepResult,
    TaskManager,
)


VALID: StandbySample = StandbySample(
    1, 1, 10.0, 10.5, 10.25, True, True, (0.19, -0.06, 0.118), (0.1, 0.2, 0.123), 0.002, 0.002,
    box_center_m=(0.0698, 0.2105),
    placed_caps_xy_m=((0.0348, 0.2455), (0.1048, 0.2455), (0.0348, 0.1755)),
)


def test_normal_transitions() -> None:
    """연속된 두 회차에서 S0부터 S10까지 순서대로 전이되고 완료 후 더 진행되지 않는다."""
    # Given: 초기 상태의 작업 관리자 준비
    manager = TaskManager()

    for episode in (1, 2):
        # Given: 해당 회차 시작
        manager.start(episode)

        # When: S0에서 S10까지 10회 상태 전이 실행
        transitions: list[tuple[str, str]] = []
        finished_before_steps: list[bool] = []
        for _ in range(10):
            finished_before_steps.append(manager.is_finished())
            result = manager.step(StepInput(standby_sample=replace(VALID, episode_id=episode)))
            assert result.transition is not None
            assert result.command is None
            previous, current = result.transition
            transitions.append((previous.value, current.value))
        extra_step = manager.step()

        # Then: 각 단계가 순서대로 전이되고 완료 이후 추가 스텝은 빈 결과를 반환
        assert not any(finished_before_steps)
        assert transitions == [(f"S{state}", f"S{state + 1}") for state in range(10)]
        assert manager.is_finished()
        assert extra_step == StepResult()


def test_cancel_prevents_next_step() -> None:
    """취소 요청 후에는 현재 상태에서 멈추고 새 회차를 시작하면 S0부터 다시 전이한다."""
    # Given: 1회차를 시작해 S1까지 한 번 전이한 작업 관리자 준비
    manager = TaskManager()
    manager.start(1)
    manager.step(StepInput(standby_sample=VALID))

    # When: 취소를 요청한 뒤 스텝을 시도
    manager.request_cancel()
    step_after_cancel = manager.step()

    # Then: 추가 전이와 외부 명령이 차단되고 현재 상태는 S1에 머무름
    assert step_after_cancel == StepResult()
    assert manager.state.value == "S1"

    # When: 2회차를 새로 시작해 첫 스텝 실행
    manager.start(2)
    restarted = manager.step(StepInput(standby_sample=replace(VALID, episode_id=2)))

    # Then: 새 회차는 S0에서 정상적으로 다시 전이
    assert restarted.transition is not None
    assert restarted.transition[0].value == "S0"
    assert restarted.command is None


@pytest.mark.parametrize("bad", [
    None, replace(VALID, episode_id=2), replace(VALID, captured_s=10.0),
    replace(VALID, now_s=12.251), replace(VALID, captured_s=10.6),
    replace(VALID, targets_valid=False), replace(VALID, joints_ready=False),
    replace(VALID, pick_error_m=0.0021), replace(VALID, place_error_m=0.0021),
    replace(VALID, pick_m=(float("nan"), 0, 0)), replace(VALID, generation=0),
    replace(VALID, box_center_m=None), replace(VALID, box_center_m=(0.5, 0.2105)),
    replace(VALID, box_center_m=(float("nan"), 0.2105)),
    replace(VALID, placed_caps_xy_m=()),
    replace(VALID, placed_caps_xy_m=((0.0348, 0.2455), (0.1048, 0.2455))),
    replace(VALID, placed_caps_xy_m=((float("nan"), 0.2455), (0.1048, 0.2455), (0.0348, 0.1755))),
])
def test_reobserve_before_s1(bad: StandbySample | None) -> None:
    """입력이 누락되거나 무효이면 대기 관측 명령을 돌려주고 같은 회차의 유효 목표만 채택한다."""
    # Given: 대기 자세에서 첫 회차 준비
    manager = TaskManager()
    manager.start(1)

    # When: 사용할 수 없는 관측 전달
    waiting = manager.step(StepInput(standby_sample=bad))

    # Then: S1 전이와 목표 저장을 보류하고 같은 회차의 대기 관측 명령을 반환
    assert waiting == StepResult(command=ObserveStandbyCommand(episode_id=1))
    assert manager.state == BehaviorState.STANDBY
    assert manager.targets is None

    # When: 두 목표가 유효한 새 관측 도착 후 다음 회차 시작
    accepted = manager.step(StepInput(standby_sample=VALID))
    targets = manager.targets
    manager.start(2)

    # Then: 전이할 때만 목표를 보관하고 추가 대기 관측 명령은 내지 않으며 회차가 바뀌면 폐기
    assert accepted == StepResult(
        transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH),
    )
    assert targets == VALID
    assert manager.targets is None and manager.session is None


def test_accept_frame_at_default_age_limit() -> None:
    """찍은 지 정확히 기본 한도인 2초가 된 영상까지는 사용해 S1로 넘어간다."""
    # Given: 기본 설정으로 시작한 첫 회차와 2초 전에 찍은 영상
    manager = TaskManager()
    manager.start(1)
    sample = replace(VALID, captured_s=10.25, now_s=12.25)

    # When: 관측 전달
    result = manager.step(StepInput(standby_sample=sample))

    # Then: 다시 찍지 않고 목표를 채택
    assert result == StepResult(
        transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH),
    )
    assert manager.targets == sample


@pytest.mark.parametrize(("sample", "error", "reason"), [
    (replace(VALID, now_s=13.0, captured_s=12.9), "", "initial recognition timeout"),
    (replace(VALID, generation=2), "", "unexpected simulation reset"),
    (VALID, "camera failed", "camera failed"),
])
def test_abort_overrides_valid_targets(sample: StandbySample, error: str, reason: str) -> None:
    """유효한 두 목표와 제한 도달·세대 변경·오류가 겹쳐도 S11만 허용한다."""
    # Given: 첫 촬영을 기다리는 회차
    manager = TaskManager()
    manager.start(1)
    manager.step(StepInput(standby_sample=replace(VALID, targets_valid=False)))

    # When: 목표와 중단 조건이 함께 도착
    aborted = manager.step(StepInput(standby_sample=sample, failure=error))

    # Then: 목표를 저장하지 않고 S11에서 중지하며 외부 명령은 내지 않음
    assert aborted == StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
    assert manager.failure == reason and manager.targets is None
    assert manager.step(StepInput(standby_sample=VALID)) == StepResult()


def test_sim_clock_timeout_without_sample() -> None:
    """관측 응답이 오지 않아도 시뮬레이션 시각이 제한에 도달하면 S11로 중단한다."""
    # Given: 5.0초에 시작한 첫 회차 작업 관리자
    manager = TaskManager(recognition_timeout_s=3.0)
    manager.start(1)

    # When: 응답 없이 제한시간 미만 시각과 제한시간 도달 시각을 차례로 전달
    waiting = manager.step(StepInput(now_s=7.9, goal_time_s=5.0))
    timed_out = manager.step(StepInput(now_s=8.0, goal_time_s=5.0))

    # Then: 제한 전에는 대기 관측 명령을 유지하고 제한 도달 시 S11로 중단
    assert waiting == StepResult(command=ObserveStandbyCommand(episode_id=1))
    assert timed_out == StepResult(transition=(BehaviorState.STANDBY, BehaviorState.STOP))
    assert manager.failure == "initial recognition timeout"


def test_cancel_before_recognition() -> None:
    """취소 요청을 받은 S0는 동시에 도착한 유효 관측으로 S1에 진입하지 않는다."""
    # Given: 초기 인식 중인 작업
    manager = TaskManager()
    manager.start(1)

    # When: 취소 직후 유효한 두 목표 도착
    manager.request_cancel()
    result = manager.step(StepInput(standby_sample=VALID))

    # Then: 추가 전이와 명령 모두 차단
    assert result == StepResult() and manager.is_finished() and manager.targets is None


def _reached_observation(stamp_s: float = 11.20, **overrides: float | bool) -> JointObservation:
    """6-4 도달 기준과 7축 정지·그리퍼 열림을 만족하는 기본 S1 관측을 만든다."""
    base: dict[str, float | bool] = dict(
        stamp_s=stamp_s,
        gripper_rad=0.15,
        max_speed_rad_s=0.001,
        still_confirmed=True,
        horizontal_err_m=0.0005,
        vertical_err_m=0.0005,
        rotation_err_deg=0.2,
    )
    base.update(overrides)
    return JointObservation(**base)  # type: ignore[arg-type]


def _enter_s1(manager: TaskManager) -> StepResult:
    """1회차를 S0에서 유효 관측으로 S1에 진입시킨다."""
    manager.start(1)
    entered = manager.step(StepInput(standby_sample=VALID, now_s=10.5))
    assert entered == StepResult(transition=(BehaviorState.STANDBY, BehaviorState.PRE_APPROACH))
    return entered


def test_s1_test_mode_issues_once_and_stops_at_s2() -> None:
    """S1 시험 모드는 접근 명령을 한 번만 발급하고 도달·정지 확인 뒤 S2 진입에서 종료한다."""
    # Given: 별도 S1 시험 모드로 1회차를 S1에 진입시킨 작업 관리자 준비
    manager = TaskManager(s1_approach_test=True)
    _enter_s1(manager)

    # When: S1 첫 주기, 계획 중 주기, 실행 성공 및 도달·정지 완료 주기를 차례로 실행
    first = manager.step(StepInput(now_s=10.52))
    waiting = manager.step(StepInput(
        now_s=10.80,
        approach_feedback=ApproachFeedback(1, 1, 1, ApproachExecPhase.PLANNING),
    ))
    reached = manager.step(StepInput(
        now_s=11.21,
        approach_feedback=ApproachFeedback(
            1, 1, 1, ApproachExecPhase.SUCCEEDED,
            joint_observation=_reached_observation(stamp_s=11.20),
        ),
    ))
    after_s2 = manager.step(StepInput(now_s=11.23))

    # Then: 명령 1회 발급, 대기 중 중복 명령 없음, S2 진입 후 즉시 종료(하강 0회)
    assert first == StepResult(command=ApproachBottleCommand(1, 1, 1, VALID))
    assert waiting == StepResult()
    assert reached == StepResult(transition=(BehaviorState.PRE_APPROACH, BehaviorState.APPROACH))
    assert manager.is_finished()
    assert after_s2 == StepResult()


@pytest.mark.parametrize('error_msg', ['IK failed: code=-31 attempts=3', 'planning failed: code=-1'])
def test_s1_ik_or_plan_failure_aborts_to_s11(error_msg: str) -> None:
    """IK 최종 실패나 계획 실패가 보고되면 S2 진입을 차단하고 S11로 중단한다."""
    # Given: S1에서 접근 명령을 1회 발급한 작업 관리자 준비
    manager = TaskManager(s1_approach_test=True)
    _enter_s1(manager)
    manager.step(StepInput(now_s=10.52))

    # When: 동일 요청 번호로 실패 피드백 전달
    failed = manager.step(StepInput(
        now_s=10.90,
        approach_feedback=ApproachFeedback(1, 1, 1, ApproachExecPhase.FAILED, error=error_msg),
    ))

    # Then: S11 전이와 중단 명령을 반환하고 실패 원인을 보존
    assert failed == StepResult(
        transition=(BehaviorState.PRE_APPROACH, BehaviorState.STOP),
        command=AbortMotionCommand(1, 1, 1, error_msg),
    )
    assert manager.failure == error_msg and manager.is_finished()


def test_s1_prohibited_contact_overrides_reached_success() -> None:
    """실행 성공과 도달 조건이 충족돼도 금지 접촉이 동시 발생하면 S11 중단이 우선한다."""
    # Given: S1 접근 명령을 발급한 작업 관리자 준비
    manager = TaskManager(s1_approach_test=True)
    _enter_s1(manager)
    manager.step(StepInput(now_s=10.52))

    # When: 실행 성공·도달 완료와 금지 접촉을 같은 주기에 전달
    result = manager.step(StepInput(
        now_s=11.21,
        approach_feedback=ApproachFeedback(
            1, 1, 1, ApproachExecPhase.SUCCEEDED,
            joint_observation=_reached_observation(stamp_s=11.20),
        ),
        prohibited_contact=True,
        prohibited_contact_detail='PRINT:finger<->bottle_body@11.100s',
    ))

    # Then: S2 대신 S11로 전이하고 중단 명령을 반환
    assert result.transition == (BehaviorState.PRE_APPROACH, BehaviorState.STOP)
    assert isinstance(result.command, AbortMotionCommand)
    assert 'PRINT' in manager.failure


def test_s1_ignores_stale_request_and_holds_on_missing_joints_until_timeout() -> None:
    """이전 요청의 지연 결과는 차단하고, 관절 누락·만료 시 전이를 보류하다 2초 초과 시 S11로 간다."""
    # Given: 1회차 S1 명령을 발급한 작업 관리자 준비 (진입 시각 10.5초, 제한 2.0초)
    manager = TaskManager(s1_approach_test=True, s1_timeout_s=2.0)
    _enter_s1(manager)
    manager.step(StepInput(now_s=10.52))

    # When: 이전 요청 번호(request_id=0)의 지연 성공과 현재 요청의 관절 누락·만료(25 ms) 전달
    stale_req = manager.step(StepInput(
        now_s=11.21,
        approach_feedback=ApproachFeedback(
            1, 1, 0, ApproachExecPhase.SUCCEEDED,
            joint_observation=_reached_observation(stamp_s=11.20),
        ),
    ))
    missing_joints = manager.step(StepInput(
        now_s=11.50,
        approach_feedback=ApproachFeedback(1, 1, 1, ApproachExecPhase.SUCCEEDED, joint_observation=None),
    ))
    stale_joints = manager.step(StepInput(
        now_s=11.525,
        approach_feedback=ApproachFeedback(
            1, 1, 1, ApproachExecPhase.SUCCEEDED,
            joint_observation=_reached_observation(stamp_s=11.500),
        ),
    ))
    timed_out = manager.step(StepInput(
        now_s=12.50,
        approach_feedback=ApproachFeedback(
            1, 1, 1, ApproachExecPhase.SUCCEEDED,
            joint_observation=_reached_observation(stamp_s=12.495),
        ),
    ))

    # Then: 지연 요청·관절 누락·만료 표본 모두 전이 보류 후 2.0초 도달 시 S11 중단 우선
    assert stale_req == StepResult()
    assert missing_joints == StepResult()
    assert stale_joints == StepResult()
    assert timed_out.transition == (BehaviorState.PRE_APPROACH, BehaviorState.STOP)
    assert manager.failure == 'S1 approach timeout'
