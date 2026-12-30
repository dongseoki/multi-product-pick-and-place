"""ROS 없이 S10 결과 저장과 S12 분기, S13 판정과 진단을 검증한다."""

from dataclasses import replace

import pytest

from src.judge import TrialResult
from src.multi_ppp_application.multi_ppp_application.behavior_state import BehaviorState
from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    TEMPORARY_OBSERVATION,
    EpisodeManager,
)


def test_completed_episode_stores_result_and_diagnostic_once():
    """정상 완료된 회차는 판정 결과와 진단 로그를 한 번만 저장하고 중복 저장을 막는다."""
    # Given: 1회차를 시작한 회차 관리자 준비
    manager = EpisodeManager()
    episode = manager.start_episode()

    # When: S10(FINALIZE) 상태에서 기본 관측 결과로 회차를 완료
    committed = manager.finish_episode(episode, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)

    # Then: 회차 결과와 진단 로그가 기대값대로 저장됨
    assert committed
    record = manager.records[episode]
    assert record.trial_result == TrialResult(
        print_contact=False,
        dropped=False,
        seated=True,
        neighboring_bottle_contact=False,
        elapsed_s=4.5,
    )
    assert record.diagnostic_log.trial_id == str(episode)
    assert record.diagnostic_log.end_reason == "COMPLETED"
    assert not record.diagnostic_log.box_wall_contact
    assert record.diagnostic_log.first_failure_time_s is None

    # Given: 다른 관측 값을 가진 중복 완료 입력 준비
    duplicate = replace(TEMPORARY_OBSERVATION, seated=False, box_wall_contact=True)

    # When: 이미 완료된 같은 회차 ID로 다시 완료 시도
    re_committed = manager.finish_episode(episode, BehaviorState.FINALIZE, duplicate)

    # Then: 중복 저장이 거부되고 최초 기록이 그대로 유지됨
    assert not re_committed
    assert manager.records == {episode: record}


def test_completed_episode_preserves_seating_failure_and_wall_diagnostic():
    """안착 실패와 박스 벽 접촉·최초 실패 시각 진단 정보가 회차 기록에 보존된다."""
    # Given: 1회차를 시작한 관리자와 안착 실패·벽 접촉이 포함된 관측 준비
    manager = EpisodeManager()
    episode = manager.start_episode()
    observation = replace(
        TEMPORARY_OBSERVATION,
        seated=False,
        box_wall_contact=True,
        first_failure_time_s=5.25,
        first_failure_reason="SUPPORT_LOST",
    )

    # When: S10(FINALIZE) 상태에서 회차 완료 실행
    committed = manager.finish_episode(episode, BehaviorState.FINALIZE, observation)

    # Then: 안착 실패 결과와 벽 접촉·실패 원인 진단 필드가 누락 없이 보존됨
    assert committed
    record = manager.records[episode]
    assert not record.trial_result.seated
    assert not record.trial_result.print_contact
    assert not record.trial_result.neighboring_bottle_contact
    assert record.diagnostic_log.box_wall_contact
    assert record.diagnostic_log.first_failure_time_s == 5.25
    assert record.diagnostic_log.first_failure_reason == "SUPPORT_LOST"
    assert record.diagnostic_log.end_reason == "COMPLETED"


@pytest.mark.parametrize("start, standby", [
    (None, 6.5), (2.0, None), (6.5, 2.0), (float("nan"), 6.5), (2.0, float("inf")),
])
def test_invalid_simulation_times_keep_episode_open(start, standby):
    """시뮬레이션 시작·대기 복귀 시각이 유효하지 않으면 회차 완료를 거부하고 활성 상태를 유지한다."""
    # Given: 1회차를 시작한 관리자와 비정상 시각(누락·역전·NaN·Inf)을 가진 관측 준비
    manager = EpisodeManager()
    episode = manager.start_episode()
    observation = replace(TEMPORARY_OBSERVATION, t_start_s=start, t_standby_s=standby)

    # When: 유효하지 않은 시각으로 회차 완료 시도
    committed = manager.finish_episode(episode, BehaviorState.FINALIZE, observation)

    # Then: 완료가 거부되고 회차는 활성 상태로 남아 기록과 다음 회차 진행이 막힘
    assert not committed
    assert manager.active and not manager.records
    assert not manager.has_next_episode()


def test_wrong_id_or_state_does_not_commit_a_record():
    """활성 회차 ID나 S10(FINALIZE) 상태가 일치하지 않으면 기록을 저장하지 않는다."""
    # Given: 1회차가 활성화된 회차 관리자 준비
    manager = EpisodeManager()
    episode = manager.start_episode()

    # When: 잘못된 회차 ID 또는 RETURN·STOP 상태로 완료 시도
    wrong_id = manager.finish_episode(episode + 1, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
    wrong_return = manager.finish_episode(episode, BehaviorState.RETURN, TEMPORARY_OBSERVATION)
    wrong_stop = manager.finish_episode(episode, BehaviorState.STOP, TEMPORARY_OBSERVATION)

    # Then: 모든 시도가 거부되고 회차는 미완료 상태로 유지됨
    assert not wrong_id
    assert not wrong_return
    assert not wrong_stop
    assert manager.active and not manager.records


def test_sequential_episodes(episode_log):
    """10회차를 순차 실행하면 각 회차의 기록·분기(S0/S13)·시작/종료 로그가 정확히 누적된다."""
    # Given: 10회차 배치용 회차 관리자 준비
    manager = EpisodeManager(episode_count=10)

    for episode in range(1, 11):
        # Given: 다음 회차 시작 가능 상태 확인 및 회차별 관측 준비
        assert manager.has_next_episode()
        started_id = manager.start_episode()
        observation = replace(TEMPORARY_OBSERVATION, t_standby_s=2.0 + episode)

        # When: 중복 시작·오류 ID 완료·정상 완료·중복 완료와 다음 상태 분기 실행
        assert started_id == episode
        assert not manager.has_next_episode()
        with pytest.raises(RuntimeError):
            manager.start_episode()
        wrong_id_committed = manager.finish_episode(
            episode - 1, BehaviorState.FINALIZE, observation,
        )
        committed = manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
        duplicate_committed = manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
        next_state = manager.decide_next_state()

        # Then: 정상 ID만 1회 저장되고 1~9회차는 STANDBY, 10회차는 JUDGE_BATCH로 분기
        assert not wrong_id_committed
        assert committed
        assert not duplicate_committed
        expected = BehaviorState.JUDGE_BATCH if episode == 10 else BehaviorState.STANDBY
        assert next_state is expected

    # Then: 1~10회차 기록·소요 시간·로그 20건이 모두 누적되고 추가 회차 시작은 불가
    assert list(manager.records) == list(range(1, 11))
    for episode, record in manager.records.items():
        assert record.trial_result.elapsed_s == episode
        assert record.diagnostic_log.trial_id == str(episode)
    assert not manager.has_next_episode()
    with pytest.raises(RuntimeError):
        manager.start_episode()
    assert len(episode_log.messages) == 20


def test_failed_episode_blocks_next():
    """회차 중단(stop) 이후에는 현재 회차 완료와 다음 회차 진행이 모두 차단된다."""
    # Given: 2회차 배치에서 1회차를 시작한 관리자 준비
    manager = EpisodeManager(episode_count=2)
    manager.start_episode()

    # When: 배치를 중단한 뒤 1회차 완료를 시도
    manager.stop()
    committed = manager.finish_episode(1, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)

    # Then: 완료가 거부되고 기록과 다음 회차 진행 가능 여부가 모두 거짓
    assert not committed
    assert not manager.records
    assert not manager.has_next_episode()


def test_decision_requires_a_finished_episode():
    """완료된 회차가 없거나 진행 중이면 다음 상태 분기(S12)를 호출할 수 없다."""
    # Given: 아직 회차를 시작하지 않은 관리자 준비
    manager = EpisodeManager()

    # When: 시작 전 다음 상태 분기 호출
    # Then: RuntimeError 발생
    with pytest.raises(RuntimeError):
        manager.decide_next_state()

    # Given: 1회차를 시작했지만 아직 완료하지 않은 상태
    manager.start_episode()

    # When: 진행 중 다음 상태 분기 호출
    # Then: RuntimeError 발생
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


def test_stopped_batch_cannot_advance_even_with_complete_records():
    """모든 회차 기록이 완료되었더라도 stop 상태이면 다음 상태 분기가 차단된다."""
    # Given: 1회차 배치를 완료한 뒤 stop으로 전환한 관리자 준비
    manager = EpisodeManager(episode_count=1)
    assert manager.finish_episode(
        manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
    )
    manager.stop()

    # When: 중단된 배치에서 다음 상태 분기 호출
    # Then: RuntimeError 발생
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


@pytest.mark.parametrize("missing_id", [1, 2])
def test_missing_previous_or_current_record_blocks_final_transition(missing_id):
    """이전 또는 현재 회차 기록이 하나라도 누락되면 최종 분기(S12)가 차단된다."""
    # Given: 2회차 모두 완료한 뒤 지정된 회차 기록을 삭제한 관리자 준비
    manager = EpisodeManager(episode_count=2)
    for _ in range(2):
        assert manager.finish_episode(
            manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
        )
    del manager.records[missing_id]

    # When: 누락된 기록 상태에서 다음 상태 분기 호출
    # Then: RuntimeError 발생
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


def test_unexpected_record_blocks_next_episode():
    """아직 실행하지 않은 회차의 예기치 않은 기록이 존재하면 다음 회차 분기가 차단된다."""
    # Given: 1회차만 완료한 뒤 미실행 2회차 기록을 임의로 삽입한 관리자 준비
    manager = EpisodeManager(episode_count=2)
    assert manager.finish_episode(
        manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
    )
    manager.records[2] = manager.records[1]

    # When: 비정상 기록 상태에서 다음 상태 분기 호출
    # Then: RuntimeError 발생
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


@pytest.mark.parametrize(
    "count, expected",
    [(1, BehaviorState.JUDGE_BATCH), (2, BehaviorState.STANDBY)],
)
def test_seating_failure_counts_once_without_retry(count, expected):
    """안착 실패 회차도 재시도 없이 1회로 집계하고 분기 호출은 멱등적으로 동작한다."""
    # Given: 안착 실패 관측으로 1회차를 완료한 관리자 준비
    manager = EpisodeManager(episode_count=count)
    observation = replace(TEMPORARY_OBSERVATION, seated=False)
    assert manager.finish_episode(manager.start_episode(), BehaviorState.FINALIZE, observation)
    records = manager.records.copy()

    # When: 다음 상태 분기를 두 번 호출
    first_decision = manager.decide_next_state()
    second_decision = manager.decide_next_state()

    # Then: 총 회차 수에 맞는 분기 상태를 일관되게 반환하고 기록은 변경되지 않음
    assert first_decision is expected
    assert second_decision is expected
    assert manager.episode_id == 1
    assert manager.records == records
    if count == 2:
        assert manager.start_episode() == 2


def completed_batch(count=10, **changes):
    """마지막 회차에만 다른 관측을 주고 S10을 거쳐 기록한다."""
    manager = EpisodeManager(episode_count=count)
    for episode in range(1, count + 1):
        observation = TEMPORARY_OBSERVATION
        if episode == count:
            observation = replace(observation, **changes)
        assert manager.finish_episode(manager.start_episode(), BehaviorState.FINALIZE, observation)
    return manager


@pytest.mark.parametrize("misses, expected", [(0, True), (1, True), (2, False)])
def test_batch_seating_threshold(misses, expected):
    """10회 배치 최종 판정에서 미안착 0·1회는 합격, 2회 이상은 불합격한다."""
    # Given: 미안착 횟수(misses)를 반영한 10회 완료 배치 준비
    manager = EpisodeManager()
    for index in range(10):
        observation = replace(TEMPORARY_OBSERVATION, seated=index >= misses)
        assert manager.finish_episode(manager.start_episode(), BehaviorState.FINALIZE, observation)

    # When: S13 최종 배치 판정 실행
    result = manager.finalize_batch()

    # Then: 안착 임계치(9/10)에 따른 기대 합격 여부 반환
    assert result.passed is expected


@pytest.mark.parametrize("event", ["print_contact", "dropped", "neighboring_bottle_contact"])
def test_batch_fails_on_one_prohibited_event(event):
    """10회 중 한 회차라도 금지 사건이 발생하면 최종 배치 판정은 불합격한다."""
    # Given: 마지막 회차에 금지 사건이 1회 발생한 10회 완료 배치 준비
    manager = completed_batch(**{event: True})

    # When: S13 최종 배치 판정 실행
    result = manager.finalize_batch()

    # Then: 금지 사건으로 인해 불합격 반환
    assert result.passed is False


@pytest.mark.parametrize("limit, met", [(None, None), (5.0, True), (4.5, False)])
def test_batch_keeps_diagnostics_ordered_and_separate(limit, met):
    """최종 배치 판정은 진단 목록을 회차 ID 순으로 정렬하고 사이클타임·벽 접촉을 별도 유지한다."""
    # Given: 마지막 회차에 5.0초 소요·벽 접촉이 있고 내부 딕셔너리 순서가 뒤집힌 10회 배치 준비
    manager = completed_batch(t_standby_s=7.0, box_wall_contact=True)
    records = manager.records.copy()
    manager.records = dict(reversed(manager.records.items()))

    # When: 지정된 사이클타임 상한으로 최종 배치 판정 실행
    result = manager.finalize_batch(cycle_time_limit_s=limit)

    # Then: 합격 판정과 별도로 1~10회차 순 진단 정보와 마지막 회차의 시간·벽 접촉이 보존됨
    assert result.passed is True
    assert result.trial_count == 10
    assert result.cycle_time_limit_s == limit
    assert [item.trial_id for item in result.diagnostics] == [str(i) for i in range(1, 11)]
    for item in result.diagnostics[:-1]:
        assert item.elapsed_s == 4.5
        assert item.cycle_time_met is (None if limit is None else True)
        assert item.box_wall_contact is False
    last = result.diagnostics[-1]
    assert last.elapsed_s == 5.0
    assert last.cycle_time_met is met
    assert last.box_wall_contact is True
    assert manager.records == records


@pytest.mark.parametrize("count", [2, 10, 11])
def test_batch_recorded_once_and_checks_skip_judgment(count, episode_log):
    """배치 결과는 1회만 확정되며 10회가 아닌 점검 실행은 합격 판정을 생략한다."""
    # Given: 회차 수가 2·10·11인 완료 배치 준비
    manager = completed_batch(count)
    assert manager.batch_result is None

    # When: 최종 배치 판정을 두 번 연속 호출
    result = manager.finalize_batch()
    repeated = manager.finalize_batch()

    # Then: 10회일 때만 judgment 로그·합격 판정을 기록하고 재호출 시 동일 결과 객체 반환
    assert result.passed is (True if count == 10 else None)
    assert result.trial_count == len(result.diagnostics) == count
    assert repeated is manager.batch_result is result
    messages = episode_log.messages
    assert sum("event=judgment " in msg for msg in messages) == (1 if count == 10 else 0)
    assert sum("event=trial_diagnostic " in msg for msg in messages) == count
    assert sum("event=batch_completed " in msg for msg in messages) == 1


@pytest.mark.parametrize("state", ["pending", "active", "missing", "extra", "stopped"])
def test_invalid_batch_cannot_be_judged(state, episode_log):
    """미완료·진행 중·기록 불일치·중단 상태에서는 최종 배치 판정을 거부하고 이벤트를 남기지 않는다."""
    # Given: state 매개변수에 따른 비정상 배치 상태 구성
    manager = completed_batch(2)
    if state in ("pending", "active"):
        manager = EpisodeManager()
        assert manager.finish_episode(
            manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
        )
        if state == "active":
            manager.start_episode()
    elif state == "missing":
        del manager.records[1]
    elif state == "extra":
        manager.records[3] = manager.records[1]
    else:
        manager.stop()

    # When: 비정상 배치 상태에서 최종 배치 판정 호출
    # Then: RuntimeError가 발생하고 배치 결과와 이벤트가 남지 않음
    with pytest.raises(RuntimeError):
        manager.finalize_batch()
    assert manager.batch_result is None
    assert not any("event=" in message for message in episode_log.messages)


def test_initialization_failure_stops_selected_episode_without_record():
    """7회차 초기화 오류는 S11과 원인을 남기고 임시 성공 저장과 다음 회차 시작을 차단한다."""
    # Given: 7회차부터 두 배치를 실행하는 회차 관리자 준비
    manager = EpisodeManager(episode_count=2, start_episode_id=7)
    episode = manager.start_episode()

    # When: 대기 명령 검증 실패로 초기화를 중단
    state = manager.abort_initialization("invalid standby command")

    # Then: 해당 회차에서 S11로 전이하고 결과 저장과 후속 요청을 차단
    assert episode == 7
    assert state is BehaviorState.STOP
    assert manager.initialization_error == "invalid standby command"
    assert not manager.has_next_episode()
    assert not manager.finish_episode(episode, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
    assert not manager.records


def test_auto_start_once_per_active_episode() -> None:
    """준비 후 시작 시각은 회차별로 한 번만 기록하며 임시 집계와 섞이지 않는다."""
    # Given: 첫 회차를 준비한 관리자
    manager = EpisodeManager()
    episode: int = manager.start_episode()

    # When: 잘못된 시각, 정상 시각, 중복 시각을 차례로 전달하고 회차 종료
    with pytest.raises(ValueError):
        manager.record_start(float("nan"))
    manager.record_start(17.5)
    with pytest.raises(RuntimeError):
        manager.record_start(18.0)
    manager.finish_episode(episode, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)

    # Then: 원래 시각과 임시 결과를 따로 유지하며 종료 후 기록 차단
    assert manager.start_times == {episode: 17.5}
    assert manager.records[episode].trial_result.elapsed_s == 4.5
    with pytest.raises(RuntimeError):
        manager.record_start(20.0)
