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
    manager = EpisodeManager()
    episode = manager.start_episode()
    assert manager.finish_episode(episode, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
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

    duplicate = replace(TEMPORARY_OBSERVATION, seated=False, box_wall_contact=True)
    assert not manager.finish_episode(episode, BehaviorState.FINALIZE, duplicate)
    assert manager.records == {episode: record}


def test_completed_episode_preserves_seating_failure_and_wall_diagnostic():
    manager = EpisodeManager()
    episode = manager.start_episode()
    observation = replace(
        TEMPORARY_OBSERVATION,
        seated=False,
        box_wall_contact=True,
        first_failure_time_s=5.25,
        first_failure_reason="SUPPORT_LOST",
    )
    assert manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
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
    manager = EpisodeManager()
    episode = manager.start_episode()
    observation = replace(TEMPORARY_OBSERVATION, t_start_s=start, t_standby_s=standby)
    assert not manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
    assert manager.active and not manager.records
    assert not manager.has_next_episode()


def test_wrong_id_or_state_does_not_commit_a_record():
    manager = EpisodeManager()
    episode = manager.start_episode()
    assert not manager.finish_episode(episode + 1, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
    assert not manager.finish_episode(episode, BehaviorState.RETURN, TEMPORARY_OBSERVATION)
    assert not manager.finish_episode(episode, BehaviorState.STOP, TEMPORARY_OBSERVATION)
    assert manager.active and not manager.records


def test_sequential_episodes(episode_log):
    manager = EpisodeManager(episode_count=10)
    for episode in range(1, 11):
        assert manager.has_next_episode()
        assert manager.start_episode() == episode
        assert not manager.has_next_episode()
        with pytest.raises(RuntimeError):
            manager.start_episode()
        observation = replace(TEMPORARY_OBSERVATION, t_standby_s=2.0 + episode)
        assert not manager.finish_episode(episode - 1, BehaviorState.FINALIZE, observation)
        assert manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
        assert not manager.finish_episode(episode, BehaviorState.FINALIZE, observation)
        expected = BehaviorState.JUDGE_BATCH if episode == 10 else BehaviorState.STANDBY
        assert manager.decide_next_state() is expected
    assert list(manager.records) == list(range(1, 11))
    for episode, record in manager.records.items():
        assert record.trial_result.elapsed_s == episode
        assert record.diagnostic_log.trial_id == str(episode)
    assert not manager.has_next_episode()
    with pytest.raises(RuntimeError):
        manager.start_episode()
    assert len(episode_log.messages) == 20


def test_failed_episode_blocks_next():
    manager = EpisodeManager(episode_count=2)
    manager.start_episode()
    manager.stop()
    assert not manager.finish_episode(1, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
    assert not manager.records
    assert not manager.has_next_episode()


def test_decision_requires_a_finished_episode():
    manager = EpisodeManager()
    with pytest.raises(RuntimeError):
        manager.decide_next_state()
    manager.start_episode()
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


def test_stopped_batch_cannot_advance_even_with_complete_records():
    manager = EpisodeManager(episode_count=1)
    assert manager.finish_episode(
        manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
    )
    manager.stop()
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


@pytest.mark.parametrize("missing_id", [1, 2])
def test_missing_previous_or_current_record_blocks_final_transition(missing_id):
    manager = EpisodeManager(episode_count=2)
    for _ in range(2):
        assert manager.finish_episode(
            manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
        )
    del manager.records[missing_id]
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


def test_unexpected_record_blocks_next_episode():
    manager = EpisodeManager(episode_count=2)
    assert manager.finish_episode(
        manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
    )
    manager.records[2] = manager.records[1]
    with pytest.raises(RuntimeError):
        manager.decide_next_state()


@pytest.mark.parametrize(
    "count, expected",
    [(1, BehaviorState.JUDGE_BATCH), (2, BehaviorState.STANDBY)],
)
def test_seating_failure_counts_once_without_retry(count, expected):
    manager = EpisodeManager(episode_count=count)
    observation = replace(TEMPORARY_OBSERVATION, seated=False)
    assert manager.finish_episode(manager.start_episode(), BehaviorState.FINALIZE, observation)
    records = manager.records.copy()
    assert manager.decide_next_state() is expected
    assert manager.decide_next_state() is expected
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
    manager = EpisodeManager()
    for index in range(10):
        observation = replace(TEMPORARY_OBSERVATION, seated=index >= misses)
        assert manager.finish_episode(manager.start_episode(), BehaviorState.FINALIZE, observation)
    assert manager.finalize_batch().passed is expected


@pytest.mark.parametrize("event", ["print_contact", "dropped", "neighboring_bottle_contact"])
def test_batch_fails_on_one_prohibited_event(event):
    manager = completed_batch(**{event: True})
    assert manager.finalize_batch().passed is False


@pytest.mark.parametrize("limit, met", [(None, None), (5.0, True), (4.5, False)])
def test_batch_keeps_diagnostics_ordered_and_separate(limit, met):
    manager = completed_batch(t_standby_s=7.0, box_wall_contact=True)
    records = manager.records.copy()
    manager.records = dict(reversed(manager.records.items()))
    result = manager.finalize_batch(cycle_time_limit_s=limit)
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
    manager = completed_batch(count)
    assert manager.batch_result is None
    result = manager.finalize_batch()
    assert result.passed is (True if count == 10 else None)
    assert result.trial_count == len(result.diagnostics) == count
    assert manager.finalize_batch() is manager.batch_result is result
    messages = episode_log.messages
    assert sum("event=judgment " in msg for msg in messages) == (1 if count == 10 else 0)
    assert sum("event=trial_diagnostic " in msg for msg in messages) == count
    assert sum("event=batch_completed " in msg for msg in messages) == 1


@pytest.mark.parametrize("state", ["pending", "active", "missing", "extra", "stopped"])
def test_invalid_batch_cannot_be_judged(state, episode_log):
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
    with pytest.raises(RuntimeError):
        manager.finalize_batch()
    assert manager.batch_result is None
    assert not any("event=" in message for message in episode_log.messages)
