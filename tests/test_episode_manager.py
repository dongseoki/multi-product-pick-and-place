"""ROS 없이 회차 실행 정책과 S10 결과 저장을 검증한다."""

from dataclasses import replace

import pytest

from src.judge import TrialResult
from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    TEMPORARY_OBSERVATION,
    EpisodeManager,
)


def test_completed_episode_stores_result_and_diagnostic_once():
    manager = EpisodeManager()
    episode = manager.start_episode()
    assert manager.finish_episode(episode, "S10", TEMPORARY_OBSERVATION)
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
    assert not manager.finish_episode(episode, "S10", duplicate)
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
    assert manager.finish_episode(episode, "S10", observation)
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
    assert not manager.finish_episode(episode, "S10", observation)
    assert manager.active and not manager.records
    assert not manager.has_next_episode()


def test_wrong_id_or_state_does_not_commit_a_record():
    manager = EpisodeManager()
    episode = manager.start_episode()
    assert not manager.finish_episode(episode + 1, "S10", TEMPORARY_OBSERVATION)
    assert not manager.finish_episode(episode, "S9", TEMPORARY_OBSERVATION)
    assert not manager.finish_episode(episode, "S11", TEMPORARY_OBSERVATION)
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
        assert not manager.finish_episode(episode - 1, "S10", observation)
        assert manager.finish_episode(episode, "S10", observation)
        assert not manager.finish_episode(episode, "S10", observation)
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
    assert not manager.finish_episode(1, "S10", TEMPORARY_OBSERVATION)
    assert not manager.records
    assert not manager.has_next_episode()
