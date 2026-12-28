"""ROS 없이 회차 실행 정책과 결과 중복 방지를 검증한다."""

import pytest

from src.multi_ppp_application.multi_ppp_application.episode_manager import EpisodeManager


def test_sequential_episodes(episode_log):
    manager = EpisodeManager(episode_count=10)
    for episode in range(1, 11):
        assert manager.has_next_episode()
        assert manager.start_episode() == episode
        assert not manager.has_next_episode()
        with pytest.raises(RuntimeError):
            manager.start_episode()
        assert not manager.finish_episode(episode - 1, "S10")
        assert manager.finish_episode(episode, "S10")
        assert not manager.finish_episode(episode, "S10")
    assert not manager.has_next_episode()
    with pytest.raises(RuntimeError):
        manager.start_episode()
    assert len(episode_log.messages) == 20


def test_failed_episode_blocks_next():
    manager = EpisodeManager(episode_count=2)
    manager.start_episode()
    manager.stop()
    assert not manager.finish_episode(1, "S10")
    assert not manager.has_next_episode()
