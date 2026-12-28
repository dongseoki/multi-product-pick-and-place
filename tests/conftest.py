"""회차 실행 테스트에서 공통으로 사용하는 로그 수집 설정."""

import logging

import pytest


@pytest.fixture
def episode_log(caplog, monkeypatch):
    """ROS 2의 LaunchLogger도 pytest의 루트 로그 수집기에 전달하도록 한다."""
    from src.multi_ppp_application.multi_ppp_application import episode_manager, task_manager

    for module in (episode_manager, task_manager):
        monkeypatch.setattr(logging.getLogger(module.__name__), "propagate", True)
    caplog.set_level(logging.INFO)
    return caplog
