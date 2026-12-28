"""진단 로그의 회차 연결과 출력 경계를 확인한다."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    EpisodeManager,
)
from src.multi_ppp_application.multi_ppp_application.task_manager import TaskManager

ROOT = Path(__file__).resolve().parents[1]


def test_episode_boundaries(episode_log):
    """시작부터 상태 전이와 종료까지 호출자가 지정한 회차 ID를 유지한다."""
    EpisodeManager(None, TaskManager()).run(episode_id=7)
    messages = episode_log.messages
    assert messages[0] == "episode=7 start"
    assert messages[-1] == "episode=7 end"
    assert all(message.startswith("episode=7 ") for message in messages)


def test_scene_cli_logs_separately(tmp_path):
    """검사 결과는 stdout에 유지하고 진단은 stderr와 지정한 파일에 남긴다."""
    if not (ROOT / "scenes/_mycobot/robot.xml").exists():
        pytest.skip("먼저 scripts/prepare_v0_robot.py로 v0 모델 생성")
    path = tmp_path / "logs" / "scene.log"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_v0_scene.py")],
        cwd=tmp_path, capture_output=True, text=True, check=True,
        env={**os.environ, "PPP_LOG_LEVEL": "DEBUG", "PPP_LOG_FILE": str(path)},
    )
    assert "PASS:" in result.stdout and "event=" not in result.stdout
    assert "event=scene_check" in result.stderr
    assert "timestep_s=0.001" in path.read_text(encoding="utf-8")


def test_default_episode_output():
    """로깅을 두 번 설정해도 단일 회차의 로그가 중복되지 않는다."""
    env = os.environ.copy()
    env.pop("PPP_LOG_LEVEL", None)
    env.pop("PPP_LOG_FILE", None)
    result = subprocess.run(
        [sys.executable, "-c", """
from scripts.logging_config import setup_logging
from src.multi_ppp_application.multi_ppp_application.episode_manager import EpisodeManager
from src.multi_ppp_application.multi_ppp_application.task_manager import TaskManager
setup_logging()
setup_logging()
EpisodeManager(None, TaskManager()).run()
"""],
        cwd=ROOT, capture_output=True, text=True, check=True, env=env,
    )
    lines = result.stderr.splitlines()
    assert len(lines) == 12
    assert "episode=1 start" in lines[0] and "episode=1 end" in lines[-1]
