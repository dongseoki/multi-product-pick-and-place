"""진단 로그의 회차 연결과 출력 경계를 확인한다."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.multi_ppp_application.multi_ppp_application.behavior_state import BehaviorState
from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    TEMPORARY_OBSERVATION,
    EpisodeManager,
)

ROOT = Path(__file__).resolve().parents[1]


def test_episode_boundaries(episode_log):
    """한 회차의 시작과 종료에 동일한 ID를 기록한다."""
    manager = EpisodeManager()
    episode_id = manager.start_episode()
    manager.finish_episode(episode_id, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)
    assert episode_log.messages == ["episode=1 start", "episode=1 end"]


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
from src.multi_ppp_application.multi_ppp_application.behavior_state import BehaviorState
from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    TEMPORARY_OBSERVATION, EpisodeManager,
)
setup_logging()
setup_logging()
manager = EpisodeManager()
manager.finish_episode(
    manager.start_episode(), BehaviorState.FINALIZE, TEMPORARY_OBSERVATION,
)
"""],
        cwd=ROOT, capture_output=True, text=True, check=True, env=env,
    )
    lines = result.stderr.splitlines()
    assert len(lines) == 2
    assert "episode=1 start" in lines[0] and "episode=1 end" in lines[-1]
