"""진단 로그의 회차 연결과 출력 경계를 확인한다."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.multi_ppp_application.multi_ppp_application.episode_manager import (
    EpisodeManager,
)

ROOT = Path(__file__).resolve().parents[1]


def test_episode_boundaries(caplog):
    """호출자가 지정한 회차가 시작과 종료 양쪽에 남는다."""
    with caplog.at_level(logging.INFO):
        EpisodeManager(None, None).run(episode_id=7)
    start, end = caplog.messages
    assert "episode=7 start" in start and "episode=7 end" in end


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
    """기존 1회 실행 명령의 시작·종료 메시지가 설정 중복 없이 한 번씩 출력된다."""
    env = os.environ.copy()
    env.pop("PPP_LOG_LEVEL", None)
    env.pop("PPP_LOG_FILE", None)
    result = subprocess.run(
        [sys.executable, "-c", """
from scripts.logging_config import setup_logging
from src.multi_ppp_application.multi_ppp_application.episode_manager import EpisodeManager
setup_logging()
setup_logging()
EpisodeManager(None, None).run()
"""],
        cwd=ROOT, capture_output=True, text=True, check=True, env=env,
    )
    start, end = result.stderr.splitlines()
    assert "episode=1 start" in start and "episode=1 end" in end
