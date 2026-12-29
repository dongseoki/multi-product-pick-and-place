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
    # Given: 회차 관리자 준비
    manager = EpisodeManager()

    # When: 1회차를 시작하고 최종 상태(FINALIZE)로 종료
    episode_id = manager.start_episode()
    manager.finish_episode(episode_id, BehaviorState.FINALIZE, TEMPORARY_OBSERVATION)

    # Then: 시작·종료 로그에 동일한 episode=1 ID가 순서대로 남음
    assert episode_log.messages == ["episode=1 start", "episode=1 end"]


def test_scene_cli_logs_separately(tmp_path):
    """검사 결과는 stdout에 유지하고 진단은 stderr와 지정한 파일에 남긴다."""
    # Given: v0 모델 존재 확인 및 진단 로그 파일 경로·환경 변수 준비
    if not (ROOT / "scenes/_mycobot/robot.xml").exists():
        pytest.skip("먼저 scripts/prepare_v0_robot.py로 v0 모델 생성")
    path = tmp_path / "logs" / "scene.log"
    env = {**os.environ, "PPP_LOG_LEVEL": "DEBUG", "PPP_LOG_FILE": str(path)}

    # When: 장면 검사 CLI를 하위 프로세스로 실행
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_v0_scene.py")],
        cwd=tmp_path, capture_output=True, text=True, check=True, env=env,
    )

    # Then: stdout에는 PASS 요약만 출력되고 진단 이벤트는 stderr와 로그 파일에 기록됨
    assert "PASS:" in result.stdout and "event=" not in result.stdout
    assert "event=scene_check" in result.stderr
    assert "timestep_s=0.001" in path.read_text(encoding="utf-8")


def test_default_episode_output():
    """로깅을 두 번 설정해도 단일 회차의 로그가 중복되지 않는다."""
    # Given: 로깅 환경 변수를 비운 기본 환경과 중복 초기화 실행 코드 준비
    env = os.environ.copy()
    env.pop("PPP_LOG_LEVEL", None)
    env.pop("PPP_LOG_FILE", None)
    script = """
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
"""

    # When: 로깅 중복 초기화 후 단일 회차를 시작·종료하는 하위 프로세스 실행
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT, capture_output=True, text=True, check=True, env=env,
    )

    # Then: stderr에 시작과 종료 로그가 중복 없이 정확히 2줄만 출력됨
    lines = result.stderr.splitlines()
    assert len(lines) == 2
    assert "episode=1 start" in lines[0] and "episode=1 end" in lines[-1]
