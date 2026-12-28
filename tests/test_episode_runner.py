"""설치한 ROS 2 실행 파일과 런처가 임시 회차 한 번을 완료하는지 확인한다."""

import os
import re
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("ros2") is None, reason="ROS 2 환경 필요")
@pytest.mark.parametrize("command", [
    ["ros2", "run", "multi_ppp_application", "episode_runner"],
    ["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py"],
], ids=["run", "launch"])
def test_single_episode(command, tmp_path):
    """저장소 밖에서 시작과 종료가 순서대로 한 번씩 출력되고 정상 종료한다."""
    result = subprocess.run(
        command, cwd=tmp_path, text=True, timeout=20,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "PPP_LOG_LEVEL": "INFO", "PPP_LOG_FILE": ""},
    )
    assert result.returncode == 0, result.stdout
    assert re.findall(r"episode=\d+ (?:start|end)\b", result.stdout) == [
        "episode=1 start", "episode=1 end",
    ], result.stdout
    if command[1] == "launch":
        assert "process has finished cleanly" in result.stdout, result.stdout
