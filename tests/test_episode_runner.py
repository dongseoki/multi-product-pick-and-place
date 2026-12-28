"""설치한 ROS 2 실행 파일과 런처의 임시 10회 실행을 검증한다."""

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
def test_ten_episodes(command, tmp_path):
    """저장소 밖에서 10회분의 시작, 전이, 종료를 순서대로 출력하고 정상 종료한다."""
    result = subprocess.run(
        command, cwd=tmp_path, text=True, timeout=20,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "PPP_LOG_LEVEL": "INFO", "PPP_LOG_FILE": ""},
    )
    assert result.returncode == 0, result.stdout
    expected = []
    for episode in range(1, 11):
        expected.append(f"episode={episode} start")
        expected.extend(
            f"episode={episode} from=S{state} to=S{state + 1}" for state in range(10)
        )
        expected.append(f"episode={episode} end")
    assert re.findall(r"episode=.*", result.stdout) == expected, result.stdout
    if command[1] == "launch":
        assert "process has finished cleanly" in result.stdout, result.stdout
