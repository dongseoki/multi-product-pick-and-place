"""독립된 ROS 도메인에서 설치된 실행 파일과 Action 계약을 검증한다."""

from contextlib import contextmanager
import os
import re
import shutil
import signal
import subprocess
import time

import pytest

pytestmark = pytest.mark.skipif(shutil.which("ros2") is None, reason="ROS 2 환경 필요")
RUN = ["ros2", "run", "multi_ppp_application"]


@pytest.fixture(autouse=True)
def isolated_domain(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", str(20 + os.getpid() % 70))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("PPP_LOG_LEVEL", "INFO")
    monkeypatch.delenv("PPP_LOG_FILE", raising=False)


@contextmanager
def process(command, path):
    with path.open("w") as output:
        child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            yield child
        finally:
            if child.poll() is None:
                # launch는 직접 자식들에게 종료 신호를 전달한다.
                if command[1] == "launch":
                    child.send_signal(signal.SIGINT)
                else:
                    os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def wait_for(child, path, text):
    deadline = time.monotonic() + 25
    while child.poll() is None and time.monotonic() < deadline:
        if text in path.read_text():
            return
        time.sleep(0.05)
    pytest.fail(path.read_text())


def check_episodes(output, episode_count=10):
    expected = []
    for episode in range(1, episode_count + 1):
        expected.append(f"episode={episode} start")
        expected.extend(
            f"episode={episode} from=S{state} to=S{state + 1}" for state in range(10)
        )
        expected.append(f"episode={episode} end")
        expected.append(f"episode={episode} from=S10 to=S12")
        next_state = "S13" if episode == episode_count else "S0"
        expected.append(f"episode={episode} from=S12 to={next_state}")
    assert re.findall(r"episode=.*", output) == expected, output
    events = []
    if episode_count == 10:
        events.append("event=judgment trials=10 seated=10 prohibited=False passed=True")
    events.extend(
        f"event=trial_diagnostic trial_id={trial_id} elapsed_s=4.5 "
        "cycle_time_met=None box_wall_contact=False"
        for trial_id in range(1, episode_count + 1)
    )
    mode = "temporary" if episode_count == 10 else "check"
    passed = True if episode_count == 10 else None
    events.append(f"event=batch_completed mode={mode} trials={episode_count} passed={passed}")
    assert re.findall(r"event=(?:judgment|trial_diagnostic|batch_completed) .*", output) == events
    assert output.index(expected[-1]) < output.index(events[0])


def test_launch_keeps_task_server_alive(tmp_path, monkeypatch):
    path = tmp_path / "launch.txt"
    with process(["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
                  "headless:=true"], path) as child:
        wait_for(child, path, "event=batch_completed mode=temporary trials=10 passed=True")
        check_episodes(path.read_text())
        wait_for(child, path, "Configured and activated arm_position_controller")
        assert child.poll() is None
        log_path = tmp_path / "episodes.log"
        monkeypatch.setenv("PPP_LOG_FILE", str(log_path))
        result = subprocess.run(RUN + ["episode_runner"], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        check_episodes(result.stderr)
        check_episodes(log_path.read_text())
    assert "Traceback" not in path.read_text()
    assert "Configured and activated arm_position_controller" in path.read_text()


def test_launch_loads_v0_scene_and_joint_state_controller(tmp_path):
    path = tmp_path / "mujoco-launch.txt"
    command = ["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
               "headless:=true", "episode_count:=2"]
    with process(command, path) as child:
        wait_for(child, path, "event=batch_completed mode=check trials=2 passed=None")
        wait_for(child, path, "Configured and activated arm_position_controller")
        nodes = subprocess.run(
            ["ros2", "node", "list", "--no-daemon", "--spin-time", "5"],
            capture_output=True, text=True, timeout=10,
        )
        assert nodes.returncode == 0, nodes.stderr
        assert nodes.stdout.splitlines().count("/controller_manager") == 1
        assert "/mujoco_ros2_control_node" in nodes.stdout.splitlines()
        result = subprocess.run(
            ["ros2", "topic", "echo", "--once", "/joint_states",
             "sensor_msgs/msg/JointState"],
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        joint_states = result.stdout
        for name in (
            "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
            "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
            "gripper_controller",
        ):
            assert name in joint_states
        assert child.poll() is None
    output = path.read_text()
    assert "v0.xml" in output
    check_episodes(output, episode_count=2)
    assert "Error" not in output


def test_missing_server():
    result = subprocess.run(RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=0.5"],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "server unavailable" in result.stderr
    assert "episode=" not in result.stderr


def test_server_loss_stops_batch(tmp_path):
    path = tmp_path / "client.txt"
    with process(RUN + ["task_runner", "--ros-args", "-p", "step_period_s:=0.5"],
                 tmp_path / "server.txt") as server:
        with process(RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=3.0"], path) as client:
            wait_for(client, path, "episode=1 from=S0")
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
            assert client.wait(timeout=12) != 0
            output = path.read_text()
            assert "timeout" in output
            assert "episode=2" not in output and "episode=1 end" not in output
            assert "to=S12" not in output
            assert "event=" not in output


def test_reject_overlap_cancel_and_reuse(tmp_path):
    import rclpy
    from action_msgs.msg import GoalStatus
    from multi_ppp_interfaces.action import ExecuteTask
    from rclpy.action import ActionClient

    with process(RUN + ["task_runner", "--ros-args", "-p", "step_period_s:=0.1"],
                 tmp_path / "server.txt"):
        rclpy.init()
        node = rclpy.create_node("task_test")
        client = ActionClient(node, ExecuteTask, "execute_task")

        def wait(future):
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            assert future.done()
            return future.result()

        try:
            assert client.wait_for_server(timeout_sec=8)
            goal = ExecuteTask.Goal(episode_id=1)
            first = wait(client.send_goal_async(goal))
            assert first.accepted
            assert not wait(client.send_goal_async(goal)).accepted
            assert wait(first.cancel_goal_async()).goals_canceling
            assert wait(first.get_result_async()).status == GoalStatus.STATUS_CANCELED
            feedback = []
            second = wait(client.send_goal_async(ExecuteTask.Goal(episode_id=2),
                                                 feedback_callback=feedback.append))
            result = wait(second.get_result_async())
            assert result.status == GoalStatus.STATUS_SUCCEEDED
            assert result.result.final_state == "S10"
            assert [msg.feedback.current_state for msg in feedback] == [
                f"S{state}" for state in range(1, 11)
            ]
        finally:
            client.destroy()
            node.destroy_node()
            rclpy.try_shutdown()


def test_client_timeout_cancels_active_task(tmp_path):
    with process(RUN + ["task_runner", "--ros-args", "-p", "step_period_s:=0.4"],
                 tmp_path / "server.txt"):
        result = subprocess.run(RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=2.0"],
                                capture_output=True, text=True, timeout=12)
        assert result.returncode != 0
        assert "episode=1 from=S0" in result.stderr
        assert "cancel confirmed" in result.stderr
        assert "episode=2" not in result.stderr
        assert "to=S12" not in result.stderr
        assert "event=" not in result.stderr


@pytest.mark.parametrize("missing_record", [False, True])
def test_node_distinguishes_failed_judgment_from_incomplete_batch(missing_record):
    from dataclasses import replace

    import rclpy
    from multi_ppp_application.behavior_state import BehaviorState
    from multi_ppp_application.episode_manager import TEMPORARY_OBSERVATION
    from multi_ppp_application.episode_manager_node import EpisodeManagerNode

    rclpy.init()
    node = EpisodeManagerNode()
    try:
        manager = node.manager
        for index in range(10):
            observation = replace(TEMPORARY_OBSERVATION, dropped=index == 9)
            assert manager.finish_episode(
                manager.start_episode(), BehaviorState.FINALIZE, observation,
            )
        if missing_record:
            del manager.records[1]
        node._advance_after_episode()
        assert node.completion.done()
        if missing_record:
            assert node.completion.result() == 1
            assert manager.batch_result is None
        else:
            assert node.completion.result() == 0
            assert manager.batch_result.passed is False
    finally:
        node.client.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
