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
    """런치 실행이 10회 배치 완료 뒤에도 task 서버를 유지하고 후속 runner 실행을 처리한다."""
    # Given: 헤드리스 런치 출력 경로와 추가 회차 로그 파일 경로 준비
    path = tmp_path / "launch.txt"
    log_path = tmp_path / "episodes.log"

    # When: 런치를 기동해 초기 10회 배치와 컨트롤러 활성화를 기다린 뒤 episode_runner 재실행
    with process(["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
                  "headless:=true"], path) as child:
        wait_for(child, path, "event=batch_completed mode=temporary trials=10 passed=True")
        initial_output = path.read_text()
        wait_for(child, path, "Configured and activated arm_position_controller")
        server_alive = child.poll() is None
        monkeypatch.setenv("PPP_LOG_FILE", str(log_path))
        result = subprocess.run(RUN + ["episode_runner"], capture_output=True, text=True, timeout=20)

    # Then: 초기·후속 10회 배치 로그가 모두 계약과 일치하고 런치에 예외가 없음
    check_episodes(initial_output)
    assert initial_output.count("event=standby_ready") == 10
    assert re.findall(r"event=standby_ready trial_id=(\d+) generation=(\d+)", initial_output) == [
        (str(index), str(index)) for index in range(1, 11)
    ]
    assert server_alive
    assert result.returncode == 0, result.stderr
    check_episodes(result.stderr)
    check_episodes(log_path.read_text())
    final_output = path.read_text()
    assert "Traceback" not in final_output
    assert "Configured and activated arm_position_controller" in final_output


def test_launch_loads_v0_scene_and_joint_state_controller(tmp_path):
    """런치 실행 시 v0 장면, controller_manager, /joint_states 토픽과 점검 회차가 정상 동작한다."""
    # Given: 2회차 점검 모드 헤드리스 런치 명령과 출력 경로 준비
    path = tmp_path / "mujoco-launch.txt"
    command = ["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
               "headless:=true", "episode_count:=2"]

    # When: 런치를 기동하고 배치 완료 및 컨트롤러 활성화 후 노드 목록과 /joint_states 조회
    with process(command, path) as child:
        wait_for(child, path, "event=batch_completed mode=check trials=2 passed=None")
        wait_for(child, path, "Configured and activated arm_position_controller")
        nodes = subprocess.run(
            ["ros2", "node", "list", "--no-daemon", "--spin-time", "5"],
            capture_output=True, text=True, timeout=10,
        )
        result = subprocess.run(
            ["ros2", "topic", "echo", "--once", "/joint_states",
             "sensor_msgs/msg/JointState"],
            capture_output=True, text=True, timeout=15,
        )
        child_alive = child.poll() is None

    # Then: 필수 노드·관절 이름·v0.xml 로드·2회차 점검 로그가 오류 없이 확인됨
    assert nodes.returncode == 0, nodes.stderr
    assert nodes.stdout.splitlines().count("/controller_manager") == 1
    assert "/mujoco_ros2_control_node" in nodes.stdout.splitlines()
    assert result.returncode == 0, result.stderr
    joint_states = result.stdout
    for name in (
        "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
        "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
        "gripper_controller",
    ):
        assert name in joint_states
    assert child_alive
    output = path.read_text()
    assert "v0.xml" in output
    check_episodes(output, episode_count=2)
    assert "Error" not in output


def test_missing_server():
    """작업 서버가 없을 때 episode_runner가 오류 코드와 함께 종료하고 회차를 시작하지 않는다."""
    # Given: task_runner 서버가 실행되지 않은 격리 ROS 도메인 준비
    command = RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=0.5"]

    # When: 짧은 타임아웃으로 episode_runner 실행
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)

    # Then: 비정상 종료하며 서버 미가용 로그만 남기고 회차는 시작하지 않음
    assert result.returncode != 0
    assert "server unavailable" in result.stderr
    assert "episode=" not in result.stderr


def test_server_loss_stops_batch(tmp_path):
    """회차 진행 중 task 서버가 비정상 종료되면 타임아웃 후 배치를 즉시 중단한다."""
    # Given: task_runner 서버와 episode_runner 클라이언트를 기동해 1회차 진행 시작까지 대기
    path = tmp_path / "client.txt"
    with process(RUN + ["task_runner", "--ros-args", "-p", "step_period_s:=0.5"],
                 tmp_path / "server.txt") as server:
        with process(RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=3.0"], path) as client:
            wait_for(client, path, "episode=1 from=S0")

            # When: 진행 중인 서버 프로세스를 SIGKILL로 강제 종료
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
            returncode = client.wait(timeout=12)

    # Then: 클라이언트가 타임아웃으로 비정상 종료하며 1회차 종료·다음 회차·이벤트 없이 중단
    assert returncode != 0
    output = path.read_text()
    assert "timeout" in output
    assert "episode=2" not in output and "episode=1 end" not in output
    assert "to=S12" not in output
    assert "event=" not in output


def test_reject_overlap_cancel_and_reuse(tmp_path):
    """Action 서버가 중복 목표를 거부하고 진행 중 취소 및 후속 목표 재실행을 정상 처리한다."""
    import rclpy
    from action_msgs.msg import GoalStatus
    from multi_ppp_interfaces.action import ExecuteTask
    from rclpy.action import ActionClient

    # Given: 실행 중인 task_runner 서버와 ExecuteTask Action 클라이언트 준비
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

            # When: 1회차 목표 수락 상태에서 중복 목표를 전송한 뒤 첫 목표를 취소
            first = wait(client.send_goal_async(goal))
            overlap = wait(client.send_goal_async(goal))
            cancel_response = wait(first.cancel_goal_async())
            first_result = wait(first.get_result_async())

            # Then: 첫 목표만 수락되고 중복은 거부되며 첫 목표는 CANCELED로 종료
            assert first.accepted
            assert not overlap.accepted
            assert cancel_response.goals_canceling
            assert first_result.status == GoalStatus.STATUS_CANCELED

            # When: 취소 완료 후 2회차 목표를 피드백 콜백과 함께 새로 전송
            feedback = []
            second = wait(client.send_goal_async(ExecuteTask.Goal(episode_id=2),
                                                 feedback_callback=feedback.append))
            result = wait(second.get_result_async())

            # Then: 2회차 목표가 S1~S10 피드백을 거쳐 SUCCEEDED(최종 상태 S10)로 완료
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
    """클라이언트 타임아웃 발생 시 실행 중인 작업을 취소 확인한 뒤 배치를 중단한다."""
    # Given: 1회차 완료보다 느린 step_period_s(0.4초)로 동작하는 task_runner 서버 준비
    with process(RUN + ["task_runner", "--ros-args", "-p", "step_period_s:=0.4"],
                 tmp_path / "server.txt"):
        # When: 2.0초 타임아웃으로 episode_runner 실행
        result = subprocess.run(RUN + ["episode_runner", "--ros-args", "-p", "timeout_s:=2.0"],
                                capture_output=True, text=True, timeout=12)

    # Then: 취소 확인 로그와 함께 비정상 종료하며 다음 회차·S12 전이·이벤트를 실행하지 않음
    assert result.returncode != 0
    assert "episode=1 from=S0" in result.stderr
    assert "cancel confirmed" in result.stderr
    assert "episode=2" not in result.stderr
    assert "to=S12" not in result.stderr
    assert "event=" not in result.stderr


@pytest.mark.parametrize("missing_record", [False, True])
def test_node_distinguishes_failed_judgment_from_incomplete_batch(missing_record):
    """EpisodeManagerNode가 불합격 배치(종료 코드 0)와 기록 누락 미완료 배치(종료 코드 1)를 구분한다."""
    from dataclasses import replace

    import rclpy
    from multi_ppp_application.behavior_state import BehaviorState
    from multi_ppp_application.episode_manager import TEMPORARY_OBSERVATION
    from multi_ppp_application.episode_manager_node import EpisodeManagerNode

    # Given: 마지막 회차 낙하가 포함된 10회 완료 배치(필요 시 1회차 기록 삭제)를 가진 노드 준비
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

        # When: 회차 완료 후속 진행(_advance_after_episode) 실행
        node._advance_after_episode()

        # Then: 기록 누락이면 오류 코드 1·결과 없음, 정상 10회 불합격이면 코드 0·passed=False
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


def test_replay_resets_live_scene_and_rejects_mismatch(tmp_path):
    """저장한 7~9회차 A→B→A와 대기 간격을 확인하고 틀린 배치 요청은 S11에서 차단한다."""
    # Given: 투입대와 벨트 양쪽 경계, 중간 대기시간을 포함한 재생 요청 준비
    a = "0.184,-0.074,0.043,0.183"
    b = "0.203,-0.055,0.097,0.237"
    table = tmp_path / "replay.csv"
    header = "episode_id,pickup_x,pickup_y,box_x,box_y\n"
    table.write_text(header + f"7,{a}\n8,{b}\n9,{a}\n")
    path = tmp_path / "launch.txt"
    command = ["ros2", "launch", "multi_ppp_bringup", "multi_ppp_launch.py",
               "headless:=true", "episode_count:=3", "start_episode_id:=7",
               "episode_interval_s:=0.5", f"layouts_file:={table}"]

    # When: 같은 시뮬레이터에서 세 회차를 연속 실행
    with process(command, path) as child:
        wait_for(child, path, "event=batch_completed mode=check trials=3 passed=None")
        output = path.read_text()

        # Then: 실제 리셋 상태의 좌표·세대·그리퍼 명령이 각 회차와 일치하고 간격이 적용됨
        waits = re.findall(r"event=interval_complete waited_s=([0-9.]+)", output)
        assert len(waits) == 2 and all(float(wait) >= 0.5 for wait in waits)
        assert output.count("event=standby_ready") == 3
        for generation, xy in enumerate([a, b, a], 1):
            episode = generation + 6
            x, y, bx, by = xy.split(",")
            expected = (f"trial_id={episode} generation={generation} "
                        f"pickup_xy=({x}, {y}) box_xy=({bx}, {by})")
            assert output.index(expected) < output.index(f"episode={episode} from=S0 to=S1")
        assert len(re.findall(r"hold_rad=\(.*?, 0\.15\)", output)) == 3
        assert "episode=9 from=S12 to=S13" in output

        # Given: 7회차의 실제 키프레임과 다른 예상 좌표 준비
        table.write_text(header + f"7,{b}\n")

        # When: 거짓 배치표를 가진 회차 노드에서 동일 장면에 초기화 요청
        failed = subprocess.run(
            RUN + ["episode_runner", "--ros-args", "-p", f"layouts_file:={table}",
                   "-p", "start_episode_id:=7", "-p", "episode_count:=1"],
            capture_output=True, text=True, timeout=18)

    # Then: 이전 관측으로 작업을 허용하지 않고 원인을 남겨 배치를 중지
    assert failed.returncode != 0
    assert "episode=7 from=S0 to=S11 reason=initialization failed" in failed.stderr
    assert "reset does not match scheduled XY" in failed.stderr
    assert not re.search(r"from=S0 to=S1\b", failed.stderr)
    assert "event=standby_ready" not in failed.stderr
    assert "from=S10" not in failed.stderr
