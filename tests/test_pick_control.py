"""v0 단일 병 동적 시험과 제어 입력 재생."""

from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from scripts.check_rgb_pick import CASES, SCENE, run_trial
from src.calibration import Calibration
from src.pick_control import Arm, PickControl

pytestmark = pytest.mark.skipif(
    not (SCENE.parent / "_mycobot/robot.xml").exists(),
    reason="scripts/prepare_v0_robot.py로 v0 모델 생성 필요",
)


@pytest.fixture(scope="module")
def normal():
    return run_trial("normal")


@pytest.mark.parametrize("case", CASES)
def test_single_bottle(case, normal):
    result = normal if case == "normal" else run_trial(case)
    assert result.allowed == (case == "normal")
    assert result.truth == (case in ("normal", "occluded"))
    assert result.log[-1]["state"] == ("S5" if result.allowed else "S11")
    assert len(result.monitor.history) == round(result.log[-1]["t"] * 1000)
    if case == "loss":
        assert result.monitor.violations == {"R-02"}
        assert result.monitor.release.time_s == result.monitor.history[-1].sample.time_s
    else:
        assert not result.monitor.stopped
    if case in ("empty", "cap"):
        hold = result.log[-2]
        assert hold["action"] == "hold" and not hold["neck"]
        assert bool(hold["cap"]) == (case == "cap")
        assert not any(row["action"] == "lift" for row in result.log)
    if case == "slip":
        assert result.log[-2]["state"] == "S4"
        assert result.log[-2]["action"] == "hold"
        assert result.log[-2]["cap"] and not result.log[-2]["neck"]
    if case == "occluded":
        assert result.log[-2]["reason"] == "ambiguous or missing cap"
    if case == "normal":
        assert result.log[2]["offset_mm"] < result.log[1]["offset_mm"]
        assert [r["action"] for r in result.log] == [
            "approach",
            "align",
            "descend",
            "close",
            "lift",
            "lift",
            "allow",
        ]
        for row in result.log[4:]:
            assert abs(row["cap_z_mm"] - 138 - row["rise_mm"]) < 1


def replay(normal, count):
    model = mj.MjModel.from_xml_path(str(SCENE))
    # 채점용 초기 배치와 목표 칸 정답만 교체한다. RGB와 엔코더는 원본 그대로다.
    model.key_qpos[0, 12:15] = [0.12, 0.03, 0.04]
    model.qpos0[12:15] = model.key_qpos[0, 12:15]
    model.site("target_cell_center").pos[:2] *= -1
    control = PickControl(Arm(model), Calibration(model), 1)
    for inputs, command in normal.replay[:count]:
        assert control.advance(*inputs) == command
    return control


def test_replay_commands(normal):
    assert replay(normal, len(normal.replay)).state == "S5"


@pytest.mark.parametrize(
    "fault", ["missing", "stale", "episode", "clock", "fixed_blind", "slip"]
)
def test_no_lift_confirmation(normal, fault):
    control = replay(normal, 5)
    (now, wrist, fixed, _), _ = normal.replay[5]
    if fault == "missing":
        wrist = None
    elif fault == "stale":
        now += 0.021
    elif fault == "episode":
        wrist = replace(wrist, episode_id=2)
    elif fault == "clock":
        fixed = replace(fixed, time_s=now - 0.001)
    elif fault == "fixed_blind":
        fixed = replace(fixed, rgb=np.zeros_like(fixed.rgb))
    else:
        # 엔코더는 상승 완료, 고정 카메라 속 병은 제자리에 남았다.
        fixed = replace(fixed, rgb=normal.replay[4][0][2].rgb)
    assert control.advance(now, wrist, fixed).action == "hold"
    assert control.advance(now + 2, None).state == "S11"


def test_unreachable_before_motion():
    result = run_trial("normal", shift=(0.010, 0))
    assert not result.allowed
    assert result.log[0]["reason"] == "unreachable"
    assert [row["action"] for row in result.log] == ["hold", "stop"]
