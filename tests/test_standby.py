"""기본 키프레임을 유지한 상태에서 6-1 후보를 독립적으로 검증한다."""

import json
import sys

import mujoco as mj
import numpy as np
import pytest

from scripts import optimize_standby as opt
from scripts.check_rgb_pick import SCENE, run_trial
from src.pick_control import Arm

pytestmark = pytest.mark.skipif(
    not (SCENE.parent / "_mycobot/robot.xml").exists(), reason="v0 모델 생성 필요"
)


@pytest.fixture(scope="module")
def candidate():
    return json.loads((opt.OUT / "candidate.json").read_text())


def test_candidate_paths(candidate):
    model = mj.MjModel.from_xml_path(str(SCENE))
    original = model.key("standby").qpos[:6].copy()
    base = Arm(model)
    center = base.pose(original)[0]
    arm = Arm(model, candidate["yaw"])
    q = np.array(candidate["q"])
    start, rot = arm.pose(q)
    np.testing.assert_allclose(rot, arm.rotation, atol=1e-5)
    assert opt.margin(arm, q) > opt.margin(base, original)
    for shift in opt.GRID:
        limit, travel = opt.path(arm, q, start, center - [0, 0, 0.045], shift)
        assert limit > 0 and travel > 0
        assert opt.transfer_margin(model, candidate, shift) > 0
    np.testing.assert_array_equal(original, model.key("standby").qpos[:6])
    np.testing.assert_array_equal(original, model.key("standby").ctrl[:6])


@pytest.mark.parametrize("idx", [None, 0])
def test_viewer_start(monkeypatch, candidate, idx):
    from mujoco import viewer

    def check(model, data):
        original = model.key("standby").qpos[:6]
        expected = candidate["q"] if idx is None else original
        np.testing.assert_array_equal(data.qpos[:6], expected)
        np.testing.assert_array_equal(data.ctrl[:6], expected)
        np.testing.assert_array_equal(original, model.key("standby").ctrl[:6])
        assert data.ncon == 0
        mj.mj_step(model, data, nstep=1000)
        np.testing.assert_allclose(data.qpos[:6], expected, atol=0.001)

    monkeypatch.setattr(viewer, "launch", check)
    monkeypatch.setattr(
        sys,
        "argv",
        ["optimize_standby", "--viewer"] + ([] if idx is None else ["--id", "0"]),
    )
    opt.main()


@pytest.mark.parametrize("shift,allowed", [((0.010, 0), True), ((0, 0), False)])
def test_candidate_dynamic(candidate, shift, allowed):
    result = run_trial(
        "normal", shift=shift, standby=candidate["q"], yaw_deg=candidate["yaw"]
    )
    assert result.allowed == allowed
    if allowed:
        assert result.truth and not result.monitor.stopped
    else:
        assert result.monitor.violations == {"R-02"}


def test_replay_stops_at_judged_frame():
    import csv

    from scripts.replay_pick import joint_values, record

    model = mj.MjModel.from_xml_path(str(SCENE))
    with (opt.OUT / "search.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["id"] == "13")
    clip = record(model, row, (-10, 10))
    assert clip.result == "STOP   R-02"
    assert clip.ik_failure is None
    q, v, _ = clip.frames[-1]
    values = joint_values(model, q, v)
    assert values[:, 4].argmin() == 3
    assert values[3, 4] == pytest.approx(4.646, abs=0.005)
    assert values[3, 3] - values[3, 0] == pytest.approx(values[3, 4])
    assert joint_values(model, q, v, True).shape == (6, 5)
    assert len(clip.frames) == len(clip.samples)
    data = mj.MjData(model)
    for index in (0, -2, -1):
        sample = clip.restore(model, data, index)
        assert data.body("bottle_target").xpos[2] == pytest.approx(
            sample.bottle_bottom_z, abs=1e-10
        )
    assert clip.samples[-2].gripper_support
    assert not clip.samples[-1].gripper_support


def test_ik_bound_is_not_actual_motion():
    import csv

    from scripts.replay_pick import joint_values, record

    model = mj.MjModel.from_xml_path(str(SCENE))
    with (opt.OUT / "search.csv").open() as stream:
        original = next(csv.DictReader(stream))
    clip = record(model, original, (10, 0))
    assert clip.ik_failure == (0.0, "IK FAILED | last iterate: J6 MIN")
    q, v, _ = clip.frames[-1]
    assert joint_values(model, q, v)[5, 4] == pytest.approx(6.969, abs=0.001)
