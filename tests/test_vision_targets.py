"""제어 입력과 채점용 좌표를 분리한 v0 RGB 시험."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import pytest

from src.calibration import Calibration
from src.rgb_camera import Camera, Frame, JointSample
from src.vision_targets import estimate_pick, estimate_place

ROOT = Path(__file__).resolve().parents[1]
CLOCK = {"episode_id": 7, "now_s": 1.26, "max_age_s": 0.02}
CELLS = np.array([[-0.035, 0.035], [0.035, 0.035], [-0.035, -0.035], [0.035, -0.035]])
STANDBY = [1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357]


@pytest.fixture(scope="module")
def scene():
    """v0 모델을 불러와 1.25초의 대기 자세와 보정 객체를 준비한다.

    로봇 모델 파일이 아직 생성되지 않았으면 이 모듈의 렌더링 시험을 건너뛴다.
    병은 투입 목표 위치에 두고 그리퍼는 열린 상태로 설정한다.
    """
    if not (ROOT / "scenes/_mycobot/robot.xml").exists():
        pytest.skip("scripts/prepare_v0_robot.py로 v0 모델 생성 필요")
    model = mj.MjModel.from_xml_path(str(ROOT / "scenes/v0.xml"))
    data = mj.MjData(model)
    data.time = 1.25
    data.qpos[:6] = STANDBY
    data.qpos[6:12] = [0.15, -0.15] * 3
    # 회차별 배치를 바꾸기 전에 보정한다.
    return model, data, Calibration(model)


def assert_target_and_get_error_mm(target, expected):
    """추정 목표의 기준 좌표 오차와 유효성을 확인하고 오차를 mm로 반환한다."""
    assert target.valid and target.frame_id == "base"
    assert target.time_s == 1.25 and target.axis == (0, 0, 1)
    assert target.position_m[2] == pytest.approx(expected[2])
    error = np.linalg.norm(np.subtract(target.position_m, expected))
    assert error <= target.error_m <= 0.002
    return error * 1000


@pytest.mark.parametrize("height", [720, 1080])
def test_pick_and_place_error_stays_within_2mm_across_layouts(scene, height):
    """여러 배치와 해상도에서 파지·배치 목표의 오차가 2 mm 이내다."""
    model, data, calibration = scene
    box = model.body("packing_box")
    ids = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] == box.id and model.geom(i).name != "conveyor_belt"
    ]
    nominal = model.geom_pos[ids].copy()
    pick, place = [], []
    offsets = list(product((-1, 0, 1), repeat=2))
    with Camera(model, data, 7, height * 16 // 9, height) as camera:
        for direction in np.array(offsets):
            xy = model.body("bottle_target").pos[:2] + direction * 0.010
            data.joint("bottle_free").qpos[:2] = xy
            frame = camera.capture("pickup_view")
            result = estimate_pick(frame, calibration, **CLOCK)
            pick.append(assert_target_and_get_error_mm(result, [*xy, 0.118]))
        try:
            for direction in np.array(offsets):
                dx, dy = direction * 0.0275
                model.geom_pos[ids] = nominal + [-dy, dx, 0]
                cells = CELLS + box.pos[:2] + [dx, dy]
                for empty in range(4):
                    for i, xy in enumerate(np.delete(cells, empty, axis=0), 1):
                        joint = model.body(f"bottle_placed_{i}").jntadr[0]
                        data.joint(joint).qpos[:2] = xy
                    frame = camera.capture("packing_view")
                    result = estimate_place(frame, calibration, **CLOCK)
                    place.append(assert_target_and_get_error_mm(result, [*cells[empty], 0.123]))
        finally:
            model.geom_pos[ids] = nominal
    print(height, "Pick / Place mm", np.round(pick, 3), np.round(place, 3))


@pytest.mark.parametrize(
    "estimate,name", [(estimate_pick, "pickup"), (estimate_place, "packing")]
)
def test_replay_and_rejection(scene, estimate, name):
    """저장 영상의 추정 결과가 장면 상태와 무관하게 재현되고 잘못된 입력을 거부하는지 확인한다.

    같은 프레임으로 추정한 뒤 시험 장면의 물체 위치만 바꾸어도 결과는 같아야
    한다. 회차·시각·카메라가 맞지 않거나 영상에서 목표 영역이 가려졌을 때는
    유효하지 않은 목표를 반환하고 위치를 비워야 한다.
    """
    model, data, calibration = scene
    rgb = cv2.imread(str(ROOT / f"docs/scene-v0-{name}-view.png"))[:, :, ::-1].copy()
    joints = JointSample(1.25, data.qpos[:12].copy(), data.qvel[:12].copy())
    frame = Frame(rgb, name + "_view", 7, 1.25, joints)
    first = estimate(frame, calibration, **CLOCK)
    assert first.valid
    # 같은 입력을 재생하면서 시험 측의 물체 위치만 바꾼다.
    original = data.qpos.copy()
    try:
        data.qpos[12:] = model.qpos0[12:]
        data.qpos[12::7] += 0.05
        mj.mj_forward(model, data)
        assert estimate(frame, calibration, **CLOCK) == first
    finally:
        data.qpos[:] = original
        mj.mj_forward(model, data)
    covered = rgb.copy()
    covered[400:535, 830:970] = 0
    for bad in [
        None,
        replace(frame, episode_id=6),
        replace(frame, time_s=1.0),
        replace(frame, camera_id="wrist_view"),
        replace(frame, rgb=covered),
        replace(frame, rgb=np.zeros_like(rgb)),
    ]:
        rejected = estimate(bad, calibration, **CLOCK)
        assert not rejected.valid and rejected.position_m is None


@pytest.mark.parametrize("estimate", [estimate_pick, estimate_place])
def test_missing_frame_yields_invalid_target(estimate):
    """프레임이 None이면 파지와 배치 추정 모두 무효 목표를 반환한다.

    보정 객체도 None으로 두어 입력 프레임 부재만으로 안전하게 거부되는지 본다.
    """
    assert not estimate(None, None, **CLOCK).valid


@pytest.mark.parametrize(
    "case", ["two_pick", "four_caps", "divider", "gray_cover", "low_resolution"]
)
def test_ambiguous_scene(scene, case):
    """중복 후보·가림·저해상도 영상에서 임의의 기본 목표를 만들지 않는지 확인한다.

    각 case는 후보가 둘인 장면, 뚜껑 후보가 넷인 장면, 구획선 가림, 회색 가림,
    320×180 축소 영상 중 하나다. 어느 경우든 유효 플래그는 거짓이고 위치는 None이어야 한다.
    """
    _, _, calibration = scene
    name = "pickup" if case in ("two_pick", "low_resolution") else "packing"
    estimate = estimate_pick if name == "pickup" else estimate_place
    rgb = cv2.imread(str(ROOT / f"docs/scene-v0-{name}-view.png"))[:, :, ::-1].copy()
    if case == "two_pick":
        rgb[460:550, 1020:1100] = rgb[460:550, 920:1000]
    elif case == "four_caps":
        rgb[580:670, 1000:1090] = rgb[580:670, 830:920]
    elif case == "divider":
        rgb[405:675, 940:980] = 0
    elif case == "gray_cover":
        rgb[570:665, 985:1080] = 130
    else:
        rgb = cv2.resize(rgb, (320, 180))
    result = estimate(Frame(rgb, name + "_view", 7, 1.25), calibration, **CLOCK)
    assert not result.valid and result.position_m is None


def test_detection_diagnostics(scene, caplog):
    """성공 로그에는 좌표 정보를, 거부 로그에는 이유를 남기고 영상 배열은 남기지 않는다.

    정상 투입 영상에서는 초점거리·목표 좌표·오차 로그를 확인한다. 누락 프레임,
    카메라·회차 불일치, 오래된 프레임, 뚜껑 수 불일치는 각각 예상 사유로 기록되어야 하며,
    로그에 큰 RGB 배열의 표현이 포함되지 않아야 한다.
    """
    _, _, calibration = scene
    rgb = cv2.imread(str(ROOT / "docs/scene-v0-pickup-view.png"))[:, :, ::-1].copy()
    frame = Frame(rgb, "pickup_view", 7, 1.25)
    caplog.set_level("DEBUG", logger="src")
    assert estimate_pick(frame, calibration, **CLOCK).valid
    assert "focal_px=" in caplog.text and "position_m=" in caplog.text
    assert "error_mm=" in caplog.text
    for bad, reason in [
        (None, "frame_missing"),
        (replace(frame, camera_id="packing_view"), "camera_mismatch"),
        (replace(frame, episode_id=6), "episode_mismatch"),
        (replace(frame, time_s=1.0), "frame_expired"),
        (replace(frame, rgb=np.zeros_like(rgb)), "cap_count_mismatch"),
    ]:
        caplog.clear()
        assert not estimate_pick(bad, calibration, **CLOCK).valid
        rejected, = [m for m in caplog.messages if "reason=" in m]
        assert reason in rejected and "episode=7" in rejected
        assert "camera=pickup_view" in rejected and "array(" not in caplog.text
