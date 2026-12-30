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
    # Given: v0 장면, 포장 상자 기하 기준 위치, 3×3 위치 오프셋 격자 준비
    model, data, calibration = scene
    box = model.body("packing_box")
    ids = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] == box.id and model.geom(i).name != "conveyor_belt"
    ]
    nominal = model.geom_pos[ids].copy()
    pick_cases, place_cases = [], []
    offsets = list(product((-1, 0, 1), repeat=2))

    # When: 9개 투입 위치와 9개 상자 위치×4개 빈 칸 조합을 촬영해 파지·배치 목표 추정
    with Camera(model, data, 7, height * 16 // 9, height) as camera:
        for direction in np.array(offsets):
            xy = model.body("bottle_target").pos[:2] + direction * 0.010
            data.joint("bottle_free").qpos[:2] = xy
            frame = camera.capture("pickup_view")
            pick_cases.append((estimate_pick(frame, calibration, **CLOCK), [*xy, 0.118]))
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
                    place_cases.append(
                        (estimate_place(frame, calibration, **CLOCK), [*cells[empty], 0.123])
                    )
        finally:
            model.geom_pos[ids] = nominal

    # Then: 모든 파지·배치 추정 결과가 유효하며 기준 좌표와의 오차가 2 mm 이내
    pick = [assert_target_and_get_error_mm(res, exp) for res, exp in pick_cases]
    place = [assert_target_and_get_error_mm(res, exp) for res, exp in place_cases]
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
    # Given: 저장된 RGB 영상으로 구성한 프레임과 비정상 입력 목록 준비
    model, data, calibration = scene
    rgb = cv2.imread(str(ROOT / f"docs/scene-v0-{name}-view.png"))[:, :, ::-1].copy()
    joints = JointSample(1.25, data.qpos[:12].copy(), data.qvel[:12].copy())
    frame = Frame(rgb, name + "_view", 7, 1.25, joints)

    # When: 원본 장면에서 첫 추정 후 시뮬레이션 물체 위치만 이동시켜 동일 프레임 재추정
    first = estimate(frame, calibration, **CLOCK)
    original = data.qpos.copy()
    try:
        data.qpos[12:] = model.qpos0[12:]
        data.qpos[12::7] += 0.05
        mj.mj_forward(model, data)
        replayed = estimate(frame, calibration, **CLOCK)
    finally:
        data.qpos[:] = original
        mj.mj_forward(model, data)

    # Then: 첫 추정 결과가 유효하며 장면 물체 이동 후에도 완전히 동일한 결과 재현
    assert first.valid
    assert replayed == first

    # Given: 누락·회차 불일치·만료·카메라 불일치·가림·검은 화면 비정상 입력 준비
    covered = rgb.copy()
    covered[400:535, 830:970] = 0
    bad_frames = [
        None,
        replace(frame, episode_id=6),
        replace(frame, time_s=1.0),
        replace(frame, camera_id="wrist_view"),
        replace(frame, rgb=covered),
        replace(frame, rgb=np.zeros_like(rgb)),
    ]

    # When: 각 비정상 입력에 대해 목표 추정 실행
    rejected_results = [estimate(bad, calibration, **CLOCK) for bad in bad_frames]

    # Then: 모든 비정상 입력이 무효(valid=False, position_m=None)로 거부됨
    for rejected in rejected_results:
        assert not rejected.valid and rejected.position_m is None


@pytest.mark.parametrize("estimate", [estimate_pick, estimate_place])
def test_missing_frame_yields_invalid_target(estimate):
    """프레임이 None이면 파지와 배치 추정 모두 무효 목표를 반환한다.

    보정 객체도 None으로 두어 입력 프레임 부재만으로 안전하게 거부되는지 본다.
    """
    # Given: 프레임과 보정 객체가 모두 None인 입력 준비
    frame, calibration = None, None

    # When: 목표 추정 실행
    result = estimate(frame, calibration, **CLOCK)

    # Then: 안전하게 무효 목표를 반환
    assert not result.valid


@pytest.mark.parametrize(
    "case", ["two_pick", "four_caps", "divider", "gray_cover", "low_resolution"]
)
def test_ambiguous_scene(scene, case):
    """중복 후보·가림·저해상도 영상에서 임의의 기본 목표를 만들지 않는지 확인한다.

    각 case는 후보가 둘인 장면, 뚜껑 후보가 넷인 장면, 구획선 가림, 회색 가림,
    320×180 축소 영상 중 하나다. 어느 경우든 유효 플래그는 거짓이고 위치는 None이어야 한다.
    """
    # Given: case에 해당하는 모호·가림·저해상도 RGB 프레임 준비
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
    frame = Frame(rgb, name + "_view", 7, 1.25)

    # When: 모호한 장면에 대해 목표 추정 실행
    result = estimate(frame, calibration, **CLOCK)

    # Then: 임의 좌표를 만들지 않고 무효(position_m=None)로 거부
    assert not result.valid and result.position_m is None


def test_detection_diagnostics(scene, caplog):
    """성공 로그에는 좌표 정보를, 거부 로그에는 이유를 남기고 영상 배열은 남기지 않는다.

    정상 투입 영상에서는 초점거리·목표 좌표·오차 로그를 확인한다. 누락 프레임,
    카메라·회차 불일치, 오래된 프레임, 뚜껑 수 불일치는 각각 예상 사유로 기록되어야 하며,
    로그에 큰 RGB 배열의 표현이 포함되지 않아야 한다.
    """
    # Given: 정상 투입 프레임과 DEBUG 레벨 로그 수집기 준비
    _, _, calibration = scene
    rgb = cv2.imread(str(ROOT / "docs/scene-v0-pickup-view.png"))[:, :, ::-1].copy()
    frame = Frame(rgb, "pickup_view", 7, 1.25)
    caplog.set_level("DEBUG", logger="src")

    # When: 정상 프레임으로 파지 목표 추정 실행
    valid_target = estimate_pick(frame, calibration, **CLOCK)

    # Then: 유효 목표를 반환하고 초점거리·좌표·오차 진단 로그를 기록
    assert valid_target.valid
    assert "focal_px=" in caplog.text and "position_m=" in caplog.text
    assert "error_mm=" in caplog.text

    # Given: 거부 사유별 비정상 입력 케이스 준비
    bad_cases = [
        (None, "frame_missing"),
        (replace(frame, camera_id="packing_view"), "camera_mismatch"),
        (replace(frame, episode_id=6), "episode_mismatch"),
        (replace(frame, time_s=1.0), "frame_expired"),
        (replace(frame, rgb=np.zeros_like(rgb)), "cap_count_mismatch"),
    ]

    for bad, reason in bad_cases:
        # When: 로그를 비운 뒤 각 비정상 입력으로 파지 목표 추정 실행
        caplog.clear()
        rejected_target = estimate_pick(bad, calibration, **CLOCK)

        # Then: 무효 목표를 반환하고 예상 사유·회차·카메라만 남기며 RGB 배열 문자열은 제외
        assert not rejected_target.valid
        rejected, = [m for m in caplog.messages if "reason=" in m]
        assert reason in rejected and "episode=7" in rejected
        assert "camera=pickup_view" in rejected and "array(" not in caplog.text


def test_standby_pair_requires_synchronous_encoders(
    scene: tuple[mj.MjModel, mj.MjData, Calibration],
) -> None:
    """고정 RGB 두 장의 회차와 시각, 촬영 당시의 관절 정지 여부를 함께 검사한다."""
    from src.multi_ppp_application.multi_ppp_application.perception import estimate_pair

    # Given: 두 카메라에서 같은 시각에 얻은 v0 기준 영상과 대기 자세
    calibration: Calibration = scene[2]
    command: np.ndarray = np.array([*STANDBY, 0.15])
    joints = JointSample(1.25, np.array([*STANDBY, *([0.15, -0.15] * 3)]), np.zeros(12))
    pickup = Frame(cv2.imread(str(ROOT / "docs/scene-v0-pickup-view.png"))[:, :, ::-1],
                   "pickup_view", 7, 1.25, joints)
    packing = Frame(cv2.imread(str(ROOT / "docs/scene-v0-packing-view.png"))[:, :, ::-1],
                    "packing_view", 7, 1.25, joints)

    # When: 정상 관측과 회차 불일치, 오래된 관절, 이동 중인 관절 조건을 각각 처리
    normal = estimate_pair(pickup, packing, calibration, 7, 3, command)
    wrong = estimate_pair(pickup, replace(packing, episode_id=6), calibration, 7, 3, command)
    old = replace(packing, joints=replace(joints, time_s=1.20))
    stale = estimate_pair(pickup, old, calibration, 7, 3, command)
    moving = replace(joints, velocity=np.full(12, 0.02))
    motion = estimate_pair(replace(pickup, joints=moving), replace(packing, joints=moving),
                           calibration, 7, 3, command)

    # Then: 동기화된 대기 관측만 유효하고 이전 회차의 목표는 폐기
    assert normal.joints_ready and normal.pick.valid and normal.place.valid
    assert not wrong.place.valid
    assert not stale.joints_ready and not motion.joints_ready
