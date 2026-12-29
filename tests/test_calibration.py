"""v0의 실제 RGB 렌더링과 설계값 기반 보정을 독립적으로 비교한다."""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import pytest

from src.calibration import Calibration
from src.rgb_camera import Camera, Frame, JointSample

SCENE = Path(__file__).resolve().parents[1] / "scenes/v0.xml"
# check_v0_layout 기준 경로의 대기, 접근 끝, 배치 끝 (rad)
POSES = [
    [1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357],
    [1.50377918, -0.34368283, 2.29565762, 1.06771958, -1.63832048, -3.01996943],
    [2.85640203, -0.36399169, 2.25191576, 1.13177073, -1.63832071, -3.01996985],
]


@pytest.fixture(scope="module")
def model():
    """테스트에서 재사용할 MuJoCo 모델과 초기 상태를 준비한다."""
    if not (SCENE.parent / "_mycobot/robot.xml").exists():
        pytest.skip("먼저 scripts/prepare_v0_robot.py로 v0 모델 생성")
    return mj.MjModel.from_xml_path(str(SCENE))


def test_frame_validity_and_bgr():
    """RGB 채널 변환과 프레임의 회차·시간·관절 표본 검사를 확인한다.

    빨강과 파랑 픽셀을 BGR로 바꾸면 두 채널만 뒤바뀌어야 한다. 촬영 시각이
    1.0초인 프레임은 1.01초에 검사할 때 0.02초 허용 범위 안이라 통과하고,
    회차가 다르거나 0.03초 지난 경우, 현재 시각보다 미래인 경우에는 거부한다.
    손목 영상에서 관절 표본이 없거나 표본 시각이 영상과 다를 때도 거부한다.
    """
    # Given: 빨강·파랑 2픽셀 RGB 영상과 1.0초 관절 표본을 가진 손목 카메라 프레임 준비
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    sample = JointSample(1.0, np.zeros(12), np.zeros(12))
    frame = Frame(rgb, "wrist_view", 7, 1.0, sample)

    # When: BGR 변환과 정상·불일치 조건별 프레임 유효성 검사 실행
    bgr = frame.to_bgr().tolist()
    valid_ok = frame.is_valid_for(7, 1.01, 0.02)
    wrong_episode = frame.is_valid_for(8, 1.01, 0.02)
    too_old = frame.is_valid_for(7, 1.03, 0.02)
    future_frame = frame.is_valid_for(7, 0.99, 0.02)
    missing_joints = replace(frame, joints=None).is_valid_for(7, 1.0, 0.02)
    mismatched_joints = replace(
        frame, joints=replace(sample, time_s=0.999)
    ).is_valid_for(7, 1.0, 0.02)

    # Then: 채널 순서가 정확히 반전되고 유효 조건을 만족하는 경우에만 통과
    assert bgr == [[[0, 0, 255], [255, 0, 0]]]
    assert valid_ok
    assert not wrong_episode
    assert not too_old
    assert not future_frame
    assert not missing_joints
    assert not mismatched_joints


def test_capture_snapshot(model, caplog):
    """촬영 순간의 영상·관절 상태를 함께 저장하고 카메라별 첫 로그를 확인한다.

    촬영 뒤 원본 data의 자세와 속도를 초기화해도 Frame에는 촬영 당시
    POSES[0]과 0.7 rad/s가 남아 있어야 한다. 같은 카메라를 두 번 찍어도
    첫 촬영 로그는 한 번만 남고, 세 카메라의 프레임은 모두 회차 4에서 유효해야 한다.
    """
    # Given: t=0.25초, POSES[0] 자세, 속도 0.7 rad/s로 설정한 시뮬레이션 상태와 로그 수집기 준비
    caplog.set_level("INFO", logger="src.rgb_camera")
    data = mj.MjData(model)
    data.time = 0.25
    data.qpos[:6] = POSES[0]
    data.qvel[1] = 0.7

    # When: 손목 카메라를 두 번 촬영하고 원본 data의 자세와 속도를 초기화
    with Camera(model, data, episode_id=4, width=640, height=360) as camera:
        frame = camera.capture("wrist_view")
        camera.capture("wrist_view")
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0

        # Then: 초기화·첫 촬영 로그가 1회만 남고 스냅샷에 촬영 당시 영상·관절 상태가 보존됨
        assert "event=camera_initialized" in caplog.text
        assert caplog.text.count("event=first_frame") == 1
        assert frame.is_valid_for(4, 0.25, 0)
        assert frame.camera_id == "wrist_view"
        assert frame.rgb.shape == (360, 640, 3) and frame.rgb.std() > 5
        assert frame.joints.position.shape == frame.joints.velocity.shape == (12,)
        np.testing.assert_allclose(frame.joints.position[:6], POSES[0])
        assert frame.joints.velocity[1] == 0.7

        # When: 고정 카메라 두 대(pickup_view, packing_view)를 추가 촬영
        other_frames = [camera.capture(name) for name in ("pickup_view", "packing_view")]

        # Then: 두 고정 카메라 프레임도 회차 4, 시각 0.25초에서 유효함
        assert all(other.is_valid_for(4, 0.25, 0) for other in other_frames)


def render_points(renderer, data, name, depth):
    """카메라 앞의 알려진 점 5개를 렌더링해 실제 픽셀 중심을 읽는다.

    점은 화면 중앙과 네 모서리 방향에 배치한다. 빨간색 연결 요소의 중심을
    영상 위쪽 행부터 왼쪽에서 오른쪽 순서로 정렬해, 투영 계산 결과와 같은
    순서로 3차원 점과 픽셀을 반환한다.
    """
    renderer.update_scene(data, camera=name)
    scene = renderer.scene
    scene.ngeom = 0
    scene.nlight = 0
    cam = data.camera(name)
    rotation = cam.xmat.reshape(3, 3)
    points = []
    for x, y in [(0, 0), (-0.54, 0.30), (0.54, 0.30), (-0.54, -0.30), (0.54, -0.30)]:
        point = cam.xpos + rotation @ (np.array([x, y, -1]) * depth)
        points.append(point)
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_BOX,
            depth * np.array([0.01, 0.01, 0.00001]),
            point,
            rotation.flatten(),
            np.array([1, 0, 0, 1], np.float32),
        )
        geom.emission = 1
        geom.specular = 0
        scene.ngeom += 1
    mask = cv2.inRange(renderer.render(), (180, 0, 0), (255, 80, 80))
    count, _, _, centers = cv2.connectedComponentsWithStats(mask)
    assert count == 6
    # 영상의 위·아래 두 행은 각각 x 순으로 정렬
    rows = sorted(centers[1:], key=lambda p: p[1])
    return points, [
        rows[2],
        *sorted(rows[:2], key=lambda p: p[0]),
        *sorted(rows[3:], key=lambda p: p[0]),
    ]


@pytest.mark.parametrize("name", ["pickup_view", "packing_view", "wrist_view"])
@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080)])
def test_rendered_projection(model, name, width, height):
    """세 카메라와 두 해상도에서 투영·역투영이 실제 렌더링과 맞는지 확인한다.

    손목 카메라는 세 팔 자세를, 고정 카메라는 첫 자세를 사용한다. 렌더링된
    점의 픽셀과 project 결과 차이는 1 px 미만이어야 하며, 같은 픽셀을 점의
    높이 평면으로 역투영한 거리도 1 mm 미만이어야 한다. 다른 회차의 프레임과
    카메라 높이와 같은 평면으로의 역투영은 ValueError를 내야 한다.
    """
    # Given: 카메라별 시험 자세 목록, 시뮬레이션 데이터, 보정 객체 준비
    data = mj.MjData(model)
    calibration = Calibration(model)
    errors = []
    wrist = name == "wrist_view"
    poses = POSES if wrist else POSES[:1]

    # When: 각 자세에서 기준 점 5개를 렌더링하고 보정 투영·역투영 오차 및 예외 조건 측정
    with (
        Camera(model, data, 1, width, height) as camera,
        mj.Renderer(model, width=width, height=height) as renderer,
    ):
        for pose in poses:
            data.qpos[:6] = pose
            frame = camera.capture(name)
            mj.mj_forward(model, data)
            points, pixels = render_points(
                renderer, data, name, 0.12 if wrist else 0.65
            )
            data.qpos[:] = model.qpos0
            mj.mj_forward(model, data)
            view = calibration.view_for_frame(frame, episode_id=1, now_s=0, max_age_s=0.02)
            for point, pixel in zip(points, pixels, strict=True):
                px = np.linalg.norm(view.project(point) - pixel)
                mm = np.linalg.norm(view.unproject_to_z_plane(pixel, point[2]) - point) * 1000
                errors.append((px, mm))
            # Then: 잘못된 회차 조회 및 카메라 높이 평면 역투영은 ValueError 발생
            with pytest.raises(ValueError):
                calibration.view_for_frame(frame, episode_id=2, now_s=0, max_age_s=0.02)
            with pytest.raises(ValueError):
                view.unproject_to_z_plane(pixel, view.origin[2])

    # Then: 모든 기준 점에서 최대 투영 오차는 1 px 미만, 역투영 오차는 1 mm 미만
    print(name, width, "max px, mm", np.max(errors, axis=0))
    assert np.max(errors, axis=0)[0] < 1
    assert np.max(errors, axis=0)[1] < 1


def test_frame_rejects_missing_or_malformed_rgb():
    """RGB 배열이 없거나 3채널 영상 형태가 아니면 프레임을 거부한다.

    None, 채널 축이 없는 2차원 배열, 픽셀이 하나도 없는 배열을 각각 검사한다.
    """
    # Given: 누락(None)·2차원·빈 3차원 비정상 RGB 입력 목록 준비
    malformed_inputs = (None, np.zeros((1, 1)), np.empty((0, 0, 3), np.uint8))

    # When: 각 비정상 입력으로 생성한 프레임의 유효성 검사 실행
    results = [
        Frame(rgb, "pickup_view", 1, 0).is_valid_for(1, 0, 0.01)
        for rgb in malformed_inputs
    ]

    # Then: 모든 비정상 프레임이 거부됨
    assert not any(results)


def test_work_images_hide_markers(model):
    """작업용 촬영 영상에서 검증 표시가 빠졌는지 픽셀 단위로 비교한다.

    카메라가 숨기도록 설정한 site와 geom 그룹 5를 같은 옵션으로 기준 렌더링하고,
    세 카메라에서 Camera.capture가 만든 RGB 배열 전체가 기준 영상과 같아야 한다.
    """
    # Given: POSES[0] 상태의 시뮬레이션과 site·geom 그룹 5를 숨긴 기준 렌더링 옵션 준비
    data = mj.MjData(model)
    data.qpos[:6] = POSES[0]
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[5] = 0

    # When: 세 카메라에서 Camera.capture 영상과 기준 렌더러 영상을 각각 생성
    captured_pairs = []
    with (
        Camera(model, data, 1, 640, 360) as camera,
        mj.Renderer(model, width=640, height=360) as reference,
    ):
        for name in ("pickup_view", "packing_view", "wrist_view"):
            reference.update_scene(data, camera=name, scene_option=options)
            captured_pairs.append((camera.capture(name).rgb, reference.render()))

    # Then: 세 카메라 모두 작업용 영상이 기준 영상과 픽셀 단위로 완전히 일치
    for captured_rgb, reference_rgb in captured_pairs:
        np.testing.assert_array_equal(captured_rgb, reference_rgb)


def test_open_gripper_clearance(model):
    """열린 그리퍼 손가락과 병 목·뚜껑 사이 여유가 각각 6 mm를 넘는지 확인한다.

    POSES[0]에서 세 손가락 쌍의 간격을 구하고, 병 부품 반지름을 양쪽에서
    뺀 뒤 한쪽 여유로 환산한다. 계산된 여유가 각 부품에서 6 mm보다 커야 한다.
    """
    # Given: POSES[0] 팔 자세와 열린 그리퍼 상태를 반영한 MuJoCo 데이터 준비
    data = mj.MjData(model)
    data.qpos[:6] = POSES[0]
    data.qpos[6:12] = [0.15, -0.15] * 3
    mj.mj_forward(model, data)
    fingers = [model.body(f"gripper_{side}1").geomadr[0] for side in ("left", "right")]

    # When: 열린 양쪽 손가락 사이 거리와 병 목·뚜껑 기준 편측 여유(mm) 계산
    gap = mj.mj_geomDistance(model, data, *fingers, 1.0, None)
    margins = {
        part: (gap / 2 - model.geom(part).size[0]) * 1000
        for part in ("bottle_neck", "bottle_cap")
    }

    # Then: 병 목과 뚜껑 모두 편측 여유가 6 mm 초과
    for part, margin in margins.items():
        print(part, "open clearance mm", margin)
        assert margin > 6


def test_cell_clearance(model):
    """두 배치 칸의 이웃 벽 사이 병 몸통 여유가 7.5 mm인지 확인한다.

    x와 y 방향 벽을 각각 검사한다. 이웃한 두 벽의 중심 간 거리에서 벽 두께를
    빼 반 칸 폭을 구하고, 병 몸통 반지름을 뺀 한쪽 간격이 7.5 mm여야 한다.
    """
    # Given: 병 몸통 반지름과 x·y 축 배치 칸 벽 목록 준비
    radius = model.geom("bottle_body").size[0]

    # When: 각 축의 이웃 벽 쌍에서 병 몸통 편측 여유(mm) 계산
    clearances_mm = []
    for axis, suffix in enumerate(("", "_left")):
        walls = [model.geom(f"box_wall_{'xy'[axis]}{i}{suffix}") for i in range(3)]
        for a, b in pairwise(walls):
            width = b.pos[axis] - a.pos[axis] - a.size[axis] - b.size[axis]
            clearances_mm.append((width / 2 - radius) * 1000)

    # Then: 모든 배치 칸의 편측 여유가 7.5 mm와 일치
    for clearance in clearances_mm:
        assert clearance == pytest.approx(7.5)
