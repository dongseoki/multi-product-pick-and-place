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
    """“test frame validity and bgr” 조건에서 기대하는 동작을 확인한다."""
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    sample = JointSample(1.0, np.zeros(12), np.zeros(12))
    frame = Frame(rgb, "wrist_view", 7, 1.0, sample)
    assert frame.to_bgr().tolist() == [[[0, 0, 255], [255, 0, 0]]]
    assert frame.is_valid_for(7, 1.01, 0.02)
    assert not frame.is_valid_for(8, 1.01, 0.02)
    assert not frame.is_valid_for(7, 1.03, 0.02)
    assert not frame.is_valid_for(7, 0.99, 0.02)
    assert not replace(frame, joints=None).is_valid_for(7, 1.0, 0.02)
    assert not replace(frame, joints=replace(sample, time_s=0.999)).is_valid_for(7, 1.0, 0.02)


def test_capture_snapshot(model, caplog):
    """“test capture snapshot” 조건에서 기대하는 동작을 확인한다."""
    caplog.set_level("INFO", logger="src.rgb_camera")
    data = mj.MjData(model)
    data.time = 0.25
    data.qpos[:6] = POSES[0]
    data.qvel[1] = 0.7
    with Camera(model, data, episode_id=4, width=640, height=360) as camera:
        frame = camera.capture("wrist_view")
        camera.capture("wrist_view")
        assert "event=camera_initialized" in caplog.text
        assert caplog.text.count("event=first_frame") == 1
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0
        assert frame.is_valid_for(4, 0.25, 0)
        assert frame.camera_id == "wrist_view"
        assert frame.rgb.shape == (360, 640, 3) and frame.rgb.std() > 5
        assert frame.joints.position.shape == frame.joints.velocity.shape == (12,)
        np.testing.assert_allclose(frame.joints.position[:6], POSES[0])
        assert frame.joints.velocity[1] == 0.7
        for name in ("pickup_view", "packing_view"):
            assert camera.capture(name).is_valid_for(4, 0.25, 0)


def render_points(renderer, data, name, depth):
    """시험 전용 장면에 빨간 사각형 5개를 그려 실제 픽셀 중심을 읽는다."""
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
    """“test rendered projection” 조건에서 기대하는 동작을 확인한다."""
    data = mj.MjData(model)
    calibration = Calibration(model)
    errors = []
    wrist = name == "wrist_view"
    with (
        Camera(model, data, 1, width, height) as camera,
        mj.Renderer(model, width=width, height=height) as renderer,
    ):
        for pose in POSES if wrist else POSES[:1]:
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
            with pytest.raises(ValueError):
                calibration.view_for_frame(frame, episode_id=2, now_s=0, max_age_s=0.02)
            with pytest.raises(ValueError):
                view.unproject_to_z_plane(pixel, view.origin[2])
    print(name, width, "max px, mm", np.max(errors, axis=0))
    assert np.max(errors, axis=0)[0] < 1
    assert np.max(errors, axis=0)[1] < 1


def test_frame_rejects_missing_or_malformed_rgb():
    """영상이 없거나 형식이 잘못되면 프레임을 거부한다."""
    for rgb in (None, np.zeros((1, 1)), np.empty((0, 0, 3), np.uint8)):
        assert not Frame(rgb, "pickup_view", 1, 0).is_valid_for(1, 0, 0.01)


def test_work_images_hide_markers(model):
    """“test work images hide markers” 조건에서 기대하는 동작을 확인한다."""
    data = mj.MjData(model)
    data.qpos[:6] = POSES[0]
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[5] = 0
    with (
        Camera(model, data, 1, 640, 360) as camera,
        mj.Renderer(model, width=640, height=360) as reference,
    ):
        for name in ("pickup_view", "packing_view", "wrist_view"):
            reference.update_scene(data, camera=name, scene_option=options)
            np.testing.assert_array_equal(camera.capture(name).rgb, reference.render())


def test_open_gripper_clearance(model):
    """“test open gripper clearance” 조건에서 기대하는 동작을 확인한다."""
    data = mj.MjData(model)
    data.qpos[:6] = POSES[0]
    data.qpos[6:12] = [0.15, -0.15] * 3
    mj.mj_forward(model, data)
    fingers = [model.body(f"gripper_{side}1").geomadr[0] for side in ("left", "right")]
    gap = mj.mj_geomDistance(model, data, *fingers, 1.0, None)
    for part in ("bottle_neck", "bottle_cap"):
        margin = (gap / 2 - model.geom(part).size[0]) * 1000
        print(part, "open clearance mm", margin)
        assert margin > 6


def test_cell_clearance(model):
    """“test cell clearance” 조건에서 기대하는 동작을 확인한다."""
    radius = model.geom("bottle_body").size[0]
    for axis, suffix in enumerate(("", "_left")):
        walls = [model.geom(f"box_wall_{'xy'[axis]}{i}{suffix}") for i in range(3)]
        for a, b in pairwise(walls):
            width = b.pos[axis] - a.pos[axis] - a.size[axis] - b.size[axis]
            assert (width / 2 - radius) * 1000 == pytest.approx(7.5)
