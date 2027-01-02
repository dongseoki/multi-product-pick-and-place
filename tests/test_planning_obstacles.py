"""카메라 추정값으로 만든 장애물이 실제 물체를 감싸고, 정답 좌표를 쓰지 않는지 검사한다."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import pytest

from src.calibration import Calibration
from src.multi_ppp_application.multi_ppp_application.planning_obstacles import (
    Obstacle, Shape, build_obstacles,
)
from src.rgb_camera import Camera, Frame
from src.vision_targets import Target, estimate_pick, estimate_place

ROOT: Path = Path(__file__).resolve().parents[1]
CLOCK: dict[str, float] = {"episode_id": 7, "now_s": 0.0, "max_age_s": 0.0}
# (집을 병의 XY, 빈 칸의 XY, 1번 병이 칸 중앙에서 벗어난 XY). 단위는 m다.
# 앞의 두 배치는 P1-C1과 반대쪽 경계이고, 마지막은 기본 배치에서 1번 병을 안쪽으로 민다.
# 세 병이 함께 치우치면 1 mm에서도 박스 인식이 거부되므로 인식되는 배치만 쓴다.
LAYOUTS: tuple[tuple[tuple[float, float], tuple[float, float], tuple[float, float]], ...] = (
    ((0.18399984, -0.07437967), (0.07734411, 0.14796622), (0.0, 0.0)),
    ((0.20399984, -0.05437967), (0.13234411, 0.20296622), (0.0, 0.0)),
    ((0.19399984, -0.06437967), (0.10484411, 0.17546622), (0.005, -0.005)),
)
Scene = tuple[mj.MjModel, mj.MjData]


def make_scene(layout: int) -> Scene:
    """시험 배치대로 병과 박스를 옮긴 장면을 만든다.

    Args:
        layout: `LAYOUTS`에서 쓸 배치의 번호. 예: `0`은 P1-C1이다.

    Returns:
        `(모델, 대기 상태)`. 예: `0`이면 집을 병의 x, y는 약 `0.184`, `-0.074`다.
    """
    if not (ROOT / "scenes/_mycobot/robot.xml").exists():
        pytest.skip("scripts/prepare_v0_robot.py로 v0 모델 생성 필요")
    if str(ROOT / "scripts") not in sys.path:
        sys.path.append(str(ROOT / "scripts"))
    from check_v0_layout import shifted_layout, standby_data

    xml = ROOT / "scenes/v0.xml"
    pickup, cell, offset = map(np.array, LAYOUTS[layout])
    model, data = shifted_layout(xml, standby_data(mj.MjModel.from_xml_path(str(xml))), pickup, cell)
    address = model.jnt_qposadr[model.body("bottle_placed_1").jntadr[0]]
    data.qpos[address:address + 2] += offset
    mj.mj_forward(model, data)
    return model, data


def take_photos(model: mj.MjModel, data: mj.MjData) -> tuple[Frame, Frame]:
    """투입부와 배치부를 한 장씩 찍는다.

    Args:
        model: 촬영할 장면의 모델. 예: `make_scene(0)[0]`.
        data: 촬영할 순간의 상태. 예: `make_scene(0)[1]`.

    Returns:
        `(투입부 영상, 배치부 영상)`. 예: 두 영상 모두 1280×720이다.
    """
    with Camera(model, data, 7, 1280, 720) as camera:
        return camera.capture("pickup_view"), camera.capture("packing_view")


def estimate(photos: tuple[Frame, Frame], calibration: Calibration) -> tuple[Target, Target]:
    """영상 두 장과 보정값만으로 병과 박스의 위치를 추정한다.

    Args:
        photos: 투입부와 배치부 영상. 예: `take_photos(model, data)`의 반환값.
        calibration: 카메라 보정 정보. 예: `Calibration(model)`.

    Returns:
        `(집을 병의 추정, 빈 칸과 박스의 추정)`. 예: 둘 다 찾으면 `valid`가 `True`다.
    """
    pickup, packing = photos
    return estimate_pick(pickup, calibration, **CLOCK), estimate_place(packing, calibration, **CLOCK)


def outline_points(model: mj.MjModel, data: mj.MjData, geom: int) -> np.ndarray:
    """실제 물체 모양의 바깥 꼭짓점을 구한다. 채점에만 쓴다.

    Args:
        model: 장면 모델. 예: `make_scene(0)[0]`.
        data: 물체 위치가 계산된 상태. 예: `make_scene(0)[1]`.
        geom: 모양의 번호. 예: `model.geom("bottle_body").id`.

    Returns:
        월드 기준 꼭짓점 `[x, y, z]`(m)의 배열. 예: 직육면체는 모양이 `(8, 3)`이다.
    """
    size = model.geom_size[geom]
    if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        local = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    elif model.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER:
        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        ring = np.stack((size[0] * np.cos(angles), size[0] * np.sin(angles)), axis=1)
        local = np.array([[x, y, z] for x, y in ring for z in (-size[1], size[1])])
    else:
        local = np.array(list(product((-1, 1), repeat=3))) * size
    return data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T


def contains(obstacle: Obstacle, points: np.ndarray) -> bool:
    """점들이 모두 장애물 하나의 안쪽에 있는지 확인한다.

    Args:
        obstacle: 여유를 더한 장애물. 예: `build_obstacles(pick, place)[0]`.
        points: 월드 기준 `[x, y, z]`(m)의 배열. 예: `outline_points(model, data, geom)`.

    Returns:
        모두 안에 있으면 `True`. 예: 장애물의 가운데 점만 넣으면 `True`다.
    """
    local = np.abs(points - obstacle.center_m)
    if obstacle.shape is Shape.BOX:
        return bool(np.all(local <= np.array(obstacle.size_m) / 2))
    height_m, radius_m = obstacle.size_m
    radial = np.linalg.norm(local[:, :2], axis=1)
    return bool(np.all(radial <= radius_m) and np.all(local[:, 2] <= height_m / 2))


@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_obstacles_cover_real_objects(layout: int) -> None:
    """경계 배치와 병이 치우친 배치에서도 모든 실제 물체가 장애물 안에 들어간다."""
    # Given: 시험 배치를 촬영하고, 채점에 쓸 실제 물체의 모양을 모은다.
    model, data = make_scene(layout)
    photos = take_photos(model, data)
    robot = model.body_rootid[model.body("g_base").id]
    solid = [i for i in range(model.ngeom) if model.geom_contype[i]
             and model.body_rootid[model.geom_bodyid[i]] != robot and model.geom(i).name != "ground"]

    # When: 영상에서 추정한 위치만으로 장애물을 만든다.
    obstacles = build_obstacles(*estimate(photos, Calibration(model)))

    # Then: 실제 모양은 모두 볼록하므로 꼭짓점이 한 장애물 안에 있으면 전체가 들어간다.
    exposed = [model.geom(i).name for i in solid
               if not any(contains(o, outline_points(model, data, i)) for o in obstacles)]
    assert len(obstacles) == 20
    assert exposed == []


def test_obstacles_follow_photos_not_truth() -> None:
    """실제 물체만 옮기면 장애물은 그대로이고, 다시 촬영해야 바뀐다."""
    # Given: 기준 배치를 촬영해 장애물을 만들어 둔다.
    model, data = make_scene(0)
    calibration = Calibration(model)
    photos = take_photos(model, data)
    before = build_obstacles(*estimate(photos, calibration))

    # When: 집을 병을 10 mm 옮긴 뒤 이전 영상과 새 영상으로 각각 다시 만든다.
    data.joint("bottle_free").qpos[0] += 0.010
    mj.mj_forward(model, data)
    replayed = build_obstacles(*estimate(photos, calibration))
    updated = build_obstacles(*estimate(take_photos(model, data), calibration))

    # Then: 이전 영상의 결과는 같고, 새 영상에서는 집을 병만 약 10 mm 움직인다.
    assert replayed == before
    moved = {new.name for old, new in zip(before, updated, strict=True) if old != new}
    assert moved == {"target_body", "target_neck"}
    assert updated[-1].center_m[0] - before[-1].center_m[0] == pytest.approx(0.010, abs=0.001)


@pytest.mark.parametrize("case", ["no_bottle", "no_box", "missing_cap", "outside_belt"])
def test_unreliable_estimate_blocks_planning(case: str) -> None:
    """병이나 박스를 못 찾았거나 박스가 벨트 밖이면 장애물을 일부만 만들지 않고 거부한다."""
    # Given: 기본 배치의 정상 추정값에서 한 가지만 잘못된 값으로 바꾼다.
    pick = Target(0.0, (0.194, -0.064, 0.118), 0.001)
    caps = ((0.0348, 0.2455), (0.1048, 0.2455), (0.0348, 0.1755))
    place = Target(0.0, (0.1048, 0.1755, 0.123), 0.001,
                   box_center_m=(0.0698, 0.2105), cap_centers_m=caps)
    assert len(build_obstacles(pick, place)) == 20
    if case == "no_bottle":
        pick = Target(0.0)
    elif case == "no_box":
        place = Target(0.0)
    elif case == "missing_cap":
        place = replace(place, cap_centers_m=caps[:2])
    else:
        place = replace(place, box_center_m=(0.0698 + 0.030, 0.2105))

    # When, Then: 장애물을 만들지 못하고 이유가 담긴 예외가 발생한다.
    with pytest.raises(ValueError):
        build_obstacles(pick, place)
