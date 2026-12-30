"""v0 MJCF의 점유 상태와 대기 안정성을 검사하고 선택적으로 렌더링한다."""

import logging
from argparse import ArgumentParser, Namespace
from itertools import product
from math import atan2, cos, radians, sin
from pathlib import Path
from struct import pack
from zlib import compress, crc32

import mujoco
import numpy as np

logger: logging.Logger = logging.getLogger(__name__)
SCENE: Path = Path(__file__).resolve().parents[1] / "scenes" / "v0.xml"
# 병마다 (바닥에 닿는 병 부위, 병을 받치는 면)의 이름
SUPPORTS: dict[str, tuple[str, str]] = {
    "bottle_target": ("bottle_body", "support"),
    "bottle_placed_1": ("bottle_placed_1_body", "cell_floor_1"),
    "bottle_placed_2": ("bottle_placed_2_body", "cell_floor_2"),
    "bottle_placed_3": ("bottle_placed_3_body", "cell_floor_3"),
}
# 병이 이미 들어 있는 칸. 박스 가운데에서 본 (x 방향, y 방향)의 부호다.
EXPECTED_CELLS: set[tuple[int, int]] = {(-1, -1), (-1, 1), (1, -1)}
MAX_DRIFT_M: float = 0.001
MAX_TILT_DEG: float = 1.0
IDLE_SECONDS: float = 1.0
BOTTLE_MASS_KG: float = 0.100
# 그리퍼 원점에서 병 바닥까지의 로컬 오프셋(m)
HAND_OFFSET: np.ndarray = np.array([-0.00062, 0.054, -0.1385])
# v0 모델에서 팔을 최대로 펼쳤을 때 g_base 원점에서 양쪽 손끝의 중점까지의 거리(m)
WORKSPACE_RADIUS_M: float = 0.518
GOAL_NAMES: tuple[str, ...] = (
    "goal_approach", "goal_grasp", "goal_lift", "goal_above_cell",
    "goal_place", "goal_retreat", "goal_return",
)

# 병을 집기 전에 멈출 높이와 집은 뒤 들어 올릴 높이. 병 바닥 기준이다.
APPROACH_HEIGHT_M: float = 0.045
LIFT_HEIGHT_M: float = 0.060

# 작업대와 받침의 설계 치수. 높이는 방바닥에서 잰다.
HEIGHT_TOLERANCE_M: float = 1e-7
BENCH_TOP_HEIGHT_M: float = 0.880
PLATFORM_TOP_HEIGHT_M: float = 0.900
PLATFORM_ANGLE_TOLERANCE_DEG: float = 0.001
# 박스 가운데에서 빈 칸 가운데까지, 그리고 칸 가운데까지의 한 축 거리
TARGET_CELL_IN_BOX_M: tuple[float, float, float] = (0.035, 0.035, 0.005)
CELL_OFFSET_M: float = 0.035

# 관찰자의 키, 몸이 차지할 수 있는 수평 반경, 로봇과 떨어져야 할 최소 거리
OBSERVER_HEIGHT_M: float = 1.720
OBSERVER_RADIUS_M: float = 0.350
MIN_OBSERVER_CLEARANCE_M: float = 0.150

# 카메라 설치 기준. 높이는 카메라가 내려다보는 면의 윗면에서 잰다.
CAMERA_HEIGHT_M: float = 0.750
STAND_CAMERA_TILTS_DEG: dict[str, float] = {"pickup": 20, "packing": 0}
CAMERA_SURFACES: dict[str, str] = {"pickup": "support", "packing": "conveyor_belt"}
WRIST_TILT_DEG: float = 25
FOV_RANGE_DEG: tuple[float, float] = (40, 60)
WRIST_DISTANCE_RANGE_M: tuple[float, float] = (0.100, 0.150)

# 화면의 가로세로 비율과 광선을 쏘기 시작할 렌즈 앞 거리(m)
FHD_ASPECT: float = 16 / 9
RAY_START_M: float = 0.001

MARKER_BLUE: tuple[float, float, float] = (0.05, 0.72, 1)
MARKER_SIZE_M: float = 0.006


def yaw_matrix(angle_rad: float) -> np.ndarray:
    """위에서 볼 때 주어진 각도만큼 돌리는 3×3 회전 행렬을 만든다.

    회전 행렬은 점의 좌표에 곱하면 그 점을 돌린 위치가 나오는 숫자표다.

    Args:
        angle_rad: 돌릴 각도(rad). 반시계 방향이 양수다. 예: `pi / 2`는 90도다.

    Returns:
        좌표의 왼쪽에서 곱하는 3×3 행렬.
        예: `yaw_matrix(pi / 2) @ [1, 0, 0]`은 약 `[0, 1, 0]`이다.
    """
    c, s = cos(angle_rad), sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def bottle_bottom_waypoints(
    pickup: np.ndarray, placement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """병을 집어 빈 칸으로 옮길 때 거쳐 갈 위치와 돌아야 할 각도를 구한다.

    Args:
        pickup: 집을 병 바닥의 `[x, y, z]` 위치(m).
            예: `np.array([0.194, -0.064, -0.012])`.
        placement: 빈 칸 가운데의 `[x, y, z]` 위치(m).
            예: `np.array([0.105, 0.176, -0.007])`.

    Returns:
        `(접근 위치, 들어 올린 위치, 빈 칸 위 위치, 회전각 rad)`. 위치는 모두 병 바닥 기준이다.
        예: 위의 예시 값을 넣으면 접근 위치는 집을 곳보다 4.5 cm, 들어 올린 위치는
        6 cm 높고, 회전각은 약 `1.353`(77.5도)이다.
    """
    # 외적과 내적을 atan2에 넣으면 두 방향 사이의 각도를 도는 방향까지 알 수 있다.
    cross = pickup[0] * placement[1] - pickup[1] * placement[0]
    turn_rad = atan2(cross, np.dot(pickup[:2], placement[:2]))
    approach = pickup + [0, 0, APPROACH_HEIGHT_M]
    lifted = pickup + [0, 0, LIFT_HEIGHT_M]
    above_cell = yaw_matrix(turn_rad) @ lifted
    return approach, lifted, above_cell, turn_rad


def box_geom_xy_half_extent(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    """상자를 위에서 봤을 때 x와 y 방향으로 차지하는 폭의 절반을 구한다.

    상자가 비스듬히 돌아가 있으면 그만큼 넓어진 폭을 구한다.

    Args:
        model: 상자의 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 상자의 방향이 계산된 상태. 예: `mj_forward(model, data)`를 마친 `data`.
        geom_id: 상자 모양의 번호. 예: `model.geom("support").id`는 병 받침대다.

    Returns:
        `[x 방향 절반 폭, y 방향 절반 폭]`(m).
        예: 병 받침대는 `[0.035, 0.035]`로, 한 변이 7 cm다.
    """
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    return np.abs(rotation[:2]) @ model.geom_size[geom_id]


def pickup_and_placement_xy_bounds(
    model: mujoco.MjModel, data: mujoco.MjData,
) -> tuple[np.ndarray, np.ndarray]:
    """병과 박스가 받침 밖으로 나가지 않게 놓을 수 있는 위치의 범위를 구한다.

    Args:
        model: 받침대, 벨트, 박스가 있는 v0 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `mj_forward(model, data)`를 마친 `data`.

    Returns:
        `(병을 집을 곳의 범위, 빈 칸 가운데의 범위)`. 각각
        `[[x 최솟값, y 최솟값], [x 최댓값, y 최댓값]]`(m)이다.
        예: 집을 곳의 범위는 약 `[[0.184, -0.074], [0.204, -0.054]]`다.

    Raises:
        RuntimeError: 병이 받침대보다 크거나 박스가 벨트보다 커서 올려놓을 수 없는 경우.
    """
    # 병 바닥이 받침대 안에 다 들어오도록 가장자리에서 병의 반지름만큼 뺀다.
    support = model.geom("support").id
    bottle_radius_m = model.geom("bottle_body").size[0]
    pickup_margin = box_geom_xy_half_extent(model, data, support) - bottle_radius_m
    pickup_bounds = data.geom_xpos[support, :2] + np.stack((-pickup_margin, pickup_margin))

    # 박스의 바닥 면적을 칸 기준 상대 좌표로 표현해 상자와 칸을 옮겨도
    # 동일한 변위가 계산되도록 한다.
    cell_xy = data.site("target_cell_center").xpos[:2]
    walls = [i for i in range(model.ngeom) if model.geom(i).name.startswith("box_wall_")]
    wall_offsets = data.geom_xpos[walls, :2] - cell_xy
    wall_halves = np.stack([box_geom_xy_half_extent(model, data, geom_id) for geom_id in walls])
    box_min = (wall_offsets - wall_halves).min(axis=0)
    box_max = (wall_offsets + wall_halves).max(axis=0)

    # 박스의 바깥 벽이 벨트를 벗어나지 않는 칸 가운데의 범위를 구한다.
    belt = model.geom("conveyor_belt").id
    belt_half = box_geom_xy_half_extent(model, data, belt)
    belt_xy = data.geom_xpos[belt, :2]
    cell_bounds = np.stack((belt_xy - belt_half - box_min, belt_xy + belt_half - box_max))
    require(np.all(pickup_bounds[0] <= pickup_bounds[1]) and np.all(cell_bounds[0] <= cell_bounds[1]),
            "Bottle or box footprint does not fit on its support")
    return pickup_bounds, cell_bounds


def reset_to_standby(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """로봇과 병을 작업을 시작하기 전의 대기 상태로 되돌린다.

    Args:
        model: `standby` 자세가 저장된 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 되돌릴 시뮬레이션 상태. 내용이 직접 바뀐다. 예: `mujoco.MjData(model)`.

    Raises:
        KeyError: 모델에 `standby`라는 이름의 자세가 없는 경우.
    """
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)


def goal_points_and_bounds(
    model: mujoco.MjModel, data: mujoco.MjData,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """로봇 손끝이 차례로 가야 할 목표 위치와 각 목표가 놓일 수 있는 범위를 구한다.

    모든 위치는 손끝이 잡을 병목 가운데를 기준으로 한다.

    Args:
        model: v0 장면의 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 대기 자세로 놓은 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Returns:
        `(목표 위치, 목표 범위)`. 둘 다 `GOAL_NAMES`의 이름으로 찾는다. 위치는 `[x, y, z]`(m),
        범위는 `[[x 최솟값, y 최솟값], [x 최댓값, y 최댓값]]`(m)이다.
        예: `goal_grasp`의 위치는 약 `[0.194, -0.064, 0.118]`이다. `goal_return`은
        한 점이라 범위의 두 줄이 같다.

    Raises:
        RuntimeError: 병이나 박스가 받침보다 커서 범위를 정할 수 없는 경우.
    """
    pickup = data.body("bottle_target").xpos
    neck_offset = data.site("bottle_target_neck_center").xpos - pickup
    placement = data.site("target_cell_center").xpos
    approach, lifted, above_cell, _ = bottle_bottom_waypoints(pickup, placement)
    hand = data.body("gripper_base")
    home = hand.xpos + hand.xmat.reshape(3, 3) @ (HAND_OFFSET + neck_offset)
    points = (approach + neck_offset, pickup + neck_offset, lifted + neck_offset,
              above_cell + neck_offset, placement + neck_offset, above_cell + neck_offset, home)

    pickup_bounds, cell_bounds = pickup_and_placement_xy_bounds(model, data)
    pickup_neck_bounds = pickup_bounds + neck_offset[:2]
    cell_neck_bounds = cell_bounds + neck_offset[:2]
    bounds = (
        pickup_neck_bounds, pickup_neck_bounds, pickup_neck_bounds,
        cell_neck_bounds, cell_neck_bounds, cell_neck_bounds, np.stack((home[:2], home[:2])),
    )
    return dict(zip(GOAL_NAMES, points, strict=True)), dict(zip(GOAL_NAMES, bounds, strict=True))


def add_goal_marker(spec: mujoco.MjSpec, name: str, point: np.ndarray) -> None:
    """목표 위치에 눈으로 확인할 표시를 하나 추가한다.

    Args:
        spec: 표시를 추가할 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
        name: 목표의 이름. 예: `"goal_grasp"`는 병을 잡는 위치다.
        point: 표시를 놓을 `[x, y, z]` 위치(m). 예: `np.array([0.194, -0.064, 0.118])`.
    """
    kind = mujoco.mjtGeom.mjGEOM_SPHERE
    size = (MARKER_SIZE_M, 0, 0)
    rgba = (*MARKER_BLUE, 1)
    if name == "goal_grasp":
        # 더 넓은 원판이 노란색 목 부분 마커 바깥으로 보이게 한다.
        kind = mujoco.mjtGeom.mjGEOM_CYLINDER
        size = (0.023, 0.001, 0)
    elif name in {"goal_retreat", "goal_return"}:
        # 이 목표들은 파란 구의 중심과 같거나 거의 같은 위치를 공유한다.
        kind = mujoco.mjtGeom.mjGEOM_CYLINDER
        size = (0.013, 0.001, 0)
        rgba = (0.72, 0.26, 1, 1)
    spec.worldbody.add_site(name=name, type=kind, pos=point, size=size, rgba=rgba)


def add_goal_range(spec: mujoco.MjSpec, name: str, height_m: float, bounds: np.ndarray) -> None:
    """목표가 놓일 수 있는 범위를 반투명한 얇은 판으로 표시한다.

    Args:
        spec: 표시를 추가할 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
        name: 목표의 이름. 표시에는 뒤에 `_range`를 붙인다. 예: `"goal_grasp"`.
        height_m: 판을 놓을 높이(m). 예: `0.118`.
        bounds: `[[x 최솟값, y 최솟값], [x 최댓값, y 최댓값]]`(m).
            예: `np.array([[0.184, -0.074], [0.204, -0.054]])`.
    """
    lower, upper = bounds
    x, y = (lower + upper) / 2
    half_x, half_y = (upper - lower) / 2
    # 집는 쪽은 파란색, 놓는 쪽은 보라색으로 구분한다.
    color = (*MARKER_BLUE, 0.28) if name in GOAL_NAMES[:3] else (0.76, 0.30, 1, 0.28)
    spec.worldbody.add_site(name=f"{name}_range", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=(x, y, height_m), size=(half_x, half_y, 0.0004), rgba=color)


def build_scene_with_goals(path: Path) -> tuple[mujoco.MjSpec, dict[str, np.ndarray]]:
    """장면에 로봇이 갈 목표 위치와 범위 표시를 더한 설계도를 만든다.

    표시는 이 설계도에만 들어가며 원본 파일은 바뀌지 않는다.

    Args:
        path: 불러올 장면 파일의 경로. 예: `Path("scenes/v0.xml")`.

    Returns:
        `(표시를 더한 설계도, 목표 범위)`. 범위는 목표 이름마다
        `[[x 최솟값, y 최솟값], [x 최댓값, y 최댓값]]`(m)을 담는다.
        예: `goal_grasp`의 범위는 약 `[[0.184, -0.074], [0.204, -0.054]]`다.

    Raises:
        RuntimeError: 병이나 박스가 받침보다 커서 범위를 정할 수 없는 경우.
        KeyError: 장면에 필요한 물체나 `standby` 자세가 없는 경우.
    """
    spec = mujoco.MjSpec.from_file(str(path))
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_to_standby(model, data)
    goal_points, goal_bounds = goal_points_and_bounds(model, data)

    for name, point in goal_points.items():
        add_goal_marker(spec, name, point)
        # 후퇴 목표는 칸 위 평면을 공유한다. 복귀 목표에는 점 마커가 이미 있다.
        if name not in {"goal_retreat", "goal_return"}:
            add_goal_range(spec, name, point[2], goal_bounds[name])
    # 검증용 모델에서만 기본 뷰어에 측정 마커를 보인다.
    for site in spec.sites:
        site.group = 0
    return spec, goal_bounds


def require(condition: bool | np.bool_, message: str) -> None:
    """조건이 맞지 않으면 이유를 알리고 검사를 멈춘다.

    Args:
        condition: 참이어야 하는 조건. 예: `model.ncam == 3`.
        message: 조건이 거짓일 때 보여 줄 이유. 예: `"layout mismatch"`.

    Raises:
        RuntimeError: 조건이 거짓인 경우. 적어 준 이유를 함께 전달한다.
    """
    if not condition:
        raise RuntimeError(message)


def check_bench(model: mujoco.MjModel, data: mujoco.MjData, floor_z: float) -> float:
    """작업대의 높이가 맞고 다리 네 개가 바닥과 상판을 잇는지 검사한다.

    Args:
        model: 작업대의 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치가 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        floor_z: 방바닥의 z 좌표(m). 로봇 바닥이 0이라 음수다. 예: `-0.912`.

    Returns:
        작업대 윗면의 z 좌표(m). 예: 방바닥이 `-0.912`이면 88 cm 위인 `-0.032`다.

    Raises:
        RuntimeError: 작업대가 0.880 m 높이가 아니거나 다리가 떠 있는 경우.
    """
    bench = model.geom("workbench_top").id
    bench_top = data.geom_xpos[bench, 2] + model.geom_size[bench, 2]
    bench_bottom = data.geom_xpos[bench, 2] - model.geom_size[bench, 2]
    require(abs(bench_top - floor_z - BENCH_TOP_HEIGHT_M) < HEIGHT_TOLERANCE_M,
            "Workbench must be 0.880 m above the floor")
    for name in ("bench_leg_fl", "bench_leg_fr", "bench_leg_rl", "bench_leg_rr"):
        leg = model.geom(name).id
        z = data.geom_xpos[leg, 2]
        half_height = model.geom_size[leg, 2]
        require(abs(z - half_height - floor_z) < HEIGHT_TOLERANCE_M
                and abs(z + half_height - bench_bottom) < HEIGHT_TOLERANCE_M,
                f"{name} must connect the floor and workbench")
    return bench_top


def check_platforms(
    model: mujoco.MjModel, data: mujoco.MjData, floor_z: float, bench_top_z: float,
) -> None:
    """병 받침대와 컨베이어가 작업대 위에 똑바로 놓였는지 검사한다.

    Args:
        model: 받침의 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        floor_z: 방바닥의 z 좌표(m). 예: `-0.912`.
        bench_top_z: 작업대 윗면의 z 좌표(m). 예: `-0.032`.

    Raises:
        RuntimeError: 받침이 작업대에서 떠 있거나, 윗면이 0.900 m 높이가 아니거나,
            로봇 바닥과 방향이 어긋난 경우.
    """
    base_rotation = data.body("g_base").xmat.reshape(3, 3)
    for name in ("support", "conveyor_belt"):
        platform = model.geom(name).id
        platform_z = data.geom_xpos[platform, 2]
        half_height = model.geom_size[platform, 2]
        require(abs(platform_z - half_height - bench_top_z) < HEIGHT_TOLERANCE_M,
                f"{name} does not sit on the workbench")
        require(abs(platform_z + half_height - floor_z - PLATFORM_TOP_HEIGHT_M) < HEIGHT_TOLERANCE_M,
                f"{name} top must be 0.900 m high")
        # 베이스 좌표계에서 두 수평 변을 검사하므로 90° 단위 회전도 허용된다.
        relative = base_rotation.T @ data.geom_xmat[platform].reshape(3, 3)
        require(np.allclose(np.max(np.abs(relative[:2, :2]), axis=0), 1, atol=1e-7, rtol=0)
                and abs(relative[2, 2] - 1) < 1e-7, f"{name} is not aligned to the robot base")


def check_floor_and_angle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """작업대, 병 받침대, 컨베이어의 높이와 놓인 방향이 설계와 같은지 검사한다.

    로봇에서 봤을 때 병 받침대와 컨베이어는 서로 90도 떨어진 방향에 있어야 한다.

    Args:
        model: 작업대와 받침이 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Raises:
        RuntimeError: 높이, 다리의 연결, 받침의 방향이나 두 받침 사이의 각도가 어긋난 경우.
    """
    floor_z = data.geom("ground").xpos[2]
    bench_top_z = check_bench(model, data, floor_z)
    check_platforms(model, data, floor_z, bench_top_z)

    base = data.body("g_base").xpos[:2]
    pickup = data.geom("pickup_zone").xpos[:2] - base
    belt = data.geom("conveyor_belt").xpos[:2] - base
    cosine = np.dot(pickup, belt) / (np.linalg.norm(pickup) * np.linalg.norm(belt))
    angle_deg = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    require(abs(angle_deg - 90) < PLATFORM_ANGLE_TOLERANCE_DEG,
            f"Pickup and conveyor must be 90° apart; found {angle_deg:.4f}°")
    print(f"PASS: both platforms are 0.900 m high; base-aligned edges, center angle {angle_deg:.3f}°")


def robot_reach_bound(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """로봇이 어떤 자세를 해도 넘을 수 없는 거리를 구한다.

    부품의 길이를 모두 더한 값이라 실제로 닿는 거리보다 넉넉하다.

    Args:
        model: 로봇 부품의 연결과 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 부품의 위치가 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Returns:
        로봇 바닥의 가운데에서 잰 최대 거리(m). 예: v0 로봇은 약 `0.632`다.
    """
    # 링크와 형상까지의 거리 상한을 더하면 관절 각도와 무관한 도달 반경을 구할 수 있다.
    base = model.body("g_base").id
    offsets: dict[int, float] = {base: 0.0}
    for body in range(base + 1, model.nbody):
        parent = model.body_parentid[body]
        if parent in offsets:
            offsets[body] = offsets[parent] + np.linalg.norm(model.body_pos[body])
    # 손목 플랜지와 카메라처럼 한 덩어리로 움직이는 링크는 실제 고정 거리를 쓴다.
    reach_m = 0.0
    for geom, body in enumerate(model.geom_bodyid):
        if body not in offsets:
            continue
        root = model.body_weldid[body]
        if root == 0:
            root = base
        radius_m = np.linalg.norm(data.geom_xpos[geom] - data.xpos[root]) + model.geom_rbound[geom]
        reach_m = max(reach_m, offsets[root] + radius_m)
    return reach_m


def horizontal_bound(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> float:
    """모양의 가운데에서 옆으로 가장 멀리 뻗은 거리를 넉넉하게 구한다.

    Args:
        model: 모양의 종류와 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 모양의 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        geom_id: 확인할 모양의 번호. 예: `model.geom("observer_shin_l").id`는 왼쪽 정강이다.

    Returns:
        옆으로 뻗은 거리(m). 알약 모양은 누워 있을수록 길어진다. 그 밖의 모양은
        전체를 감싸는 공의 반지름을 쓴다.
        예: 반지름 5 cm, 길이의 절반이 20 cm인 알약 모양이 서 있으면 `0.05`, 완전히 누우면
        `0.25`다(단순하게 만든 예시).
    """
    if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_CAPSULE:
        return model.geom_rbound[geom_id]
    radius_m, half_length_m = model.geom_size[geom_id, :2]
    axis_xy = data.geom_xmat[geom_id].reshape(3, 3)[:2, 2]
    return radius_m + half_length_m * np.linalg.norm(axis_xy)


def check_observer(model: mujoco.MjModel, data: mujoco.MjData, reach_m: float) -> None:
    """작업을 지켜보는 사람 모형이 바닥에 서 있고 로봇이 닿지 않는 곳에 있는지 검사한다.

    Args:
        model: 사람 모형과 로봇이 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        reach_m: 로봇이 넘을 수 없는 거리(m). 예: `robot_reach_bound(model, data)`는 약 `0.632`다.

    Raises:
        RuntimeError: 사람 모형이 움직이거나 충돌하게 설정된 경우, 키가 1.720 m가 아니거나
            몸이 반경 0.350 m를 벗어난 경우, 로봇과의 여유가 0.150 m보다 작은 경우.
    """
    # 보여 주기 위한 모형이므로 움직이거나 다른 물체와 부딪히면 안 된다.
    observer = model.body("observer").id
    geoms = np.flatnonzero(model.geom_bodyid == observer)
    require(model.body_parentid[observer] == 0 and model.body_jntnum[observer] == 0
            and not np.any(model.body_parentid == observer), "Observer must be a static world child")
    require(not np.any(model.geom_contype[geoms]) and not np.any(model.geom_conaffinity[geoms]),
            "Observer collision must be disabled")

    # 두 신발이 바닥에 닿고 머리끝이 설계한 키와 같아야 한다.
    floor_z = data.geom("ground").xpos[2]
    for name in ("observer_shoe_l", "observer_shoe_r"):
        shoe = model.geom(name).id
        require(abs(data.geom_xpos[shoe, 2] - model.geom_size[shoe, 2] - floor_z) < HEIGHT_TOLERANCE_M,
                f"{name} must sit on the floor")
    head = model.geom("observer_head").id
    head_top_z = data.geom_xpos[head, 2] + model.geom_size[head, 2]
    require(abs(head_top_z - floor_z - OBSERVER_HEIGHT_M) < HEIGHT_TOLERANCE_M,
            "Observer must be 1.720 m tall")

    # 로봇과 사람이 각각 가장 멀리 뻗은 경우에도 여유가 남는지 확인한다.
    observer_radius_m = max(
        np.linalg.norm(model.geom_pos[geom, :2]) + horizontal_bound(model, data, geom) for geom in geoms
    )
    require(observer_radius_m <= OBSERVER_RADIUS_M,
            "Observer extends outside its 0.350 m horizontal envelope")
    base = model.body("g_base").id
    distance_m = np.linalg.norm(data.xpos[observer, :2] - data.xpos[base, :2])
    separation_m = distance_m - reach_m - OBSERVER_RADIUS_M
    require(separation_m >= MIN_OBSERVER_CLEARANCE_M,
            f"Observer is too close to the robot envelope: {separation_m:.3f} m")
    print(f"PASS: 1.720 m static observer on the floor; conservative clearance {separation_m:.3f} m")


def check_bottle_inventory(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """병 4개가 빠짐없이 있고, 무게와 처음 위치가 설계와 같은지 검사한다.

    Args:
        model: 병 4개가 있는 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 대기 자세로 놓은 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Raises:
        RuntimeError: 병의 종류, 무게(100 g) 또는 대기 자세의 위치가 다른 경우.
    """
    bottles = {
        model.body(i).name for i in range(model.nbody) if model.body(i).name.startswith("bottle_")
    }
    require(bottles == set(SUPPORTS), f"Wrong bottle inventory: {sorted(bottles)}")
    ids = [model.body(name).id for name in SUPPORTS]
    masses = model.body_mass[ids]
    require(np.allclose(masses, BOTTLE_MASS_KG, atol=1e-9, rtol=0), f"Wrong bottle masses: {masses}")
    for name, body_id in zip(SUPPORTS, ids, strict=True):
        start = model.jnt_qposadr[model.body_jntadr[body_id]]
        # 자유 관절의 qpos 7개는 위치 3개와 자세 쿼터니언 4개다.
        require(np.allclose(data.qpos[start:start + 7], model.qpos0[start:start + 7]),
                f"Standby keyframe does not match declared initial pose of {name}")


def check_target_cell(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """비워 둔 칸의 가운데가 박스 안의 정해진 자리에 있는지 검사한다.

    Args:
        model: 박스가 있는 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Raises:
        RuntimeError: 빈 칸의 가운데가 박스 가운데에서 x, y로 3.5 cm 떨어진 자리가 아닌 경우.
    """
    box = model.body("packing_box").id
    rotation = data.xmat[box].reshape(3, 3)
    target_center = rotation.T @ (data.site("target_cell_center").xpos - data.xpos[box])
    require(np.allclose(target_center, TARGET_CELL_IN_BOX_M, atol=1e-7),
            f"Target center outside expected box cell: {target_center}")


def check_occupancy(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """집을 병이 받침대 가운데에 있고 나머지 세 병이 정해진 칸에 하나씩 있는지 검사한다.

    Args:
        model: 병과 박스가 있는 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 병의 위치가 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Raises:
        RuntimeError: 병이 정해진 자리의 가운데에서 1 mm 넘게 벗어났거나 칸이 틀린 경우.
    """
    target = model.body("bottle_target").id
    support = model.geom("support").id
    require(np.allclose(data.xpos[target, :2], data.geom_xpos[support, :2], atol=MAX_DRIFT_M, rtol=0),
            "Target bottle is not on the pickup support")
    # 박스 로컬 좌표에서 x, y의 부호로 각 병이 속한 칸을 구분한다.
    box = model.body("packing_box").id
    rotation = data.xmat[box].reshape(3, 3)
    placed_ids = [model.body(name).id for name in SUPPORTS if name != "bottle_target"]
    placed = (data.xpos[placed_ids] - data.xpos[box]) @ rotation
    cells = {tuple(np.sign(point[:2])) for point in placed}
    centered = np.allclose(np.abs(placed[:, :2]), CELL_OFFSET_M, atol=MAX_DRIFT_M, rtol=0)
    require(cells == EXPECTED_CELLS and centered,
            f"Expected one bottle centered in each non-target cell, got {placed.tolist()}")


def check_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> set[frozenset[str]]:
    """지금 닿아 있는 물체를 모두 찾고, 병과 그 받침 외의 접촉이 있으면 멈춘다.

    Args:
        model: 물체의 이름을 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 접촉이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.

    Returns:
        닿아 있는 두 물체의 이름을 묶은 집합. 이름의 순서는 상관없다.
        예: `{frozenset({"bottle_body", "support"}), ...}`.

    Raises:
        RuntimeError: 병과 그 병의 받침이 아닌 물체끼리 닿은 경우.
    """
    permitted = {frozenset(pair) for pair in SUPPORTS.values()}
    # 거리가 0보다 크면 가까이 있을 뿐 아직 닿지 않은 것이다.
    active = {
        frozenset(model.geom(int(geom)).name for geom in contact.geom)
        for contact in data.contact if contact.dist <= 0
    }
    require(active <= permitted, f"Unexpected contact at {data.time:.3f} s: {active - permitted}")
    return active


def check_idle_stability(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """로봇이 대기하는 1초 동안 병이 움직이거나 기울지 않는지 검사한다.

    Args:
        model: 검사할 장면의 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 대기 자세로 놓은 상태. 검사가 끝나면 1초 뒤의 상태가 된다.
            예: `reset_to_standby(model, data)`를 마친 `data`.

    Returns:
        네 병 중 가장 많이 움직인 거리(m). 예: 현재 장면은 약 `0.000115`로 0.115 mm다.

    Raises:
        RuntimeError: 병이 1 mm 넘게 움직이거나 1도 넘게 기운 경우, 닿으면 안 되는 물체가
            닿은 경우, 시뮬레이션이 경고를 낸 경우.
    """
    ids = [model.body(name).id for name in SUPPORTS]
    initial = data.xpos[ids].copy()
    peak_drift_m = 0.0
    min_upright_cosine = cos(radians(MAX_TILT_DEG))
    check_occupancy(model, data)
    check_contacts(model, data)

    # 매 스텝마다 접촉, 이동 거리, 기울기를 확인한다.
    for _ in range(round(IDLE_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)
        check_contacts(model, data)
        drift_m = np.linalg.norm(data.xpos[ids] - initial, axis=1)
        peak_drift_m = max(peak_drift_m, float(np.max(drift_m)))
        require(peak_drift_m <= MAX_DRIFT_M, f"Bottle moved {peak_drift_m * 1000:.3f} mm while idle")
        # 회전 행렬의 마지막 원소는 병의 로컬 z축과 월드 z축 사이 각도의 코사인이다.
        require(np.all(data.xmat[ids, 8] >= min_upright_cosine),
                f"Bottle tilted by more than {MAX_TILT_DEG:g}°")

    # 마지막에는 네 병이 모두 자기 받침에 닿아 있어야 한다.
    mujoco.mj_forward(model, data)
    check_occupancy(model, data)
    require(check_contacts(model, data) == {frozenset(pair) for pair in SUPPORTS.values()},
            "A bottle is not supported by its intended base at the end")
    require(abs(data.time - IDLE_SECONDS) < 1e-8 and not any(w.number for w in data.warning),
            "Simulation terminated early or issued a warning")
    return peak_drift_m


def check_scene(model: mujoco.MjModel) -> mujoco.MjData:
    """장면의 배치가 설계와 같고, 대기하는 1초 동안 병이 안정적인지 검사한다.

    Args:
        model: 검사할 v0 장면의 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.

    Returns:
        1초 동안 시뮬레이션한 뒤의 상태. 화면을 저장할 때 쓴다.
        예: `data.time`은 약 `1.0`이다.

    Raises:
        RuntimeError: 배치, 안정성, 접촉 기준 중 하나라도 어긋난 경우.
    """
    data = mujoco.MjData(model)
    reset_to_standby(model, data)
    check_floor_and_angle(model, data)
    reach_m = robot_reach_bound(model, data)
    check_observer(model, data, reach_m)
    check_cameras(model, data, reach_m)
    check_bottle_inventory(model, data)
    check_target_cell(model, data)
    peak_drift_m = check_idle_stability(model, data)

    total_mass_kg = sum(model.body_mass[[model.body(name).id for name in SUPPORTS]])
    print(f"PASS: {len(SUPPORTS)} bottles, total {total_mass_kg:.3f} kg")
    print("PASS: 3 occupied cells, 1 empty target cell (+x, +y)")
    print(f"PASS: standby held for {data.time:.3f} s; max bottle drift {peak_drift_m * 1000:.3f} mm")
    print("PASS: only bottle-base support contacts; all 4 bottles supported after settling")
    return data


def camera_axis_at_lens(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    """카메라가 렌즈 앞면에 정확히 붙어 있는지 확인하고, 카메라의 방향을 구한다.

    Args:
        model: 카메라와 렌즈가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        name: 카메라의 짧은 이름. 예: `"pickup"`은 병을 집는 쪽 카메라다.

    Returns:
        카메라 뒤쪽을 가리키는 길이 1의 방향 `[x, y, z]`.
        예: 똑바로 아래를 보는 카메라는 뒤쪽이 위이므로 `[0, 0, 1]`이다.

    Raises:
        RuntimeError: 카메라의 위치나 방향이 렌즈와 다른 경우.
    """
    camera = data.camera(f"{name}_view")
    lens = data.geom(f"{name}_lens")
    axis = lens.xmat.reshape(3, 3)[:, 2]
    front = lens.xpos - model.geom_size[lens.id, 1] * axis
    require(np.allclose(camera.xpos, front, atol=1e-8, rtol=0)
            and np.allclose(camera.xmat.reshape(3, 3)[:, 2], axis),
            f"{name}: lens and optical axis mismatch")
    return axis


def check_wrist_camera(model: mujoco.MjModel, data: mujoco.MjData, axis: np.ndarray) -> None:
    """손목 카메라가 그리퍼에 고정되어 있고 25도 기울어져 있는지 검사한다.

    Args:
        model: 손목 카메라가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        axis: 카메라 뒤쪽을 가리키는 길이 1의 방향 `[x, y, z]`.
            예: `camera_axis_at_lens(model, data, "wrist")`의 반환값.

    Raises:
        RuntimeError: 기울기가 다르거나 카메라가 그리퍼를 따라 움직이지 않는 경우.
    """
    hand_axis = data.body("gripper_base").xmat.reshape(3, 3).T @ axis
    tilt_rad = radians(WRIST_TILT_DEG)
    require(np.allclose(hand_axis, [0, -sin(tilt_rad), cos(tilt_rad)]), "Unexpected wrist tilt")
    require(model.cam_bodyid[data.camera("wrist_view").id] == model.body("gripper_base").id,
            "Wrist camera must follow the rigid gripper base")


def stand_clearance(model: mujoco.MjModel, data: mujoco.MjData, name: str, reach_m: float) -> float:
    """카메라 스탠드와 로봇이 닿을 수 있는 영역 사이에 남는 거리를 구한다.

    Args:
        model: 스탠드의 크기를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        name: 스탠드에 달린 카메라의 짧은 이름. 예: `"packing"`.
        reach_m: 로봇이 넘을 수 없는 거리(m). 예: `robot_reach_bound(model, data)`는 약 `0.632`다.

    Returns:
        가장 가까운 부분까지 남는 거리(m). 0 이하이면 부딪힐 수 있다.
        예: 병을 집는 쪽은 약 `0.204`, 놓는 쪽은 약 `0.120`이다.
    """
    # 상부 암은 작업대 위에 있으므로 높이까지 포함해 도달 구와의 이격을 구한다.
    stand = model.body(f"{name}_stand").id
    clearance_m = np.inf
    for geom in np.flatnonzero(model.geom_bodyid == stand):
        offset = np.abs(data.geom_xpos[geom] - data.body("g_base").xpos)
        extent = model.geom_rbound[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_size[geom]
        clearance_m = min(clearance_m, np.linalg.norm(np.maximum(offset - extent, 0)) - reach_m)
    return clearance_m


def check_stand_camera(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, axis: np.ndarray, reach_m: float,
) -> None:
    """스탠드에 달린 카메라의 높이, 각도, 시야와 로봇과의 거리를 검사한다.

    Args:
        model: 카메라와 스탠드가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        name: 카메라의 짧은 이름. 예: `"pickup"` 또는 `"packing"`.
        axis: 카메라 뒤쪽을 가리키는 길이 1의 방향 `[x, y, z]`.
            예: `camera_axis_at_lens(model, data, "pickup")`의 반환값.
        reach_m: 로봇이 넘을 수 없는 거리(m). 예: `robot_reach_bound(model, data)`는 약 `0.632`다.

    Raises:
        RuntimeError: 카메라가 정해진 높이(0.750 m)나 각도에 있지 않거나, 시야각이
            40~60도를 벗어나거나, 스탠드가 로봇이 닿는 곳에 있는 경우.
    """
    camera = data.camera(f"{name}_view")
    plate = data.geom(f"{name}_plate")
    ground = data.geom("ground").xpos[2]
    surface = CAMERA_SURFACES[name]
    surface_top = data.geom(surface).xpos[2] + model.geom(surface).size[2]
    require(abs(plate.xpos[2] - model.geom_size[plate.id, 2] - ground) < 1e-8
            and abs(camera.xpos[2] - surface_top - CAMERA_HEIGHT_M) < 1e-8,
            f"{name}: wrong mounting height")
    tilt_deg = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
    min_fov_deg, max_fov_deg = FOV_RANGE_DEG
    require(abs(tilt_deg - STAND_CAMERA_TILTS_DEG[name]) < 1e-6
            and min_fov_deg <= model.cam_fovy[camera.id] <= max_fov_deg, f"{name}: wrong angle or FOV")
    clearance_m = stand_clearance(model, data, name, reach_m)
    require(clearance_m > 0, f"{name}: stand inside robot envelope")
    print(f"PASS: {name} stand clearance >= {clearance_m:.3f} m")


def check_cameras(model: mujoco.MjModel, data: mujoco.MjData, reach_m: float) -> None:
    """카메라 세 대가 설계대로 설치되어 있고 칸 바닥의 색이 모두 같은지 검사한다.

    Args:
        model: 카메라 세 대가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치와 방향이 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        reach_m: 로봇이 넘을 수 없는 거리(m). 예: `robot_reach_bound(model, data)`는 약 `0.632`다.

    Raises:
        RuntimeError: 카메라의 수, 위치, 각도, 시야각, 로봇과의 거리나 칸 바닥의 색이
            설계와 다른 경우.
    """
    require(model.ncam == 3, "Rebuild the v0 robot include with prepare_v0_robot.py")
    for name in ("pickup", "packing", "wrist"):
        axis = camera_axis_at_lens(model, data, name)
        if name == "wrist":
            check_wrist_camera(model, data, axis)
        else:
            check_stand_camera(model, data, name, axis, reach_m)
    # 빈 칸만 색이 다르면 실제 인식보다 쉬운 문제가 되므로 모두 같아야 한다.
    for i in range(1, 4):
        require(np.array_equal(model.geom(f"cell_floor_{i}").rgba, model.geom("target_cell_floor").rgba),
                "Cell floors must have identical colors")


def work_options() -> mujoco.MjvOption:
    """로봇이 실제로 볼 영상에 확인용 표시가 찍히지 않게 하는 그리기 설정을 만든다.

    Returns:
        위치 표시와 5번 묶음의 모양을 숨긴 설정.
        예: `renderer.update_scene(data, camera="pickup_view", scene_option=work_options())`.
    """
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[5] = 0
    return options


def visible_sample_fraction(
    model: mujoco.MjModel, data: mujoco.MjData, view: str, geom: str, offsets: np.ndarray,
) -> float:
    """물체 윗면의 여러 점 중 카메라에서 가려지지 않고 보이는 점의 비율을 구한다.

    카메라에서 각 점으로 직선을 그어 처음 만나는 물체가 그 물체인지 확인한다.

    Args:
        model: 카메라와 물체가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 물체의 위치가 계산된 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        view: 카메라의 이름. 예: `"pickup_view"`.
        geom: 보이는지 확인할 물체 모양의 이름. 예: `"bottle_cap"`은 병뚜껑이다.
        offsets: 윗면 가운데에서 각 점까지의 `[x, y, z]` 거리(m)를 한 줄씩 담은 배열.
            가운데 점이 배열의 한가운데에 있어야 한다.
            예: `np.array([[-0.01, 0, 0], [0, 0, 0], [0.01, 0, 0]])`(단순하게 만든 예시).

    Returns:
        보이는 점의 비율(0~1). 예: 점 100개 중 75개가 보이면 `0.75`다.

    Raises:
        RuntimeError: 점이 화면 밖으로 나가거나 가운데 점이 가려진 경우.
    """
    camera = data.camera(view)
    surface = data.geom(geom)
    center = surface.xpos.copy()
    # 원기둥인 뚜껑은 두 번째, 상자인 바닥은 세 번째 크기 값이 높이의 절반이다.
    center[2] += model.geom_size[surface.id, 1 if geom == "bottle_cap" else 2]
    rays = center + offsets - camera.xpos

    # 카메라에서 본 좌표로 바꿔 모든 점이 16:9 화면 안에 들어오는지 확인한다.
    in_camera = rays @ camera.xmat.reshape(3, 3)
    half_height = -in_camera[:, 2] * np.tan(radians(model.cam_fovy[camera.id]) / 2)
    require(np.all(np.abs(in_camera[:, :2]) <= half_height[:, None] * [FHD_ASPECT, 1]),
            f"{view}: {geom} outside FHD frame")

    # 점마다 광선을 쏴 처음 만나는 물체가 확인하려는 물체인지 센다.
    groups = work_options().geomgroup.copy()
    hit = np.empty(1, dtype=np.int32)
    visible: list[bool] = []
    for ray in rays:
        direction = ray / np.linalg.norm(ray)
        # 렌즈 표면 자체와 교차하지 않도록 앞쪽 1 mm에서 시작한다.
        mujoco.mj_ray(model, data, camera.xpos + RAY_START_M * direction, direction,
                      groups, 1, -1, hit)
        visible.append(hit[0] == surface.id)
    require(visible[len(visible) // 2], f"{view}: {geom} center occluded")
    return float(np.mean(visible))


def check_cap_visibility(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """병을 집을 수 있는 범위의 가운데와 네 모서리에서 병뚜껑이 보이는지 검사한다.

    Args:
        model: 카메라와 병이 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 대기 자세로 놓은 상태. 병의 위치가 바뀐다.
            예: `reset_to_standby(model, data)`를 마친 `data`.

    Raises:
        RuntimeError: 병뚜껑이 화면 밖에 있거나 뚜껑 가운데가 가려진 경우.
    """
    bounds, _ = pickup_and_placement_xy_bounds(model, data)
    # 반지름 15 mm인 뚜껑 윗면에 1 mm 간격으로 점을 찍는다.
    cap_points_m = np.array([(x, y, 0) for x, y in product(range(-14, 15), repeat=2)
                             if x * x + y * y < 15**2]) / 1000
    positions = [bounds.mean(axis=0), *product(*bounds.T)]
    for camera in ("pickup_view", "wrist_view"):
        scores: list[float] = []
        for xy in positions:
            data.joint("bottle_free").qpos[:2] = xy
            mujoco.mj_forward(model, data)
            scores.append(visible_sample_fraction(model, data, camera, "bottle_cap", cap_points_m))
        print(f"PASS: {camera} cap center and corners, visible samples {min(scores):.1%}–{max(scores):.1%}")


def check_cell_visibility(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """네 칸이 각각 비어 있을 때 칸 바닥이 위쪽 카메라에서 보이는지 검사한다.

    Args:
        model: 카메라와 박스가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 시험에 쓸 상태. 칸마다 대기 자세로 되돌린 뒤 병을 옮긴다.
            예: `mujoco.MjData(model)`.

    Raises:
        RuntimeError: 칸 바닥이 화면 밖에 있거나 바닥 가운데가 가려진 경우.
    """
    # 바닥 가운데에서 ±30 mm 안에 2 mm 간격으로 점을 찍는다.
    floor_points_m = np.array([(x, y, 0) for x, y in product(range(-30, 31, 2), repeat=2)]) / 1000
    for index in range(4):
        reset_to_standby(model, data)
        geom = "target_cell_floor"
        if index:
            # 진단용 데이터에서만 기존 병 한 개를 원래 빈 칸으로 옮긴다.
            joint = model.body(f"bottle_placed_{index}").jntadr[0]
            start = model.jnt_qposadr[joint]
            data.qpos[start:start + 2] = data.site("target_cell_center").xpos[:2]
            mujoco.mj_forward(model, data)
            geom = f"cell_floor_{index}"
        score = visible_sample_fraction(model, data, "packing_view", geom, floor_points_m)
        print(f"PASS: {geom} center visible, visible samples {score:.1%}")


def check_visibility(model: mujoco.MjModel) -> None:
    """대기 자세에서 카메라가 병뚜껑과 빈 칸의 바닥을 볼 수 있는지 검사한다.

    Args:
        model: 카메라 세 대가 있는 v0 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.

    Raises:
        RuntimeError: 뚜껑이나 바닥이 화면 밖에 있거나 가운데가 가려진 경우.
    """
    data = mujoco.MjData(model)
    reset_to_standby(model, data)
    check_cap_visibility(model, data)
    check_cell_visibility(model, data)


def check_wrist_mount(model: mujoco.MjModel, data: mujoco.MjData, phase: str) -> None:
    """팔이 움직여도 손목 카메라가 그리퍼의 같은 자리에 붙어 있는지 검사한다.

    Args:
        model: 손목 카메라가 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 확인할 자세의 상태. 예: 경로 검사기가 콜백에 넘겨주는 `data`.
        phase: 지금 작업 단계의 이름. 실패했을 때 알려 준다. 예: `"lift"`.

    Raises:
        RuntimeError: 카메라의 위치나 방향이 그리퍼에 붙인 자리와 다른 경우.
    """
    hand = data.body("gripper_base")
    hand_rotation = hand.xmat.reshape(3, 3)
    camera = data.camera("wrist_view")
    mount = model.camera("wrist_view")
    mount_rotation = np.empty(9)
    mujoco.mju_quat2Mat(mount_rotation, mount.quat)
    expected_rotation = hand_rotation @ mount_rotation.reshape(3, 3)
    require(np.allclose(camera.xpos, hand.xpos + hand_rotation @ mount.pos)
            and np.allclose(camera.xmat.reshape(3, 3), expected_rotation, atol=1e-7),
            f"{phase}: wrist camera moved relative to mount")


def collect_path_poses() -> dict[str, np.ndarray]:
    """작업 경로를 따라가며 사진을 찍을 네 자세를 모은다.

    모든 자세에서 손목 카메라가 그리퍼에 붙어 있는지도 함께 검사한다.

    Returns:
        자세 이름마다 모든 관절의 위치를 담은 배열.
        예: `"standby"`, `"approach"`, `"grasp"`, `"descent"` 네 가지가 들어 있다.

    Raises:
        PathCheckError: 작업 경로가 도달·접촉 검사를 통과하지 못한 경우.
        RuntimeError: 손목 카메라가 그리퍼에 붙인 자리에서 벗어난 경우.
    """
    # check_v0_layout이 이 파일을 불러오므로 서로 물리지 않게 여기에서 불러온다.
    from check_v0_layout import check_pick_and_place_path

    poses: dict[str, np.ndarray] = {}
    checked = 0
    pose_names = {"standby": "standby", "pickup approach": "approach",
                  "close": "grasp", "placement descent": "descent"}

    def collect(
        phase: str, model: mujoco.MjModel, data: mujoco.MjData, _joint_ids: list[int],
    ) -> None:
        """검사를 통과한 자세를 세고, 사진을 찍을 단계이면 관절 위치를 저장한다.

        같은 단계의 자세가 이어지면 덮어써서 마지막 자세만 남긴다.

        Args:
            phase: 지금 작업 단계의 이름. 예: `"close"`는 그리퍼를 닫는 단계다.
            model: 검사 중인 장면의 MuJoCo 모델. 예: 경로 검사기가 넘겨주는 `model`.
            data: 검사를 통과한 자세의 상태. 예: 경로 검사기가 넘겨주는 `data`.
            _joint_ids: 팔 관절의 번호. 여기에서는 쓰지 않는다. 예: `[0, 1, 2, 3, 4, 5]`.

        Raises:
            RuntimeError: 손목 카메라가 그리퍼에 붙인 자리에서 벗어난 경우.
        """
        nonlocal checked
        checked += 1
        if phase in pose_names:
            poses[pose_names[phase]] = data.qpos.copy()
        check_wrist_mount(model, data, phase)

    check_pick_and_place_path(SCENE, collect)
    print(f"PASS: wrist camera tracked gripper_base at {checked} poses")
    return poses


def check_wrist_distance(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """병을 잡았을 때 손목 카메라가 병뚜껑과 병목에서 알맞게 떨어졌는지 검사한다.

    Args:
        model: 손목 카메라와 병이 있는 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 병을 잡은 자세의 상태. 예: `collect_path_poses()["grasp"]`를 적용한 `data`.

    Raises:
        RuntimeError: 거리가 100~150 mm를 벗어난 경우.
    """
    for part in ("cap", "neck"):
        target = data.geom(f"bottle_{part}").xpos.copy()
        if part == "cap":
            target[2] += model.geom("bottle_cap").size[1]
        distance_m = np.linalg.norm(data.camera("wrist_view").xpos - target)
        min_distance_m, max_distance_m = WRIST_DISTANCE_RANGE_M
        require(min_distance_m <= distance_m <= max_distance_m, f"Wrist distance out of range: {part}")
        print(f"PASS: wrist to {part} at grasp {distance_m * 1000:.1f} mm")


def save_wrist_mount_view(renderer: mujoco.Renderer, data: mujoco.MjData, path: Path) -> None:
    """손목 카메라가 달린 모습을 가까이에서 찍어 저장한다.

    Args:
        renderer: 그림을 그릴 렌더러. 예: `mujoco.Renderer(model, width=1920, height=1080)`.
        data: 화면에 그릴 자세의 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        path: 저장할 PNG 파일의 경로. 예: `Path("/tmp/views/scene-v0-wrist-mount.png")`.

    Raises:
        OSError: 파일을 저장할 수 없는 경우.
    """
    camera = mujoco.MjvCamera()
    camera.lookat[:] = data.body("gripper_base").xpos + [.012, 0, .043]
    camera.distance, camera.azimuth, camera.elevation = .32, 115, 12
    renderer.update_scene(data, camera=camera, scene_option=work_options())
    save_png(path, renderer.render())


def capture_views(directory: Path) -> None:
    """작업 중 네 자세에서 각 카메라가 보는 모습을 PNG 파일로 저장한다.

    Args:
        directory: 사진을 저장할 폴더. 없으면 새로 만든다. 예: `Path("/tmp/views")`에는
            `scene-v0-pickup-view.png`를 비롯해 사진 10장이 생긴다.

    Raises:
        PathCheckError: 작업 경로가 도달·접촉 검사를 통과하지 못한 경우.
        RuntimeError: 카메라의 설치, 시야, 병과의 거리 중 하나가 기준을 벗어난 경우.
    """
    directory.mkdir(parents=True, exist_ok=True)
    poses = collect_path_poses()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    check_visibility(model)

    # 자세마다 병이나 빈 칸이 잘 보이는 카메라만 골라 찍는다.
    views = {"standby": ("pickup", "packing", "wrist"), "approach": ("pickup", "wrist"),
             "grasp": ("pickup", "wrist"), "descent": ("packing", "wrist")}
    with mujoco.Renderer(model, width=1920, height=1080) as renderer:
        for pose, names in views.items():
            data.qpos[:] = poses[pose]
            mujoco.mj_forward(model, data)
            if pose == "grasp":
                check_wrist_distance(model, data)
            for name in names:
                renderer.update_scene(data, camera=f"{name}_view", scene_option=work_options())
                suffix = "view" if pose == "standby" else pose
                save_png(directory / f"scene-v0-{name}-{suffix}.png", renderer.render())
            if pose == "standby":
                save_wrist_mount_view(renderer, data, directory / "scene-v0-wrist-mount.png")


def save_screenshot(
    model: mujoco.MjModel, data: mujoco.MjData, path: Path, *, top_down: bool, overview: bool,
) -> None:
    """장면을 정해진 방향에서 찍어 가로 1000, 세로 750 픽셀의 PNG로 저장한다.

    Args:
        model: 그릴 장면의 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 화면에 그릴 상태. 예: `check_scene(model)`의 반환값.
        path: 저장할 PNG 파일의 경로. 예: `Path("/tmp/scene.png")`.
        top_down: `True`이면 바로 위에서 내려다본다. 예: `False`이면 비스듬히 본다.
        overview: `True`이면 작업대와 사람 모형까지 모두 보이게 찍는다. 이때 `top_down`은
            쓰지 않는다. 예: `False`이면 작업하는 곳만 가까이 찍는다.

    Raises:
        OSError: 파일을 저장할 수 없는 경우.
    """
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    if not overview:
        camera.lookat[:] = [0.102, 0.075, 0.144]
        camera.distance = 0.69
        camera.azimuth = 90 if top_down else 126
        camera.elevation = -90 if top_down else -49
        camera.orthographic = top_down
    with mujoco.Renderer(model, width=1000, height=750) as renderer:
        debug = mujoco.MjvOption()
        debug.geomgroup[5] = 1
        renderer.update_scene(data, camera=camera, scene_option=debug)
        rgb = renderer.render()

    save_png(path, rgb)


def png_chunk(tag: bytes, payload: bytes) -> bytes:
    """PNG 파일을 이루는 조각(청크) 하나를 만든다.

    PNG 조각은 내용의 길이, 종류, 내용, 오류를 찾기 위한 검사값(CRC)의 순서로 적는다.

    Args:
        tag: 조각의 종류를 나타내는 네 글자. 예: `b"IHDR"`은 그림의 크기를 담는 조각이다.
        payload: 조각에 담을 내용. 예: 마지막 조각 `IEND`는 내용이 없어 `b""`다.

    Returns:
        파일에 그대로 쓸 수 있는 바이트.
        예: `png_chunk(b"IEND", b"")`는 길이 0으로 시작하는 12바이트다.
    """
    return pack(">I", len(payload)) + tag + payload + pack(">I", crc32(tag + payload))


def save_png(path: Path, rgb: np.ndarray) -> None:
    """픽셀 색을 담은 배열을 PNG 그림 파일로 저장한다.

    Args:
        path: 저장할 파일의 경로. 예: `Path("/tmp/scene.png")`.
        rgb: `(세로, 가로, 3)` 모양의 배열. 픽셀마다 빨강, 초록, 파랑을 0~255로 담는다.
            예: 빨간 픽셀은 `[255, 0, 0]`이다.

    Raises:
        OSError: 파일을 저장할 수 없는 경우.
    """
    height, width, _ = rgb.shape
    # PNG에서 각 행의 첫 바이트 0은 필터를 적용하지 않았음을 뜻한다.
    rows = b"".join(b"\x00" + row.tobytes() for row in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", compress(rows)) + png_chunk(b"IEND", b"")
    )
    print(f"Saved screenshot: {path}")


def parse_arguments() -> Namespace:
    """명령행에 적은 옵션을 읽고, 로봇 파일이 준비되어 있는지 확인한다.

    Returns:
        읽은 옵션. 예: `--screenshot /tmp/scene.png --top-down`을 붙이면
        `args.screenshot`은 `Path("/tmp/scene.png")`, `args.top_down`은 `True`다.

    Raises:
        SystemExit: 옵션이 잘못됐거나 로봇 파일을 아직 만들지 않은 경우.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path, help="write a PNG of the settled scene")
    parser.add_argument("--camera-views", type=Path, metavar="DIR",
                        help="save unmarked RGB images and a wrist close-up at path poses")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--top-down", action="store_true", help="render the screenshot from directly above")
    view.add_argument("--overview", action="store_true", help="include the entire workbench and observer")
    parser.add_argument("--viewer", action="store_true", help="open the scene with a translucent workspace sphere")
    args = parser.parse_args()
    if not (SCENE.parent / "_mycobot" / "robot.xml").is_file():
        parser.error("Missing robot assets. Run scripts/prepare_v0_robot.py as described in docs/scene.md.")
    return args


def print_goals(data: mujoco.MjData, goal_bounds: dict[str, np.ndarray]) -> None:
    """병목, 빈 칸, 로봇 목표의 위치와 목표가 놓일 수 있는 범위를 출력한다.

    Args:
        data: 목표 표시가 있는 장면의 대기 상태. 예: `reset_to_standby(model, data)`를 마친 `data`.
        goal_bounds: 목표 이름마다 `[[x 최솟값, y 최솟값], [x 최댓값, y 최댓값]]`(m)을 담은
            딕셔너리. 예: `build_scene_with_goals(SCENE)`가 돌려준 두 번째 값.
    """
    print("Marker world coordinates at standby [m] (x, y, z)")
    marker_names = [f"{name}_neck_center" for name in SUPPORTS] + ["target_cell_center", *GOAL_NAMES]
    for name in marker_names:
        x, y, z = data.site(name).xpos
        print(f"  {name}: ({x:.8f}, {y:.8f}, {z:.8f})")

    print("Goal placement ranges [m] (fixed Z)")
    for name, ((x_min, y_min), (x_max, y_max)) in goal_bounds.items():
        z = data.site(name).xpos[2]
        print(f"  {name}: X {x_min:.8f} ~ {x_max:.8f}, Y {y_min:.8f} ~ {y_max:.8f}, Z {z:.8f}")


def open_viewer(spec: mujoco.MjSpec) -> None:
    """로봇이 닿는 범위를 반투명한 공으로 더해 장면을 창에서 보여 준다.

    Args:
        spec: 보여 줄 장면의 설계도. 공 표시가 추가된다.
            예: `build_scene_with_goals(SCENE)`가 돌려준 첫 번째 값.
    """
    from mujoco import viewer

    # site는 시각화 마커이며 접촉 계산에는 참여하지 않는다.
    spec.body("g_base").add_site(
        name="workspace_sphere",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=(0, 0, 0),
        size=(WORKSPACE_RADIUS_M, 0, 0),
        rgba=(0.15, 0.80, 1.0, 0.12),
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_to_standby(model, data)
    print("Opening MuJoCo viewer at the standby keyframe.", flush=True)
    viewer.launch(model, data)


def main() -> None:
    """v0 장면을 검사하고, 옵션에 따라 사진을 저장하거나 창으로 보여 준다.

    사진에는 1초가 지난 뒤의 상태를, 창에는 처음 대기 상태를 보여 준다.

    Raises:
        SystemExit: 옵션이 잘못됐거나 로봇 파일을 아직 만들지 않은 경우.
        RuntimeError: 장면이 검사 기준을 통과하지 못한 경우.
    """
    args = parse_arguments()
    logger.info("event=scene_check scene=%s", SCENE)
    spec, goal_bounds = build_scene_with_goals(SCENE)
    model = spec.compile()
    logger.debug("event=scene_compiled timestep_s=%s cameras=%d", model.opt.timestep, model.ncam)
    data = check_scene(model)
    if args.camera_views:
        capture_views(args.camera_views)
    if args.screenshot:
        save_screenshot(model, data, args.screenshot, top_down=args.top_down, overview=args.overview)

    reset_to_standby(model, data)
    print_goals(data, goal_bounds)
    if args.viewer:
        open_viewer(spec)


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
