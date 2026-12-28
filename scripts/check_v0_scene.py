"""v0 MJCF의 점유 상태와 대기 안정성을 검사하고 선택적으로 렌더링한다."""

import logging
from argparse import ArgumentParser
from math import atan2, cos, radians, sin
from pathlib import Path
from struct import pack
from zlib import compress, crc32

import mujoco
import numpy as np

logger = logging.getLogger(__name__)
SCENE = Path(__file__).resolve().parents[1] / "scenes" / "v0.xml"
SUPPORTS = {
    "bottle_target": ("bottle_body", "support"),
    "bottle_placed_1": ("bottle_placed_1_body", "cell_floor_1"),
    "bottle_placed_2": ("bottle_placed_2_body", "cell_floor_2"),
    "bottle_placed_3": ("bottle_placed_3_body", "cell_floor_3"),
}
EXPECTED_CELLS = {(-1, -1), (-1, 1), (1, -1)}
MAX_DRIFT = 0.001
MAX_TILT_DEG = 1.0
IDLE_SECONDS = 1.0
HAND_OFFSET = np.array([-0.00062, 0.054, -0.1385])  # 그리퍼 원점에서 병 바닥까지의 로컬 오프셋
# v0 모델에서 팔을 최대로 펼쳤을 때 g_base 원점에서 양쪽 손끝의 중점까지의 거리 [m].
WORKSPACE_RADIUS = 0.518
GOAL_NAMES = ("goal_approach", "goal_grasp", "goal_lift", "goal_above_cell",
              "goal_place", "goal_retreat", "goal_return")


def yaw_matrix(angle: float) -> np.ndarray:
    """월드 Z축을 기준으로 회전하는 3×3 행렬을 만든다.

    Args:
        angle: 회전각(rad). 예를 들어 `pi / 2`는 XY 평면의 +X 방향을 +Y로
            돌리는 90도 회전이다.

    Returns:
        벡터에 왼쪽에서 곱할 회전 행렬. `yaw_matrix(pi / 2) @ [1, 0, 0]`은
        수치 오차 범위에서 `[0, 1, 0]`이다.
    """
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def bottle_bottom_waypoints(
    pickup: np.ndarray, placement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """병 바닥 기준의 접근·들기·칸 위 목표와 수평 회전량을 계산한다.

    Args:
        pickup: 병 바닥의 월드 위치(m), 최소 3개 원소.
        placement: 목표 칸 중심의 월드 위치(m), 최소 3개 원소.

    Returns:
        `(approach, lifted, above_cell, turn)`을 반환한다. 앞의 세 값은
        모양 `(3,)`의 월드 위치(m)이고 `turn`은 라디안이다. 접근점은 픽업점
        위 45 mm, 들어 올린 점은 60 mm다. 예를 들어 두 점이 같은 XY 방향에
        있으면 `turn`은 0이다.

    함수 상세 설명:
        XY 외적과 내적을 `atan2`에 넣어 -π부터 π 사이의 부호 있는 회전량을
        구한다. `above_cell`은 들어 올린 위치를 그 회전만큼 돌린 점이다.
    """
    cross = pickup[0] * placement[1] - pickup[1] * placement[0]
    turn = atan2(cross, np.dot(pickup[:2], placement[:2]))
    approach = pickup + [0, 0, 0.045]
    lifted = pickup + [0, 0, 0.060]
    above_cell = yaw_matrix(turn) @ lifted
    return approach, lifted, above_cell, turn


def box_geom_xy_half_extent(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    """상자 형상이 월드 XY축 방향으로 차지하는 반길이를 구한다.

    Args:
        model: 형상 종류와 크기를 가진 MuJoCo 모델.
        data: 형상의 현재 월드 회전 행렬이 계산된 시뮬레이션 데이터.
        geom_id: 검사할 형상의 MuJoCo ID.

    Returns:
        월드 X·Y축 방향의 반길이 `[half_x, half_y]`(m). 예를 들어 축 정렬된
        상자의 반길이가 `(0.2, 0.1, 0.05)` m이면 반환값은 `[0.2, 0.1]`이다.

    함수 상세 설명:
        회전 행렬의 각 월드 축 행에 로컬 반길이를 투영하고 절댓값을 합한다.
        따라서 XY 회전이 있는 상자도 월드 축에 대한 점유 경계를 계산한다.
    """
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    return np.abs(rotation[:2]) @ model.geom_size[geom_id]


def pickup_and_placement_xy_bounds(
    model: mujoco.MjModel, data: mujoco.MjData,
) -> tuple[np.ndarray, np.ndarray]:
    """지지대와 컨베이어 안에 들어가는 픽업점·빈 칸 중심의 XY 경계를 구한다.

    Args:
        model: v0 지지대, 벨트, 상자 형상을 포함한 MuJoCo 모델.
        data: 형상과 셀 중심의 월드 좌표·회전이 계산된 시뮬레이션 데이터.

    Returns:
        `(pickup_bounds, cell_bounds)`를 반환한다. 각각 모양 `(2, 2)`이며
        첫 행은 `[x_min, y_min]`, 둘째 행은 `[x_max, y_max]`(m)다. 픽업 범위는
        병 반지름을 뺀 지지대 내부이고, 셀 범위는 상자 벽과 겹치지 않는 벨트
        영역이다. 예를 들어 `pickup_bounds.mean(axis=0)`은 범위 중앙점이다.

    Raises:
        RuntimeError: 병이 픽업 지지대에 들어가지 않거나 상자 바닥이 벨트에
            들어가지 않아 최소 경계가 최대 경계보다 커지는 경우.
    """
    support = model.geom("support").id
    radius = model.geom("bottle_body").size[0]
    pickup_margin = box_geom_xy_half_extent(model, data, support) - radius
    pickup_bounds = data.geom_xpos[support, :2] + np.stack((-pickup_margin, pickup_margin))

    belt = model.geom("conveyor_belt").id
    belt_half = box_geom_xy_half_extent(model, data, belt)
    belt_xy = data.geom_xpos[belt, :2]
    cell_xy = data.site("target_cell_center").xpos[:2]
    # 상자의 바닥 면적을 칸 기준 상대 좌표로 표현해 상자와 칸을 옮겨도
    # 동일한 변위가 계산되도록 한다.
    walls = [i for i in range(model.ngeom) if model.geom(i).name.startswith("box_wall_")]
    wall_offsets = data.geom_xpos[walls, :2] - cell_xy
    wall_halves = np.stack([box_geom_xy_half_extent(model, data, geom_id) for geom_id in walls])
    box_min = (wall_offsets - wall_halves).min(axis=0)
    box_max = (wall_offsets + wall_halves).max(axis=0)
    cell_bounds = np.stack((belt_xy - belt_half - box_min, belt_xy + belt_half - box_max))
    require(np.all(pickup_bounds[0] <= pickup_bounds[1]) and np.all(cell_bounds[0] <= cell_bounds[1]),
            "Bottle or box footprint does not fit on its support")
    return pickup_bounds, cell_bounds


def build_scene_with_goals(path: Path) -> tuple[mujoco.MjSpec, dict[str, np.ndarray]]:
    """경로 목표 마커와 목표 XY 범위를 추가한 장면 명세를 만든다.

    Args:
        path: 로드할 MuJoCo XML 장면 경로.

    Returns:
        `(spec, goal_bounds)` 쌍. `spec`에는 `GOAL_NAMES`의 목표 site와 해당하는
        반투명 범위 표시가 추가된다. `goal_bounds[name]`은 고정 Z에서의 XY
        최소·최대 경계(m), 모양 `(2, 2)`다. `goal_return`은 한 점이라 두 행이
        같다.

    함수 상세 설명:
        대기 키프레임에서 병 목 중심과 병 바닥 웨이포인트를 구하고,
        `HAND_OFFSET`과 목 오프셋을 더해 그리퍼 접촉 중심 목표로 변환한다.
        예를 들어 `goal_grasp`는 픽업 영역의 XY 범위를 가지며 Z는 해당 site의
        목표 높이로 고정된다. 추가 site는 이 검증용 spec에만 들어간다.
    """
    spec = mujoco.MjSpec.from_file(str(path))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)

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
    goal_bounds = dict(zip(GOAL_NAMES, (
        pickup_neck_bounds, pickup_neck_bounds, pickup_neck_bounds,
        cell_neck_bounds, cell_neck_bounds, cell_neck_bounds, np.stack((home[:2], home[:2])),
    ), strict=True))

    for name, point in zip(GOAL_NAMES, points, strict=True):
        kind = mujoco.mjtGeom.mjGEOM_SPHERE
        size = (0.006, 0, 0)
        rgba = (0.05, 0.72, 1, 1)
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
        # 후퇴 목표는 칸 위 평면을 공유한다. 복귀 목표에는 점 마커가 이미 있다.
        if name not in {"goal_retreat", "goal_return"}:
            lower, upper = goal_bounds[name]
            x, y = (lower + upper) / 2
            half_x, half_y = (upper - lower) / 2
            color = (0.05, 0.72, 1, 0.28) if name in GOAL_NAMES[:3] else (0.76, 0.30, 1, 0.28)
            spec.worldbody.add_site(name=f"{name}_range", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=(x, y, point[2]), size=(half_x, half_y, 0.0004), rgba=color)
    # 검증용 모델에서만 기본 뷰어에 측정 마커를 보인다.
    for site in spec.sites:
        site.group = 0
    return spec, goal_bounds


def require(condition, message: str) -> None:
    """검사 조건이 거짓이면 지정한 메시지로 검사를 중단한다.

    Args:
        condition: 참이어야 하는 검사 조건.
        message: 조건이 거짓일 때 표시할 실패 이유.

    Raises:
        RuntimeError: 조건이 거짓인 경우.

    Example:
        `require(2 + 2 == 4, "sum mismatch")`는 정상 반환하고,
        `require(False, "layout mismatch")`는 `RuntimeError("layout mismatch")`를 낸다.
    """
    if not condition:
        raise RuntimeError(message)


def check_floor_and_angle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """작업대와 두 플랫폼의 높이, 지지 상태, 방향을 검사한다.

    작업대 상판은 바닥에서 0.880 m, 픽업 지지대와 컨베이어 상면은
    0.900 m 높이여야 한다. 두 플랫폼의 변은 로봇 베이스 축에 정렬되고,
    베이스에서 픽업 구역과 컨베이어 중심으로 향하는 수평 벡터는 직교해야 한다.

    Args:
        model: 작업대와 플랫폼의 형상 정보가 포함된 MuJoCo 모델.
        data: 현재 자세의 월드 좌표와 회전 행렬이 계산된 시뮬레이션 데이터.

    Raises:
        RuntimeError: 높이, 다리와 상판의 연결, 플랫폼의 지지 또는 방향 조건이 어긋난 경우.

    함수 상세 설명:
        높이와 연결은 1e-7 m 허용오차로 비교한다. 플랫폼 변은 로봇 베이스
        좌표계에서 검사하므로 90도 단위 회전은 통과한다. 픽업 구역과 벨트
        중심 방향의 각도는 90도에서 0.001도 미만으로 벗어나야 통과한다.
    """
    floor_z = data.geom("ground").xpos[2]
    bench = model.geom("workbench_top").id
    bench_top = data.geom_xpos[bench, 2] + model.geom_size[bench, 2]
    bench_bottom = data.geom_xpos[bench, 2] - model.geom_size[bench, 2]
    require(abs(bench_top - floor_z - 0.880) < 1e-7, "Workbench must be 0.880 m above the floor")
    for name in ("bench_leg_fl", "bench_leg_fr", "bench_leg_rl", "bench_leg_rr"):
        leg = model.geom(name).id
        z = data.geom_xpos[leg, 2]
        half_height = model.geom_size[leg, 2]
        require(abs(z - half_height - floor_z) < 1e-7 and abs(z + half_height - bench_bottom) < 1e-7,
                f"{name} must connect the floor and workbench")
    base_rotation = data.body("g_base").xmat.reshape(3, 3)
    for name in ("support", "conveyor_belt"):
        platform = model.geom(name).id
        platform_z = data.geom_xpos[platform, 2]
        half_height = model.geom_size[platform, 2]
        require(abs(platform_z - half_height - bench_top) < 1e-7, f"{name} does not sit on the workbench")
        require(abs(platform_z + half_height - floor_z - 0.900) < 1e-7, f"{name} top must be 0.900 m high")
        relative = base_rotation.T @ data.geom_xmat[platform].reshape(3, 3)
        # 베이스 좌표계에서 두 수평 변을 검사하므로 90° 단위 회전도 허용된다.
        require(np.allclose(np.max(np.abs(relative[:2, :2]), axis=0), 1, atol=1e-7, rtol=0)
                and abs(relative[2, 2] - 1) < 1e-7, f"{name} is not aligned to the robot base")

    base = data.body("g_base").xpos[:2]
    pickup = data.geom("pickup_zone").xpos[:2] - base
    belt = data.geom("conveyor_belt").xpos[:2] - base
    dot = np.dot(pickup, belt) / (np.linalg.norm(pickup) * np.linalg.norm(belt))
    angle = float(np.degrees(np.arccos(np.clip(dot, -1, 1))))
    require(abs(angle - 90) < 0.001, f"Pickup and conveyor must be 90° apart; found {angle:.4f}°")
    print(f"PASS: both platforms are 0.900 m high; base-aligned edges, center angle {angle:.3f}°")


def robot_reach_bound(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """링크 위치와 형상 경계로 로봇의 보수적 도달 반경을 계산한다.

    Args:
        model: 바디 계층, 형상 크기와 용접 바디 정보가 있는 MuJoCo 모델.
        data: 각 형상의 월드 위치가 계산된 시뮬레이션 데이터.

    Returns:
        `g_base` 원점에서 로봇 형상의 바깥 경계까지의 보수적 최대 거리(m).
        이 값은 팔 관절 각도에 독립적인 상한으로, 예를 들어 관찰자와의
        이격을 확인할 때 로봇 전체가 도달할 수 있는 구의 반지름으로 사용한다.

    함수 상세 설명:
        베이스 아래 각 바디의 로컬 위치 길이를 누적하고, 각 형상에서 해당
        용접 루트까지의 실제 거리와 `geom_rbound`를 더해 가장 큰 값을 택한다.
    """
    # 링크와 형상까지의 거리 상한을 더하면 관절 각도와 무관한 도달 반경을 구할 수 있다.
    base = model.body("g_base").id
    offsets = {base: 0.0}
    for body in range(base + 1, model.nbody):
        parent = model.body_parentid[body]
        if parent in offsets:
            offsets[body] = offsets[parent] + np.linalg.norm(model.body_pos[body])
    # 손목 플랜지와 카메라처럼 한 덩어리로 움직이는 링크는 실제 고정 거리를 쓴다.
    reach = 0.0
    for g, body in enumerate(model.geom_bodyid):
        if body not in offsets:
            continue
        root = model.body_weldid[body]
        if root == 0:
            root = base
        radius = np.linalg.norm(data.geom_xpos[g] - data.xpos[root]) + model.geom_rbound[g]
        reach = max(reach, offsets[root] + radius)
    return reach


def check_observer(model: mujoco.MjModel, data: mujoco.MjData, reach: float) -> None:
    """관찰자의 고정 상태, 충돌 설정, 크기와 로봇 이격거리를 검사한다.

    관찰자는 바닥에 서 있는 높이 1.720 m의 고정 물체다. 수평 반경
    0.350 m 안에 들어와야 하며, 이 경계와 로봇 도달 범위의 보수적
    상한 사이에 수평으로 최소 0.150 m가 확보되어야 한다.

    Args:
        model: 관찰자와 로봇의 바디 계층 및 형상 정보가 포함된 MuJoCo 모델.
        data: 현재 자세의 월드 좌표와 회전 행렬이 계산된 시뮬레이션 데이터.
        reach: 로봇 형상을 포함한 도달 반경 상한(m).

    Raises:
        RuntimeError: 관찰자의 고정 상태, 충돌 설정, 치수 또는 이격 조건이 어긋난 경우.

    함수 상세 설명:
        관찰자 형상은 충돌 타입과 친화도를 모두 0으로 요구한다. 수평 외곽은
        0.350 m 이내, 로봇 도달 구와의 남은 수평 간격은 0.150 m 이상이어야 한다.
        예를 들어 `separation == 0.150` m는 경계값으로 통과한다.
    """
    observer = model.body("observer").id
    geoms = np.flatnonzero(model.geom_bodyid == observer)
    require(model.body_parentid[observer] == 0 and model.body_jntnum[observer] == 0
            and not np.any(model.body_parentid == observer), "Observer must be a static world child")
    require(not np.any(model.geom_contype[geoms]) and not np.any(model.geom_conaffinity[geoms]),
            "Observer collision must be disabled")
    floor_z = data.geom("ground").xpos[2]
    for name in ("observer_shoe_l", "observer_shoe_r"):
        shoe = model.geom(name).id
        require(abs(data.geom_xpos[shoe, 2] - model.geom_size[shoe, 2] - floor_z) < 1e-7,
                f"{name} must sit on the floor")
    head = model.geom("observer_head").id
    require(abs(data.geom_xpos[head, 2] + model.geom_size[head, 2] - floor_z - 1.720) < 1e-7,
            "Observer must be 1.720 m tall")

    base = model.body("g_base").id

    def horizontal_bound(g: int) -> float:
        """형상 중심에서 수평 방향으로 뻗는 최대 거리의 상한을 구한다.

        Args:
            g: 검사할 MuJoCo 형상 ID.

        Returns:
            캡슐은 반경에 중심축 반길이의 수평 투영을 더한 값,
            그 외 형상은 전체를 감싸는 구의 반경(m).

        함수 상세 설명:
            입력 ID는 `model.geom`에서 얻은 형상 ID다. 캡슐의 로컬 z축이
            수평면과 나란할수록 반길이 기여가 커지고, 수직이면 반길이는
            수평 경계에 기여하지 않는다.
        """
        radius, half_length = model.geom_size[g, :2]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis_xy = data.geom_xmat[g].reshape(3, 3)[:2, 2]
            return radius + half_length * np.linalg.norm(axis_xy)
        return model.geom_rbound[g]

    observer_radius = max(np.linalg.norm(model.geom_pos[g, :2]) + horizontal_bound(g) for g in geoms)
    require(observer_radius <= 0.350, "Observer extends outside its 0.350 m horizontal envelope")
    separation = np.linalg.norm(data.xpos[observer, :2] - data.xpos[base, :2]) - reach - 0.350
    require(separation >= 0.150, f"Observer is too close to the robot envelope: {separation:.3f} m")
    print(f"PASS: 1.720 m static observer on the floor; conservative clearance {separation:.3f} m")


def check_scene(model: mujoco.MjModel) -> mujoco.MjData:
    """대기 자세에서 병 4개의 초기 배치와 1초간의 안정성을 검사한다.

    병의 무게와 위치, 빈 목표 칸을 확인한다. 시뮬레이션 중 병의 이동은
    1 mm 이하, 기울기는 1° 이하여야 하며 지정된 병과 지지면의 접촉만 허용한다.
    마지막에는 병 4개가 모두 각자의 지지면에 닿아 있어야 한다.

    Args:
        model: `standby` 키프레임과 v0 장면의 바디·형상을 포함한 MuJoCo 모델.

    Returns:
        대기 자세에서 1초간 시뮬레이션한 뒤 월드 좌표와 접촉 정보를 갱신한 데이터.

    Raises:
        RuntimeError: 장면, 배치, 안정성 또는 접촉 기준을 위반하거나 시뮬레이션에 경고가 발생한 경우.

    함수 상세 설명:
        병 중심 이동은 처음 위치에서 1 mm 이하, 기울기는 1도 이하로 검사한다.
        1초 동안 매 물리 스텝에서 금지 접촉을 검사하고, 마지막에는 네 병 각각이
        지정된 바닥에 닿아 있어야 한다. 반환 데이터는 이후 스크린샷 저장에 쓰인다.
    """
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    check_floor_and_angle(model, data)
    reach = robot_reach_bound(model, data)
    check_observer(model, data, reach)
    check_cameras(model, data, reach)

    bottles = {
        model.body(i).name for i in range(model.nbody) if model.body(i).name.startswith("bottle_")
    }
    require(bottles == set(SUPPORTS), f"Wrong bottle inventory: {sorted(bottles)}")
    ids = [model.body(name).id for name in SUPPORTS]
    masses = model.body_mass[ids]
    require(np.allclose(masses, 0.100, atol=1e-9, rtol=0), f"Wrong bottle masses: {masses}")
    target = model.body("bottle_target").id
    initial = data.xpos[ids].copy()
    for name, body_id in zip(SUPPORTS, ids, strict=True):
        qadr = model.jnt_qposadr[model.body_jntadr[body_id]]
        # 자유 관절의 qpos 7개는 위치 3개와 자세 쿼터니언 4개다.
        require(np.allclose(data.qpos[qadr:qadr + 7], model.qpos0[qadr:qadr + 7]),
                f"Standby keyframe does not match declared initial pose of {name}")

    box = model.body("packing_box").id
    rotation = data.xmat[box].reshape(3, 3)
    target_center = rotation.T @ (data.site("target_cell_center").xpos - data.xpos[box])
    require(np.allclose(target_center, (0.035, 0.035, 0.005), atol=1e-7),
            f"Target center outside expected box cell: {target_center}")

    def check_occupancy() -> None:
        """현재 병 중심의 수평 좌표로 픽업 위치와 세 칸의 점유를 검사한다.

        Raises:
            RuntimeError: 대상 병이 지지대 중심에서 벗어나거나 적재된 병이
                박스의 지정된 세 칸 중앙에 하나씩 놓여 있지 않은 경우.

        함수 상세 설명:
            픽업 병의 XY 중심은 지지대 중심에서 `MAX_DRIFT`(1 mm) 이내여야 한다.
            나머지 병은 박스 로컬 좌표로 바꿔 x/y 부호가 `EXPECTED_CELLS`와
            일치하고 각 축 절댓값이 0.035 m에서 1 mm 이내인지 확인한다.
        """
        support = model.geom("support").id
        require(np.allclose(data.xpos[target, :2], data.geom_xpos[support, :2], atol=MAX_DRIFT, rtol=0),
                "Target bottle is not on the pickup support")
        # 박스 로컬 좌표에서 x, y의 부호로 각 병이 속한 칸을 구분한다.
        placed = (data.xpos[ids[1:]] - data.xpos[box]) @ rotation
        cells = {tuple(np.sign(point[:2])) for point in placed}
        require(cells == EXPECTED_CELLS and np.allclose(np.abs(placed[:, :2]), 0.035, atol=MAX_DRIFT, rtol=0),
                f"Expected one bottle centered in each non-target cell, got {placed.tolist()}")

    permitted = {frozenset(pair) for pair in SUPPORTS.values()}

    def check_and_collect_contacts() -> set[frozenset[str]]:
        """현재 거리가 0 이하인 접촉을 모아 허용된 형상 쌍인지 검사한다.

        Returns:
            형상 이름의 순서와 상관없이 비교할 수 있는 접촉 쌍의 집합.

        Raises:
            RuntimeError: 지정된 병과 지지면의 조합 이외의 접촉이 있는 경우.

        함수 상세 설명:
            MuJoCo 접촉 중 `dist <= 0`인 쌍만 활성 접촉으로 취급한다.
            예를 들어 거리 0은 맞닿은 상태로 포함되고, 허용 집합에 없는 쌍이면
            현재 시뮬레이션 시각과 함께 실패한다.
        """
        active = {
            frozenset(model.geom(int(g)).name for g in contact.geom)
            for contact in data.contact if contact.dist <= 0
        }
        require(active <= permitted, f"Unexpected contact at {data.time:.3f} s: {active - permitted}")
        return active

    check_occupancy()
    check_and_collect_contacts()
    peak_drift = 0.0
    tilt_limit = cos(radians(MAX_TILT_DEG))
    for _ in range(round(IDLE_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)
        check_and_collect_contacts()
        drift = np.linalg.norm(data.xpos[ids] - initial, axis=1)
        peak_drift = max(peak_drift, float(np.max(drift)))
        require(peak_drift <= MAX_DRIFT, f"Bottle moved {peak_drift * 1000:.3f} mm while idle")
        # 회전 행렬의 마지막 원소는 병의 로컬 z축과 월드 z축 사이 각도의 코사인이다.
        require(np.all(data.xmat[ids, 8] >= tilt_limit), f"Bottle tilted by more than {MAX_TILT_DEG:g}°")
    mujoco.mj_forward(model, data)
    check_occupancy()
    require(check_and_collect_contacts() == permitted,
            "A bottle is not supported by its intended base at the end")
    require(abs(data.time - IDLE_SECONDS) < 1e-8 and not any(w.number for w in data.warning),
            "Simulation terminated early or issued a warning")

    print(f"PASS: {len(bottles)} bottles, total {sum(masses):.3f} kg")
    print("PASS: 3 occupied cells, 1 empty target cell (+x, +y)")
    print(f"PASS: standby held for {data.time:.3f} s; max bottle drift {peak_drift * 1000:.3f} mm")
    print("PASS: only bottle-base support contacts; all 4 bottles supported after settling")
    return data


def check_cameras(model: mujoco.MjModel, data: mujoco.MjData, reach: float) -> None:
    """세 카메라의 렌즈 장착, 시야각과 로봇·작업대 이격을 확인한다.

    Args:
        model: 카메라, 렌즈, 스탠드와 작업대 형상을 가진 MuJoCo 모델.
        data: 카메라·형상의 월드 자세가 계산된 시뮬레이션 데이터.
        reach: `robot_reach_bound`가 계산한 로봇 도달 반경 상한(m).

    Raises:
        RuntimeError: 카메라 수, 렌즈 전면과 광축, 장착 높이·각도·FOV,
            스탠드 이격 또는 셀 바닥 색 조건을 위반한 경우.

    함수 상세 설명:
        픽업·패킹 카메라는 FOV 40~60도, 각각 20도·0도 기울기 조건을 검사한다.
        손목 카메라는 그리퍼에 고정되고 로컬 기준 25도 기울어져야 한다.
        스탠드와 로봇 도달 구 사이의 계산된 여유가 0보다 커야 통과한다.
    """
    require(model.ncam == 3, "Rebuild the v0 robot include with prepare_v0_robot.py")
    for name in ("pickup", "packing", "wrist"):
        camera = data.camera(f"{name}_view")
        lens = data.geom(f"{name}_lens")
        axis = lens.xmat.reshape(3, 3)[:, 2]
        front = lens.xpos - model.geom_size[lens.id, 1] * axis
        require(np.allclose(camera.xpos, front, atol=1e-8, rtol=0)
                and np.allclose(camera.xmat.reshape(3, 3)[:, 2], axis),
                f"{name}: lens and optical axis mismatch")
        tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
        if name == "wrist":
            local_axis = data.body("gripper_base").xmat.reshape(3, 3).T @ axis
            require(np.allclose(local_axis, [0, -sin(radians(25)), cos(radians(25))]),
                    "Unexpected wrist tilt")
            require(model.cam_bodyid[camera.id] == model.body("gripper_base").id,
                    "Wrist camera must follow the rigid gripper base")
            continue
        plate = data.geom(f"{name}_plate")
        ground = data.geom("ground").xpos[2]
        surface = "support" if name == "pickup" else "conveyor_belt"
        top = data.geom(surface).xpos[2] + model.geom(surface).size[2]
        require(abs(plate.xpos[2] - model.geom_size[plate.id, 2] - ground) < 1e-8
                and abs(camera.xpos[2] - top - 0.750) < 1e-8,
                f"{name}: wrong mounting height")
        require(abs(tilt - (20 if name == "pickup" else 0)) < 1e-6
                and 40 <= model.cam_fovy[camera.id] <= 60, f"{name}: wrong angle or FOV")
        # 상부 암은 작업대 위에 있으므로 높이까지 포함해 도달 구와의 이격을 구한다.
        stand = model.body(f"{name}_stand").id
        clearance = np.inf
        for g in np.flatnonzero(model.geom_bodyid == stand):
            offset = np.abs(data.geom_xpos[g] - data.body("g_base").xpos)
            extent = model.geom_rbound[g]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g]
            clearance = min(clearance, np.linalg.norm(np.maximum(offset - extent, 0)) - reach)
        require(clearance > 0, f"{name}: stand inside robot envelope")
        print(f"PASS: {name} stand clearance >= {clearance:.3f} m")
    for i in range(1, 4):
        require(np.array_equal(model.geom(f"cell_floor_{i}").rgba, model.geom("target_cell_floor").rgba),
                "Cell floors must have identical colors")


def work_options() -> mujoco.MjvOption:
    """작업용 렌더링에서 site와 5번 geom 그룹을 숨기는 옵션을 만든다.

    Returns:
        새 MjvOption. 모든 site 그룹과 geom 그룹 5가 꺼져 있다. 렌더러에
        전달하면 검증용 마커가 RGB 영상에 표시되지 않는다.
    """
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[5] = 0
    return options


def check_visibility(model: mujoco.MjModel) -> None:
    """대기 상태에서 병뚜껑과 배치 바닥의 표본 가시성을 검사한다.

    Args:
        model: `standby` 키프레임과 pickup, wrist, packing 카메라가 있는 모델.

    Raises:
        RuntimeError: 표면 표본이 FHD 화면 밖에 있거나 중심 광선이 대상 표면에
            처음 닿지 않는 경우.

    함수 상세 설명:
        픽업·손목 시야에서는 병뚜껑 표면의 중심과 원형 표본을 검사하고,
        패킹 시야에서는 빈 칸 또는 병을 옮긴 각 칸 바닥의 표본을 검사한다.
        화면 포함 여부는 16:9 화면의 시야각으로 계산하고, 가림 여부는 각 광선의
        첫 교차 형상 ID로 판정한다. 표본 비율 출력은 검사 결과를 비교하기 위한 값이다.
    """
    from itertools import product

    data = mujoco.MjData(model)
    groups = work_options().geomgroup.copy()
    hit = np.empty(1, dtype=np.int32)

    def reset() -> None:
        """공유 진단 데이터를 대기 키프레임으로 되돌린다.

        함수 상세 설명:
            병 위치를 바꿔 한 시야를 검사한 뒤 다음 시야를 검사하기 전에
            위치와 파생 자세를 원래 대기 상태로 복원한다.
        """
        mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
        mujoco.mj_forward(model, data)

    def visible_sample_fraction(view: str, geom: str, offsets: np.ndarray) -> float:
        """표면의 오프셋 표본 중 화면 안에서 직접 보이는 비율을 구한다.

        Args:
            view: MuJoCo 카메라 이름.
            geom: 가시성을 검사할 표면 형상 이름.
            offsets: 표면 중심 기준 월드 오프셋 배열(m), 모양 `(N, 3)`.

        Returns:
            보이는 표본 수를 전체 표본 수로 나눈 값(0~1). 예를 들어 100개 중
            75개가 대상 형상에 처음 닿으면 `0.75`를 반환한다.

        Raises:
            RuntimeError: 표본 중 하나라도 FHD 화면 밖에 있거나 중앙 표본이
                다른 형상에 가려진 경우.

        함수 상세 설명:
            각 표본을 카메라 좌표로 투영해 16:9 FHD 프레임 안인지 확인한 뒤,
            카메라에서 해당 점으로 광선을 쏴 첫 교차 형상이 `geom`인지 센다.
        """
        cam = data.camera(view)
        surface = data.geom(geom)
        center = surface.xpos.copy()
        center[2] += model.geom_size[surface.id, 1 if geom == "bottle_cap" else 2]
        rays = center + offsets - cam.xpos
        local = rays @ cam.xmat.reshape(3, 3)
        half_height = -local[:, 2] * np.tan(radians(model.cam_fovy[cam.id]) / 2)
        require(np.all(np.abs(local[:, :2]) <= half_height[:, None] * [16 / 9, 1]),
                f"{view}: {geom} outside FHD frame")
        visible = []
        for ray in rays:
            direction = ray / np.linalg.norm(ray)
            # 렌즈 표면 자체와 교차하지 않도록 앞쪽 1 mm에서 시작한다.
            mujoco.mj_ray(model, data, cam.xpos + .001 * direction, direction,
                          groups, 1, -1, hit)
            visible.append(hit[0] == surface.id)
        require(visible[len(visible) // 2], f"{view}: {geom} center occluded")
        return float(np.mean(visible))

    reset()
    bounds, _ = pickup_and_placement_xy_bounds(model, data)
    cap = np.array([(x, y, 0) for x, y in product(range(-14, 15), repeat=2)
                    if x * x + y * y < 15**2]) / 1000
    positions = [bounds.mean(axis=0), *product(*bounds.T)]
    for camera in ("pickup_view", "wrist_view"):
        scores = []
        for xy in positions:
            data.joint("bottle_free").qpos[:2] = xy
            mujoco.mj_forward(model, data)
            scores.append(visible_sample_fraction(camera, "bottle_cap", cap))
        print(f"PASS: {camera} cap center and corners, visible samples {min(scores):.1%}–{max(scores):.1%}")

    floor = np.array([(x, y, 0) for x, y in product(range(-30, 31, 2), repeat=2)]) / 1000
    for index in range(4):
        reset()
        geom = "target_cell_floor"
        if index:
            # 진단용 데이터에서만 기존 병 한 개를 원래 빈 칸으로 옮긴다.
            joint = model.body(f"bottle_placed_{index}").jntadr[0]
            start = model.jnt_qposadr[joint]
            data.qpos[start:start + 2] = data.site("target_cell_center").xpos[:2]
            mujoco.mj_forward(model, data)
            geom = f"cell_floor_{index}"
        score = visible_sample_fraction("packing_view", geom, floor)
        print(f"PASS: {geom} center visible, visible samples {score:.1%}")


def capture_views(directory: Path) -> None:
    """기준 경로의 여러 자세에서 카메라 RGB 스크린샷을 저장한다.

    Args:
        directory: PNG 결과를 쓸 디렉터리. 없으면 부모 디렉터리와 함께 만든다.

    Raises:
        PathCheckError: 기준 pick-and-place 경로 표본이 도달·접촉 검사에 실패한 경우.
        RuntimeError: 손목 카메라가 장착 기준에서 움직이거나 파지 시 카메라와
            병 캡·목 사이 거리가 100~150 mm 범위를 벗어난 경우.

    함수 상세 설명:
        `check_pick_and_place_path` 콜백에서 각 구간의 마지막 관절 상태를 복사하고,
        수집한 상태를 pickup·packing·wrist 시야로 렌더링한다. 예를 들어 대기
        상태에서는 세 카메라 이미지와 손목 장착 근접 이미지를 저장한다.
        저장 파일 이름은 `scene-v0-<camera>-<pose>.png` 형식이다.
    """
    from check_v0_layout import check_pick_and_place_path

    directory.mkdir(parents=True, exist_ok=True)
    poses = {}
    checked = 0
    phases = {"standby": "standby", "pickup approach": "approach",
              "close": "grasp", "placement descent": "descent"}

    def collect(phase, model, data, _joint_ids):
        """경로 검사 표본을 세고 지정 구간 자세와 카메라 상대 자세를 기록한다.

        Args:
            phase: 경로 검사 구간 이름.
            model: 현재 경로의 MuJoCo 모델.
            data: 통과한 표본 자세의 시뮬레이션 데이터.
            _joint_ids: 경로 검사기가 전달하는 팔 관절 ID 목록(이 콜백에서는 사용하지 않음).

        Raises:
            RuntimeError: 손목 카메라의 월드 위치 또는 회전이 그리퍼 장착 변환과
                일치하지 않는 경우.

        함수 상세 설명:
            `standby`, `pickup approach`, `close`, `placement descent` 각 구간의
            마지막 표본 qpos를 저장한다. 모든 통과 표본에서 손목 카메라가
            `gripper_base`에 고정된 관계를 유지하는지 검사한다.
        """
        nonlocal checked
        checked += 1
        # 각 구간의 마지막 자세를 사용한다. 손가락은 개폐해도 카메라가 움직이지 않는다.
        if phase in phases:
            poses[phases[phase]] = data.qpos.copy()
        hand = data.body("gripper_base")
        rotation = hand.xmat.reshape(3, 3)
        camera = data.camera("wrist_view")
        local = model.camera("wrist_view")
        mount = np.empty(9)
        mujoco.mju_quat2Mat(mount, local.quat)
        require(np.allclose(camera.xpos, hand.xpos + rotation @ local.pos)
                and np.allclose(camera.xmat.reshape(3, 3), rotation @ mount.reshape(3, 3), atol=1e-7),
                f"{phase}: wrist camera moved relative to mount")

    check_pick_and_place_path(SCENE, collect)
    print(f"PASS: wrist camera tracked gripper_base at {checked} poses")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    check_visibility(model)
    views = {"standby": ("pickup", "packing", "wrist"), "approach": ("pickup", "wrist"),
             "grasp": ("pickup", "wrist"), "descent": ("packing", "wrist")}
    with mujoco.Renderer(model, width=1920, height=1080) as renderer:
        for pose, names in views.items():
            data.qpos[:] = poses[pose]
            mujoco.mj_forward(model, data)
            if pose == "grasp":
                for part in ("cap", "neck"):
                    target = data.geom(f"bottle_{part}").xpos.copy()
                    if part == "cap":
                        target[2] += model.geom("bottle_cap").size[1]
                    distance = np.linalg.norm(data.camera("wrist_view").xpos - target)
                    require(.100 <= distance <= .150, f"Wrist distance out of range: {part}")
                    print(f"PASS: wrist to {part} at grasp {distance * 1000:.1f} mm")
            for name in names:
                renderer.update_scene(data, camera=f"{name}_view", scene_option=work_options())
                suffix = "view" if pose == "standby" else pose
                save_png(directory / f"scene-v0-{name}-{suffix}.png", renderer.render())
            if pose == "standby":
                camera = mujoco.MjvCamera()
                camera.lookat[:] = data.body("gripper_base").xpos + [.012, 0, .043]
                camera.distance, camera.azimuth, camera.elevation = .32, 115, 12
                renderer.update_scene(data, camera=camera, scene_option=work_options())
                save_png(directory / "scene-v0-wrist-mount.png", renderer.render())


def save_screenshot(
    model: mujoco.MjModel, data: mujoco.MjData, path: Path, *, top_down: bool, overview: bool,
) -> None:
    """지정한 시점에서 장면을 렌더링해 1000×750 RGB PNG로 저장한다.

    Args:
        model: 렌더링할 MuJoCo 모델.
        data: 화면에 그릴 현재 시뮬레이션 상태.
        path: PNG 파일을 저장할 경로.
        top_down: 기본 사선 시점 대신 수직 하향 직교 투영을 사용할지 여부.
        overview: MuJoCo 기본 카메라로 작업대와 관찰자를 포함한 전체 장면을 볼지 여부.
            True이면 top_down 설정은 적용되지 않는다.

    함수 상세 설명:
        기본 이미지는 1000×750 픽셀이다. `top_down=True`는 위에서 보는 직교 투영,
        `overview=True`는 전체 장면 기본 카메라를 선택한다. 렌더 결과는 PNG로
        인코딩해 `path`에 기록한다.
    """
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    if not overview:
        camera.lookat[:] = [0.102, 0.075, 0.144]
        camera.distance = 0.69
        camera.azimuth = 90 if top_down else 126
        camera.elevation = -90 if top_down else -49
        camera.orthographic = top_down
    width, height = 1000, 750
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        debug = mujoco.MjvOption()
        debug.geomgroup[5] = 1
        renderer.update_scene(data, camera=camera, scene_option=debug)
        rgb = renderer.render()

    save_png(path, rgb)


def save_png(path: Path, rgb: np.ndarray) -> None:
    """uint8 RGB 배열을 PNG 파일로 인코딩해 저장한다.

    Args:
        path: 생성할 PNG 파일 경로.
        rgb: 모양 `(height, width, 3)`인 RGB 픽셀 배열. 각 채널은 8비트 값이어야
            하며, 예를 들어 빨강 픽셀은 `[255, 0, 0]`이다.

    함수 상세 설명:
        각 행 앞에 PNG의 필터 종류 0을 붙이고, IHDR·압축 IDAT·IEND 청크를
        순서대로 기록한다. 이 함수는 RGB 값 자체를 BGR로 바꾸지 않는다.

    Raises:
        OSError: 경로에 파일을 쓸 수 없는 경우.
    """
    height, width, _ = rgb.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        """데이터 길이, 유형, 본문, CRC를 순서대로 붙여 PNG 청크를 만든다.

        Args:
            tag: PNG 청크 유형을 나타내는 4바이트 코드.
            payload: 청크에 담을 데이터.

        Returns:
            PNG 파일에 바로 쓸 수 있는 청크 바이트열.

        함수 상세 설명:
            CRC는 유형 바이트와 payload를 이어 계산한다. 예를 들어 `IHDR`의
            길이 필드는 payload 길이를 big-endian 4바이트 정수로 기록한다.
        """
        return pack(">I", len(payload)) + tag + payload + pack(">I", crc32(tag + payload))

    # PNG에서 각 행의 첫 바이트 0은 필터를 적용하지 않았음을 뜻한다.
    rows = b"".join(b"\x00" + row.tobytes() for row in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", compress(rows)) + chunk(b"IEND", b"")
    )
    print(f"Saved screenshot: {path}")


def main() -> None:
    """명령행 옵션을 읽어 v0 장면을 검사하고 요청한 방식으로 표시한다.

    검사를 통과하면 스크린샷에는 1초 후 상태를 사용하고, 뷰어는
    `standby` 키프레임으로 되돌린 초기 상태에서 연다.

    Raises:
        SystemExit: 명령행 옵션이 잘못되었거나 준비된 로봇 XML 파일이 없는 경우.
        RuntimeError: 장면 검사 기준을 위반한 경우.

    함수 상세 설명:
        기본 실행은 장면 구성·안정성·카메라·가시성 검사를 수행한다.
        `--screenshot PATH`는 PNG를 저장하고, `--camera-views DIR`은 경로 자세별
        RGB를 추가 저장한다. `--top-down`과 `--overview`는 스크린샷 시점을
        선택하며 서로 함께 쓸 수 없다. `--viewer`는 검증용 작업 공간 구를 표시한다.

    Example:
        `python scripts/check_v0_scene.py --screenshot /tmp/scene.png --top-down`
        은 기본 검사를 마친 상태의 상부 스크린샷을 저장한다.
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
    logger.info("event=scene_check scene=%s", SCENE)
    spec, goal_bounds = build_scene_with_goals(SCENE)
    model = spec.compile()
    logger.debug("event=scene_compiled timestep_s=%s cameras=%d", model.opt.timestep, model.ncam)
    data = check_scene(model)
    if args.camera_views:
        capture_views(args.camera_views)
    if args.screenshot:
        save_screenshot(model, data, args.screenshot, top_down=args.top_down, overview=args.overview)

    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    print("Marker world coordinates at standby [m] (x, y, z)")
    marker_names = [f"{name}_neck_center" for name in SUPPORTS] + ["target_cell_center", *GOAL_NAMES]
    for name in marker_names:
        x, y, z = data.site(name).xpos
        print(f"  {name}: ({x:.8f}, {y:.8f}, {z:.8f})")

    print("Goal placement ranges [m] (fixed Z)")
    for name, ((x_min, y_min), (x_max, y_max)) in goal_bounds.items():
        z = data.site(name).xpos[2]
        print(f"  {name}: X {x_min:.8f} ~ {x_max:.8f}, Y {y_min:.8f} ~ {y_max:.8f}, Z {z:.8f}")

    if args.viewer:
        from mujoco import viewer

        # site는 시각화 마커이며 접촉 계산에는 참여하지 않는다.
        spec.body("g_base").add_site(
            name="workspace_sphere",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=(0, 0, 0),
            size=(WORKSPACE_RADIUS, 0, 0),
            rgba=(0.15, 0.80, 1.0, 0.12),
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
        mujoco.mj_forward(model, data)
        print("Opening MuJoCo viewer at the standby keyframe.", flush=True)
        viewer.launch(model, data)


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
