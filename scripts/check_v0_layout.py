"""v0 장면에서 픽 앤 플레이스 경로의 표본 자세마다 접촉을 검사한다."""

from argparse import ArgumentParser
from collections.abc import Callable
from itertools import product
from math import pi, sin
from pathlib import Path

import mujoco
import numpy as np

from check_neck_grasp import BOTTLE, CLOSED, DRIVE, OPEN, START, Trial, vector
from check_v0_scene import HAND_OFFSET, SCENE, SUPPORTS, bottle_bottom_waypoints, placement_xy_bounds, yaw_matrix

PICKUP_YAW = -pi / 2


class PathCheckError(RuntimeError):
    """A sampled pose did not meet the geometric path criteria."""


def standby_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    return data


def shifted_layout(
    xml: Path, data: mujoco.MjData, pickup_xy: np.ndarray, placement_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Move the box and its contents together while keeping the belt fixed."""
    pickup_shift = pickup_xy - data.body(BOTTLE).xpos[:2]
    box_shift = np.r_[placement_xy - data.site("target_cell_center").xpos[:2], 0.0]
    box_rotation = data.body("packing_box").xmat.reshape(3, 3)
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.body("packing_box").pos[:] += box_shift
    spec.geom("conveyor_belt").pos[:] -= box_rotation.T @ box_shift
    model = spec.compile()
    data = standby_data(model)
    for bottle in SUPPORTS:
        shift = pickup_shift if bottle == BOTTLE else box_shift[:2]
        joint = model.body(bottle).jntadr[0]
        address = model.jnt_qposadr[joint]
        data.qpos[address:address + 2] += shift
    mujoco.mj_forward(model, data)
    return model, data


def check_layout(
    xml: Path,
    on_pose: Callable[[str, mujoco.MjModel, mujoco.MjData, list[int]], None] | None = None,
    *,
    candidate: tuple[np.ndarray, np.ndarray] | None = None,
    pickup_yaw: float = PICKUP_YAW,
    placement_yaw: float | None = None,
    inward_offset: float = 0.0,
    lift_height: float = 0.060,
) -> None:
    """장면 XML을 불러와 경로의 도달 여부와 허용 접촉 조건을 검사한다.

    표본 자세를 구할 수 없거나 관절 한계 위반 또는 금지 접촉이 발견되면
    PathCheckError를 발생시킨다. on_pose가 주어지면 검사 직후 각 표본의 상태를 전달한다.
    요 각도는 라디안이다. inward_offset은 이송 중간에서 베이스 쪽으로 당기는 거리,
    lift_height는 투입 위치부터 들어 올리는 높이이며 두 값의 단위는 m다.
    """
    # 대기 자세를 기준으로 병과 배치 지점 사이의 수평 회전각을 구한다.
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = standby_data(model)
    if candidate is not None:
        model, data = shifted_layout(xml, data, *candidate)
    check_path(model, data, on_pose, candidate is not None, pickup_yaw, placement_yaw, inward_offset, lift_height)


def check_path(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    on_pose: Callable[[str, mujoco.MjModel, mujoco.MjData, list[int]], None] | None,
    vertical_descent: bool,
    pickup_yaw: float,
    placement_yaw: float | None,
    inward_offset: float,
    lift_height: float,
) -> None:
    """검사할 배치가 반영된 초기 상태에서 경로를 검사한다."""
    pickup = data.body(BOTTLE).xpos.copy()
    placement = data.site("target_cell_center").xpos.copy()
    standby, raised, raised_place, turn = bottle_bottom_waypoints(pickup, placement)
    if vertical_descent:
        raised_place[:2] = placement[:2]
    raised[2] = raised_place[2] = pickup[2] + lift_height

    # 팔 구동 관절과 그리퍼 연동 관절을 구분해 각 관절의 위치를 계산할 준비를 한다.
    drive = model.joint(DRIVE).id
    arm = [model.joint(joint).name for joint in model.actuator_trnid[:, 0] if joint != drive]
    coupled = {DRIVE: (1.0, 0.0)}
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] == drive:
            offset, multiplier = model.eq_data[i, :2]
            coupled[model.joint(model.eq_obj1id[i]).name] = (multiplier, offset)
    if len(arm) != len(START) or len(coupled) != 6:
        raise RuntimeError("Unexpected arm or gripper drive configuration")
    # 장면의 기본 지지 접촉을 정리하고 역기구학에 쓸 관절 인덱스와 범위를 읽는다.
    resting = {frozenset(pair) for pair in SUPPORTS.values()}
    hand = model.body("gripper_base").id
    bottle_id = model.body(BOTTLE).id
    bottle_qpos = model.joint("bottle_free").qposadr[0]
    joint_ids = [model.joint(name).id for name in arm]
    qpos = model.jnt_qposadr[joint_ids]
    dofs = model.jnt_dofadr[joint_ids]
    low, high = model.jnt_range[joint_ids].T
    jp = np.zeros((3, model.nv))
    jr = np.zeros_like(jp)
    damping = 0.002 * np.eye(len(arm))
    q = np.array(START)
    place_yaw = pickup_yaw + turn if placement_yaw is None else placement_yaw

    def solve(phase: str, bottom: np.ndarray, yaw: float) -> None:
        """병 바닥의 목표점과 요 각도에서 그리퍼 목표 자세를 구하고 팔 관절값 q를 갱신한다."""
        nonlocal q
        goal_rot = yaw_matrix(yaw)
        goal_pos = bottom - goal_rot @ HAND_OFFSET
        for _ in range(100):
            data.qpos[qpos] = q
            mujoco.mj_kinematics(model, data)
            rot = data.xmat[hand].reshape(3, 3)
            residual = np.r_[goal_pos - data.xpos[hand], 0.5 * np.cross(rot.T, goal_rot.T).sum(axis=0)]
            if np.linalg.norm(residual) < 5e-6:
                return
            # 감쇠 최소제곱으로 위치·회전 오차를 줄이고 관절별 보정량과 가동 범위를 제한한다.
            mujoco.mj_comPos(model, data)
            mujoco.mj_jacBody(model, data, jp, jr, hand)
            jac = np.r_[jp[:, dofs], jr[:, dofs]]
            delta = np.linalg.lstsq(
                np.r_[jac, damping], np.r_[residual, np.zeros(len(arm))], rcond=None,
            )[0]
            q = np.clip(q + np.clip(delta, -0.15, 0.15), low, high)
        raise PathCheckError(f"{phase}: No arm pose found for {bottom} at yaw {yaw:.4f}")

    def verify(phase, tool_bottom, yaw, grip, bottle_bottom) -> None:
        """단일 표본에서 관절 범위와 접촉을 검사하고 위반 시 공정 단계명을 보고한다.

        tool_bottom은 그리퍼 목표 자세를 계산하는 기준점이고, bottle_bottom은
        실제로 장면에 놓을 병의 바닥 위치다. yaw와 grip은 라디안 단위다.
        """
        # 팔과 그리퍼를 목표 자세로 맞춘 뒤 지정된 병 위치에서 접촉을 계산한다.
        solve(phase, tool_bottom, yaw)
        for name, (multiplier, offset) in coupled.items():
            angle = grip * multiplier + offset
            joint = model.joint(name)
            if not joint.range[0] - 1e-9 <= angle <= joint.range[1] + 1e-9:
                raise PathCheckError(f"{phase}: {name} exceeds its URDF joint limits")
            data.joint(name).qpos[0] = angle
        data.qpos[bottle_qpos:bottle_qpos + 3] = bottle_bottom
        mujoco.mj_forward(model, data)
        # 기본 지지 접촉을 건너뛰고 병의 접촉은 병목 파지 기준으로 판정한다.
        trial = Trial()
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if model.geom_bodyid[b] == bottle_id:
                a, b = b, a
            part, other = model.geom(a).name, model.geom(b).name
            if frozenset((part, other)) in resting:
                continue
            if model.geom_bodyid[a] == bottle_id:
                if part == "bottle_body" and other in {"support", "target_cell_floor"}:
                    continue
                if model.geom_contype[b] == 1:
                    link = model.body(model.geom_bodyid[b]).name
                    trial.record_contact(part, link, 0)
                    if not trial.forbidden:
                        continue
                else:
                    link = other
                raise PathCheckError(f"{phase}: {part} touched {link} at {bottle_bottom}")
            if model.geom_contype[b] == 1:
                a, b = b, a
            raise PathCheckError(
                f"{phase}: {model.body(model.geom_bodyid[a]).name} touched "
                f"{model.geom(b).name} at {tool_bottom}"
            )

        if on_pose is not None:
            on_pose(phase, model, data, joint_ids)

    def linear(phase, start, end, yaw, grip, carry, parked_bottle) -> None:
        """양 끝점을 포함해 직선 구간을 최대 1 mm 간격으로 검사한다.

        carry가 참이면 병도 각 표본 위치로 옮기고, 그렇지 않으면 parked_bottle에 둔다.
        """
        intervals = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.001)))
        for frac in np.linspace(0, 1, intervals + 1):
            point = start + frac * (end - start)
            verify(phase, point, yaw, grip, point if carry else parked_bottle)
        print(f"PASS {phase}: {intervals + 1} poses")

    def print_pose(name) -> None:
        """현재 팔 관절값을 단계 이름과 함께 라디안 단위로 출력한다."""
        print(f"{name} q [rad]: {vector(round(float(value), 8) for value in q)}")

    # 병에 접근하고 그리퍼를 닫은 뒤 병을 수직으로 들어 올리는 구간을 검사한다.
    verify("standby", standby, pickup_yaw, OPEN, pickup)
    print_pose("Standby")
    linear("pickup approach", standby, pickup, pickup_yaw, OPEN, False, pickup)
    print_pose("Pickup")
    for grip in np.linspace(OPEN, CLOSED, 66):
        verify("close", pickup, pickup_yaw, grip, pickup)
    print("PASS close: 66 poses")
    linear("lift", pickup, raised, pickup_yaw, CLOSED, True, None)

    # 높이를 유지하면서 회전하고, 반경 차이가 있으면 빈 칸 위까지 반경도 보간한다.
    start_radius = np.linalg.norm(raised[:2])
    end_radius = np.linalg.norm(raised_place[:2])
    radial_change = end_radius - start_radius
    length_bound = max(start_radius, end_radius) * abs(turn) + abs(radial_change) + pi * inward_offset
    intervals = max(320, int(np.ceil(length_bound / 0.001)))
    for fraction in np.linspace(0, 1, intervals + 1):
        theta = fraction * turn
        point = yaw_matrix(theta) @ raised
        radius = start_radius + fraction * radial_change - inward_offset * sin(pi * fraction)
        point[:2] *= radius / start_radius
        yaw = pickup_yaw + fraction * (place_yaw - pickup_yaw)
        verify("transfer", point, yaw, CLOSED, point)
    print(f"PASS transfer: {intervals + 1} poses")
    # 배치 위치까지 내리고, 병을 내려놓은 상태에서 그리퍼를 열어 후퇴한다.
    linear("placement descent", raised_place, placement, place_yaw, CLOSED, True, None)
    print_pose("Placement")
    for grip in np.linspace(CLOSED, OPEN, 66):
        verify("open", placement, place_yaw, grip, placement)
    print("PASS open: 66 poses")
    linear("placement retreat", placement, raised_place, place_yaw, OPEN, False, placement)


def check_candidate_layouts(xml: Path) -> int:
    """Check the baseline and all pickup-corner/placement-corner pairs."""
    model = mujoco.MjModel.from_xml_path(str(xml))
    pickup_bounds, placement_bounds = placement_xy_bounds(model, standby_data(model))
    corners = list(product(range(2), repeat=2))
    cases = [("baseline", None)]
    for i, (px, py) in enumerate(corners, 1):
        pickup_xy = pickup_bounds[[px, py], [0, 1]]
        for j, (cx, cy) in enumerate(corners, 1):
            placement_xy = placement_bounds[[cx, cy], [0, 1]]
            name = f"P{i}-C{j} pickup XY={pickup_xy} cell XY={placement_xy}"
            cases.append((name, (pickup_xy, placement_xy)))

    failures = 0
    for name, candidate in cases:
        print(f"\nCASE {name}")
        try:
            check_layout(xml, candidate=candidate)
        except PathCheckError as error:
            print(f"FAIL CASE {name}: {error}")
            failures += 1
        else:
            print(f"PASS CASE {name}")
    print(f"\nSUMMARY: {len(cases) - failures}/{len(cases)} paths passed, {failures} failed")
    return int(failures > 0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corners", action="store_true", help="검사 범위에 투입·배치 꼭짓점 16개 조합을 추가한다.")
    if parser.parse_args().corners:
        raise SystemExit(check_candidate_layouts(SCENE))
    check_layout(SCENE)
