"""v0 장면에서 픽 앤 플레이스 경로의 표본 자세마다 접촉을 검사한다."""

from math import atan2, cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from check_neck_grasp import BOTTLE, CLOSED, DRIVE, OPEN, START, Trial, vector
from check_v0_scene import SCENE, SUPPORTS

HAND_OFFSET = np.array([-0.00062, 0.054, -0.1385])  # 그리퍼 원점에서 병 바닥까지의 로컬 오프셋
PICKUP_YAW = -pi / 2
LIFT_HEIGHT = 0.060
APPROACH_HEIGHT = 0.045


def yaw_matrix(angle: float) -> np.ndarray:
    """라디안 단위의 각도로 z축을 회전하는 3×3 회전 행렬을 반환한다."""
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def check_layout(xml: Path) -> None:
    """장면 XML을 불러와 경로의 도달 여부와 허용 접촉 조건을 검사한다.

    표본 자세를 구할 수 없거나 관절 한계 위반 또는 금지 접촉이 발견되면
    RuntimeError를 발생시킨다.
    """
    # 대기 자세를 기준으로 병과 배치 지점 사이의 수평 회전각을 구한다.
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    pickup = data.body(BOTTLE).xpos.copy()
    placement = data.site("target_cell_center").xpos.copy()
    cross = pickup[0] * placement[1] - pickup[1] * placement[0]
    turn = atan2(cross, np.dot(pickup[:2], placement[:2]))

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
    # 접근 높이와 들어 올리는 높이를 적용하고 이송이 끝나는 공중 위치를 구한다.
    standby = pickup + np.array([0, 0, APPROACH_HEIGHT])
    raised = pickup + np.array([0, 0, LIFT_HEIGHT])
    place_yaw = PICKUP_YAW + turn
    raised_place = yaw_matrix(turn) @ raised

    def solve(bottom: np.ndarray, yaw: float) -> None:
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
        raise RuntimeError(f"No arm pose found for {bottom} at yaw {yaw:.4f}")

    def verify(phase, tool_bottom, yaw, grip, bottle_bottom) -> None:
        """단일 표본에서 관절 범위와 접촉을 검사하고 위반 시 공정 단계명을 보고한다.

        tool_bottom은 그리퍼 목표 자세를 계산하는 기준점이고, bottle_bottom은
        실제로 장면에 놓을 병의 바닥 위치다. yaw와 grip은 라디안 단위다.
        """
        # 팔과 그리퍼를 목표 자세로 맞춘 뒤 지정된 병 위치에서 접촉을 계산한다.
        solve(tool_bottom, yaw)
        for name, (multiplier, offset) in coupled.items():
            angle = grip * multiplier + offset
            joint = model.joint(name)
            if not joint.range[0] - 1e-9 <= angle <= joint.range[1] + 1e-9:
                raise RuntimeError(f"{phase}: {name} exceeds its URDF joint limits")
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
                raise RuntimeError(f"{phase}: {part} touched {link} at {bottle_bottom}")
            if model.geom_contype[b] == 1:
                a, b = b, a
            raise RuntimeError(
                f"{phase}: {model.body(model.geom_bodyid[a]).name} touched "
                f"{model.geom(b).name} at {tool_bottom}"
            )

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
    verify("standby", standby, PICKUP_YAW, OPEN, pickup)
    print_pose("Standby")
    linear("pickup approach", standby, pickup, PICKUP_YAW, OPEN, False, pickup)
    print_pose("Pickup")
    for grip in np.linspace(OPEN, CLOSED, 66):
        verify("close", pickup, PICKUP_YAW, grip, pickup)
    print("PASS close: 66 poses")
    linear("lift", pickup, raised, PICKUP_YAW, CLOSED, True, None)

    # 병을 들어 올린 높이에서 위치와 요 각도를 함께 회전시켜 이송 구간을 검사한다.
    for theta in np.linspace(0, turn, 321):
        point = yaw_matrix(theta) @ raised
        verify("transfer", point, PICKUP_YAW + theta, CLOSED, point)
    print("PASS transfer: 321 poses")
    # 배치 위치까지 내리고, 병을 내려놓은 상태에서 그리퍼를 열어 후퇴한다.
    linear("placement descent", raised_place, placement, place_yaw, CLOSED, True, None)
    print_pose("Placement")
    for grip in np.linspace(CLOSED, OPEN, 66):
        verify("open", placement, place_yaw, grip, placement)
    print("PASS open: 66 poses")
    linear("placement retreat", placement, raised_place, place_yaw, OPEN, False, placement)


if __name__ == "__main__":
    check_layout(SCENE)
