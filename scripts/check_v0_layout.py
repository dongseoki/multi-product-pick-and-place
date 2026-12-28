"""v0 장면에서 픽 앤 플레이스 경로의 표본 자세마다 접촉을 검사한다."""

import logging
from argparse import ArgumentParser
from collections.abc import Callable
from itertools import product
from math import pi
from pathlib import Path

import mujoco
import numpy as np

from check_neck_grasp import BOTTLE, CLOSED, DRIVE, OPEN, START, Trial, format_vector
from check_v0_scene import (
    HAND_OFFSET,
    SCENE,
    SUPPORTS,
    bottle_bottom_waypoints,
    pickup_and_placement_xy_bounds,
    yaw_matrix,
)

logger = logging.getLogger(__name__)
PICKUP_YAW = -pi / 2


class PathCheckError(RuntimeError):
    """A sampled pose did not meet the geometric path criteria."""


def standby_data(model: mujoco.MjModel) -> mujoco.MjData:
    """대기 키프레임의 위치와 속도로 경로 검사 상태를 초기화한다.

    Args:
        model: `standby` 키프레임이 있는 MuJoCo 모델.

    Returns:
        키프레임을 복원하고 `mj_forward`까지 적용한 새 MjData. 예를 들어
        `data.time`과 `data.qpos`는 대기 키프레임 값이며, 바디 자세와 접촉
        정보는 그 상태에서 계산되어 있다.

    Raises:
        KeyError: 모델에 `standby` 키프레임이 없는 경우 MuJoCo 키 조회에서 발생한다.

    함수 상세 설명:
        경로 검사에서 매 표본마다 상태를 덮어쓰므로 호출할 때마다 새 MjData를
        만든다. `mj_forward`는 시간을 진행하지 않고 키프레임의 상태에서 파생
        정보를 계산한다.
    """
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    return data


def shifted_layout(
    xml: Path, data: mujoco.MjData, pickup_xy: np.ndarray, placement_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """투입점과 배치점을 옮긴 검사 장면의 모델과 대기 상태를 만든다.

    Args:
        xml: 원본 MuJoCo 장면 XML 경로.
        data: 원본 모델의 대기 상태. 병과 배치 셀의 현재 위치, 상자 회전을
            읽는 데 사용하며 이 객체 자체는 수정하지 않는다.
        pickup_xy: 병 중심을 옮길 월드 XY 좌표(m), 모양은 `(2,)`다. 예를 들어
            `[0.4, 0.1]`은 월드 좌표 x=0.4 m, y=0.1 m를 뜻한다.
        placement_xy: `target_cell_center`를 옮길 월드 XY 좌표(m), 모양은
            `(2,)`다.

    Returns:
        수정한 MjSpec에서 컴파일한 `(model, data)` 쌍. `data`는 새 모델의
        `standby` 상태이며, 투입 병과 `SUPPORTS`에 포함된 병의 위치를 함께
        옮긴 뒤 전방 계산을 마친 상태다.

    함수 상세 설명:
        `pickup_xy`는 원래 병 위치와의 차이만큼 병 쪽 지지 물체를 이동시킨다.
        배치점 이동은 packing_box의 평면 이동으로 적용하고, 컨베이어 벨트에는
        상자 회전의 역변환을 적용해 월드에서 벨트 위치가 유지되게 한다.
        따라서 두 XY 인자는 월드 좌표이고, XML 안의 로컬 좌표에 직접 더하는
        값이 아니다.
    """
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


def check_pick_and_place_path(
    xml: Path,
    on_pose: Callable[[str, mujoco.MjModel, mujoco.MjData, list[int]], None] | None = None,
    *,
    candidate: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """장면 XML을 불러와 경로의 도달 여부와 허용 접촉 조건을 검사한다.

    Args:
        xml: 검사할 MuJoCo 장면 XML 경로.
        on_pose: 선택 콜백. 각 표본 검사가 통과한 직후
            `on_pose(phase, model, data, joint_ids)`로 호출한다. `phase`는 공정
            구간 이름, `model`과 `data`는 해당 자세, `joint_ids`는 팔 관절
            ID 목록이다. 생략하면 표본 상태를 외부로 전달하지 않는다.
        candidate: 선택한 `(pickup_xy, placement_xy)` 월드 좌표(m) 쌍. 각 배열은
            모양 `(2,)`다. 예를 들어
            `(np.array([0.4, 0.1]), np.array([0.5, 0.2]))`는 투입 위치와
            `target_cell_center` 위치를 각각 지정한 XY로 옮긴다. 이 숫자는
            호출 형식 예시이며 장면 경계 안에 있는지는 별도로 확인해야 한다.
            생략하면 XML의 기본 배치를 사용한다.

    Raises:
        PathCheckError: 역기구학으로 표본 자세를 찾지 못하거나, 그리퍼 관절
            한계를 벗어나거나, 표본에서 허용되지 않은 접촉이 발견된 경우.
        RuntimeError: 모델의 팔 구동 관절 수 또는 그리퍼 연동 관절 구성이
            이 검사기가 기대하는 v0 구성과 다른 경우.

    함수 상세 설명:
        기본 배치에서는 병 바닥 웨이포인트를 따라 대기, 접근, 들어 올리기,
        회전 이송, 하강, 그리퍼 열기, 후퇴 순서로 검사한다. `candidate`가
        있으면 `shifted_layout`으로 장면을 다시 만들고, 배치 높이 웨이포인트는
        이동한 배치점에 맞춘다.

        직선 구간은 양 끝을 포함해 최대 1 mm 간격으로 표본화한다. 이 간격은
        이산 표본 검사 간격이며, 표본 사이 모든 연속 자세의 무충돌을 증명하지는
        않는다. 접촉·도달 조건 하나라도 실패하면 해당 공정 구간을 포함한
        `PathCheckError`가 발생한다.
    """
    # 대기 자세를 기준으로 병과 배치 지점 사이의 수평 회전각을 구한다.
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = standby_data(model)
    if candidate is not None:
        model, data = shifted_layout(xml, data, *candidate)
    pickup = data.body(BOTTLE).xpos.copy()
    placement = data.site("target_cell_center").xpos.copy()
    logger.debug("event=layout_targets pickup_m=%s placement_m=%s", pickup, placement)
    standby, raised, raised_place, turn = bottle_bottom_waypoints(pickup, placement)
    if candidate is not None:
        raised_place[:2] = placement[:2]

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
    place_yaw = PICKUP_YAW + turn

    def solve_arm_ik(phase: str, bottom: np.ndarray, yaw: float) -> None:
        """병 바닥 목표와 요 각도에 맞는 팔 관절값을 반복 계산한다.

        Args:
            phase: 실패 메시지에 넣을 공정 구간 이름.
            bottom: 병 바닥의 목표 월드 위치(m), 모양 `(3,)`.
            yaw: 목표 그리퍼의 월드 z축 회전각(rad). 예를 들어 `-pi/2`는
                음의 90도 회전이다.

        Raises:
            PathCheckError: 최대 100회 반복 안에 위치와 회전 잔차가 모두
                `5e-6` 미만이 되지 않은 경우.

        함수 상세 설명:
            `HAND_OFFSET`을 회전시켜 병 바닥 목표에서 그리퍼 기준 위치를
            계산한다. 현재 관절값으로 위치·자세 잔차와 자코비안을 구하고,
            감쇠 최소제곱 보정량을 최대 관절당 0.15 rad로 제한해 적용한다.
            계산된 `q`는 각 팔 관절의 `low`와 `high` 범위 안으로 잘린다.
        """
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

    def check_pose(phase, tool_bottom, yaw, grip, bottle_bottom) -> None:
        """단일 표본에서 관절 범위와 접촉을 검사하고 위반 시 공정 단계명을 보고한다.

        Args:
            phase: 실패 메시지와 콜백에 전달할 공정 구간 이름.
            tool_bottom: IK가 맞출 병 바닥 기준점의 월드 위치(m), 모양 `(3,)`.
            yaw: 그리퍼 목표 요 각도(rad).
            grip: 연동 그리퍼의 구동 각도(rad). 예를 들어 `OPEN`과 `CLOSED`는
                각각 이 파일에서 가져온 열린 상태와 닫힌 상태 목표다.
            bottle_bottom: 해당 표본에서 병을 놓을 월드 위치(m), 모양 `(3,)`.

        Raises:
            PathCheckError: 팔 자세를 풀 수 없거나 연동 관절이 한계를 벗어나거나
                병 또는 로봇이 허용되지 않은 물체와 접촉한 경우.

        함수 상세 설명:
            `tool_bottom`은 IK 목표를 정하고 `bottle_bottom`은 실제 접촉 계산을
            위해 병 자유 관절의 위치를 설정한다. 병이 지지대나 배치 바닥에
            놓이는 접촉과 `SUPPORTS`에 등록된 기본 지지 접촉은 허용 대상으로
            건너뛴다. 병목 파지 접촉은 `Trial`의 정책으로 기록해 판정한다.
            모든 접촉 검사가 끝난 표본에 한해서만 `on_pose` 콜백을 실행한다.
        """
        # 팔과 그리퍼를 목표 자세로 맞춘 뒤 지정된 병 위치에서 접촉을 계산한다.
        solve_arm_ik(phase, tool_bottom, yaw)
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

    def check_linear_segment(phase, start, end, yaw, grip, carry, parked_bottle) -> None:
        """직선 구간의 양 끝과 내부를 최대 1 mm 간격으로 표본 검사한다.

        Args:
            phase: 각 표본의 검사와 진행 출력에 사용할 공정 구간 이름.
            start: 시작점 월드 위치(m), 모양 `(3,)`.
            end: 끝점 월드 위치(m), 모양 `(3,)`.
            yaw: 구간 전체에서 유지할 요 각도(rad).
            grip: 구간 전체에서 유지할 그리퍼 구동 각도(rad).
            carry: 참이면 병 바닥도 각 표본의 `point`로 옮긴다. 거짓이면 병을
                `parked_bottle` 위치에 둔다.
            parked_bottle: `carry`가 거짓일 때 쓸 병 바닥 월드 위치(m), 모양 `(3,)`.

        함수 상세 설명:
            구간 길이를 0.001 m로 나눈 올림값을 간격 수로 삼고 최소 한 간격을
            사용한다. 예를 들어 길이가 2.4 mm면 3개 간격, 양 끝 포함 4개
            자세를 검사한다. 각 표본은 `check_pose`로 전달된다.
        """
        intervals = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.001)))
        for frac in np.linspace(0, 1, intervals + 1):
            point = start + frac * (end - start)
            check_pose(phase, point, yaw, grip, point if carry else parked_bottle)
        print(f"PASS {phase}: {intervals + 1} poses")

    def print_pose(name) -> None:
        """현재 팔 관절 목표값을 이름과 함께 라디안으로 출력한다.

        Args:
            name: 출력 줄에 붙일 공정 위치 이름. 예를 들어 호출부의
                `print_pose("Standby")`는 대기 표본 뒤에 `Standby q [rad]:`를
                출력한다.

        함수 상세 설명:
            `q`의 각 값은 팔 관절 순서의 라디안 값이다. `format_vector`가
            각 값을 소수점 아래 8자리까지 반올림해 한 줄로 표시한다.
        """
        print(f"{name} q [rad]: {format_vector(round(float(value), 8) for value in q)}")

    # 병에 접근하고 그리퍼를 닫은 뒤 병을 수직으로 들어 올리는 구간을 검사한다.
    check_pose("standby", standby, PICKUP_YAW, OPEN, pickup)
    print_pose("Standby")
    check_linear_segment("pickup approach", standby, pickup, PICKUP_YAW, OPEN, False, pickup)
    print_pose("Pickup")
    for grip in np.linspace(OPEN, CLOSED, 66):
        check_pose("close", pickup, PICKUP_YAW, grip, pickup)
    print("PASS close: 66 poses")
    check_linear_segment("lift", pickup, raised, PICKUP_YAW, CLOSED, True, None)

    # 높이를 유지하면서 회전하고, 반경 차이가 있으면 빈 칸 위까지 반경도 보간한다.
    start_radius = np.linalg.norm(raised[:2])
    end_radius = np.linalg.norm(raised_place[:2])
    radial_change = end_radius - start_radius
    length_bound = max(start_radius, end_radius) * abs(turn) + abs(radial_change)
    intervals = max(320, int(np.ceil(length_bound / 0.001)))
    for fraction in np.linspace(0, 1, intervals + 1):
        theta = fraction * turn
        point = yaw_matrix(theta) @ raised
        point[:2] *= 1 + fraction * radial_change / start_radius
        check_pose("transfer", point, PICKUP_YAW + theta, CLOSED, point)
    print(f"PASS transfer: {intervals + 1} poses")
    # 배치 위치까지 내리고, 병을 내려놓은 상태에서 그리퍼를 열어 후퇴한다.
    check_linear_segment("placement descent", raised_place, placement, place_yaw, CLOSED, True, None)
    print_pose("Placement")
    for grip in np.linspace(CLOSED, OPEN, 66):
        check_pose("open", placement, place_yaw, grip, placement)
    print("PASS open: 66 poses")
    check_linear_segment("placement retreat", placement, raised_place, place_yaw, OPEN, False, placement)


def check_candidate_layouts(xml: Path) -> int:
    """기본 배치와 투입·배치 꼭짓점의 모든 조합을 검사한다.

    Args:
        xml: 꼭짓점 경계를 계산하고 각 후보 경로를 검사할 장면 XML 경로.

    Returns:
        검사 실패 여부를 프로세스 종료 코드로 반환한다. 모든 경로가
        통과하면 `0`, 하나 이상 실패하면 `1`이다. 기본 배치 1개와
        투입 경계 4개 × 배치 경계 4개 조합, 총 17개 사례를 검사한다.

    함수 상세 설명:
        `pickup_and_placement_xy_bounds`의 두 XY 경계에서 각 x/y 끝값 조합을
        만든다. 각 사례는 독립적으로 `check_pick_and_place_path`에 전달되며,
        `PathCheckError`는 해당 사례의 실패로 기록하고 다음 사례를 계속한다.
        예를 들어 `0/17`이면 모든 사례가 실패했고 `17/17`이면 모두 통과했다.
    """
    model = mujoco.MjModel.from_xml_path(str(xml))
    pickup_bounds, placement_bounds = pickup_and_placement_xy_bounds(model, standby_data(model))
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
            check_pick_and_place_path(xml, candidate=candidate)
        except PathCheckError as error:
            logger.error("event=path_failed case=%s reason=%s", name, error)
            print(f"FAIL CASE {name}: {error}")
            failures += 1
        else:
            print(f"PASS CASE {name}")
    print(f"\nSUMMARY: {len(cases) - failures}/{len(cases)} paths passed, {failures} failed")
    return int(failures > 0)


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corners", action="store_true", help="검사 범위에 투입·배치 꼭짓점 16개 조합을 추가한다.")
    args = parser.parse_args()
    logger.info("event=layout_check scene=%s corners=%s", SCENE, args.corners)
    if args.corners:
        raise SystemExit(check_candidate_layouts(SCENE))
    check_pick_and_place_path(SCENE)
