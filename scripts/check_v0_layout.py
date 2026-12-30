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

logger: logging.Logger = logging.getLogger(__name__)

PICKUP_YAW_RAD: float = -pi / 2

# 경로 표본화: 직선·이송 구간의 최대 간격과 구간별 표본 수
MAX_SAMPLE_STEP_M: float = 0.001
MIN_TRANSFER_INTERVALS: int = 320
GRIPPER_POSE_COUNT: int = 66

# 역기구학: 반복 한도, 수렴 기준(위치 m와 회전 rad를 합친 잔차의 크기), 감쇠 계수
IK_MAX_ITERATIONS: int = 100
IK_TOLERANCE: float = 5e-6
IK_DAMPING: float = 0.002
IK_MAX_JOINT_STEP_RAD: float = 0.15

# 구동 관절을 포함해 함께 움직이는 그리퍼 관절 수
GRIPPER_JOINT_COUNT: int = 6
# 그리퍼 관절 한계를 비교할 때 허용할 부동소수점 오차
JOINT_LIMIT_TOLERANCE_RAD: float = 1e-9

# 공정 구간 이름, 모델, 해당 자세의 데이터, 팔 관절 ID 목록을 받는다.
PoseCallback = Callable[[str, mujoco.MjModel, mujoco.MjData, list[int]], None]
# (투입점, 배치점) 월드 XY 좌표(m). 각 배열의 모양은 (2,)다.
LayoutCandidate = tuple[np.ndarray, np.ndarray]


class PathCheckError(RuntimeError):
    """표본 자세가 도달·관절 한계·접촉 조건 중 하나를 만족하지 못했음을 알린다."""


def standby_data(model: mujoco.MjModel) -> mujoco.MjData:
    """로봇이 작업을 시작하기 전의 대기 상태를 새로 만든다.

    Args:
        model: 로봇, 병, 상자의 모양과 연결 관계가 담긴 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.

    Returns:
        XML에 `standby`라는 이름으로 저장된 자세를 불러온 시뮬레이션 상태.
        물체들의 위치와 서로 닿은 곳까지 계산되어 있다.
        예: v0 장면이면 `data.time`은 `0.0`이고, 병은 투입 위치에 서 있다.

    Raises:
        KeyError: 모델에 `standby`라는 이름의 자세가 없는 경우.
    """
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("standby").id)
    mujoco.mj_forward(model, data)
    return data


def shifted_layout(
    xml: Path, data: mujoco.MjData, pickup_xy: np.ndarray, placement_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """병을 집을 곳과 내려놓을 곳을 옮긴 새 장면을 만든다.

    Args:
        xml: 원본 장면 파일의 경로. 파일은 바뀌지 않는다. 예: `Path("scenes/v0.xml")`.
        data: 원본 장면의 대기 상태. 옮기기 전 위치를 읽는 데만 쓴다.
            예: `standby_data(model)`의 반환값.
        pickup_xy: 집을 병을 옮길 `[x, y]` 위치(m). 장면 전체의 고정된 기준점에서 잰다.
            예: `np.array([0.184, -0.074])`는 x로 18.4 cm, y로 -7.4 cm인 곳이다.
        placement_xy: 병을 내려놓을 빈칸의 중심을 옮길 `[x, y]` 위치(m).
            예: `np.array([0.077, 0.148])`.

    Returns:
        위치를 옮긴 장면의 `(모델, 대기 상태)`.
        예: 위의 예시 값을 넣으면 병의 x, y가 `0.184`, `-0.074`인 상태가 나온다.

    Raises:
        KeyError: 장면에 필요한 병, 상자, `standby` 자세 중 하나가 없는 경우.
    """
    # 현재 위치와의 차이로 병과 상자의 이동량을 구한다.
    pickup_shift = pickup_xy - data.body(BOTTLE).xpos[:2]
    box_shift = np.r_[placement_xy - data.site("target_cell_center").xpos[:2], 0.0]

    # 상자를 옮기되, 상자에 딸린 컨베이어 벨트는 반대로 옮겨 월드 위치를 유지한다.
    box_rotation = data.body("packing_box").xmat.reshape(3, 3)
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.body("packing_box").pos[:] += box_shift
    spec.geom("conveyor_belt").pos[:] -= box_rotation.T @ box_shift
    model = spec.compile()

    # 자유 물체인 병은 상자를 따라가지 않으므로 각 병의 위치를 직접 옮긴다.
    shifted_data = standby_data(model)
    for bottle in SUPPORTS:
        shift = pickup_shift if bottle == BOTTLE else box_shift[:2]
        joint = model.body(bottle).jntadr[0]
        address = model.jnt_qposadr[joint]
        shifted_data.qpos[address:address + 2] += shift
    mujoco.mj_forward(model, shifted_data)
    return model, shifted_data


def read_gripper_coupling(model: mujoco.MjModel) -> dict[str, tuple[float, float]]:
    """그리퍼(로봇 손)의 관절들이 구동 관절을 어떻게 따라 움직이는지 읽는다.

    모터가 관절 하나를 돌리면 나머지도 함께 움직인다. 각 관절의 각도는
    `모터가 돌린 각도 × 배율 + 더할 각도`로 구한다.

    Args:
        model: 그리퍼가 포함된 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.

    Returns:
        관절 이름마다 `(배율, 더할 각도 rad)`를 담은 딕셔너리.
        예: `{"gripper_controller": (1.0, 0.0), "gripper_left3_to_gripper_left1": (-1.0, 0.0), ...}`.
        배율이 `-1.0`인 관절은 모터 관절과 반대 방향으로 같은 각도만큼 돈다.

    Raises:
        KeyError: 모델에 그리퍼의 구동 관절이 없는 경우.
    """
    drive_id = model.joint(DRIVE).id
    coupling: dict[str, tuple[float, float]] = {DRIVE: (1.0, 0.0)}
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] == drive_id:
            offset_rad, multiplier = model.eq_data[i, :2]
            coupling[model.joint(model.eq_obj1id[i]).name] = (multiplier, offset_rad)
    return coupling


class PathChecker:
    """로봇과 병을 여러 자세로 놓아 보며 팔이 닿는지, 부딪히지 않는지 검사한다.

    바로 전 자세의 팔 각도에서 다음 각도를 찾기 시작하므로 작업 순서대로 호출해야 한다.
    """

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, on_pose: PoseCallback | None = None,
    ) -> None:
        """검사할 장면을 받아 팔, 그리퍼, 병의 정보를 찾아 둔다.

        Args:
            model: 검사할 장면의 MuJoCo 모델.
                예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
            data: 검사를 시작할 상태. 검사하는 동안 내용이 계속 바뀐다.
                예: `standby_data(model)`의 반환값.
            on_pose: 자세 하나가 검사를 통과할 때마다 실행할 함수. 필요 없으면 `None`.
                예: `lambda phase, model, data, joint_ids: print(phase)`는 단계 이름을 출력한다.

        Raises:
            RuntimeError: 팔 관절이 6개가 아니거나 그리퍼 관절이 6개가 아닌 경우.
            KeyError: 장면에 필요한 그리퍼나 병이 없는 경우.
        """
        self.model: mujoco.MjModel = model
        self.data: mujoco.MjData = data
        self.on_pose: PoseCallback | None = on_pose

        # 구동 관절 중 그리퍼를 뺀 나머지가 팔 관절이다.
        drive_id = model.joint(DRIVE).id
        self.arm_joint_ids: list[int] = [
            int(joint) for joint in model.actuator_trnid[:, 0] if joint != drive_id
        ]
        self.gripper_coupling: dict[str, tuple[float, float]] = read_gripper_coupling(model)
        if len(self.arm_joint_ids) != len(START) or len(self.gripper_coupling) != GRIPPER_JOINT_COUNT:
            raise RuntimeError("Unexpected arm or gripper drive configuration")

        # 역기구학에서 읽고 쓸 팔 관절의 배열 위치와 가동 범위다.
        self.arm_qpos_indices: np.ndarray = model.jnt_qposadr[self.arm_joint_ids]
        self.arm_dof_indices: np.ndarray = model.jnt_dofadr[self.arm_joint_ids]
        self.arm_lower_rad: np.ndarray = model.jnt_range[self.arm_joint_ids, 0]
        self.arm_upper_rad: np.ndarray = model.jnt_range[self.arm_joint_ids, 1]
        self.arm_angles_rad: np.ndarray = np.array(START)

        # 접촉 판정에 쓸 바디 ID, 병의 위치 인덱스, 항상 허용하는 받침 접촉이다.
        self.hand_id: int = model.body("gripper_base").id
        self.bottle_id: int = model.body(BOTTLE).id
        self.bottle_qpos_start: int = int(model.joint("bottle_free").qposadr[0])
        self.resting_contacts: set[frozenset[str]] = {frozenset(pair) for pair in SUPPORTS.values()}

    def solve_arm_ik(self, phase: str, tool_bottom: np.ndarray, yaw_rad: float) -> None:
        """그리퍼를 목표 위치로 보내는 팔 관절 각도를 찾는다.

        손의 목표 위치에서 관절 각도를 거꾸로 구하는 이 계산을 역기구학(IK)이라고 한다.
        각도를 조금씩 고치며 목표에 가까워지게 하고, 찾은 각도는 `arm_angles_rad`에 저장한다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"standby"`.
            tool_bottom: 그리퍼가 병을 잡았을 때 병 바닥이 있어야 할 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, 0.033])`은 투입 위치의 병보다 4.5 cm 위다.
            yaw_rad: 위에서 볼 때 그리퍼가 돌아간 각도(rad). 반시계 방향이 양수다.
                예: `-pi / 2`는 시계 방향으로 90도다.

        Raises:
            PathCheckError: 정해진 횟수만큼 고쳐도 목표에 닿는 각도를 찾지 못한 경우.
                목표가 팔이 닿지 않을 만큼 멀 때 생길 수 있다.
        """
        goal_rotation = yaw_matrix(yaw_rad)
        goal_position = tool_bottom - goal_rotation @ HAND_OFFSET
        for _ in range(IK_MAX_ITERATIONS):
            self.data.qpos[self.arm_qpos_indices] = self.arm_angles_rad
            mujoco.mj_kinematics(self.model, self.data)
            residual = self._hand_pose_residual(goal_position, goal_rotation)
            if np.linalg.norm(residual) < IK_TOLERANCE:
                return
            step_rad = np.clip(
                self._damped_joint_step(residual), -IK_MAX_JOINT_STEP_RAD, IK_MAX_JOINT_STEP_RAD,
            )
            self.arm_angles_rad = np.clip(
                self.arm_angles_rad + step_rad, self.arm_lower_rad, self.arm_upper_rad,
            )
        raise PathCheckError(f"{phase}: No arm pose found for {tool_bottom} at yaw {yaw_rad:.4f}")

    def _hand_pose_residual(self, goal_position: np.ndarray, goal_rotation: np.ndarray) -> np.ndarray:
        """그리퍼가 목표에서 얼마나 벗어났는지 구한다.

        Args:
            goal_position: 그리퍼 기준점의 목표 `[x, y, z]` 위치(m).
                예: `np.array([0.140, -0.065, 0.172])`.
            goal_rotation: 그리퍼가 향할 방향을 나타내는 3×3 회전 행렬.
                예: `yaw_matrix(-pi / 2)`는 시계 방향으로 90도 돌린 방향이다.

        Returns:
            숫자 6개. 앞의 3개는 x, y, z로 더 가야 할 거리(m)이고, 뒤의 3개는
            각 축을 중심으로 더 돌아야 할 각도(rad)의 근삿값이다.
            예: `[0, 0, -0.1085, 0, 0, 0]`은 방향은 맞고 10.85 cm 내려가야 한다는 뜻이다.
        """
        hand_rotation = self.data.xmat[self.hand_id].reshape(3, 3)
        position_error = goal_position - self.data.xpos[self.hand_id]
        # 두 자세의 같은 축끼리 외적해 더하면 작은 회전 오차의 축과 크기를 얻는다.
        rotation_error = 0.5 * np.cross(hand_rotation.T, goal_rotation.T).sum(axis=0)
        return np.r_[position_error, rotation_error]

    def _damped_joint_step(self, residual: np.ndarray) -> np.ndarray:
        """목표와의 차이를 줄이려면 팔 관절을 각각 얼마나 돌려야 하는지 구한다.

        관절을 조금 돌릴 때 손이 얼마나 움직이는지 나타낸 표(자코비안)를 이용한다.
        한 번에 너무 크게 돌리라는 답이 나오지 않도록 움직임을 억제하는 값(감쇠)을 더한다.

        Args:
            residual: `_hand_pose_residual`이 구한 목표와의 차이 6개. 위치(m) 3개, 회전(rad) 3개다.
                예: `np.array([0, 0, -0.1085, 0, 0, 0])`은 10.85 cm 내려가야 한다는 뜻이다.

        Returns:
            팔 관절 6개를 각각 더 돌릴 각도(rad).
            예: 팔이 `START` 자세이고 위의 예시 값을 넣으면 약 `[0, -1.02, 0.94, 0.07, 0, 0]`이다.
        """
        position_jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacBody(self.model, self.data, position_jacobian, rotation_jacobian, self.hand_id)
        arm_jacobian = np.r_[
            position_jacobian[:, self.arm_dof_indices], rotation_jacobian[:, self.arm_dof_indices],
        ]

        # 감쇠 행을 덧붙이면 특이 자세 근처에서도 보정량이 지나치게 커지지 않는다.
        joint_count = len(self.arm_joint_ids)
        damped_jacobian = np.r_[arm_jacobian, IK_DAMPING * np.eye(joint_count)]
        damped_residual = np.r_[residual, np.zeros(joint_count)]
        return np.linalg.lstsq(damped_jacobian, damped_residual, rcond=None)[0]

    def check_pose(
        self, phase: str, tool_bottom: np.ndarray, yaw_rad: float, grip_rad: float,
        bottle_bottom: np.ndarray,
    ) -> None:
        """로봇과 병을 한 자세로 놓아 보고 문제가 없는지 검사한다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"lift"`.
            tool_bottom: 그리퍼가 병을 잡았을 때 병 바닥이 있어야 할 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, 0.033])`.
            yaw_rad: 위에서 볼 때 그리퍼가 돌아간 각도(rad). 예: `-pi / 2`는 시계 방향 90도다.
            grip_rad: 그리퍼를 여닫는 구동 관절의 각도(rad).
                예: `OPEN`(0.15)은 열린 상태, `CLOSED`(-0.50)는 닫힌 상태다.
            bottle_bottom: 병 바닥을 실제로 놓을 `[x, y, z]` 위치(m). 병을 들고 있으면
                `tool_bottom`과 같고, 병이 바닥에 서 있으면 다를 수 있다.
                예: `np.array([0.194, -0.064, -0.012])`는 투입 위치에 서 있는 병이다.

        Raises:
            PathCheckError: 팔이 목표에 닿지 못하거나, 그리퍼가 움직일 수 있는 범위를
                넘거나, 닿으면 안 되는 물체끼리 닿은 경우.
        """
        self.solve_arm_ik(phase, tool_bottom, yaw_rad)
        self._set_gripper(phase, grip_rad)
        self.data.qpos[self.bottle_qpos_start:self.bottle_qpos_start + 3] = bottle_bottom
        mujoco.mj_forward(self.model, self.data)
        self._check_contacts(phase, tool_bottom, bottle_bottom)
        if self.on_pose is not None:
            self.on_pose(phase, self.model, self.data, self.arm_joint_ids)

    def _set_gripper(self, phase: str, grip_rad: float) -> None:
        """그리퍼의 모든 관절을 주어진 구동 각도에 맞게 움직인다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"close"`.
            grip_rad: 그리퍼를 여닫는 구동 관절의 각도(rad).
                예: `-0.50`을 넣으면 배율이 `-1.0`인 관절은 `0.50`이 된다.

        Raises:
            PathCheckError: 관절 하나라도 움직일 수 있는 범위를 넘는 경우.
        """
        for name, (multiplier, offset_rad) in self.gripper_coupling.items():
            angle_rad = grip_rad * multiplier + offset_rad
            lower_rad, upper_rad = self.model.joint(name).range
            if not lower_rad - JOINT_LIMIT_TOLERANCE_RAD <= angle_rad <= upper_rad + JOINT_LIMIT_TOLERANCE_RAD:
                raise PathCheckError(f"{phase}: {name} exceeds its URDF joint limits")
            self.data.joint(name).qpos[0] = angle_rad

    def _check_contacts(self, phase: str, tool_bottom: np.ndarray, bottle_bottom: np.ndarray) -> None:
        """지금 자세에서 닿으면 안 되는 물체끼리 닿았는지 검사한다.

        병이 받침 위에 서 있거나 손가락이 병목을 잡는 것처럼 작업에 필요한 접촉은 허용한다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"transfer"`.
            tool_bottom: 그리퍼의 목표가 된 병 바닥 `[x, y, z]` 위치(m). 병과 관계없는
                접촉의 실패 메시지에 쓴다. 예: `np.array([0.194, -0.064, 0.048])`.
            bottle_bottom: 병 바닥의 실제 `[x, y, z]` 위치(m). 병이 닿은 경우의 실패
                메시지에 쓴다. 예: `np.array([0.194, -0.064, 0.048])`.

        Raises:
            PathCheckError: 허용되지 않은 접촉이 있는 경우. 예: 병 몸통이 로봇 팔에 닿았다.
        """
        trial = Trial()
        for contact in self.data.contact:
            geom_a, geom_b = map(int, contact.geom)
            # 병이 포함된 접촉은 항상 geom_a가 병이 되도록 순서를 맞춘다.
            if self.model.geom_bodyid[geom_b] == self.bottle_id:
                geom_a, geom_b = geom_b, geom_a
            name_a, name_b = self.model.geom(geom_a).name, self.model.geom(geom_b).name
            if frozenset((name_a, name_b)) in self.resting_contacts:
                continue

            if self.model.geom_bodyid[geom_a] == self.bottle_id:
                touched = self._forbidden_bottle_contact(trial, name_a, geom_b)
                if touched is None:
                    continue
                raise PathCheckError(f"{phase}: {name_a} touched {touched} at {bottle_bottom}")

            # 병이 없는 접촉은 모두 금지한다. 메시지에는 로봇 링크를 먼저 적는다.
            if self._is_robot_geom(geom_b):
                geom_a, geom_b = geom_b, geom_a
            raise PathCheckError(
                f"{phase}: {self._body_name(geom_a)} touched "
                f"{self.model.geom(geom_b).name} at {tool_bottom}"
            )

    def _forbidden_bottle_contact(self, trial: Trial, bottle_part: str, other_geom: int) -> str | None:
        """병에 닿은 물체가 닿아도 되는 것인지 판단한다.

        Args:
            trial: 병과 로봇의 접촉을 허용과 금지로 나누어 적는 기록지. 자세마다 새로 만든다.
                예: `Trial()`.
            bottle_part: 병에서 닿은 부분의 이름.
                예: `"bottle_neck"`은 병목, `"bottle_body"`는 몸통이다.
            other_geom: 병에 닿은 물체 모양의 번호. MuJoCo는 장면 속 모양마다 번호를 붙인다.
                예: `model.geom("support").id`는 병 받침대의 번호다.

        Returns:
            닿으면 안 되는 물체의 이름. 닿아도 되면 `None`.
            예: 손가락 `gripper_left1`이 병목에 닿으면 `None`, 팔의 `joint3`이 병 몸통에
            닿으면 `"joint3"`이다.
        """
        other_name = self.model.geom(other_geom).name
        if bottle_part == "bottle_body" and other_name in {"support", "target_cell_floor"}:
            return None
        if not self._is_robot_geom(other_geom):
            return other_name
        # 로봇과의 접촉은 병목 파지 시험과 같은 기준으로 판정한다.
        link = self._body_name(other_geom)
        trial.record_contact(bottle_part, link, 0)
        return link if trial.forbidden else None

    def _is_robot_geom(self, geom_id: int) -> bool:
        """주어진 모양이 로봇의 일부인지 확인한다.

        v0 장면에서는 로봇의 모양에만 접촉 종류(contype) 1을 붙여 두어 이것으로 구분한다.

        Args:
            geom_id: 확인할 모양의 번호. 예: `model.geom("support").id`는 병 받침대의 번호다.

        Returns:
            로봇의 일부이면 `True`, 아니면 `False`. 예: 병 받침대를 넣으면 `False`다.
        """
        return bool(self.model.geom_contype[geom_id] == 1)

    def _body_name(self, geom_id: int) -> str:
        """모양이 어느 부품에 속하는지 부품의 이름을 찾는다.

        Args:
            geom_id: 찾을 모양의 번호. 예: `model.geom("bottle_neck").id`는 병목의 번호다.

        Returns:
            부품의 이름. 예: 병목을 넣으면 병 전체의 이름인 `"bottle_target"`이 나온다.
        """
        return self.model.body(self.model.geom_bodyid[geom_id]).name

    def check_linear_segment(
        self, phase: str, start: np.ndarray, end: np.ndarray, yaw_rad: float, grip_rad: float,
        *, parked_bottle: np.ndarray | None = None,
    ) -> None:
        """시작점에서 끝점까지 곧게 움직이는 동안 문제가 없는지 검사한다.

        길을 1 mm 이하 간격으로 나누고, 양 끝을 포함한 모든 지점의 자세를 검사한다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"lift"`.
            start: 출발할 때의 병 바닥 기준 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, -0.012])`.
            end: 도착할 때의 병 바닥 기준 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, 0.048])`은 위 출발점보다 6 cm 높다.
            yaw_rad: 움직이는 동안 유지할 그리퍼의 회전각(rad). 예: `-pi / 2`는 시계 방향 90도다.
            grip_rad: 움직이는 동안 유지할 그리퍼 구동 각도(rad). 예: `CLOSED`(-0.50).
            parked_bottle: 병을 두고 팔만 움직일 때 병 바닥의 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, -0.012])`. `None`이면 병을 들고 함께 움직인다.

        Raises:
            PathCheckError: 지나가는 자세 중 하나라도 검사를 통과하지 못한 경우.
        """
        intervals = max(1, int(np.ceil(np.linalg.norm(end - start) / MAX_SAMPLE_STEP_M)))
        for fraction in np.linspace(0, 1, intervals + 1):
            point = start + fraction * (end - start)
            bottle_bottom = point if parked_bottle is None else parked_bottle
            self.check_pose(phase, point, yaw_rad, grip_rad, bottle_bottom)
        print(f"PASS {phase}: {intervals + 1} poses")

    def check_gripper_motion(
        self, phase: str, bottle_bottom: np.ndarray, yaw_rad: float,
        start_grip_rad: float, end_grip_rad: float,
    ) -> None:
        """팔과 병은 멈추고 그리퍼만 여닫는 동안 문제가 없는지 검사한다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 실패했을 때 어느 단계인지 알려 준다.
                예: `"close"`.
            bottle_bottom: 멈춰 있는 병 바닥의 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, -0.012])`.
            yaw_rad: 그리퍼의 회전각(rad). 예: `-pi / 2`는 시계 방향 90도다.
            start_grip_rad: 움직이기 전 그리퍼의 구동 각도(rad). 예: 닫을 때는 `OPEN`(0.15).
            end_grip_rad: 움직인 뒤 그리퍼의 구동 각도(rad). 예: 닫을 때는 `CLOSED`(-0.50).

        Raises:
            PathCheckError: 여닫는 중간 자세 중 하나라도 검사를 통과하지 못한 경우.
        """
        for grip_rad in np.linspace(start_grip_rad, end_grip_rad, GRIPPER_POSE_COUNT):
            self.check_pose(phase, bottle_bottom, yaw_rad, grip_rad, bottle_bottom)
        print(f"PASS {phase}: {GRIPPER_POSE_COUNT} poses")

    def check_transfer(self, raised: np.ndarray, raised_place: np.ndarray, turn_rad: float) -> None:
        """병을 든 채 빈칸 위까지 돌아가는 동안 문제가 없는지 검사한다.

        로봇을 중심으로 원을 그리듯 움직이며, 중심에서 병까지의 거리도 조금씩 맞춘다.

        Args:
            raised: 집은 자리에서 들어 올린 병 바닥의 `[x, y, z]` 위치(m).
                예: `np.array([0.194, -0.064, 0.048])`.
            raised_place: 빈칸 바로 위에 왔을 때 병 바닥의 `[x, y, z]` 위치(m).
                예: `np.array([0.105, 0.176, 0.048])`.
            turn_rad: 위에서 볼 때 돌아야 할 각도(rad). 반시계 방향이 양수다.
                예: `1.353`은 반시계 방향으로 약 77.5도다.

        Raises:
            PathCheckError: 지나가는 자세 중 하나라도 검사를 통과하지 못한 경우.
        """
        # 회전 호와 반경 변화를 더한 이동 거리 상한으로 표본 수를 정한다.
        start_radius_m = np.linalg.norm(raised[:2])
        end_radius_m = np.linalg.norm(raised_place[:2])
        radial_change_m = end_radius_m - start_radius_m
        length_bound_m = max(start_radius_m, end_radius_m) * abs(turn_rad) + abs(radial_change_m)
        intervals = max(MIN_TRANSFER_INTERVALS, int(np.ceil(length_bound_m / MAX_SAMPLE_STEP_M)))

        # 높이를 유지하면서 회전각과 반경을 같은 비율로 보간한다.
        for fraction in np.linspace(0, 1, intervals + 1):
            theta_rad = fraction * turn_rad
            point = yaw_matrix(theta_rad) @ raised
            point[:2] *= 1 + fraction * radial_change_m / start_radius_m
            self.check_pose("transfer", point, PICKUP_YAW_RAD + theta_rad, CLOSED, point)
        print(f"PASS transfer: {intervals + 1} poses")

    def print_arm_angles(self, name: str) -> None:
        """지금 팔 관절 6개의 각도(rad)를 화면에 출력한다.

        Args:
            name: 출력할 줄의 맨 앞에 붙일 자세 이름.
                예: `"Standby"`를 넣으면 `Standby q [rad]: 1.50378043 -0.40376298 ...`처럼 나온다.
        """
        rounded = (round(float(angle), 8) for angle in self.arm_angles_rad)
        print(f"{name} q [rad]: {format_vector(rounded)}")


def check_pick_and_place_path(
    xml: Path, on_pose: PoseCallback | None = None, *, candidate: LayoutCandidate | None = None,
) -> None:
    """병을 집어 빈칸에 놓고 물러나는 전체 과정에 문제가 없는지 검사한다.

    최대 1 mm 간격으로 나눈 자세만 검사하므로, 그 사이에 부딪히지 않는다는 것까지
    보장하지는 않는다.

    Args:
        xml: 검사할 장면 파일의 경로. 예: `Path("scenes/v0.xml")`.
        on_pose: 자세 하나가 검사를 통과할 때마다 실행할 함수. 필요 없으면 `None`.
            예: `lambda phase, model, data, joint_ids: print(phase)`는 단계 이름을 출력한다.
        candidate: 집을 곳과 내려놓을 곳을 바꿔 검사할 때 쓰는 `[x, y]` 위치(m) 한 쌍.
            예: `(np.array([0.184, -0.074]), np.array([0.077, 0.148]))`.
            `None`이면 장면 파일에 적힌 위치를 그대로 쓴다.

    Raises:
        PathCheckError: 팔이 닿지 못하거나, 그리퍼가 움직일 수 있는 범위를 넘거나,
            닿으면 안 되는 물체끼리 닿은 자세가 있는 경우.
        RuntimeError: 팔이나 그리퍼의 관절 수가 v0 로봇과 다른 경우.
        KeyError: 장면에 필요한 물체나 `standby` 자세가 없는 경우.
    """
    # 장면을 불러오고, 후보 배치가 있으면 투입점과 배치점을 옮긴다.
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = standby_data(model)
    if candidate is not None:
        model, data = shifted_layout(xml, data, *candidate)

    # 병 바닥이 지나갈 웨이포인트를 정한다. 옮긴 배치는 반경도 달라 배치점 XY에 맞춘다.
    pickup = data.body(BOTTLE).xpos.copy()
    placement = data.site("target_cell_center").xpos.copy()
    logger.debug("event=layout_targets pickup_m=%s placement_m=%s", pickup, placement)
    standby, raised, raised_place, turn_rad = bottle_bottom_waypoints(pickup, placement)
    if candidate is not None:
        raised_place[:2] = placement[:2]
    place_yaw_rad = PICKUP_YAW_RAD + turn_rad

    # 투입: 병에 접근해 그리퍼를 닫고 수직으로 들어 올린다.
    checker = PathChecker(model, data, on_pose)
    checker.check_pose("standby", standby, PICKUP_YAW_RAD, OPEN, pickup)
    checker.print_arm_angles("Standby")
    checker.check_linear_segment(
        "pickup approach", standby, pickup, PICKUP_YAW_RAD, OPEN, parked_bottle=pickup,
    )
    checker.print_arm_angles("Pickup")
    checker.check_gripper_motion("close", pickup, PICKUP_YAW_RAD, OPEN, CLOSED)
    checker.check_linear_segment("lift", pickup, raised, PICKUP_YAW_RAD, CLOSED)

    # 이송: 높이를 유지하며 빈 칸 위로 옮긴다.
    checker.check_transfer(raised, raised_place, turn_rad)

    # 배치: 병을 내려놓고 그리퍼를 연 뒤 병을 남기고 후퇴한다.
    checker.check_linear_segment("placement descent", raised_place, placement, place_yaw_rad, CLOSED)
    checker.print_arm_angles("Placement")
    checker.check_gripper_motion("open", placement, place_yaw_rad, CLOSED, OPEN)
    checker.check_linear_segment(
        "placement retreat", placement, raised_place, place_yaw_rad, OPEN, parked_bottle=placement,
    )


def corner_layout_cases(xml: Path) -> list[tuple[str, LayoutCandidate | None]]:
    """집을 곳과 내려놓을 곳을 바꿔 가며 검사할 배치 17개를 만든다.

    기본 배치 1개에, 집을 영역의 꼭짓점 4개와 내려놓을 영역의 꼭짓점 4개를
    짝지은 16개를 더한다.

    Args:
        xml: 두 영역의 크기를 읽을 장면 파일의 경로. 예: `Path("scenes/v0.xml")`.

    Returns:
        `(배치 이름, 위치 한 쌍)`의 목록. 기본 배치는 위치 대신 `None`을 담는다.
        예: 첫 항목은 `("baseline", None)`이고, 둘째 항목은 이름이 `P1-C1`로 시작하며
        위치는 약 `([0.184, -0.074], [0.077, 0.148])`이다.

    Raises:
        KeyError: 장면에 필요한 물체나 `standby` 자세가 없는 경우.
    """
    model = mujoco.MjModel.from_xml_path(str(xml))
    pickup_bounds, placement_bounds = pickup_and_placement_xy_bounds(model, standby_data(model))
    # 각 쌍은 X와 Y에서 경계의 최솟값(0)과 최댓값(1) 중 무엇을 쓸지 나타낸다.
    corners = list(product(range(2), repeat=2))
    cases: list[tuple[str, LayoutCandidate | None]] = [("baseline", None)]
    for i, pickup_corner in enumerate(corners, 1):
        pickup_xy = pickup_bounds[pickup_corner, [0, 1]]
        for j, placement_corner in enumerate(corners, 1):
            placement_xy = placement_bounds[placement_corner, [0, 1]]
            name = f"P{i}-C{j} pickup XY={pickup_xy} cell XY={placement_xy}"
            cases.append((name, (pickup_xy, placement_xy)))
    return cases


def check_candidate_layouts(xml: Path) -> int:
    """배치 17개를 모두 검사하고 몇 개가 통과했는지 출력한다.

    한 배치가 `PathCheckError`로 실패해도 멈추지 않고 다음 배치를 검사한다.

    Args:
        xml: 검사할 장면 파일의 경로. 예: `Path("scenes/v0.xml")`.

    Returns:
        프로그램이 끝날 때 운영체제에 알릴 숫자. 모두 통과하면 `0`, 아니면 `1`이다.
        예: 17개 중 4개만 통과하면 `1`이다.

    Raises:
        RuntimeError: 팔이나 그리퍼의 관절 수가 v0 로봇과 다른 경우.
        KeyError: 장면에 필요한 물체나 `standby` 자세가 없는 경우.
    """
    cases = corner_layout_cases(xml)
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
