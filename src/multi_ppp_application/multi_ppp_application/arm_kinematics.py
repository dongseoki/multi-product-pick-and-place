"""URDF 기구 체인으로 팔 관절각에서 손끝 파지 중심(gripper_tcp)의 자세를 계산한다."""

from __future__ import annotations

from dataclasses import dataclass
import math
from xml.etree import ElementTree as ET

import numpy as np

# 제어기와 동일한 팔 6축 관절 이름 순서다.
ARM_JOINTS: tuple[str, ...] = (
    'joint2_to_joint1', 'joint3_to_joint2', 'joint4_to_joint3',
    'joint5_to_joint4', 'joint6_to_joint5', 'joint6output_to_joint6',
)
BASE_LINK: str = 'base'
TCP_LINK: str = 'gripper_tcp'
# 롤·피치·요 (0°, 0°, -90°)에 해당하는 S1 목표 회전 행렬이다.
S1_TARGET_ROTATION: np.ndarray = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float,
)


def _rpy_matrix(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """URDF의 롤·피치·요 각도(rad)를 3×3 회전 행렬로 바꾼다.

    Args:
        roll_rad: X축 회전각(rad). 예: `0.0`.
        pitch_rad: Y축 회전각(rad). 예: `1.5708`은 약 90°다.
        yaw_rad: Z축 회전각(rad). 예: `-1.5708`은 약 -90°다.

    Returns:
        고정 축 X→Y→Z 순서(Rz @ Ry @ Rx)의 3×3 회전 행렬.
        예: `(0, 0, -pi/2)`이면 S1 목표 회전 행렬과 같다.
    """
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def _axis_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """단위 회전축과 각도(rad)로 로드리게스 회전 행렬을 만든다.

    Args:
        axis: 길이가 1인 회전축 벡터 `[x, y, z]`. 예: `np.array([0.0, 0.0, 1.0])`.
        angle_rad: 회전 각도(rad). 예: `1.5038`.

    Returns:
        해당 축 주위로 `angle_rad`만큼 돌리는 3×3 회전 행렬.
        예: 각도가 `0.0`이면 3×3 단위 행렬이다.
    """
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return c * np.eye(3) + s * skew + (1.0 - c) * np.outer(axis, axis)


def _parse_vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    """공백으로 구분된 세 숫자 문자열을 실수 배열로 바꾼다.

    Args:
        text: URDF 속성 문자열. 예: `'0 0 0.13156'`. 속성이 없으면 `None`이다.
        default: `text`가 `None`일 때 쓸 기본값 3개. 예: `(0.0, 0.0, 0.0)`.

    Returns:
        길이 3의 실수 배열. 예: `np.array([0.0, 0.0, 0.13156])`.

    Raises:
        ValueError: 숫자 개수가 3개가 아니거나 유한한 실수가 아닌 경우.
    """
    if text is None:
        return np.array(default, dtype=float)
    values = [float(token) for token in text.split()]
    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise ValueError(f'invalid 3D vector in URDF: {text!r}')
    return np.array(values, dtype=float)


@dataclass(frozen=True)
class ChainJoint:
    """기구 체인의 관절 하나가 만드는 고정 변환과 회전축 정보."""

    name: str
    joint_type: str
    origin_m: np.ndarray
    origin_rot: np.ndarray
    axis: np.ndarray | None


def _build_chain(urdf_xml: str, base_link: str, tip_link: str) -> tuple[ChainJoint, ...]:
    """URDF XML에서 기준 링크부터 끝 링크까지 이어진 관절 순서를 추출한다.

    Args:
        urdf_xml: 로봇 링크와 관절이 정의된 URDF XML 문자열. 예: `/get_urdf` 응답 문자열.
        base_link: 시작 기준 링크 이름. 예: `'base'`.
        tip_link: 끝 링크 이름. 예: `'gripper_tcp'`.

    Returns:
        `base_link`에서 `tip_link` 순서로 나열한 관절 튜플.
        예: v0 모델에서는 `base_to_g_base`부터 `gripper_base_to_gripper_tcp`까지다.

    Raises:
        ET.ParseError: URDF XML 문법이 잘못된 경우.
        ValueError: 링크 체인이 끊겨 있거나 지원하지 않는 관절 종류가 있는 경우.
    """
    robot = ET.fromstring(urdf_xml)
    by_child: dict[str, tuple[str, ChainJoint]] = {}
    for elem in robot.findall('joint'):
        name = elem.attrib['name']
        joint_type = elem.attrib['type']
        parent_el, child_el = elem.find('parent'), elem.find('child')
        if parent_el is None or child_el is None:
            continue
        origin_el = elem.find('origin')
        xyz = _parse_vector(
            None if origin_el is None else origin_el.attrib.get('xyz'), (0.0, 0.0, 0.0),
        )
        rpy = _parse_vector(
            None if origin_el is None else origin_el.attrib.get('rpy'), (0.0, 0.0, 0.0),
        )
        axis: np.ndarray | None = None
        if joint_type in ('revolute', 'continuous'):
            axis_el = elem.find('axis')
            raw = _parse_vector(
                None if axis_el is None else axis_el.attrib.get('xyz'), (1.0, 0.0, 0.0),
            )
            norm = float(np.linalg.norm(raw))
            if norm <= 0:
                raise ValueError(f'zero axis for joint {name}')
            axis = raw / norm
        elif joint_type != 'fixed':
            continue
        joint = ChainJoint(name, joint_type, xyz, _rpy_matrix(*rpy), axis)
        by_child[child_el.attrib['link']] = (parent_el.attrib['link'], joint)

    # 끝 링크에서 부모 링크를 거슬러 올라가 기준 링크까지의 체인을 복원한다.
    chain: list[ChainJoint] = []
    cursor = tip_link
    visited: set[str] = set()
    while cursor != base_link:
        if cursor in visited or cursor not in by_child:
            raise ValueError(f'cannot trace URDF chain from {base_link} to {tip_link}')
        visited.add(cursor)
        parent, joint = by_child[cursor]
        chain.append(joint)
        cursor = parent
    chain.reverse()
    return tuple(chain)


class ArmKinematics:
    """URDF 기구 체인을 이용해 팔 6축 각도에서 손끝 자세를 구하는 순기구학 계산기."""

    def __init__(self, chain: tuple[ChainJoint, ...]) -> None:
        """검증된 관절 체인을 보관한다.

        Args:
            chain: `base`에서 `gripper_tcp`까지 순서대로 나열한 관절 튜플.
                예: `ArmKinematics.from_urdf(urdf_xml)`이 추출한 체인.

        Raises:
            ValueError: 체인의 회전 관절이 `ARM_JOINTS`와 일치하지 않는 경우.
        """
        movable = tuple(j.name for j in chain if j.joint_type != 'fixed')
        if movable != ARM_JOINTS:
            raise ValueError(f'unexpected arm joint chain: {movable}')
        self.chain: tuple[ChainJoint, ...] = chain

    @classmethod
    def from_urdf(cls, urdf_xml: str, base_link: str = BASE_LINK,
                  tip_link: str = TCP_LINK) -> ArmKinematics:
        """URDF XML 문자열에서 팔 순기구학 계산기를 만든다.

        Args:
            urdf_xml: 로봇 기구 정의가 담긴 URDF XML 문자열. 예: MoveIt `/get_urdf` 응답.
            base_link: 기준 좌표계 링크 이름. 예: `'base'`.
            tip_link: 손끝 파지 중심 링크 이름. 예: `'gripper_tcp'`.

        Returns:
            준비된 순기구학 계산기. 예: `kin.tcp_pose(standby_rad)`로 손끝 자세를 구한다.

        Raises:
            ET.ParseError: XML 구문이 잘못된 경우.
            ValueError: 체인이 끊겼거나 팔 6축 구성이 다른 경우.
        """
        return cls(_build_chain(urdf_xml, base_link, tip_link))

    def tcp_pose(self, arm_rad: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        """팔 6축 각도(rad)로부터 `base` 기준 `gripper_tcp` 위치와 회전을 계산한다.

        Args:
            arm_rad: `ARM_JOINTS` 순서의 팔 6축 관절 각도(rad).
                예: 대기 자세 `(1.50378, -0.40376, 1.85230, 1.57115, -1.63832, -3.01996)`.

        Returns:
            `(위치, 회전)`. 위치는 `[x, y, z]`(m), 회전은 3×3 회전 행렬이다.
            예: 대기 자세 위치는 약 `[0.194, -0.0644, 0.163]` m다.

        Raises:
            ValueError: 각도 개수가 6개가 아니거나 유한한 값이 아닌 경우.
        """
        if len(arm_rad) != len(ARM_JOINTS) or not all(map(math.isfinite, arm_rad)):
            raise ValueError('expected 6 finite arm angles in radians')
        angles = dict(zip(ARM_JOINTS, arm_rad, strict=True))
        position_m = np.zeros(3, dtype=float)
        rotation = np.eye(3, dtype=float)
        for joint in self.chain:
            position_m = position_m + rotation @ joint.origin_m
            rotation = rotation @ joint.origin_rot
            if joint.axis is not None:
                rotation = rotation @ _axis_rotation(joint.axis, angles[joint.name])
        return position_m, rotation


def pose_errors(
    actual_pos_m: np.ndarray, actual_rot: np.ndarray,
    goal_pos_m: tuple[float, float, float], goal_rot: np.ndarray = S1_TARGET_ROTATION,
) -> tuple[float, float, float]:
    """실제 손끝 자세와 목표 자세 사이의 수평·수직 거리 오차(m)와 회전 오차(°)를 구한다.

    Args:
        actual_pos_m: 실제 손끝 위치 `[x, y, z]`(m). 예: `np.array([0.184, -0.074, 0.163])`.
        actual_rot: 실제 손끝의 3×3 회전 행렬. 예: `kin.tcp_pose(arm_rad)[1]`.
        goal_pos_m: 목표 손끝 위치 `(x, y, z)`(m). 예: `(0.184, -0.0744, 0.163)`.
        goal_rot: 목표 손끝의 3×3 회전 행렬. 예: 기본값 `S1_TARGET_ROTATION`(요 -90°).

    Returns:
        `(수평 오차 m, 수직 오차 m, 방향 오차 도)`.
        예: 정확히 일치하면 `(0.0, 0.0, 0.0)`이다.
    """
    dx = float(actual_pos_m[0]) - goal_pos_m[0]
    dy = float(actual_pos_m[1]) - goal_pos_m[1]
    dz = float(actual_pos_m[2]) - goal_pos_m[2]
    horizontal_m = math.hypot(dx, dy)
    vertical_m = abs(dz)
    # 작은 각도에서도 수치 정밀도를 유지하도록 회전 행렬 차이의 프로베니우스 노름으로 계산한다.
    half_sine = float(np.linalg.norm(actual_rot - goal_rot)) / (2.0 * math.sqrt(2.0))
    rotation_deg = math.degrees(2.0 * math.asin(min(1.0, half_sine)))
    return horizontal_m, vertical_m, rotation_deg
