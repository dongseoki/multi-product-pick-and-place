"""URDF 기반 순기구학이 6-5-1에서 검증한 MuJoCo 손끝 위치·방향과 일치하는지 검증한다."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from src.multi_ppp_application.multi_ppp_application.arm_kinematics import (
    ArmKinematics,
    S1_TARGET_ROTATION,
    pose_errors,
)

# 6-5-1 대조표에서 확인한 대기 자세와 P1-C1 접근 자세의 관절각(rad) 및 MuJoCo TCP 위치(m)다.
STANDBY_RAD: tuple[float, ...] = (
    1.50378043, -0.40376298, 1.85230090, 1.57115064, -1.63831924, -3.01996357,
)
P1_C1_RAD: tuple[float, ...] = (
    1.36571042, -0.32592655, 1.80151743, 1.62573538, -1.77605168, -3.10217112,
)
STANDBY_TCP_M: tuple[float, float, float] = (0.19400008, -0.06437959, 0.16299984)
P1_C1_TCP_M: tuple[float, float, float] = (0.18399977, -0.07437938, 0.16299964)


def _v0_urdf_xml() -> str:
    """저장소의 제조사 URDF에 v0.urdf.xacro의 base·gripper_tcp 고정 관절을 합쳐 반환한다."""
    root = Path(__file__).resolve().parents[1]
    mycobot_urdf = root / 'scenes' / '_mycobot' / 'mycobot.urdf'
    if not mycobot_urdf.is_file():
        pytest.skip('scenes/_mycobot/mycobot.urdf 필요')
    robot = ET.parse(mycobot_urdf).getroot()
    extra = """
    <extra>
      <link name="base"/>
      <joint name="base_to_g_base" type="fixed">
        <parent link="base"/><child link="g_base"/><origin xyz="0 0 0" rpy="0 0 0"/>
      </joint>
      <link name="gripper_tcp"/>
      <joint name="gripper_base_to_gripper_tcp" type="fixed">
        <parent link="gripper_base"/><child link="gripper_tcp"/>
        <origin xyz="-0.00062 0.054 -0.0085" rpy="0 0 0"/>
      </joint>
    </extra>
    """
    for elem in ET.fromstring(extra):
        robot.append(elem)
    return ET.tostring(robot, encoding='unicode')


@pytest.mark.parametrize('angles_rad, expected_tcp_m', [
    (STANDBY_RAD, STANDBY_TCP_M),
    (P1_C1_RAD, P1_C1_TCP_M),
])
def test_urdf_kinematics_matches_mujoco_tcp(
    angles_rad: tuple[float, ...], expected_tcp_m: tuple[float, float, float],
) -> None:
    """URDF 체인 순기구학 결과가 6-5-1 MuJoCo TCP와 0.001 mm, 0.001° 이내로 일치한다."""
    # Given: v0.urdf.xacro와 동일한 base -> gripper_tcp 체인을 가진 순기구학 계산기 준비
    kin = ArmKinematics.from_urdf(_v0_urdf_xml())

    # When: 대기 자세 또는 P1-C1 접근 관절각으로 손끝 자세와 오차 계산
    pos_m, rot = kin.tcp_pose(angles_rad)
    horiz_m, vert_m, rot_deg = pose_errors(pos_m, rot, expected_tcp_m, S1_TARGET_ROTATION)

    # Then: 6-5-1에서 측정한 MuJoCo TCP 위치와 요 -90° 방향에 0.001 mm, 0.001° 이내로 일치
    assert horiz_m <= 1e-6
    assert vert_m <= 1e-6
    assert rot_deg <= 0.001


def test_urdf_kinematics_rejects_invalid_angles() -> None:
    """관절 개수가 다르거나 NaN이 섞인 입력은 예외로 거부한다."""
    # Given: 정상 순기구학 계산기 준비
    kin = ArmKinematics.from_urdf(_v0_urdf_xml())

    # When / Then: 축 부족 또는 NaN 입력 시 ValueError 발생
    with pytest.raises(ValueError):
        kin.tcp_pose(STANDBY_RAD[:5])
    with pytest.raises(ValueError):
        kin.tcp_pose((float('nan'), *STANDBY_RAD[1:]))
    assert np.allclose(S1_TARGET_ROTATION @ S1_TARGET_ROTATION.T, np.eye(3))
