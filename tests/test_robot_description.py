"""ROS 2 패키지에 설치한 v0 로봇 모델을 검증한다."""

from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

pytestmark: pytest.MarkDecorator = pytest.mark.skipif(
    shutil.which("ros2") is None, reason="ROS 2 환경 필요"
)


def test_v0_robot_description() -> None:
    """Xacro를 펼치면 제조사 모델의 구동 관절 7개만 제어하며 모든 메시를 찾을 수 있다."""
    # Given: 런처와 같은 설치 경로에서 로봇 설명 파일을 찾는다.
    from ament_index_python.packages import get_package_share_directory
    import xacro

    share = Path(get_package_share_directory("multi_ppp_bringup"))
    config = share / "config" / "v0.urdf.xacro"

    # When: Xacro를 펼쳐 독립 구동 관절과 손가락 연동 관절을 구분한다.
    robot = ET.fromstring(xacro.process_file(str(config)).toxml())
    joints = robot.findall("joint[@type='revolute']")
    driven = [j.get("name") for j in joints if j.find("mimic") is None]
    followers = robot.findall("joint/mimic")
    controlled = robot.findall("ros2_control/joint")

    # Then: 베이스부터 그리퍼까지 실제 기구 치수와 기존 제어 구성이 남아 있다.
    mount = robot.find("joint[@name='base_to_g_base'][@type='fixed']")
    assert mount is not None
    assert mount.find("parent[@link='base']") is not None
    assert mount.find("child[@link='g_base']") is not None
    assert robot.find("link[@name='gripper_base']") is not None
    origin = robot.find("joint[@name='joint2_to_joint1']/origin")
    assert origin is not None
    assert tuple(map(float, origin.attrib["xyz"].split())) == (0.0, 0.0, 0.13156)
    assert len(driven) == len(controlled) == 7
    assert set(driven) == {joint.attrib["name"] for joint in controlled}
    assert len(followers) == 5
    assert all(j.get("joint") == "gripper_controller" for j in followers)
    for joint in controlled:
        assert joint.find("command_interface[@name='position']") is not None
        assert {s.get("name") for s in joint.findall("state_interface")} == {"position", "velocity"}

    # Then: 시각·충돌 형상이 설치한 패키지 안의 메시 파일을 참조한다.
    prefix = "package://multi_ppp_bringup/"
    for kind in ("visual", "collision"):
        meshes = robot.findall(f"link/{kind}/geometry/mesh")
        assert meshes
        for mesh in meshes:
            filename = mesh.attrib["filename"]
            assert filename.startswith(prefix)
            assert (share / filename.removeprefix(prefix)).is_file()
