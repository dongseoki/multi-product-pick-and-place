"""같은 제조사 원본으로 MuJoCo 장면과 ROS 2에 쓸 로봇 파일을 만든다."""

import logging
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from check_mycobot_model import download_and_prepare_urdf
from check_neck_grasp import configure_model

logger: logging.Logger = logging.getLogger(__name__)
OUTPUT: Path = Path(__file__).resolve().parents[1] / "scenes" / "_mycobot"

# v0 장면에 그대로 옮길 로봇 모델의 XML 구역. 적힌 순서대로 저장한다.
ROBOT_SECTIONS: tuple[str, ...] = ("asset", "worldbody", "actuator", "equality")
ROBOT_COLOR_RGBA: str = "0.71 0.74 0.79 1"
# 렌즈를 뒤로 물리고 수직에서 25°(0.436332313 rad) 기울인 카메라 고정 위치(m)와 각도(rad)
WRIST_MOUNT_POSITION_M: str = "0 .016 .112"
WRIST_MOUNT_EULER_RAD: str = ".436332313 0 0"


def add_wrist_camera(world: ET.Element) -> None:
    """로봇 손목에 카메라와 카메라의 겉모양을 붙인다.

    렌즈의 앞면과 카메라가 보는 기준점은 같은 곳에 있다. 겉모양은 보이기만 하고
    무게와 충돌이 없다.

    Args:
        world: 로봇의 부품이 들어 있는 MuJoCo XML의 `<worldbody>` 요소.
            이 요소에 카메라가 추가된다. 예: `root.find("worldbody")`.

    Raises:
        RuntimeError: 카메라를 붙일 그리퍼 고정부 `gripper_base`가 없는 경우.
    """
    hand = world.find(".//body[@name='gripper_base']")
    if hand is None:
        raise RuntimeError("Missing gripper_base")
    # 고정부의 +Y가 손끝 방향이다.
    mount = ET.SubElement(hand, "frame", pos=WRIST_MOUNT_POSITION_M, euler=WRIST_MOUNT_EULER_RAD)
    for name, kind, pos, size, color in (
        ("post", "box", "0 -.025 .073", ".008 .005 .048", ".20 .28 .35"),
        ("bracket", "box", "0 -.007 .123", ".009 .023 .003", ".95 .52 .10"),
        ("housing", "box", "0 0 .009", ".015 .012 .005", ".12 .19 .26"),
        ("rim", "cylinder", "0 0 .0025", ".008 .002", ".76 .81 .86"),
        ("lens", "cylinder", "0 0 .0005", ".006 .0005", ".04 .34 .48"),
    ):
        parent = hand if name in {"post", "bracket"} else mount
        ET.SubElement(parent, "geom", name=f"wrist_{name}", type=kind, pos=pos,
                      size=size, rgba=color + " 1", mass="0", contype="0", conaffinity="0")
    ET.SubElement(mount, "camera", name="wrist_view", mode="fixed", fovy="50")


def keep_only_robot(world: ET.Element) -> None:
    """병과 받침대를 지워 로봇만 남기고, 로봇의 색을 칠하고 손목 카메라를 단다.

    병과 받침대는 v0 장면 파일이 따로 가지고 있어 로봇 파일에 두면 겹친다.

    Args:
        world: 로봇, 받침대, 병이 들어 있는 MuJoCo XML의 `<worldbody>` 요소.
            내용이 직접 바뀐다. 예: `root.find("worldbody")`.

    Raises:
        RuntimeError: 카메라를 붙일 그리퍼 고정부가 없는 경우.
    """
    for item in list(world):
        if item.tag != "body" or item.attrib.get("name") != "g_base":
            world.remove(item)
    for geom in world.iter("geom"):
        geom.set("rgba", ROBOT_COLOR_RGBA)
    add_wrist_camera(world)


def build_robot_include(root: ET.Element) -> ET.Element:
    """시험용 모델에서 로봇에 필요한 부분만 모아 다른 장면이 불러올 XML을 만든다.

    Args:
        root: 로봇, 병, 받침대가 모두 들어 있는 모델의 최상위 XML 요소.
            예: `ET.parse("mycobot.xml").getroot()`.

    Returns:
        로봇의 모양, 부품, 모터, 관절 연동 규칙만 담은 `<mujocoinclude>` 요소.
        예: 아래의 요소 이름은 차례로 `asset`, `worldbody`, `actuator`, `equality`다.

    Raises:
        RuntimeError: 필요한 구역이나 그리퍼 고정부가 모델에 없는 경우.
    """
    include = ET.Element("mujocoinclude")
    for name in ROBOT_SECTIONS:
        section = root.find(name)
        if section is None:
            raise RuntimeError(f"Missing robot model section: {name}")
        if name == "worldbody":
            keep_only_robot(section)
        include.append(section)
    return include


def copy_meshes(include: ET.Element, source_dir: Path) -> None:
    """로봇의 부품 모양 파일을 장면 폴더로 복사하고 XML의 경로도 맞춘다.

    Args:
        include: 부품 모양 파일의 이름이 적힌 로봇 XML 요소. 경로가 직접 바뀐다.
            예: `build_robot_include(root)`의 반환값.
        source_dir: 모양 파일이 지금 들어 있는 폴더. 예: `Path("/tmp/robot")`.

    Raises:
        FileNotFoundError: XML에 적힌 모양 파일이 폴더에 없는 경우.
    """
    for mesh in include.iter("mesh"):
        file = mesh.get("file")
        # 파일 없이 점 좌표로 모양을 직접 적은 메시는 복사할 것이 없다.
        if file is None:
            continue
        asset = source_dir / file
        (OUTPUT / asset.name).write_bytes(asset.read_bytes())
        mesh.set("file", f"_mycobot/{asset.name}")


def build_ros_urdf(source: ET.Element) -> ET.Element:
    """제조사 로봇의 부품과 관절을 ROS 2가 읽을 수 있는 로봇 설명(URDF)으로 옮긴다.

    Args:
        source: 부품 모양 파일을 OBJ 형식으로 바꾼 제조사 모델의 최상위 요소.
            예: `download_and_prepare_urdf(directory)`가 돌려준 두 번째 값.

    Returns:
        ROS 패키지 안의 모양 파일을 참조하는 로봇 요소.
        예: 첫 링크의 이름은 `g_base`다.

    Raises:
        KeyError: 부품 모양을 나타내는 mesh 요소에 파일 이름이 없는 경우.
    """
    # MuJoCo 전용 변환 옵션과 제조사 Xacro의 불필요한 속성은 제외한다.
    robot = ET.Element("robot", name="mycobot_280_m5")
    for element in source:
        if element.tag in ("link", "joint"):
            robot.append(deepcopy(element))
    for mesh in robot.iter("mesh"):
        filename = mesh.attrib["filename"]
        mesh.set("filename", f"package://multi_ppp_bringup/scenes/_mycobot/{filename}")
    return robot


def main() -> None:
    """제조사 로봇을 내려받아 MuJoCo와 ROS 2용 파일을 `scenes/_mycobot/`에 만든다.

    Raises:
        URLError: 제조사 파일을 내려받지 못한 경우.
        ModuleNotFoundError: 부품 모양 변환에 필요한 trimesh가 설치되지 않은 경우.
        OSError: 파일을 읽거나 출력 폴더에 저장할 수 없는 경우.
        KeyError: 제조사 모델에 부품 모양 파일 이름이 누락된 경우.
        ET.ParseError: 로봇이나 부품 모양 파일의 XML 형식이 잘못된 경우.
        ValueError: MuJoCo가 로봇 모델을 불러올 수 없는 경우.
        RuntimeError: 내려받은 모델의 구성이 예상과 다른 경우.
    """
    with TemporaryDirectory(prefix="mycobot-v0-build-") as directory:
        urdf, source = download_and_prepare_urdf(Path(directory))
        configure_model(urdf, source)
        include = build_robot_include(ET.parse(urdf.with_suffix(".xml")).getroot())

        logger.info("event=write_robot_assets output=%s", OUTPUT)
        OUTPUT.mkdir(exist_ok=True)
        copy_meshes(include, Path(directory))
        for filename, root in (("robot.xml", include), ("mycobot.urdf", build_ros_urdf(source))):
            ET.indent(root)
            ET.ElementTree(root).write(OUTPUT / filename, encoding="utf-8")
            print(f"Prepared {OUTPUT / filename}")


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
