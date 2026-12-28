"""Build the local manufacturer robot include for scenes/v0.xml."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from check_mycobot_model import download_and_prepare_urdf
from check_neck_grasp import configure_model

logger = logging.getLogger(__name__)
OUTPUT = Path(__file__).resolve().parents[1] / "scenes" / "_mycobot"


def add_wrist_camera(world: ET.Element) -> None:
    """그리퍼 고정부에 장착한다. 렌즈 앞면과 카메라 원점은 일치한다."""
    hand = world.find(".//body[@name='gripper_base']")
    if hand is None:
        raise RuntimeError("Missing gripper_base")
    # 고정부 +Y가 손끝 방향이다. 렌즈를 뒤로 물리고 수직에서 25° 기울인다.
    mount = ET.SubElement(hand, "frame", pos="0 .016 .112", euler=".436332313 0 0")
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


def main() -> None:
    """제조사 로봇 모델을 정리해 v0 장면에서 include할 파일을 생성한다."""
    with TemporaryDirectory(prefix="mycobot-v0-build-") as directory:
        urdf, source = download_and_prepare_urdf(Path(directory))
        configure_model(urdf, source)
        root = ET.parse(urdf.with_suffix(".xml")).getroot()
        include = ET.Element("mujocoinclude")
        for name in ("asset", "worldbody", "actuator", "equality"):
            section = root.find(name)
            if section is None:
                raise RuntimeError(f"Missing robot model section: {name}")
            if name == "worldbody":
                # The scene owns the support and all bottles, not the robot include.
                for item in list(section):
                    if item.tag != "body" or item.attrib.get("name") != "g_base":
                        section.remove(item)
                for geom in section.iter("geom"):
                    geom.set("rgba", "0.71 0.74 0.79 1")
                add_wrist_camera(section)
            include.append(section)

        logger.info("event=write_robot_assets output=%s", OUTPUT)
        OUTPUT.mkdir(exist_ok=True)
        for mesh in include.iter("mesh"):
            file = mesh.get("file")
            if file is not None:
                asset = Path(directory) / file
                (OUTPUT / asset.name).write_bytes(asset.read_bytes())
                mesh.set("file", f"_mycobot/{asset.name}")
        ET.indent(include)
        ET.ElementTree(include).write(OUTPUT / "robot.xml", encoding="utf-8")
    print(f"Prepared {OUTPUT / 'robot.xml'}")


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
