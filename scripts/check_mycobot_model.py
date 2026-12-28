"""지정된 리비전의 제조사 모델을 MuJoCo로 가져와 기구학을 점검한다."""

import logging
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from xml.etree import ElementTree as ET

import mujoco

logger = logging.getLogger(__name__)
REVISION = "25bec49559ba119395f4d335d3da230bdad494d8"
SOURCE = f"https://raw.githubusercontent.com/elephantrobotics/mycobot_ros2/{REVISION}"
URDF = "mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf"
COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
DRIVE = "gripper_controller"


def download_and_prepare_urdf(directory: Path) -> tuple[Path, ET.Element]:
    """지정한 작업 디렉터리에 MuJoCo용 URDF와 OBJ 메시를 준비한다.

    변환한 URDF의 경로와 관절 연동 정보를 읽을 수 있는 XML 루트 요소를 반환한다.
    """
    import trimesh

    # 제조사 URDF를 내려받고 메시 경로와 고정 링크를 유지하도록 가져오기 옵션을 지정한다.
    path = directory / "mycobot.urdf"
    logger.info("event=download_urdf revision=%s path=%s", REVISION, URDF)
    urlretrieve(f"{SOURCE}/{URDF}", path)
    tree = ET.parse(path)
    robot = tree.getroot()
    ET.SubElement(
        ET.SubElement(robot, "mujoco"),
        "compiler",
        discardvisual="true",
        fusestatic="false",
        strippath="false",
    )
    # 여러 링크가 참조하는 메시도 한 번만 변환하도록 원본 경로별로 이름을 정한다.
    meshes = list(robot.iter("mesh"))
    sources = {mesh.attrib["filename"].removeprefix("package://") for mesh in meshes}
    converted = {source: f"mesh_{i}.obj" for i, source in enumerate(sorted(sources))}

    def download_and_convert_mesh(source: str) -> None:
        """COLLADA 메시를 내려받아 단위 정보를 반영한 OBJ로 저장한다."""
        obj = directory / converted[source]
        dae = obj.with_suffix(".dae")
        logger.debug("event=convert_mesh source=%s output=%s", source, obj.name)
        urlretrieve(f"{SOURCE}/{source}", dae)
        unit = ET.parse(dae).find("c:asset/c:unit", COLLADA_NS)
        geometry = trimesh.load_scene(dae).to_geometry()
        if unit is not None:
            geometry.apply_scale(float(unit.attrib["meter"]))
        geometry.export(obj)

    # 메시 변환을 병렬로 완료한 뒤 URDF가 로컬 OBJ를 참조하도록 경로를 바꾼다.
    with ThreadPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(download_and_convert_mesh, sorted(sources)):
            pass
    for mesh in meshes:
        source = mesh.attrib["filename"].removeprefix("package://")
        mesh.set("filename", converted[source])
    tree.write(path, encoding="utf-8")
    return path, robot


def check_kinematics(model: mujoco.MjModel, robot: ET.Element) -> None:
    """관절과 메시 수를 확인하고 관절 위치를 설정해 그리퍼와 손가락의 움직임을 검사한다.

    model은 MuJoCo로 불러온 모델이고, robot은 URDF의 관절 연동 정보가 담긴 XML 루트다.
    """
    # URDF에서 팔 관절과 그리퍼 종속 관절을 찾아 가져온 모델의 구성과 대조한다.
    data = mujoco.MjData(model)
    joints = robot.findall("joint")
    arm = [
        joint.attrib["name"]
        for joint in joints
        if joint.get("type") == "revolute"
        and joint.find("mimic") is None
        and joint.get("name") != DRIVE
    ]
    mimics = [
        (joint.attrib["name"], mimic)
        for joint in joints
        if (mimic := joint.find("mimic")) is not None
    ]
    if (len(arm), len(mimics), model.njnt, model.nmesh) != (6, 5, 12, 15):
        raise RuntimeError("Unexpected arm, gripper joint, or mesh count")

    def set_joint(name: str, angle: float) -> None:
        """라디안 단위의 각도가 관절 범위 안에 있으면 해당 관절의 qpos에 기록한다."""
        joint_id = model.joint(name).id
        low, high = model.jnt_range[joint_id]
        if not low <= angle <= high:
            raise RuntimeError(f"Test angle outside limits: {name}={angle}")
        data.qpos[model.jnt_qposadr[joint_id]] = angle

    # 팔의 첫 관절을 회전시켜 그리퍼 베이스의 방향이 달라지는지 확인한다.
    mujoco.mj_forward(model, data)
    base = data.body("gripper_base")
    before = base.xmat.copy()
    set_joint(arm[0], 0.20)
    mujoco.mj_forward(model, data)
    if dist(before, base.xmat) <= 1e-6:
        raise RuntimeError("Arm joint did not change gripper orientation")

    fingers = ("gripper_left1", "gripper_right1")

    def move_gripper(angle: float) -> tuple[float, float, float]:
        """구동·종속 관절의 각도를 설정하고 왼쪽 손가락 위치에서 오른쪽 위치를 뺀 벡터를 반환한다."""
        set_joint(DRIVE, angle)
        for name, mimic in mimics:
            if mimic.attrib["joint"] != DRIVE:
                raise RuntimeError(f"Unexpected mimic driver for {name}")
            multiplier = float(mimic.get("multiplier", "1"))
            offset = float(mimic.get("offset", "0"))
            set_joint(name, angle * multiplier + offset)
        mujoco.mj_forward(model, data)
        return tuple(data.body(fingers[0]).xpos - data.body(fingers[1]).xpos)

    # 두 구동 각도에서 손가락 사이의 상대 위치가 달라지는지 확인한다.
    if dist(move_gripper(-0.40), move_gripper(0.10)) <= 1e-6:
        raise RuntimeError("Gripper joint positions did not change relative finger position")

    print(f"PASS: {len(arm)} arm joints, {len(mimics) + 1} gripper joints, {model.nmesh} meshes")
    print("PASS: arm rotation and coupled finger poses change when qpos is set")
    print(f"Imported control: actuators={model.nu}, equality_constraints={model.neq}")
    print("NOT TESTED: commanded actuation, bottle contact, lift")


def main() -> None:
    """임시 디렉터리에서 제조사 모델을 준비하고 기구학 검사를 실행한다."""
    with TemporaryDirectory(prefix="mycobot-smoke-") as scratch:
        path, robot = download_and_prepare_urdf(Path(scratch))
        check_kinematics(mujoco.MjModel.from_xml_path(str(path)), robot)


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
