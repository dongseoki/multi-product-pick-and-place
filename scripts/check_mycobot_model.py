"""지정된 리비전의 제조사 모델을 MuJoCo로 가져와 기구학을 점검한다."""

import logging
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from xml.etree import ElementTree as ET

import mujoco

logger: logging.Logger = logging.getLogger(__name__)
REVISION: str = "25bec49559ba119395f4d335d3da230bdad494d8"
SOURCE: str = f"https://raw.githubusercontent.com/elephantrobotics/mycobot_ros2/{REVISION}"
URDF: str = "mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf"
COLLADA_NS: dict[str, str] = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
DRIVE: str = "gripper_controller"

# 동시에 내려받아 변환할 메시 파일 수
MESH_WORKERS: int = 5
# 이 모델에 있어야 할 팔 관절, 그리퍼 연동 관절, 전체 관절, 메시의 수
EXPECTED_COUNTS: tuple[int, int, int, int] = (6, 5, 12, 15)
# 자세가 달라졌다고 볼 최소 차이. 계산 오차보다 충분히 크게 둔다.
MIN_POSE_CHANGE: float = 1e-6
# 움직임을 확인할 때 넣어 볼 각도(rad). 모두 관절이 움직일 수 있는 범위 안에 있다.
ARM_TEST_ANGLE_RAD: float = 0.20
GRIPPER_TEST_ANGLES_RAD: tuple[float, float] = (-0.40, 0.10)


def mesh_source_path(mesh: ET.Element) -> str:
    """URDF의 메시 항목에서 제조사 저장소 안의 파일 경로를 꺼낸다.

    Args:
        mesh: 로봇 부품의 겉모양 파일을 가리키는 URDF의 `<mesh>` 항목.
            예: `ET.fromstring('<mesh filename="package://a/b.dae"/>')`(단순하게 만든 예시).

    Returns:
        앞의 `package://`를 뺀 경로. 예: 위의 예시를 넣으면 `"a/b.dae"`다.

    Raises:
        KeyError: 메시 항목에 파일 이름이 없는 경우.
    """
    return mesh.attrib["filename"].removeprefix("package://")


def download_and_convert_mesh(source: str, obj: Path) -> None:
    """부품 모양 파일(메시) 하나를 내려받아 MuJoCo가 읽는 OBJ 형식으로 바꾼다.

    원본 COLLADA(.dae) 파일마다 길이 단위가 다를 수 있어 미터로 맞춘 뒤 저장한다.

    Args:
        source: 제조사 저장소 안의 메시 경로.
            예: `"mycobot_description/urdf/part.dae"`(단순하게 만든 예시).
        obj: 변환한 파일을 저장할 경로. 예: `Path("/tmp/robot/mesh_0.obj")`.

    Raises:
        URLError: 인터넷에 연결할 수 없거나 파일이 없어 내려받지 못한 경우.
    """
    import trimesh

    dae = obj.with_suffix(".dae")
    logger.debug("event=convert_mesh source=%s output=%s", source, obj.name)
    urlretrieve(f"{SOURCE}/{source}", dae)
    unit = ET.parse(dae).find("c:asset/c:unit", COLLADA_NS)
    geometry = trimesh.load_scene(dae).to_geometry()
    if unit is not None:
        geometry.apply_scale(float(unit.attrib["meter"]))
    geometry.export(obj)


def download_and_prepare_urdf(directory: Path) -> tuple[Path, ET.Element]:
    """제조사의 로봇 설명 파일과 부품 모양을 내려받아 MuJoCo가 읽을 수 있게 준비한다.

    URDF는 로봇의 부품과 관절이 어떻게 이어졌는지 적은 XML 파일이다.

    Args:
        directory: 파일을 저장할 폴더. 미리 만들어 두어야 한다.
            예: `Path("/tmp/robot")`.

    Returns:
        `(고친 URDF의 경로, URDF의 최상위 XML 요소)`. 뒤의 값으로 관절 연결 관계를 읽는다.
        예: 경로는 `Path("/tmp/robot/mycobot.urdf")`이고, 같은 폴더에
        `mesh_0.obj`부터 `mesh_14.obj`까지 만들어진다.

    Raises:
        URLError: 인터넷에 연결할 수 없거나 파일이 없어 내려받지 못한 경우.
        ModuleNotFoundError: 모양 변환에 쓰는 `trimesh`가 설치되지 않은 경우.
    """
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
    sources = sorted({mesh_source_path(mesh) for mesh in meshes})
    converted = {source: f"mesh_{i}.obj" for i, source in enumerate(sources)}

    # 메시 변환을 병렬로 완료한 뒤 URDF가 로컬 OBJ를 참조하도록 경로를 바꾼다.
    outputs = [directory / converted[source] for source in sources]
    with ThreadPoolExecutor(max_workers=MESH_WORKERS) as pool:
        # 결과를 끝까지 꺼내야 작업 중에 난 예외가 이곳으로 전달된다.
        for _ in pool.map(download_and_convert_mesh, sources, outputs):
            pass
    for mesh in meshes:
        mesh.set("filename", converted[mesh_source_path(mesh)])
    tree.write(path, encoding="utf-8")
    return path, robot


def find_arm_and_mimic_joints(robot: ET.Element) -> tuple[list[str], list[tuple[str, ET.Element]]]:
    """URDF에서 팔 관절과 그리퍼를 따라 움직이는 관절을 골라낸다.

    Args:
        robot: URDF의 최상위 XML 요소.
            예: `download_and_prepare_urdf(directory)`가 돌려준 두 번째 값.

    Returns:
        `(팔 관절 이름 목록, 연동 관절 목록)`. 연동 관절은 `(이름, 연동 규칙)` 쌍이며,
        다른 관절이 돌 때 정해진 비율로 함께 도는 관절이다.
        예: 팔 관절은 `"joint2_to_joint1"`부터 6개, 연동 관절은
        `"gripper_base_to_gripper_left2"`를 포함해 5개다.
    """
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
    return arm, mimics


def set_joint_angle(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, angle_rad: float,
) -> None:
    """관절 하나를 주어진 각도로 놓는다. 움직일 수 있는 범위를 넘으면 거부한다.

    Args:
        model: 관절의 움직임 범위를 읽을 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("mycobot.urdf")`.
        data: 각도를 써넣을 시뮬레이션 상태. 예: `mujoco.MjData(model)`.
        name: 움직일 관절의 이름. 예: `"joint2_to_joint1"`은 팔의 첫 관절이다.
        angle_rad: 관절의 각도(rad). 예: `0.20`은 약 11.5도다.

    Raises:
        RuntimeError: 각도가 관절의 움직임 범위를 벗어난 경우.
        KeyError: 모델에 그 이름의 관절이 없는 경우.
    """
    joint_id = model.joint(name).id
    lower_rad, upper_rad = model.jnt_range[joint_id]
    if not lower_rad <= angle_rad <= upper_rad:
        raise RuntimeError(f"Test angle outside limits: {name}={angle_rad}")
    data.qpos[model.jnt_qposadr[joint_id]] = angle_rad


def check_arm_turns_gripper(
    model: mujoco.MjModel, data: mujoco.MjData, first_arm_joint: str,
) -> None:
    """팔의 첫 관절을 돌리면 그리퍼의 방향도 바뀌는지 확인한다.

    Args:
        model: 검사할 로봇의 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("mycobot.urdf")`.
        data: 자세를 바꿔 볼 시뮬레이션 상태. 예: `mujoco.MjData(model)`.
        first_arm_joint: 돌려 볼 관절의 이름. 예: `"joint2_to_joint1"`.

    Raises:
        RuntimeError: 관절을 돌려도 그리퍼의 방향이 그대로인 경우.
    """
    mujoco.mj_forward(model, data)
    base = data.body("gripper_base")
    rotation_before = base.xmat.copy()
    set_joint_angle(model, data, first_arm_joint, ARM_TEST_ANGLE_RAD)
    mujoco.mj_forward(model, data)
    if dist(rotation_before, base.xmat) <= MIN_POSE_CHANGE:
        raise RuntimeError("Arm joint did not change gripper orientation")


def finger_offset_at(
    model: mujoco.MjModel, data: mujoco.MjData, mimics: list[tuple[str, ET.Element]], drive_rad: float,
) -> tuple[float, float, float]:
    """그리퍼를 주어진 각도로 움직이고 두 손가락이 서로 얼마나 떨어졌는지 구한다.

    Args:
        model: 검사할 로봇의 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("mycobot.urdf")`.
        data: 자세를 바꿔 볼 시뮬레이션 상태. 예: `mujoco.MjData(model)`.
        mimics: 그리퍼를 따라 움직이는 관절의 `(이름, 연동 규칙)` 목록.
            예: `find_arm_and_mimic_joints(robot)`가 돌려준 두 번째 값.
        drive_rad: 그리퍼를 여닫는 구동 관절의 각도(rad). 예: `-0.40`은 닫는 쪽이다.

    Returns:
        왼쪽 손가락 위치에서 오른쪽 손가락 위치를 뺀 `(x, y, z)` 거리(m).
        예: `(0.03, 0.0, 0.0)`이면 x 방향으로 3 cm 떨어져 있다(단순하게 만든 예시).

    Raises:
        RuntimeError: 연동 관절이 그리퍼 구동 관절이 아닌 다른 관절을 따르거나,
            각도가 움직임 범위를 벗어난 경우.
    """
    set_joint_angle(model, data, DRIVE, drive_rad)
    for name, mimic in mimics:
        if mimic.attrib["joint"] != DRIVE:
            raise RuntimeError(f"Unexpected mimic driver for {name}")
        multiplier = float(mimic.get("multiplier", "1"))
        offset_rad = float(mimic.get("offset", "0"))
        set_joint_angle(model, data, name, drive_rad * multiplier + offset_rad)
    mujoco.mj_forward(model, data)
    return tuple(data.body("gripper_left1").xpos - data.body("gripper_right1").xpos)


def check_kinematics(model: mujoco.MjModel, robot: ET.Element) -> None:
    """가져온 로봇의 부품 수가 맞고, 관절을 돌리면 손과 손가락이 움직이는지 검사한다.

    관절 각도만 직접 바꿔 보는 검사다. 모터의 힘이나 병과의 접촉은 확인하지 않는다.

    Args:
        model: 검사할 로봇의 MuJoCo 모델.
            예: `mujoco.MjModel.from_xml_path("mycobot.urdf")`.
        robot: URDF의 최상위 XML 요소. 관절이 함께 움직이는 규칙을 읽는다.
            예: `download_and_prepare_urdf(directory)`가 돌려준 두 번째 값.

    Raises:
        RuntimeError: 관절이나 메시의 수가 다르거나, 관절을 돌려도 그리퍼 또는
            손가락이 움직이지 않는 경우.
    """
    data = mujoco.MjData(model)
    arm, mimics = find_arm_and_mimic_joints(robot)
    if (len(arm), len(mimics), model.njnt, model.nmesh) != EXPECTED_COUNTS:
        raise RuntimeError("Unexpected arm, gripper joint, or mesh count")

    check_arm_turns_gripper(model, data, arm[0])
    # 두 구동 각도에서 손가락 사이의 상대 위치가 달라지는지 확인한다.
    closed, opened = (finger_offset_at(model, data, mimics, angle) for angle in GRIPPER_TEST_ANGLES_RAD)
    if dist(closed, opened) <= MIN_POSE_CHANGE:
        raise RuntimeError("Gripper joint positions did not change relative finger position")

    print(f"PASS: {len(arm)} arm joints, {len(mimics) + 1} gripper joints, {model.nmesh} meshes")
    print("PASS: arm rotation and coupled finger poses change when qpos is set")
    print(f"Imported control: actuators={model.nu}, equality_constraints={model.neq}")
    print("NOT TESTED: commanded actuation, bottle contact, lift")


def main() -> None:
    """임시 폴더에 제조사 모델을 준비하고 관절과 손가락의 움직임을 검사한다.

    Raises:
        URLError: 제조사 파일을 내려받지 못한 경우.
        RuntimeError: 모델이 검사 기준을 통과하지 못한 경우.
    """
    with TemporaryDirectory(prefix="mycobot-smoke-") as scratch:
        path, robot = download_and_prepare_urdf(Path(scratch))
        check_kinematics(mujoco.MjModel.from_xml_path(str(path)), robot)


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
