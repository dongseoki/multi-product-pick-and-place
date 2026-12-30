"""지정된 리비전의 myCobot 모델로 병목 파지, 들어 올리기, 유지 동작을 한 차례 시뮬레이션한다."""

import logging
from argparse import ArgumentParser
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import cos, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from check_mycobot_model import DRIVE, download_and_prepare_urdf

logger: logging.Logger = logging.getLogger(__name__)

# 병 한 개를 시험할 때 사용하는 팔 자세. 제조사 관절 순서대로 라디안 값을 나열한다.
START: tuple[float, ...] = (-0.00625177, -1.62534365, 2.17351433, -0.55637027, 0.00625150, -0.00005529)
LIFT: tuple[float, ...] = (-0.00625419, -1.36386027, 1.88549590, -0.52983521, 0.00625395, -0.00005531)
# 그리퍼가 열린 상태와 닫힌 상태의 구동 관절 각도(rad)
OPEN: float = 0.15
CLOSED: float = -0.50

# 시험 일정(초): 닫기 → 들어 올리기 → 유지 순서로 진행한다.
TIMESTEP_S: float = 0.001
CLOSE_START_S: float = 0.20
CLOSE_DURATION_S: float = 0.55
LIFT_START_S: float = 0.95
LIFT_DURATION_S: float = 0.85
HOLD_START_S: float = 1.8
END_S: float = 2.3
# 유지하는 동안 병이 처음보다 이만큼(m) 이상 올라가 있어야 통과한다.
MIN_LIFT_M: float = 0.020

FINGERS: set[str] = {"gripper_left1", "gripper_right1"}
FINGER_LINKS: set[str] = {f"gripper_{side}{index}" for side in ("left", "right") for index in (1, 2, 3)}
ALLOWED_SECONDARY_PARTS: set[str] = {"bottle_cap", "bottle_shoulder"}
BOTTLE: str = "bottle_target"
NECK: str = "bottle_neck"

# 구동 관절을 포함해 함께 움직이는 그리퍼 관절 수
GRIPPER_JOINT_COUNT: int = 6
# 그리퍼 고정부에서 본 두 손가락 패드의 가운데 위치(m)
GRIP_CENTER_IN_HAND_M: tuple[float, float, float] = (-0.00062, 0.054, -0.0085)
# 병 바닥에서 병목 가운데까지의 높이(m)
NECK_CENTER_HEIGHT_M: float = 0.130
# 받침대 두께의 절반(m)
SUPPORT_HALF_HEIGHT_M: float = 0.010
# 병 어깨의 둥근 면을 흉내 낼 다각형의 변 수
SHOULDER_SEGMENTS: int = 32

# 목표 각도를 따라가게 하는 모터 설정. kp는 당기는 세기, kv는 흔들림을 줄이는 세기,
# forcerange는 낼 수 있는 토크(N·m)의 범위다.
ARM_ACTUATOR: dict[str, str] = {"kp": "300", "kv": "3", "forcerange": "-12 12"}
GRIPPER_ACTUATOR: dict[str, str] = {"kp": "20", "kv": "0.25", "forcerange": "-1 1"}

# 재생 설정: 기록 간격(스텝), 느리게 보여 줄 배율, 앞뒤에서 멈출 시간(초), 화면 갱신 간격(초)
REPLAY_RECORD_STEPS: int = 10
REPLAY_SLOWDOWN: int = 4
REPLAY_PAUSE_BEFORE_S: float = 1.0
REPLAY_PAUSE_AFTER_S: float = 2.0
REPLAY_FRAME_S: float = 1 / 60

# 그리퍼 관절 이름마다 `(배율, 더할 각도 rad)`를 담는다.
Coupling = dict[str, tuple[float, float]]
# 재생할 한 순간의 `(시각 초, 관절 위치, 관절 속도)`
ReplayFrame = tuple[float, np.ndarray, np.ndarray]


def format_vector(numbers: Iterable[object]) -> str:
    """숫자들을 MuJoCo XML에 적는 방식대로 공백으로 이어 붙인다.

    Args:
        numbers: 이어 붙일 숫자들. 예: `(0.1, 0.2, 0.3)`.

    Returns:
        공백으로 구분한 문자열. 예: 위의 예시를 넣으면 `"0.1 0.2 0.3"`이다.
    """
    return " ".join(map(str, numbers))


def add_actuators_and_couplings(root: ET.Element, source: ET.Element) -> tuple[list[str], Coupling]:
    """모델에 모터를 달고, 그리퍼 관절들이 함께 움직이게 하는 규칙을 넣는다.

    Args:
        root: 모터와 규칙을 추가할 MuJoCo XML의 최상위 요소. 내용이 직접 바뀐다.
            예: `ET.parse("mycobot.xml").getroot()`.
        source: 관절 연결 관계가 적힌 원본 URDF의 최상위 요소.
            예: `download_and_prepare_urdf(directory)`가 돌려준 두 번째 값.

    Returns:
        `(팔 관절 이름 목록, 그리퍼 연동표)`. 연동표는 관절마다 `(배율, 더할 각도 rad)`를 담는다.
        예: 팔 관절은 `"joint2_to_joint1"`부터 6개이고, 연동표에는
        `{"gripper_controller": (1.0, 0.0), "gripper_left3_to_gripper_left1": (-1.0, 0.0), ...}`가 담긴다.

    Raises:
        RuntimeError: 연동 관절이 그리퍼 구동 관절이 아닌 다른 관절을 따르거나,
            팔 또는 그리퍼의 관절 수가 예상과 다른 경우.
    """
    # 최신 URDF 가져오기에서 생성한 mimic 제약을 같은 관절 쌍으로 재사용한다.
    actuators = ET.SubElement(root, "actuator")
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    imported_couplings = {
        (constraint.get("joint1"), constraint.get("joint2")): constraint
        for constraint in equality.findall("joint")
    }

    # 독립 관절에는 위치 제어기를 달고 종속 관절에는 구동 관절을 따르는 제약을 건다.
    arm: list[str] = []
    coupled: Coupling = {DRIVE: (1.0, 0.0)}
    for joint in source.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        name = joint.attrib["name"]
        mimic = joint.find("mimic")
        if mimic is None:
            if name != DRIVE:
                arm.append(name)
            settings = GRIPPER_ACTUATOR if name == DRIVE else ARM_ACTUATOR
            ET.SubElement(actuators, "position", name=name, joint=name, **settings)
            continue
        if mimic.attrib["joint"] != DRIVE:
            raise RuntimeError(f"Unexpected coupling on {name}")
        multiplier = float(mimic.get("multiplier", "1"))
        offset_rad = float(mimic.get("offset", "0"))
        coupled[name] = (multiplier, offset_rad)
        constraint = imported_couplings.get((name, DRIVE))
        if constraint is None:
            constraint = ET.SubElement(equality, "joint", joint1=name, joint2=DRIVE)
        constraint.set("polycoef", format_vector((offset_rad, multiplier, 0, 0, 0)))
        constraint.set("solref", "0.004 1")

    if len(arm) != len(START) or len(coupled) != GRIPPER_JOINT_COUNT:
        raise RuntimeError("Unexpected arm or gripper joint count")
    return arm, coupled


def bottle_bottom_at_start(model: mujoco.MjModel, arm: list[str]) -> np.ndarray:
    """시작 자세에서 두 손가락 사이에 병목이 오도록 병 바닥의 위치를 정한다.

    Args:
        model: 병을 넣기 전의 로봇 모델. 예: `mujoco.MjModel.from_xml_path("mycobot.urdf")`.
        arm: 팔 관절 6개의 이름. 예: `["joint2_to_joint1", "joint3_to_joint2", ...]`.

    Returns:
        병 바닥의 `[x, y, z]` 위치(m). 로봇 바닥의 가운데가 원점이다.
        예: 현재 시작 자세에서는 약 `[0.194, -0.064, 0.142]`다.
    """
    data = mujoco.MjData(model)
    for name, angle_rad in zip(arm, START, strict=True):
        data.joint(name).qpos[0] = angle_rad
    mujoco.mj_forward(model, data)
    hand = data.body("gripper_base")
    bottom = hand.xpos + hand.xmat.reshape(3, 3) @ GRIP_CENTER_IN_HAND_M
    bottom[2] -= NECK_CENTER_HEIGHT_M
    return bottom


def configure_physics(root: ET.Element, world: ET.Element) -> None:
    """시뮬레이션 계산 방식을 정하고, 로봇의 중력과 충돌 규칙을 설정한다.

    Args:
        root: 계산 방식을 추가할 MuJoCo XML의 최상위 요소.
            예: `ET.parse("mycobot.xml").getroot()`.
        world: 로봇 부품이 들어 있는 `<worldbody>` 요소. 예: `root.find("worldbody")`.
    """
    ET.SubElement(
        root, "option", timestep=str(TIMESTEP_S), integrator="implicitfast",
        iterations="80", cone="elliptic",
    )
    # 로봇 무게는 상쇄해 팔이 스스로 처지지 않게 한다.
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    # 로봇의 자체 충돌을 제외하고 로봇과 병·받침대 사이의 접촉을 검사한다.
    for geom in world.iter("geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "6")


def add_support(world: ET.Element, bottle_bottom: np.ndarray) -> None:
    """병 바로 아래에 병을 올려 둘 받침대를 놓는다.

    Args:
        world: 받침대를 추가할 `<worldbody>` 요소. 예: `root.find("worldbody")`.
        bottle_bottom: 병 바닥의 `[x, y, z]` 위치(m). 받침대의 윗면이 이 높이에 온다.
            예: `np.array([0.194, -0.064, 0.142])`.
    """
    x, y, z = bottle_bottom
    ET.SubElement(
        world, "geom", name="support", type="box", size="0.035 0.035 0.010",
        pos=format_vector((x, y, z - SUPPORT_HALF_HEIGHT_M)),
        contype="4", conaffinity="2",
    )


def add_bottle(world: ET.Element, asset: ET.Element, bottle_bottom: np.ndarray) -> None:
    """몸통, 어깨, 병목, 뚜껑으로 나눈 병을 놓는다.

    부위를 나누면 로봇이 병의 어디에 닿았는지 구분할 수 있다.

    Args:
        world: 병을 추가할 `<worldbody>` 요소. 예: `root.find("worldbody")`.
        asset: 어깨의 모양을 추가할 `<asset>` 요소. 예: `root.find("asset")`.
        bottle_bottom: 병 바닥을 놓을 `[x, y, z]` 위치(m).
            예: `np.array([0.194, -0.064, 0.142])`.
    """
    # 어깨는 아래가 넓고 위가 좁은 모양이라 두 원의 점들로 직접 만든다.
    shoulder = (
        (radius * cos(tau * i / SHOULDER_SEGMENTS), radius * sin(tau * i / SHOULDER_SEGMENTS), z)
        for radius, z in ((0.025, -0.005), (0.012, 0.005)) for i in range(SHOULDER_SEGMENTS)
    )
    ET.SubElement(
        asset, "mesh", name="shoulder_taper",
        vertex=format_vector(value for point in shoulder for value in point),
    )
    bottle = ET.SubElement(world, "body", name=BOTTLE, pos=format_vector(bottle_bottom))
    ET.SubElement(bottle, "freejoint", name="bottle_free")
    for name, center, mass, shape in (
        ("bottle_body", "0.055", "0.110", {"type": "cylinder", "size": "0.025 0.055"}),
        ("bottle_shoulder", "0.115", "0.010", {"type": "mesh", "mesh": "shoulder_taper"}),
        (NECK, "0.130", "0.020", {"type": "cylinder", "size": "0.012 0.010"}),
        ("bottle_cap", "0.145", "0.010", {"type": "cylinder", "size": "0.015 0.005"}),
    ):
        ET.SubElement(
            bottle, "geom", name=name, pos=f"0 0 {center}", mass=mass,
            contype="2", conaffinity="5", friction="0.8 0.005 0.001", condim="4", **shape,
        )


def configure_model(urdf: Path, source: ET.Element) -> tuple[mujoco.MjModel, list[str], Coupling]:
    """제조사 로봇에 모터, 그리퍼 연동, 병, 받침대를 더해 시험할 장면을 만든다.

    완성한 장면은 URDF와 같은 이름의 `.xml` 파일로도 저장한다.

    Args:
        urdf: MuJoCo가 읽을 수 있게 준비한 URDF의 경로. 예: `Path("/tmp/robot/mycobot.urdf")`.
        source: 그 URDF의 최상위 XML 요소.
            예: `download_and_prepare_urdf(directory)`가 돌려준 두 번째 값.

    Returns:
        `(모델, 팔 관절 이름 목록, 그리퍼 연동표)`.
        예: 모델에는 모터 7개가 있고, 팔 관절은 6개, 연동표의 관절도 6개다.

    Raises:
        RuntimeError: 모델에 필요한 구역이 없거나 관절 구성이 예상과 다른 경우.
    """
    # URDF를 불러온 뒤 장면과 제어 설정을 편집할 수 있게 MuJoCo XML로 저장한다.
    raw = mujoco.MjModel.from_xml_path(str(urdf))
    xml = urdf.with_suffix(".xml")
    mujoco.mj_saveLastXML(str(xml), raw)
    tree = ET.parse(xml)
    root = tree.getroot()
    world = root.find("worldbody")
    asset = root.find("asset")
    if world is None or asset is None:
        raise RuntimeError("Imported model must have a worldbody and mesh assets")

    # 로봇을 먼저 완성한 뒤 받침대와 병을 넣어야 로봇에만 중력·충돌 설정이 적용된다.
    arm, coupled = add_actuators_and_couplings(root, source)
    bottle_bottom = bottle_bottom_at_start(raw, arm)
    configure_physics(root, world)
    add_support(world, bottle_bottom)
    add_bottle(world, asset, bottle_bottom)

    # 고친 XML을 다시 읽어 관절 연동이 빠짐없이 들어갔는지 확인한다.
    tree.write(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    if model.neq != len(coupled) - 1:
        raise RuntimeError(f"Unexpected gripper coupling count: {model.neq}")
    return model, arm, coupled


def is_finger_neck_contact(part: str, link: str) -> bool:
    """병을 잡기로 한 두 손가락 중 하나가 병목에 닿았는지 확인한다.

    Args:
        part: 병에서 닿은 부분의 이름. 예: `"bottle_neck"`은 병목이다.
        link: 병에 닿은 로봇 부품의 이름. 예: `"gripper_left1"`은 왼쪽 손가락이다.

    Returns:
        올바른 병목 접촉이면 `True`, 아니면 `False`.
        예: 위의 두 예시를 넣으면 `True`, `part`가 `"bottle_body"`이면 `False`다.
    """
    return part == NECK and link in FINGERS


@dataclass
class Trial:
    """한 차례 시험에서 들어 올린 높이, 유지 구간의 상태, 최초 접촉 시각을 기록한다.

    Attributes:
        peak_lift_m: 시험 전체에서 병이 가장 높이 올라간 높이(m). 예: `0.0298`은 약 3 cm다.
        hold_lift_m: 유지하는 동안 병이 가장 낮았을 때의 높이(m). 예: `0.0294`.
        two_finger_hold: 유지하는 동안 두 손가락이 모두 병목에 닿아 있던 스텝 수. 예: `500`.
        hold_steps: 유지 구간의 전체 스텝 수. 예: `500`은 0.5초다.
        support_hold_steps: 유지하는 동안 병이 받침대에 닿아 있던 스텝 수. 예: `0`.
        allowed_secondary: 허용한 접촉과 처음 닿은 시각(초).
            예: `{("bottle_cap", "gripper_right1"): 0.551}`.
        forbidden: 금지한 접촉과 처음 닿은 시각(초).
            예: `{("bottle_body", "gripper_right1"): 0.1}`(단순하게 만든 예시).
    """

    peak_lift_m: float = 0.0
    hold_lift_m: float = float("inf")
    two_finger_hold: int = 0
    hold_steps: int = 0
    support_hold_steps: int = 0
    allowed_secondary: dict[tuple[str, str], float] = field(default_factory=dict)
    forbidden: dict[tuple[str, str], float] = field(default_factory=dict)

    def record_contact(self, part: str, link: str, time_s: float) -> bool:
        """로봇이 병에 닿은 것을 기록하고, 올바르게 잡은 접촉인지 알려 준다.

        병목을 손가락으로 잡은 접촉이 아니면 허용 또는 금지로 나누어 적는다.

        Args:
            part: 병에서 닿은 부분의 이름. 예: `"bottle_cap"`은 뚜껑이다.
            link: 병에 닿은 로봇 부품의 이름. 예: `"gripper_left1"`.
            time_s: 닿은 시각(초). 예: `0.1`은 시험을 시작하고 0.1초 뒤다.

        Returns:
            지정한 손가락이 병목에 닿았으면 `True`, 그 밖의 접촉이면 `False`.
            예: 위의 예시는 뚜껑에 닿은 것이라 `False`이고 허용 목록에 적힌다.
        """
        if is_finger_neck_contact(part, link):
            return True
        self.record_secondary_or_forbidden_contact(part, link, time_s)
        return False

    def record_secondary_or_forbidden_contact(self, part: str, link: str, time_s: float) -> None:
        """병목을 잡은 것이 아닌 접촉을 허용과 금지로 나누어 적는다.

        같은 접촉이 여러 번 생겨도 처음 닿은 시각만 남긴다.

        Args:
            part: 병에서 닿은 부분의 이름. 예: `"bottle_body"`는 몸통이라 금지된다.
            link: 병에 닿은 로봇 부품의 이름. 예: `"gripper_right1"`.
            time_s: 닿은 시각(초). 예: `0.1`.
        """
        if part in ALLOWED_SECONDARY_PARTS and link in FINGER_LINKS:
            self.allowed_secondary.setdefault((part, link), time_s)
        else:
            self.forbidden.setdefault((part, link), time_s)

    @property
    def passed(self) -> bool:
        """병을 제대로 잡고 들어 올렸는지 최종 판정한다.

        Returns:
            아래를 모두 만족하면 `True`, 하나라도 어긋나면 `False`다.
            금지 접촉이 없고, 유지하는 내내 두 손가락이 병목에 닿아 있으며, 병이
            받침대에서 떨어져 2 cm 이상 올라가 있어야 한다.
            예: 유지 중 가장 낮은 높이가 `0.0294`(2.94 cm)이면 높이 조건을 만족한다.
        """
        return (
            not self.forbidden
            and self.hold_steps > 0
            and self.two_finger_hold == self.hold_steps
            and self.support_hold_steps == 0
            and self.hold_lift_m >= MIN_LIFT_M
        )


def start_pose_data(model: mujoco.MjModel, arm: list[str], coupled: Coupling) -> mujoco.MjData:
    """팔을 시작 자세에 놓고 그리퍼를 연 시뮬레이션 상태를 만든다.

    Args:
        model: 시험할 장면의 MuJoCo 모델. 예: `configure_model(urdf, source)`의 첫 번째 값.
        arm: 팔 관절 6개의 이름. 예: `["joint2_to_joint1", "joint3_to_joint2", ...]`.
        coupled: 그리퍼 관절마다 `(배율, 더할 각도 rad)`를 담은 연동표.
            예: `{"gripper_controller": (1.0, 0.0), ...}`.

    Returns:
        물체의 위치와 접촉까지 계산한 시작 상태. 예: `data.time`은 `0.0`이다.
    """
    data = mujoco.MjData(model)
    for name, angle_rad in zip(arm, START, strict=True):
        data.joint(name).qpos[0] = angle_rad
    for name, (multiplier, offset_rad) in coupled.items():
        data.joint(name).qpos[0] = OPEN * multiplier + offset_rad
    mujoco.mj_forward(model, data)
    return data


def record_bottle_contacts(
    model: mujoco.MjModel, data: mujoco.MjData, trial: Trial,
) -> tuple[set[str], bool]:
    """지금 병에 닿은 것을 모두 살펴 기록하고, 잡은 손가락과 받침대 접촉을 알려 준다.

    Args:
        model: 시험 중인 장면의 MuJoCo 모델. 예: `configure_model(urdf, source)`의 첫 번째 값.
        data: 접촉을 읽을 현재 상태. 예: `mujoco.mj_step(model, data)`를 마친 `data`.
        trial: 접촉을 적을 시험 기록. 예: `Trial()`.

    Returns:
        `(병목에 닿은 손가락 이름들, 병이 받침대에 닿았는지 여부)`.
        예: 병을 들고 있으면 `({"gripper_left1", "gripper_right1"}, False)`다.
    """
    bottle_id = model.body(BOTTLE).id
    support_id = model.geom("support").id
    fingers: set[str] = set()
    supported = False
    for contact in data.contact:
        geom_a, geom_b = contact.geom
        body_a, body_b = model.geom_bodyid[[geom_a, geom_b]]
        if bottle_id not in (body_a, body_b):
            continue
        # 항상 geom_a가 병이 되도록 순서를 맞춘다.
        if body_b == bottle_id:
            geom_a, geom_b = geom_b, geom_a
        if geom_b == support_id:
            supported = True
            continue
        part = model.geom(geom_a).name
        link = model.body(model.geom_bodyid[geom_b]).name
        if trial.record_contact(part, link, data.time):
            fingers.add(link)
    return fingers, supported


def observe_bottle(
    model: mujoco.MjModel, data: mujoco.MjData, trial: Trial, initial_height_m: float, *, holding: bool,
) -> None:
    """지금 병의 높이와 접촉을 시험 기록에 더한다.

    Args:
        model: 시험 중인 장면의 MuJoCo 모델. 예: `configure_model(urdf, source)`의 첫 번째 값.
        data: 병의 위치와 접촉을 읽을 현재 상태. 예: `mujoco.mj_step(model, data)`를 마친 `data`.
        trial: 결과를 더할 시험 기록. 예: `Trial()`.
        initial_height_m: 시험을 시작할 때 병 바닥의 높이(m). 예: `0.142`.
        holding: 지금이 병을 들고 버티는 구간이면 `True`. 예: 1.8초부터 `True`다.
    """
    fingers, supported = record_bottle_contacts(model, data, trial)
    lift_m = data.body(BOTTLE).xpos[2] - initial_height_m
    trial.peak_lift_m = max(trial.peak_lift_m, lift_m)
    if not holding:
        return
    trial.hold_lift_m = min(trial.hold_lift_m, lift_m)
    trial.hold_steps += 1
    trial.two_finger_hold += fingers == FINGERS
    trial.support_hold_steps += supported


def progress(time_s: float, start_s: float, duration_s: float) -> float:
    """어떤 동작이 지금까지 얼마나 진행됐는지 0과 1 사이의 비율로 구한다.

    Args:
        time_s: 지금 시각(초). 예: `0.475`.
        start_s: 동작을 시작하는 시각(초). 예: `0.20`.
        duration_s: 동작에 걸리는 시간(초). 예: `0.55`.

    Returns:
        시작 전이면 `0.0`, 끝난 뒤이면 `1.0`, 그 사이면 지나간 비율.
        예: 위의 예시 값을 넣으면 절반이 지난 약 `0.5`다.
    """
    return min(max((time_s - start_s) / duration_s, 0.0), 1.0)


def command_targets(data: mujoco.MjData, arm: list[str], time_s: float) -> None:
    """지금 시각에 맞춰 모터가 따라갈 목표 각도를 정한다.

    그리퍼를 먼저 닫고, 다 닫힌 뒤에 팔을 들어 올린다.

    Args:
        data: 모터 명령을 써넣을 시뮬레이션 상태. 예: `start_pose_data(model, arm, coupled)`의 반환값.
        arm: 팔 관절 6개의 이름. 예: `["joint2_to_joint1", "joint3_to_joint2", ...]`.
        time_s: 시험을 시작하고 지난 시간(초). 예: `1.0`이면 그리퍼는 다 닫혔고
            팔은 막 올라가기 시작했다.
    """
    lift = progress(time_s, LIFT_START_S, LIFT_DURATION_S)
    for name, start_rad, end_rad in zip(arm, START, LIFT, strict=True):
        data.actuator(name).ctrl[0] = start_rad + (end_rad - start_rad) * lift
    close = progress(time_s, CLOSE_START_S, CLOSE_DURATION_S)
    data.actuator(DRIVE).ctrl[0] = OPEN + (CLOSED - OPEN) * close


def copy_frame(data: mujoco.MjData) -> ReplayFrame:
    """나중에 다시 볼 수 있도록 지금 순간의 상태를 복사한다.

    Args:
        data: 복사할 시뮬레이션 상태. 예: `mujoco.mj_step(model, data)`를 마친 `data`.

    Returns:
        `(시각 초, 관절 위치, 관절 속도)`. 이후 `data`가 바뀌어도 이 값은 그대로다.
        예: 시작할 때 복사하면 시각은 `0.0`이다.
    """
    return data.time, data.qpos.copy(), data.qvel.copy()


def run_trial(
    model: mujoco.MjModel, arm: list[str], coupled: Coupling, trace: list[ReplayFrame] | None = None,
) -> Trial:
    """그리퍼로 병을 잡아 들어 올리고 버티는 시험을 한 번 실행한다.

    처음 자세를 놓은 뒤에는 모터 명령만 준다. 병은 물리 계산에 따라 움직인다.

    Args:
        model: 시험할 장면의 MuJoCo 모델. 예: `configure_model(urdf, source)`의 첫 번째 값.
        arm: 팔 관절 6개의 이름. 예: `["joint2_to_joint1", "joint3_to_joint2", ...]`.
        coupled: 그리퍼 관절마다 `(배율, 더할 각도 rad)`를 담은 연동표.
            예: `{"gripper_controller": (1.0, 0.0), ...}`.
        trace: 다시 볼 장면을 모을 빈 목록. 예: `[]`를 넘기면 231개 장면이 담긴다.
            `None`이면 모으지 않는다.

    Returns:
        들어 올린 높이와 접촉을 담은 시험 기록.
        예: 현재 모델에서는 `peak_lift_m`이 약 `0.0298`이고 `passed`는 `True`다.

    Raises:
        RuntimeError: 시뮬레이션이 경고를 내거나 도중에 초기화된 경우.
    """
    data = start_pose_data(model, arm, coupled)
    initial_height_m = data.body(BOTTLE).xpos[2]
    trial = Trial()
    observe_bottle(model, data, trial, initial_height_m, holding=False)
    if trace is not None:
        trace.append(copy_frame(data))

    # 매 스텝 목표를 갱신하고 물리를 계산한 뒤 병의 상태를 기록한다.
    for step in range(round(END_S / TIMESTEP_S)):
        time_s = step * TIMESTEP_S
        command_targets(data, arm, time_s)
        mujoco.mj_step(model, data)
        observe_bottle(model, data, trial, initial_height_m, holding=time_s >= HOLD_START_S)
        if trace is not None and (step + 1) % REPLAY_RECORD_STEPS == 0:
            trace.append(copy_frame(data))

    # 종료 시각과 경고를 확인해 시뮬레이션이 정상적으로 끝났는지 검사한다.
    if abs(data.time - END_S) > TIMESTEP_S or any(w.number for w in data.warning):
        raise RuntimeError("Simulation reported a warning or reset during the trial")
    return trial


def restore_frame(model: mujoco.MjModel, data: mujoco.MjData, frame: ReplayFrame) -> None:
    """기록해 둔 한 순간으로 장면을 되돌린다.

    Args:
        model: 기록할 때 쓴 장면의 MuJoCo 모델. 예: `configure_model(urdf, source)`의 첫 번째 값.
        data: 되돌린 상태를 써넣을 곳. 예: `mujoco.MjData(model)`.
        frame: `copy_frame`이 만든 `(시각 초, 관절 위치, 관절 속도)`. 예: `trace[0]`은 첫 장면이다.
    """
    data.time, positions, velocities = frame
    data.qpos[:] = positions
    data.qvel[:] = velocities
    mujoco.mj_forward(model, data)


def replay_index(elapsed_s: float, frame_count: int) -> int:
    """재생을 시작하고 지난 시간에 맞춰 몇 번째 장면을 보여 줄지 고른다.

    실제보다 4배 느리게 되풀이하며, 처음과 끝 장면에서는 잠시 멈춘다.

    Args:
        elapsed_s: 재생을 시작하고 지난 실제 시간(초). 예: `5.0`.
        frame_count: 기록한 장면의 수. 예: `231`.

    Returns:
        보여 줄 장면의 번호. 0부터 센다. 예: 위의 예시 값을 넣으면 시험 시작
        1초 뒤의 장면인 `100`이다.
    """
    period_s = REPLAY_PAUSE_BEFORE_S + END_S * REPLAY_SLOWDOWN + REPLAY_PAUSE_AFTER_S
    trial_time_s = (elapsed_s % period_s - REPLAY_PAUSE_BEFORE_S) / REPLAY_SLOWDOWN
    index = round(trial_time_s / (REPLAY_RECORD_STEPS * TIMESTEP_S))
    return min(max(index, 0), frame_count - 1)


def show_replay(model: mujoco.MjModel, trace: list[ReplayFrame]) -> None:
    """기록한 시험을 창에서 느리게 되풀이해 보여 준다. 창을 닫으면 끝난다.

    Args:
        model: 시험한 장면의 MuJoCo 모델. 병의 색이 바뀐다.
            예: `configure_model(urdf, source)`의 첫 번째 값.
        trace: `run_trial`이 모은 장면 목록. 예: 장면 231개가 담긴 목록.

    Raises:
        IndexError: 장면 목록이 비어 있는 경우.
    """
    from mujoco import viewer

    # 병의 각 부위를 색으로 구분해 접촉 위치를 쉽게 확인할 수 있게 한다.
    data = mujoco.MjData(model)
    for name, color in (
        ("bottle_body", (0.25, 0.64, 0.86, 1)),
        ("bottle_shoulder", (0.86, 0.49, 0.19, 1)),
        (NECK, (0.25, 0.75, 0.39, 1)),
        ("bottle_cap", (0.85, 0.24, 0.21, 1)),
    ):
        model.geom(name).rgba = color

    # 첫 장면에서 병목이 잘 보이도록 카메라를 놓고 창을 연다.
    restore_frame(model, data, trace[0])
    with viewer.launch_passive(model, data) as window:
        with window.lock():
            window.cam.lookat[:] = data.geom(NECK).xpos
            window.cam.distance = 0.31
            window.cam.azimuth = 55
            window.cam.elevation = -17
            window.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True

        # 창이 열려 있는 동안 시간에 맞는 장면을 계속 바꿔 보여 준다.
        print("Viewer opened: replaying at 0.25x. Close the window to exit.", flush=True)
        start = monotonic()
        while window.is_running():
            index = replay_index(monotonic() - start, len(trace))
            with window.lock():
                restore_frame(model, data, trace[index])
            window.sync()
            sleep(REPLAY_FRAME_S)


def format_contacts(contacts: dict[tuple[str, str], float]) -> str:
    """접촉 기록을 먼저 닿은 순서대로 한 줄로 적는다.

    Args:
        contacts: `(병 부위, 로봇 부품)`마다 처음 닿은 시각(초).
            예: `{("bottle_cap", "gripper_right1"): 0.551}`.

    Returns:
        쉼표로 이은 접촉 목록. 접촉이 없으면 `"none"`이다.
        예: 위의 예시를 넣으면 `"bottle_cap:gripper_right1@0.551s"`다.
    """
    lines = [
        f"{part}:{link}@{time_s:.3f}s"
        for (part, link), time_s in sorted(contacts.items(), key=lambda item: item[1])
    ]
    return ", ".join(lines) or "none"


def print_result(model: mujoco.MjModel, result: Trial) -> None:
    """들어 올린 높이, 접촉, 통과 여부를 화면에 출력한다.

    Args:
        model: 모터와 연동 규칙의 수를 읽을 MuJoCo 모델.
            예: `configure_model(urdf, source)`의 첫 번째 값.
        result: 시험을 마친 기록. 예: `run_trial(model, arm, coupled)`의 반환값.
    """
    print(f"Model: {model.nu} position actuators, {model.neq} joint couplings")
    print(
        "Bottle lift (peak / hold minimum): "
        f"{result.peak_lift_m * 1000:.2f} / {result.hold_lift_m * 1000:.2f} mm"
    )
    print(f"Two-finger neck contact during hold: {result.two_finger_hold}/{result.hold_steps} steps")
    print(f"Support contacts during hold: {result.support_hold_steps}/{result.hold_steps} steps")
    print(f"Allowed secondary bottle contacts: {format_contacts(result.allowed_secondary)}")
    print(f"Forbidden bottle contacts: {format_contacts(result.forbidden)}")
    status = "PASS" if result.passed else "FAIL"
    print(f"{status}: neck grasp and lift without bottle-body contact")


def main() -> int:
    """병 파지 시험을 실행하고, `--viewer`를 붙였으면 다시 보여 준다.

    Returns:
        프로그램이 끝날 때 운영체제에 알릴 숫자. 시험을 통과하면 `0`, 실패하면 `1`이다.
        예: 현재 모델에서는 `0`이다.

    Raises:
        URLError: 제조사 파일을 내려받지 못한 경우.
        RuntimeError: 모델의 구성이 예상과 다르거나 시뮬레이션이 비정상 종료된 경우.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="replay the trial in the MuJoCo GUI")
    args = parser.parse_args()
    trace: list[ReplayFrame] | None = [] if args.viewer else None
    with TemporaryDirectory(prefix="mycobot-grasp-") as scratch:
        urdf, source = download_and_prepare_urdf(Path(scratch))
        model, arm, coupled = configure_model(urdf, source)
        logger.info("event=grasp_start timestep_s=%s min_lift_m=%s", TIMESTEP_S, MIN_LIFT_M)
        result = run_trial(model, arm, coupled, trace)
        logger.info("event=grasp_end passed=%s", result.passed)
        print_result(model, result)
        if trace is not None:
            show_replay(model, trace)
    return 0 if result.passed else 1


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    raise SystemExit(main())
