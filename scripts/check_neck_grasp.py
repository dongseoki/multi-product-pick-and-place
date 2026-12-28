"""지정된 리비전의 myCobot 모델로 병목 파지, 들어 올리기, 유지 동작을 한 차례 시뮬레이션한다."""

import logging
from argparse import ArgumentParser
from dataclasses import dataclass, field
from math import cos, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from xml.etree import ElementTree as ET

import mujoco

from check_mycobot_model import DRIVE, download_and_prepare_urdf

logger = logging.getLogger(__name__)

# 병 한 개를 시험할 때 사용하는 팔 자세. 제조사 관절 순서대로 라디안 값을 나열한다.
START = (-0.00625177, -1.62534365, 2.17351433, -0.55637027, 0.00625150, -0.00005529)
LIFT = (-0.00625419, -1.36386027, 1.88549590, -0.52983521, 0.00625395, -0.00005531)
OPEN, CLOSED = 0.15, -0.50
DT = 0.001
HOLD_START = 1.8
END = 2.3
MIN_LIFT_M = 0.020
FINGERS = {"gripper_left1", "gripper_right1"}
FINGER_LINKS = {f"gripper_{side}{index}" for side in ("left", "right") for index in (1, 2, 3)}
ALLOWED_SECONDARY_PARTS = {"bottle_cap", "bottle_shoulder"}
BOTTLE = "bottle_target"
NECK = "bottle_neck"


def format_vector(numbers) -> str:
    """숫자들을 공백으로 이어 MuJoCo XML의 벡터 속성에 쓸 문자열로 반환한다."""
    return " ".join(map(str, numbers))


def configure_model(urdf: Path, source: ET.Element):
    """제조사 URDF에 제어기, 관절 연동 제약, 병과 받침대를 추가한다.

    source는 URDF의 XML 루트다. 구성한 MuJoCo 모델, 팔 관절 이름 목록,
    그리퍼 관절별 연동 계수와 오프셋을 반환한다.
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

    # 독립 관절에는 위치 제어기를 달고 종속 관절에는 구동 관절을 따르는 제약을 건다.
    actuators = ET.SubElement(root, "actuator")
    # 최신 URDF 가져오기에서 생성한 mimic 제약을 같은 관절 쌍으로 재사용한다.
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    imported_couplings = {
        (constraint.get("joint1"), constraint.get("joint2")): constraint
        for constraint in equality.findall("joint")
    }
    arm = []
    coupled = {DRIVE: (1.0, 0.0)}
    for joint in source.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        name = joint.attrib["name"]
        mimic = joint.find("mimic")
        if mimic is not None:
            if mimic.attrib["joint"] != DRIVE:
                raise RuntimeError(f"Unexpected coupling on {name}")
            multiplier = float(mimic.get("multiplier", "1"))
            offset = float(mimic.get("offset", "0"))
            coupled[name] = (multiplier, offset)
            constraint = imported_couplings.get((name, DRIVE))
            if constraint is None:
                constraint = ET.SubElement(equality, "joint", joint1=name, joint2=DRIVE)
            constraint.set("polycoef", format_vector((offset, multiplier, 0, 0, 0)))
            constraint.set("solref", "0.004 1")
            continue
        is_gripper = name == DRIVE
        if not is_gripper:
            arm.append(name)
        ET.SubElement(
            actuators, "position", name=name, joint=name,
            kp="20" if is_gripper else "300",
            kv="0.25" if is_gripper else "3",
            forcerange="-1 1" if is_gripper else "-12 12",
        )

    if len(arm) != len(START) or len(coupled) != 6:
        raise RuntimeError("Unexpected arm or gripper joint count")

    # 시작 자세에서 그리퍼 안쪽 패드에 병목이 오도록 병 바닥 위치를 구한다.
    posed = mujoco.MjData(raw)
    for name, angle in zip(arm, START, strict=True):
        posed.joint(name).qpos[0] = angle
    mujoco.mj_forward(raw, posed)
    hand = posed.body("gripper_base")
    bottom = hand.xpos + hand.xmat.reshape(3, 3) @ (-0.00062, 0.054, -0.0085)
    bottom[2] -= 0.130

    # 적분기와 로봇 중력 보상을 설정하고 병을 놓을 받침대를 만든다.
    ET.SubElement(
        root, "option", timestep=str(DT), integrator="implicitfast",
        iterations="80", cone="elliptic",
    )
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    # 로봇의 자체 충돌을 제외하고 로봇과 병·받침대 사이의 접촉을 검사한다.
    for geom in world.iter("geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "6")
    ET.SubElement(
        world, "geom", name="support", type="box", size="0.035 0.035 0.010",
        pos=format_vector((bottom[0], bottom[1], bottom[2] - 0.010)),
        contype="4", conaffinity="2",
    )

    # 병 어깨의 테이퍼 메시를 만들고 부위별 접촉을 구분할 수 있도록 형상을 나눈다.
    shoulder = (
        (radius * cos(tau * i / 32), radius * sin(tau * i / 32), z)
        for radius, z in ((0.025, -0.005), (0.012, 0.005)) for i in range(32)
    )
    ET.SubElement(
        asset, "mesh", name="shoulder_taper",
        vertex=format_vector(value for point in shoulder for value in point),
    )
    bottle = ET.SubElement(world, "body", name=BOTTLE, pos=format_vector(bottom))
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
    tree.write(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    if model.neq != len(coupled) - 1:
        raise RuntimeError(f"Unexpected gripper coupling count: {model.neq}")
    return model, arm, coupled


def is_finger_neck_contact(part: str, link: str) -> bool:
    """지정한 두 손가락 중 하나가 병목에 닿았는지 판정한다."""
    return part == NECK and link in FINGERS


@dataclass
class Trial:
    """한 차례 시험에서 들어 올린 높이, 유지 구간의 상태, 최초 접촉 시각을 기록한다."""

    peak_lift: float = 0.0
    hold_lift: float = float("inf")
    two_finger_hold: int = 0
    hold_steps: int = 0
    support_hold_steps: int = 0
    allowed_secondary: dict[tuple[str, str], float] = field(default_factory=dict)
    forbidden: dict[tuple[str, str], float] = field(default_factory=dict)

    def record_contact(self, part: str, link: str, time: float) -> bool:
        """병 부위와 로봇 링크의 접촉을 분류한다.

        병목과 지정 손가락의 접촉은 True를 반환한다. 그 밖의 접촉은 허용된
        부수 접촉 또는 금지 접촉으로 처음 관측된 시각을 기록하고 False를 반환한다.
        """
        if is_finger_neck_contact(part, link):
            return True
        self.record_secondary_or_forbidden_contact(part, link, time)
        return False

    def record_secondary_or_forbidden_contact(self, part: str, link: str, time: float) -> None:
        """지정 손가락의 병목 접촉을 제외한 접촉을 분류해 최초 시각을 남긴다."""
        if part in ALLOWED_SECONDARY_PARTS and link in FINGER_LINKS:
            self.allowed_secondary.setdefault((part, link), time)
        else:
            self.forbidden.setdefault((part, link), time)

    @property
    def passed(self) -> bool:
        """유지 구간의 양손가락 병목 접촉, 받침대 이탈, 최소 높이와 금지 접촉 여부로 통과를 판정한다."""
        return (
            not self.forbidden
            and self.hold_steps > 0
            and self.two_finger_hold == self.hold_steps
            and self.support_hold_steps == 0
            and self.hold_lift >= MIN_LIFT_M
        )


def run_trial(model, arm, coupled, trace=None) -> Trial:
    """그리퍼를 닫고 병을 들어 올려 유지하는 시험을 실행한 뒤 측정 결과를 반환한다.

    arm은 팔 관절 이름 목록이고, coupled는 그리퍼 관절별 연동 계수와 오프셋이다.
    trace 목록을 넘기면 재생용으로 시각, 관절 위치, 관절 속도를 표본마다 기록한다.
    """
    # 팔을 시작 자세에 놓고 그리퍼를 연 뒤 병의 초기 높이를 기준값으로 저장한다.
    data = mujoco.MjData(model)
    for name, angle in zip(arm, START, strict=True):
        data.joint(name).qpos[0] = angle
    for name, (multiplier, offset) in coupled.items():
        data.joint(name).qpos[0] = OPEN * multiplier + offset
    mujoco.mj_forward(model, data)

    bottle_id = model.body(BOTTLE).id
    support_id = model.geom("support").id
    initial_z = data.body(BOTTLE).xpos[2]
    result = Trial()

    def observe(holding: bool) -> None:
        """현재 상태의 병 접촉과 상승 높이를 기록하고, 유지 중이면 구간 통계도 갱신한다."""
        # 병과 접촉한 대상 중 받침대와 병목을 잡은 손가락을 따로 집계한다.
        fingers = set()
        supported = False
        for contact in data.contact:
            a, b = contact.geom
            body_a, body_b = model.geom_bodyid[[a, b]]
            if bottle_id not in (body_a, body_b):
                continue
            if body_b == bottle_id:
                a, b = b, a
            if b == support_id:
                supported = True
                continue
            part = model.geom(a).name
            link = model.body(model.geom_bodyid[b]).name
            is_finger_on_neck = result.record_contact(part, link, data.time)
            if is_finger_on_neck:
                fingers.add(link)

        # 전체 시험의 최고 상승 높이와 유지 구간의 최저 상승 높이를 구분한다.
        height = data.body(BOTTLE).xpos[2] - initial_z
        result.peak_lift = max(result.peak_lift, height)
        if holding:
            result.hold_lift = min(result.hold_lift, height)
            result.hold_steps += 1
            result.two_finger_hold += fingers == FINGERS
            result.support_hold_steps += supported

    observe(False)
    if trace is not None:
        trace.append((data.time, data.qpos.copy(), data.qvel.copy()))
    # 시간에 따라 닫기와 들어 올리기의 진행률을 계산해 제어 목표를 보간한다.
    for step in range(round(END / DT)):
        time = step * DT
        close = min(max((time - 0.20) / 0.55, 0.0), 1.0)
        lift = min(max((time - 0.95) / 0.85, 0.0), 1.0)
        for name, start, end in zip(arm, START, LIFT, strict=True):
            data.actuator(name).ctrl[0] = start + (end - start) * lift
        data.actuator(DRIVE).ctrl[0] = OPEN + (CLOSED - OPEN) * close
        # 초기화 이후 로봇은 제어기로 움직이고, 병의 움직임은 물리 시뮬레이션으로 계산한다.
        mujoco.mj_step(model, data)
        observe(time >= HOLD_START)
        if trace is not None and (step + 1) % 10 == 0:
            trace.append((data.time, data.qpos.copy(), data.qvel.copy()))
    # 종료 시각과 경고를 확인해 시뮬레이션이 정상적으로 끝났는지 검사한다.
    if abs(data.time - END) > DT or any(w.number for w in data.warning):
        raise RuntimeError("Simulation reported a warning or reset during the trial")
    return result


def show_replay(model, trace) -> None:
    """기록한 시뮬레이션 상태를 별도의 MuJoCo 데이터에 적용해 뷰어에서 재생한다."""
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

    def set_frame(frame) -> None:
        """프레임의 시각, 관절 위치, 관절 속도를 복원하고 해당 자세의 장면을 계산한다."""
        data.time, qpos, qvel = frame
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(model, data)

    set_frame(trace[0])
    with viewer.launch_passive(model, data) as window:
        with window.lock():
            window.cam.lookat[:] = data.geom(NECK).xpos
            window.cam.distance = 0.31
            window.cam.azimuth = 55
            window.cam.elevation = -17
            window.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True

        print("Viewer opened: replaying at 0.25x. Close the window to exit.", flush=True)
        # 0.25배속으로 반복 재생하고 시작과 끝 자세에서는 잠시 멈춘다.
        period = 1.0 + END * 4 + 2.0
        start = monotonic()
        while window.is_running():
            replay_time = ((monotonic() - start) % period - 1.0) / 4
            index = min(max(round(replay_time / (10 * DT)), 0), len(trace) - 1)
            with window.lock():
                set_frame(trace[index])
            window.sync()
            sleep(1 / 60)


def print_result(model, result: Trial) -> None:
    """모델 구성, 상승 높이, 접촉 통계와 시험 통과 여부를 콘솔에 출력한다."""
    print(f"Model: {model.nu} position actuators, {model.neq} joint couplings")
    print(
        "Bottle lift (peak / hold minimum): "
        f"{result.peak_lift * 1000:.2f} / {result.hold_lift * 1000:.2f} mm"
    )
    print(f"Two-finger neck contact during hold: {result.two_finger_hold}/{result.hold_steps} steps")
    print(f"Support contacts during hold: {result.support_hold_steps}/{result.hold_steps} steps")
    for label, recorded in (
        ("Allowed secondary bottle contacts", result.allowed_secondary),
        ("Forbidden bottle contacts", result.forbidden),
    ):
        contacts = ", ".join(
            f"{part}:{link}@{time:.3f}s"
            for (part, link), time in sorted(recorded.items(), key=lambda item: item[1])
        )
        print(f"{label}: {contacts or 'none'}")
    status = "PASS" if result.passed else "FAIL"
    print(f"{status}: neck grasp and lift without bottle-body contact")


def main() -> int:
    """파지 시험을 실행하고 선택적으로 재생한 뒤 통과 시 0, 실패 시 1을 반환한다."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="replay the trial in the MuJoCo GUI")
    args = parser.parse_args()
    trace = [] if args.viewer else None
    with TemporaryDirectory(prefix="mycobot-grasp-") as scratch:
        urdf, source = download_and_prepare_urdf(Path(scratch))
        model, arm, coupled = configure_model(urdf, source)
        logger.info("event=grasp_start timestep_s=%s min_lift_m=%s", DT, MIN_LIFT_M)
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
