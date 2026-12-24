"""MUJOCO_GL=egl uv run python -m scripts.check_rgb_pick [증거 폴더]"""

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image

from src.calibration import Calibration
from src.pick_control import LIMITS, OPEN, Arm, PickControl
from src.release_check import ReleaseMonitor, TrialSample, bottom_bounds
from src.rgb_camera import Camera

SCENE = Path(__file__).resolve().parents[1] / "scenes/v0.xml"
CASES = ("normal", "empty", "cap", "slip", "loss", "occluded")


class Judge:
    def __init__(self, model, data):
        self.dt = model.opt.timestep
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        self.links = [model.body(i).name for i in model.geom_bodyid]
        self.robot = model.body_rootid[model.geom_bodyid] == model.body("g_base").id
        self.start = data.body("bottle_target").xpos[2]
        x, y, z = data.site("target_cell_center").xpos
        self.monitor = ReleaseMonitor(
            target_bounds=(x - 0.0325, x + 0.0325, y - 0.0325, y + 0.0325),
            floor_z=z,
            support_timeout_s=0.2,
        )

    def observe(self, data, state):
        previous = {
            "contacts_with_robot": getattr(self, "last_contacts", []),
            "floor_support": getattr(self, "last_floor_support", "UNKNOWN"),
            "gripper_support": getattr(self, "last_gripper_support", False),
            "rise_mm": round(float(getattr(self, "last_rise", 0.0) * 1000), 3),
        }
        self.neck = set()
        self.cap = set()
        printed = neighbor = wall = supported = False
        floor = "NONE"
        for a, b in data.contact.geom:
            if self.robot[a]:
                a, b = b, a
            if self.names[b] in (
                "bottle_body",
                "bottle_cap",
                "bottle_neck",
                "bottle_shoulder",
            ):
                a, b = b, a
            part, other = self.names[a], self.names[b]
            if self.robot[b]:
                neighbor |= part.startswith("bottle_placed_")
            if part.startswith("bottle_placed_") or not part.startswith("bottle_"):
                continue
            neighbor |= other.startswith("bottle_placed_")
            wall |= other.startswith("box_wall")
            if other == "support":
                floor = "OTHER"
            if self.robot[b]:
                printed |= part == "bottle_body"
                supported |= (
                    self.links[b].startswith("gripper_") and part != "bottle_body"
                )
                if part == "bottle_neck":
                    self.neck.add(self.links[b])
                if part == "bottle_cap":
                    self.cap.add(self.links[b])
        bottle = data.body("bottle_target")
        self.rise = bottle.xpos[2] - self.start
        self.last_floor_support = floor
        self.last_gripper_support = supported
        self.last_contacts = sorted(
            (
                f"{self.links[a]} -- {self.names[b]}"
                if self.robot[a]
                else f"{self.names[a]} -- {self.links[b]}"
            )
            for a, b in data.contact.geom
            if self.robot[a] or self.robot[b]
        )
        self.last_rise = self.rise
        stopped = self.monitor.observe(
            TrialSample(
                time_s=data.time - self.dt,
                state=state,
                gripper_support=supported,
                bottle_bottom_z=bottle.xpos[2],
                bottom_bounds=bottom_bounds(
                    bottle.xpos[:2], bottle.xmat.reshape(3, 3)[:, 2], 0.025
                ),
                floor_support=floor,
                print_contact=printed,
                neighboring_bottle_contact=neighbor,
                box_wall_contact=wall,
            )
        )
        self.previous_contact_state = previous
        return stopped


@dataclass
class Result:
    allowed: bool
    truth: bool
    monitor: ReleaseMonitor
    log: list
    replay: list


def run_trial(
    case, output=None, shift=(0.0, 0.0), *, standby=None, yaw_deg=-90, on_step=None
):
    if case not in CASES:
        raise ValueError(case)
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    if standby is not None:
        data.qpos[:6] = data.ctrl[:6] = standby
    data.joint("bottle_free").qpos[:2] += shift
    mj.mj_forward(model, data)
    judge = Judge(model, data)
    arm = Arm(model, yaw_deg)
    controller = PickControl(arm, Calibration(model), 1)
    log, replay = [], []
    last_failure = None
    dt = model.opt.timestep

    def step(state):
        # mj_step의 접촉과 자세는 적분 전 시각에 해당한다.
        mj.mj_step(model, data)
        if on_step is not None:
            on_step(model, data, state)
        return judge.observe(data, state)

    frames = []

    def record(fixed, wrist, label):
        pair = np.hstack([cv2.resize(f.rgb, (480, 270)) for f in (fixed, wrist)])
        cv2.putText(
            pair,
            f"{case}   {data.time:.3f} s   {label}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        frames.append(Image.fromarray(pair))

    with Camera(model, data, 1, 1280, 720) as camera:
        while True:
            wrist = camera.capture("wrist_view")
            pickup = camera.capture("pickup_view")
            packing = (
                camera.capture("packing_view") if controller.state == "S0" else None
            )
            if case == "occluded" and controller.state == "S4":
                wrist = replace(wrist, rgb=np.full_like(wrist.rgb, 128))
            inputs = (data.time, wrist, pickup, packing)
            cmd = controller.advance(*inputs)
            replay.append((inputs, cmd))
            log.append(
                dict(
                    t=round(data.time, 4),
                    state=cmd.state,
                    action=cmd.action,
                    reason=controller.reason,
                    **controller.evidence,
                    rise_mm=round(float(judge.rise * 1000), 3) if log else 0.0,
                    neck=sorted(judge.neck) if log else [],
                    cap=sorted(judge.cap) if log else [],
                )
            )
            if controller.reason:
                evidence = dict(controller.evidence)
                failure = {
                    "category": controller.reason,
                    "state": controller.state,
                    "evidence": evidence,
                    "contact_at_check": {
                        "neck_links": sorted(judge.neck),
                        "cap_links": sorted(judge.cap),
                        "floor_support": judge.last_floor_support,
                        "rise_mm": round(float(judge.rise * 1000), 3),
                    },
                }
                if controller.reason == "empty or obstructed":
                    failure["check"] = {
                        "measured_opening_rad": evidence.get("opening_rad"),
                        "required_range_rad": [
                            round(-0.48 + 0.0005, 6),
                            round(-0.48 + 0.005, 6),
                        ],
                        "meaning": "닫힘 직후 개폐량이 설정 범위 안에 있는지 확인",
                        "source": "src/pick_control.py:197-199",
                    }
                elif controller.reason == "cap shifted":
                    offset = evidence.get("cap_offset_mm")
                    failure["check"] = {
                        "cap_offset_mm_xyz": offset,
                        "allowed_xy_radius_mm": 3.0,
                        "expected_cap_height_above_tool_mm": 20.0,
                        "allowed_height_error_mm": 3.0,
                        "meaning": "추정한 뚜껑 중심이 그리퍼 기준 위치에서 허용 범위 안인지 확인",
                        "source": "src/pick_control.py:207-218",
                    }
                log[-1]["failure"] = failure
                if controller.state != "S11":
                    last_failure = failure
                elif last_failure is not None:
                    log[-1]["failure"] = {
                        **last_failure,
                        "state": "S11",
                        "first_detected_s": next(
                            (
                                item["t"]
                                for item in log[:-1]
                                if item.get("failure") == last_failure
                            ),
                            None,
                        ),
                    }
            if arm.failed_ik is not None and controller.reason == "unreachable":
                log[-1]["failed_ik_rad"] = arm.failed_ik
            if output:
                record(pickup, wrist, cmd.state + " " + cmd.action)
            if cmd.action in ("allow", "stop"):
                break
            if cmd.action == "hold":
                count = (
                    round((controller.entered + LIMITS[cmd.state] - data.time) / dt) + 1
                )
                if any(step(cmd.state) for _ in range(count)):
                    break
                continue
            if cmd.action == "close":
                if case == "empty":
                    data.joint("bottle_free").qpos[0] += 0.10
                if case == "cap":
                    model.geom("support").pos[2] -= 0.015
                    data.joint("bottle_free").qpos[2] -= 0.015
            start, _ = arm.pose(wrist.joints.position)
            q = wrist.joints.position[:6]
            grip = data.ctrl[6]
            count = round(cmd.duration_s / dt)
            for i in range(1, count + 101):
                u = min(1.0, i / count)
                if i <= count:
                    try:
                        q = arm.solve(q, start + u * (cmd.neck_m - start))
                    except ValueError as exc:
                        log.append(
                            {
                                "t": round(data.time, 4),
                                "state": "S11",
                                "action": "stop",
                                "reason": str(exc),
                                "failed_ik_rad": arm.failed_ik,
                            }
                        )
                        break
                    data.ctrl[:6] = q
                    data.ctrl[6] = grip + u * (cmd.grip_rad - grip)
                # 독립 외란. 로봇의 정상 명령과 별도로 시험 측에서만 적용한다.
                if case == "slip" and cmd.action == "lift":
                    data.xfrc_applied[model.body("bottle_target").id, 0] = (
                        -8.0 if 250 < i <= 270 else 0.0
                    )
                if case == "loss" and cmd.action == "lift" and i > 250:
                    data.ctrl[6] = OPEN
                if step(cmd.state):
                    break
                if (
                    output
                    and not (case == "occluded" and cmd.action == "lift")
                    and i % 100 == 0
                    and cmd.action in ("close", "lift")
                ):
                    record(
                        camera.capture("pickup_view"),
                        camera.capture("wrist_view"),
                        cmd.action,
                    )
            if judge.monitor.stopped or log[-1]["state"] == "S11":
                break
        if judge.monitor.stopped:
            log.append(
                {
                    "t": round(data.time, 4),
                    "state": "S11",
                    "action": "stop",
                    "reason": sorted(judge.monitor.violations),
                    "detected_s": round(judge.monitor.history[-1].sample.time_s, 4),
                    "rise_mm": round(float(judge.rise * 1000), 3),
                    "failure": {
                        "category": sorted(judge.monitor.violations),
                        "floor_support": judge.last_floor_support,
                        "gripper_support": judge.last_gripper_support,
                        "contacts_with_robot": judge.last_contacts,
                        "previous_step": judge.previous_contact_state,
                        "release": (
                            {
                                "state": judge.monitor.release.state,
                                "open_s": judge.monitor.release.open_s,
                                "inside_target": bool(judge.monitor.release.inside),
                                "supported_at_release": bool(
                                    judge.monitor.release.supported
                                ),
                                "gap_mm": round(
                                    float(judge.monitor.release.gap_m) * 1000, 3
                                ),
                            }
                            if judge.monitor.release
                            else None
                        ),
                        "source": "src/release_check.py:109-159",
                    },
                }
            )
            if output:
                record(
                    camera.capture("pickup_view"),
                    camera.capture("wrist_view"),
                    "S11 stop",
                )
    if output:
        frames[0].save(
            output / f"{case}.webp",
            save_all=True,
            append_images=frames[1:],
            duration=[300] * (len(frames) - 1) + [1500],
            loop=0,
        )
    truth = (
        judge.neck == {"gripper_left1", "gripper_right1"}
        and judge.rise >= 0.015
        and not judge.monitor.stopped
    )
    return Result(
        cmd.action == "allow" and not judge.monitor.stopped,
        truth,
        judge.monitor,
        log,
        replay,
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        result = run_trial(case, directory)
        record = {
            "case": case,
            "allowed": result.allowed,
            "truth": bool(result.truth),
            "log": result.log,
        }
        print(json.dumps(record))
        if directory:
            (directory / f"{case}.json").write_text(json.dumps(record, indent=2) + "\n")
