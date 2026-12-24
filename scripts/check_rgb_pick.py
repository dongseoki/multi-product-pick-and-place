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
        return self.monitor.observe(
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
