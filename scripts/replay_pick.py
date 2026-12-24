"""후보별 RGB 파지 물리 시험을 다시 실행하고 MuJoCo에서 반복 재생한다."""

import argparse
import csv
from dataclasses import dataclass
from queue import SimpleQueue
from time import monotonic, sleep

import cv2
import mujoco as mj
import numpy as np

from scripts.check_rgb_pick import SCENE, run_trial
from scripts.optimize_standby import GRID, OUT, reset
from src.rgb_camera import robot_joints


def joint_values(model, q, v, fingers=False):
    """현재각, 각속도, 하한, 상한, 가까운 한계까지의 부호 있는 거리. 각도 단위는 도."""
    ids = robot_joints(model)[6:] if fingers else robot_joints(model)[:6]
    low, high = model.jnt_range[ids].T
    actual = q[model.jnt_qposadr[ids]]
    velocity = v[model.jnt_dofadr[ids]]
    return np.degrees(
        np.column_stack(
            (actual, velocity, low, high, np.minimum(actual - low, high - actual))
        )
    )


def ik_message(model, log):
    """수렴 실패 때 마지막 IK 반복값이 닿은 경계를 보고한다."""
    for event in log:
        if event.get("failed_ik_rad") is not None:
            q = np.array(event["failed_ik_rad"])
            low, high = model.jnt_range[robot_joints(model)[:6]].T
            bounds = [
                f"J{i + 1} {'MIN' if q[i] <= low[i] else 'MAX'}"
                for i in np.flatnonzero((q <= low) | (q >= high))
            ]
            return event["t"], "IK FAILED | last iterate: " + (
                ", ".join(bounds) or "no bound hit"
            )
    return None


def joint_panel(values, fingers, diagnostic):
    """화면 공간에 고정된 관절별 한계와 실제 값 표."""
    canvas = np.full((286, 456, 3), (15, 25, 40), np.uint8)
    white, muted, mint = (238, 244, 250), (158, 181, 206), (92, 229, 197)
    amber, red = (255, 198, 86), (255, 107, 98)

    def label(x, y, text, color=white, size=0.47):
        cv2.putText(
            canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
        )

    group = "GRIPPER" if fingers else "ARM"
    label(12, 22, f"{group}   /   degrees", mint, 0.55)
    label(277, 21, "J : arm / grip / hide", muted)
    cols = (53, 132, 216, 295, 374)
    for x, title in zip(cols, ("Actual", "deg/s", "Min", "Max", "Margin"), strict=True):
        label(x, 48, title, muted)
    names = (
        ("L3", "L1", "L2", "R3", "R1", "R2")
        if fingers
        else ("J1", "J2", "J3", "J4", "J5", "J6")
    )
    for i, (name, row) in enumerate(zip(names, values, strict=True)):
        angle, _, low, high, margin = row
        color = red if margin <= 0 else amber if margin < 5 else mint
        y = 72 + 32 * i
        label(12, y, name, color, 0.51)
        for x, value, tint in zip(
            cols, row, (white, muted, muted, muted, color), strict=True
        ):
            label(x, y, f"{value:.2f}", tint)
        marker = int(53 + 382 * np.clip((angle - low) / (high - low), 0, 1))
        cv2.line(canvas, (53, y + 8), (435, y + 8), (58, 78, 98), 2)
        cv2.circle(canvas, (marker, y + 8), 3, color, -1)
    label(12, 277, diagnostic, red if "FAILED" in diagnostic else white, 0.44)
    return canvas


def overlay(window, panel):
    viewport = window.viewport
    if viewport is None or viewport.width < 1 or viewport.height < 1:
        return
    h, w = panel.shape[:2]
    scale = min(1.35, viewport.width * 0.46 / w, viewport.height * 0.65 / h)
    w, h = max(1, int(w * scale)), max(1, int(h * scale))
    rect = mj.MjrRect(
        viewport.left + viewport.width - w, viewport.bottom + viewport.height - h, w, h
    )
    window.set_images((rect, cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA)))


@dataclass
class Clip:
    shift: tuple[int, int]
    frames: list
    samples: list
    result: str
    ik_failure: tuple[float, str] | None

    def restore(self, model, data, index):
        sample = self.samples[index]
        data.time = sample.time_s
        q, v, ctrl = self.frames[index]
        data.qpos[:] = q
        data.qvel[:] = v
        data.ctrl[:] = ctrl
        mj.mj_forward(model, data)
        return sample


def record(model, row, shift):
    q = np.array([float(row[f"J{i}_rad"]) for i in range(1, 7)])
    start = reset(model, q)
    start.joint("bottle_free").qpos[:2] += np.array(shift) * 0.001
    frames = [(start.qpos.copy(), start.qvel.copy(), start.ctrl.copy())]

    def capture(model, data, state):
        frames.append((data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()))

    trial = run_trial(
        "normal",
        shift=np.array(shift) * 0.001,
        standby=q,
        yaw_deg=float(row["yaw_deg"]),
        on_step=capture,
    )
    samples = [step.sample for step in trial.monitor.history]
    # 판정기는 적분 직전 접촉을 사용한다. 마지막 적분 뒤 상태를 제외해 시각을 맞춘다.
    frames.pop()
    if trial.allowed and trial.truth:
        result = "PASS   S5"
    elif trial.monitor.stopped:
        result = "STOP   " + ", ".join(sorted(trial.monitor.violations))
    else:
        result = "FAIL   " + (trial.log[-1]["reason"] or "grasp unconfirmed")
    return Clip(shift, frames, samples, result, ik_message(model, trial.log))


def play(model, clips, candidate, speed):
    from mujoco import viewer

    keys = SimpleQueue()
    data = mj.MjData(model)
    clips[0].restore(model, data, 0)
    case = 0
    panel_mode = 0
    paused = False
    elapsed = 0.0
    dt = model.opt.timestep
    with viewer.launch_passive(
        model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as window:
        with window.lock():
            window.cam.lookat[:] = [0.194, -0.064, 0.126]
            window.cam.distance = 0.32
            window.cam.azimuth = 55
            window.cam.elevation = -15
            window.opt.sitegroup[:] = 0
            window.opt.geomgroup[5] = 0
        last = monotonic()
        while window.is_running():
            now = monotonic()
            if not paused:
                elapsed += (now - last) * speed
            last = now
            while not keys.empty():
                key = keys.get()
                if key == ord("J"):
                    panel_mode = (panel_mode + 1) % 3
                    if panel_mode == 2:
                        window.clear_images()
                elif key == 32:  # Space
                    paused = not paused
                elif key in (262, 263):  # GLFW right / left
                    case = (case + (1 if key == 262 else -1)) % len(clips)
                    elapsed = 0.0
                elif key in (44, 46):  # comma / period
                    paused = True
                    end = (len(clips[case].frames) - 1) * dt
                    elapsed = min(
                        end, max(0.0, min(end, elapsed) + (dt if key == 46 else -dt))
                    )
                elif key == 269:  # End
                    paused = True
                    elapsed = (len(clips[case].frames) - 1) * dt
                elif key == 268:  # Home
                    elapsed = 0.0
            clip = clips[case]
            if elapsed >= (len(clip.frames) - 1) * dt + 2 * speed:
                case = (case + 1) % len(clips)
                clip = clips[case]
                elapsed = 0.0
            index = min(round(elapsed / dt), len(clip.frames) - 1)
            with window.lock():
                sample = clip.restore(model, data, index)
            x, y = clip.shift
            final = index == len(clip.frames) - 1
            status = f"{sample.state}  {clip.result}" if final else sample.state
            rise = (sample.bottle_bottom_z - clip.samples[0].bottle_bottom_z) * 1000
            if panel_mode != 2:
                q, v, _ = clip.frames[index]
                values = joint_values(model, q, v, panel_mode == 1)
                diagnostic = "IK: no solver failure"
                if clip.ik_failure and (
                    final or sample.time_s + 1e-9 >= clip.ik_failure[0]
                ):
                    diagnostic = clip.ik_failure[1]
                overlay(window, joint_panel(values, panel_mode == 1, diagnostic))
            window.set_texts(
                [
                    (
                        None,
                        None,
                        (
                            f"#{candidate}    {case + 1}/{len(clips)}    X {x:+d}   Y {y:+d} mm\n"
                            f"{sample.time_s:.3f} s    {status}    {'PAUSED' if paused else f'{speed:g}x'}\n"
                            f"Rise {rise:+.3f} mm    Grip {'ON' if sample.gripper_support else 'OFF'}    Floor {sample.floor_support}"
                        ),
                        None,
                    ),
                    (
                        None,
                        mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                        "Left / Right: case    Space: pause    Home / End: start / result    , / .: 1 ms",
                        None,
                    ),
                ]
            )
            window.sync()
            sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, default=13)
    parser.add_argument(
        "--xy", type=int, nargs=2, metavar=("X", "Y"), choices=(-10, 0, 10)
    )
    parser.add_argument("--speed", type=float, default=0.5)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("배속은 양수여야 합니다.")
    with (OUT / "search.csv").open() as stream:
        row = next((r for r in csv.DictReader(stream) if int(r["id"]) == args.id), None)
    if row is None:
        parser.error("등록되지 않은 후보 번호입니다.")
    model = mj.MjModel.from_xml_path(str(SCENE))
    shifts = [tuple(args.xy)] if args.xy else GRID
    clips = []
    for i, shift in enumerate(shifts, 1):
        print(f"[{i}/{len(shifts)}] #{args.id} {shift} mm 시험 중", flush=True)
        clips.append(record(model, row, shift))
        clip = clips[-1]
        q, v, _ = clip.frames[-1]
        values = joint_values(model, q, v)
        nearest = values[:, 4].argmin()
        print(
            f"{clip.result} | {clip.samples[-1].state} {clip.samples[-1].time_s:.3f} s | "
            f"J{nearest + 1} 여유 {values[nearest, 4]:.3f}°",
            flush=True,
        )
        if clip.ik_failure:
            print(clip.ik_failure[1], flush=True)
    play(model, clips, args.id, args.speed)


if __name__ == "__main__":
    main()
