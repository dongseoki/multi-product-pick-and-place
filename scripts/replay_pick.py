"""후보별 RGB 파지 물리 시험을 다시 실행하고 MuJoCo에서 반복 재생한다."""

import argparse
import csv
from dataclasses import dataclass
from queue import SimpleQueue
from time import monotonic, sleep

import mujoco as mj
import numpy as np

from scripts.check_rgb_pick import SCENE, run_trial
from scripts.optimize_standby import GRID, OUT, reset


@dataclass
class Clip:
    shift: tuple[int, int]
    frames: list
    samples: list
    result: str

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
    return Clip(shift, frames, samples, result)


def play(model, clips, candidate, speed):
    from mujoco import viewer

    keys = SimpleQueue()
    data = mj.MjData(model)
    clips[0].restore(model, data, 0)
    case = 0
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
                if key == 32:  # Space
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
            status = clip.result if index == len(clip.frames) - 1 else sample.state
            rise = (sample.bottle_bottom_z - clip.samples[0].bottle_bottom_z) * 1000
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
        print(clips[-1].result, flush=True)
    play(model, clips, args.id, args.speed)


if __name__ == "__main__":
    main()
