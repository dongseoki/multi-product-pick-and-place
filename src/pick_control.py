"""v0 S1~S5 진입 제어. 각 동작이 끝날 때 동기 RGB와 엔코더로 다음 명령을 정한다."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rgb_camera import robot_joints
from .vision_targets import (
    CAP_HEIGHT,
    NECK_HEIGHT,
    PICK_FLOOR,
    _caps,
    estimate_pick,
    estimate_place,
)

OPEN, CLOSED = 0.15, -0.48
ROT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
OFFSET = np.array([-0.00062, 0.054, -0.1385 + NECK_HEIGHT])
LIMITS = {"S0": 1.0, "S1": 0.8, "S2": 1.2, "S3": 1.5, "S4": 2.0}


class Arm:
    """독립 기구학 계산용 버퍼. 환경의 동적 상태를 읽지 않는다."""

    def __init__(self, model, yaw_deg=-90):
        theta = np.deg2rad(yaw_deg)
        c, s = np.cos(theta), np.sin(theta)
        self.rotation = (
            ROT.copy()
            if yaw_deg == -90
            else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        )
        self.failed_ik = None
        self.model = model
        self.fk = mj.MjData(model)
        self.hand = model.body("gripper_base").id
        ids = robot_joints(model)[:6]
        self.q = model.jnt_qposadr[ids]
        self.v = model.jnt_dofadr[ids]
        self.low, self.high = model.jnt_range[ids].T

    def pose(self, angles):
        self.fk.qpos[self.q] = angles[:6]
        mj.mj_kinematics(self.model, self.fk)
        r = self.fk.xmat[self.hand].reshape(3, 3)
        return self.fk.xpos[self.hand] + r @ OFFSET, r

    def solve(self, angles, neck):
        """선택한 고정 요각, 감쇠 최소제곱 역기구학."""
        self.failed_ik = None
        q = angles[:6].copy()
        jac = np.zeros((6, self.model.nv))
        for _ in range(80):
            pos, r = self.pose(q)
            error = np.r_[
                neck - pos + (r - self.rotation) @ OFFSET,
                0.5 * np.cross(r.T, self.rotation.T).sum(axis=0),
            ]
            if (
                np.linalg.norm(error) < 5e-6
                and np.linalg.norm(r - self.rotation) < 1e-5
            ):
                return q
            mj.mj_comPos(self.model, self.fk)
            mj.mj_jacBody(self.model, self.fk, jac[:3], jac[3:], self.hand)
            j = jac[:, self.v]
            dq = np.linalg.solve(j.T @ j + 4e-6 * np.eye(6), j.T @ error)
            q = np.clip(q + dq.clip(-0.15, 0.15), self.low, self.high)
        # 마지막 반복의 후보각은 실제로 실행된 관절 명령과 구분해 기록한다.
        self.failed_ik = q.tolist()
        raise ValueError("unreachable")


@dataclass(frozen=True)
class Command:
    state: str
    action: str
    neck_m: tuple | None = None
    grip_rad: float | None = None
    duration_s: float = 0.0


def opening(q):
    # 연동 관절의 회전 방향을 구동축에 맞춘 평균 각도
    return float(np.mean(q[6:] * np.array([1, -1, 1, -1, 1, -1])))


def cap_center(frame, view, floor, near):
    candidates = [
        xy
        for xy, _ in _caps(frame.rgb, view, floor)
        if np.linalg.norm(xy - near) < 0.012
    ]
    if len(candidates) != 1:
        raise ValueError("ambiguous or missing cap")
    return candidates[0]


def stereo_cap(pair, tool, floor):
    """예상 높이에서 역투영한 두 중심 광선의 수평 간격을 최소화하는 높이."""
    points, slopes = [], []
    z = floor + CAP_HEIGHT
    for frame, view in pair:
        xy = cap_center(frame, view, floor, tool[:2])
        points.append(xy)
        slopes.append((xy - view.origin[:2]) / (z - view.origin[2]))
    delta = slopes[0] - slopes[1]
    if delta @ delta < 0.01:
        raise ValueError("poor parallax")
    dz = (points[1] - points[0]) @ delta / (delta @ delta)
    xy = np.array(points) + dz * np.array(slopes)
    if np.linalg.norm(xy[0] - xy[1]) > 0.002:
        raise ValueError("inconsistent views")
    return np.r_[xy.mean(axis=0), z + dz]


class PickControl:
    def __init__(self, arm, calibration, episode_id, start_s=0.0):
        self.arm = arm
        self.calibration = calibration
        self.episode_id = episode_id
        self.state = "S0"
        self.entered = start_s
        self.last = -np.inf
        self.reason = ""
        self.evidence = {}
        self.goal = None
        self.aligned = False
        self.lift = 0.0

    def advance(self, now_s, wrist, pickup=None, packing=None):
        """동작 종료 후 호출. hold는 기존 목표 유지, S5는 이송 허가까지만 뜻한다."""
        if self.state in ("S5", "S11"):
            return Command(self.state, "stop")
        self.evidence = {}
        if not np.isfinite(now_s) or now_s - self.entered >= LIMITS[self.state]:
            self.state = "S11"
            self.reason = self.reason or "timeout"
            return Command("S11", "stop")
        clock = {"episode_id": self.episode_id, "now_s": now_s, "max_age_s": 0.02}
        try:
            if (
                wrist is None
                or wrist.camera_id != "wrist_view"
                or wrist.time_s <= self.last
                or wrist.time_s < self.entered
            ):
                raise ValueError("missing or repeated wrist frame")
            view = self.calibration.view(wrist, **clock)
            self.last = wrist.time_s
            q = wrist.joints.position
            tool, rot = self.arm.pose(q)
            grip = opening(q)
            self.evidence["opening_rad"] = round(grip, 6)
            if self.goal is not None and (
                np.linalg.norm(tool - self.goal) > 0.001
                or np.linalg.norm(rot - self.arm.rotation) > 0.01
                or np.max(abs(wrist.joints.velocity[:6])) > 0.05
            ):
                raise ValueError("pose unsettled")
            if self.state in ("S0", "S1", "S2") and abs(grip - OPEN) > 0.005:
                raise ValueError("not open")
            if self.state == "S0":
                pick = estimate_pick(pickup, self.calibration, **clock)
                place = estimate_place(packing, self.calibration, **clock)
                if not pick.valid or not place.valid:
                    raise ValueError("invalid targets")
                self.place = place
                self.pick = np.array(pick.position_m)
                for height in (0.045, 0.0, 0.060):
                    self.arm.solve(q, self.pick + [0, 0, height])
                cmd = Command(
                    "S1", "approach", tuple(self.pick + [0, 0, 0.045]), OPEN, 0.35
                )
            elif self.state in ("S1", "S2"):
                xy = cap_center(wrist, view, PICK_FLOOR, tool[:2])
                error = np.linalg.norm(xy - tool[:2])
                self.evidence["offset_mm"] = round(float(error * 1000), 3)
                if np.linalg.norm(xy - self.pick[:2]) > 0.003:
                    raise ValueError("camera disagreement")
                if self.state == "S1" and not self.aligned:
                    for height in (0.045, 0.0, 0.060):
                        self.arm.solve(q, [*xy, self.pick[2] + height])
                    cmd = Command("S1", "align", (*xy, self.goal[2]), OPEN, 0.2)
                    self.aligned = True
                elif error > 0.001:
                    raise ValueError("misaligned")
                elif self.state == "S1":
                    cmd = Command(
                        "S2", "descend", (*self.goal[:2], self.pick[2]), OPEN, 0.9
                    )
                else:
                    cmd = Command("S3", "close", self.goal, CLOSED, 0.55)
            else:
                lower = CLOSED + 0.0005 if self.state == "S3" else CLOSED - 0.001
                if not lower < grip < CLOSED + 0.005:
                    raise ValueError("empty or obstructed")
                if (
                    pickup is None
                    or pickup.camera_id != "pickup_view"
                    or pickup.time_s != wrist.time_s
                ):
                    raise ValueError("missing synchronized pickup")
                fixed = self.calibration.view(pickup, **clock)
                cap = stereo_cap(
                    ((wrist, view), (pickup, fixed)), tool, PICK_FLOOR + self.lift
                )
                self.evidence["cap_z_mm"] = round(float(cap[2] * 1000), 3)
                self.evidence["cap_offset_mm"] = np.round(
                    (cap - tool) * 1000, 3
                ).tolist()
                if (
                    np.linalg.norm(cap[:2] - tool[:2]) > 0.003
                    or abs(cap[2] - tool[2] - (CAP_HEIGHT - NECK_HEIGHT)) > 0.003
                ):
                    raise ValueError("cap shifted")
                if self.state == "S3":
                    self.initial_z = cap[2]
                elif abs(cap[2] - self.initial_z - self.lift) > 0.003:
                    raise ValueError("lift mismatch")
                if self.lift == 0.060:
                    cmd = Command("S5", "allow")
                else:
                    self.lift = 0.020 if not self.lift else 0.060
                    goal = (*self.goal[:2], self.pick[2] + self.lift)
                    cmd = Command(
                        "S4", "lift", goal, CLOSED, 0.35 if self.lift == 0.020 else 0.55
                    )
        except ValueError as exc:
            self.reason = str(exc)
            return Command(self.state, "hold")
        if cmd.state != self.state:
            self.entered = now_s
        self.reason = ""
        self.state, self.goal = cmd.state, cmd.neck_m
        return cmd
