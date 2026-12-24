"""v0 원본을 유지하는 6-1단계 대기 자세 탐색과 후보 재생."""

import argparse
import json
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.check_rgb_pick import SCENE, run_trial
from src.pick_control import CLOSED, OPEN, Arm

OUT = SCENE.parents[1] / "docs/standby"
GRID = list(product((-10, 0, 10), repeat=2))
# 기존 팔 자세와 팔꿈치를 반대쪽으로 굽힌 두 가지 해의 탐색 시작값
SEEDS = {"elbow": [-38, -70, -65, 125, 85, -4], "wrist": [104, 80, 50, -130, -56, 0]}


def margin(arm, q):
    """팔 6축 중 가장 가까운 관절 한계까지의 각도(도)."""
    return float(np.rad2deg(np.minimum(q - arm.low, arm.high - q)).min())


def reset(model, q):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("standby").id)
    data.qpos[:6] = data.ctrl[:6] = q
    mj.mj_forward(model, data)
    return data


def path(arm, q, start, neck, shift):
    """정지한 병에 접근하고 닫은 뒤 직립 상태로 60 mm 들어 올리는 기하 검사."""
    model = arm.model
    data = reset(model, q)
    bottle = data.joint("bottle_free").qpos
    bottle[:2] += np.array(shift) * 0.001
    base = bottle[2]
    goal = neck + np.r_[np.array(shift) * 0.001, 0]
    approach = goal + [0, 0, 0.045]
    # 제어기의 S0 사전 검사처럼 대기각에서 각 목표를 독립적으로 풀어야 한다.
    for height in (0.045, 0.0, 0.060):
        arm.solve(q, goal + [0, 0, height])
    robot = model.body_rootid[model.geom_bodyid] == model.body("g_base").id
    limit = margin(arm, q)
    travel = 0.0
    prev = start
    for target, grip, carry in [
        (approach, OPEN, False),
        (goal, OPEN, False),
        (goal, CLOSED, False),
        (goal + [0, 0, 0.06], CLOSED, True),
    ]:
        steps = (
            12
            if grip == CLOSED and not carry
            else max(1, int(np.ceil(np.linalg.norm(target - prev) / 0.005)))
        )
        for u in np.linspace(0, 1, steps + 1)[1:]:
            point = prev + u * (target - prev)
            new = arm.solve(q, point)
            travel += float(np.degrees(np.abs(new - q)).sum())
            q = new
            limit = min(limit, margin(arm, q))
            data.qpos[:6] = q
            g = OPEN + u * (CLOSED - OPEN) if grip == CLOSED and not carry else grip
            data.qpos[6:12] = [g, -g] * 3
            bottle[2] = base + (point[2] - goal[2] if carry else 0)
            mj.mj_fwdPosition(model, data)
            for a, b in data.contact.geom:
                if robot[b]:
                    a, b = b, a
                if robot[a] and not (
                    grip == CLOSED
                    and model.body(model.geom_bodyid[a]).name.startswith("gripper_")
                    and model.geom(b).name
                    in ("bottle_neck", "bottle_cap", "bottle_shoulder")
                ):
                    raise ValueError("collision")
        prev = target
    return limit, travel


def search(model):
    original = model.key("standby").qpos[:6].copy()
    center = Arm(model).pose(original)[0]
    neck = center - [0, 0, 0.045]
    rows = []

    def evaluate(branch, yaw, offset):
        arm = Arm(model, yaw)
        seed = original if branch == "base" else np.radians(SEEDS[branch])
        start = center + np.array(offset) * 0.001
        try:
            q = arm.solve(seed, start)
        except ValueError:
            return
        if reset(model, q).ncon:
            return
        results = []
        for shift in GRID:
            try:
                limit, travel = path(arm, q, start, neck, shift)
                results.append({"margin": limit, "travel": travel})
            except ValueError as exc:
                results.append({"error": str(exc)})
        ok = [r for r in results if "margin" in r]
        rows.append(
            {
                "branch": branch,
                "yaw": yaw,
                "offset": offset,
                "q": q.tolist(),
                "idle": margin(arm, q),
                "count": len(ok),
                "worst": min((r["margin"] for r in ok), default=0),
                "travel": sum(r["travel"] for r in ok) / max(1, len(ok)),
                "grid": results,
            }
        )

    for yaw in [-90, -85, -82, -80, -78, -75, -70, -65, -60]:
        evaluate("base", yaw, (0, 0, 0))
    for branch, yaw in product(SEEDS, range(-48, -39)):
        evaluate(branch, yaw, (0, 0, 0))

    def score(row):
        return (
            row["count"],
            round(row["worst"], 1),
            round(row["idle"], 1),
            -row["travel"],
        )

    best = max(rows, key=score)
    for offset in product((-5, 0, 5), (-5, 0, 5), (0, 10)):
        if any(offset):
            evaluate(best["branch"], best["yaw"], offset)
    for yaw in (-43.75, -43.5, -43.25, -42.75):
        evaluate("elbow", yaw, (0, 0, 0))
    return rows


def validate(row):
    """프레임에서 추정한 목표로만 이동한다. 검증 통계는 제어기로 반환하지 않는다."""
    records = []
    for shift in GRID:
        positions = []

        def observe(model, data, state, positions=positions):
            positions.append(data.qpos[:6].copy())

        trial = run_trial(
            "normal",
            shift=np.array(shift) * 0.001,
            standby=row["q"],
            yaw_deg=row["yaw"],
            on_step=observe,
        )
        last = trial.log[-1]
        cause = last["reason"]
        record = {
            "shift": shift,
            "state": last["state"],
            "reason": cause,
            "t": last["t"],
            "allowed": trial.allowed,
            "truth": bool(trial.truth),
            "rise_mm": last["rise_mm"],
            "targets_valid": trial.log[0]["reason"] != "invalid targets",
            "low": np.min(positions, axis=0).tolist(),
            "high": np.max(positions, axis=0).tolist(),
        }
        records.append(record)
        print(shift, last["state"], cause, record["truth"], flush=True)
    return records


def render(model, rows, indices, records, directory):
    import matplotlib.pyplot as plt

    from scripts.check_v0_scene import work_options

    fig, axes = plt.subplots(
        len(indices),
        2,
        figsize=(10, 3.6 * len(indices)),
        layout="constrained",
        squeeze=False,
    )
    with mj.Renderer(model, height=540, width=900) as renderer:
        camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, camera)
        camera.lookat[:] = [0.08, 0, 0.16]
        camera.distance = 0.74
        camera.azimuth = 125
        camera.elevation = -33
        for (scene, heat), i in zip(axes, indices, strict=True):
            row = rows[i]
            data = reset(model, row["q"])
            renderer.update_scene(data, camera=camera, scene_option=work_options())
            scene.imshow(renderer.render())
            scene.set_axis_off()
            scene.set_title(
                f"#{i}    Yaw {row['yaw']}°    |    Standby margin {row['idle']:.1f}°"
            )
            values = (
                np.array([r.get("margin", np.nan) for r in row["grid"]])
                .reshape(3, 3)
                .T[::-1]
            )
            im = heat.imshow(values, cmap="viridis", vmin=0, vmax=30)
            for (y, x), v in np.ndenumerate(values):
                trial = records[i][3 * x + 2 - y]
                cause = trial["reason"]
                label = (
                    "S5"
                    if trial["allowed"]
                    else (",".join(cause) if isinstance(cause, list) else cause)
                )
                heat.text(
                    x,
                    y,
                    f"{v:.1f}°\n{label}" if np.isfinite(v) else "IK / path",
                    fontsize=9,
                    ha="center",
                    va="center",
                    color="white" if v < 18 else "black",
                )
            heat.set_xticks(range(3), [-10, 0, 10])
            heat.set_yticks(range(3), [10, 0, -10])
            heat.set(
                xlabel="Bottle offset X (mm)",
                ylabel="Y (mm)",
                title="Static margin / dynamic result",
            )
    fig.colorbar(im, ax=axes[:, 1], label="Degrees")
    fig.savefig(directory / "comparison.png", dpi=145)
    plt.close(fig)


def transfer_margin(model, row, shift):
    """기준 박스의 빈 칸 상부까지 회전·반경 보간. 정적 사전 검사만 수행한다."""
    arm = Arm(model, row["yaw"])
    data = reset(model, row["q"])
    q = data.qpos[:6].copy()
    bottle = data.joint("bottle_free").qpos
    bottle[:2] += np.array(shift) * 0.001
    bottle[2] += 0.06
    start = bottle[:2].copy()
    end = data.site("target_cell_center").xpos[:2]
    turn = np.arctan2(start[0] * end[1] - start[1] * end[0], start @ end)
    ratio = np.linalg.norm(end) / np.linalg.norm(start)
    rotation = arm.rotation
    robot = model.body_rootid[model.geom_bodyid] == model.body("g_base").id
    target = model.geom_bodyid == model.body("bottle_target").id
    data.qpos[6:12] = [CLOSED, -CLOSED] * 3
    limit = np.inf
    for u in np.linspace(0, 1, 101):
        c, s = np.cos(turn * u), np.sin(turn * u)
        delta = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        arm.rotation = delta @ rotation
        bottle[:2] = (delta[:2, :2] @ start) * (1 + u * (ratio - 1))
        q = arm.solve(q, bottle[:3] + [0, 0, 0.130])
        data.qpos[:6] = q
        mj.mj_fwdPosition(model, data)
        limit = min(limit, margin(arm, q))
        for a, b in data.contact.geom:
            if robot[b]:
                a, b = b, a
            if (
                robot[a]
                and target[b]
                and model.geom(b).name != "bottle_body"
                and model.body(model.geom_bodyid[a]).name.startswith("gripper_")
            ):
                continue
            if robot[a] or target[a] or target[b]:
                raise ValueError("collision")
    return round(limit, 3)


def report(model, rows, records, directory):
    import csv

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "search.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "seed",
                "yaw_deg",
                "dx_mm",
                "dy_mm",
                "dz_mm",
                "reachable",
                "idle_deg",
                "path_min_deg",
                "travel_deg",
                *[f"J{i}_rad" for i in range(1, 7)],
                *[f"{x}_{y}_deg" for x, y in GRID],
            ]
        )
        for i, r in enumerate(rows):
            writer.writerow(
                [
                    i,
                    r["branch"],
                    r["yaw"],
                    *r["offset"],
                    r["count"],
                    round(r["idle"], 3),
                    round(r["worst"], 3),
                    round(r["travel"], 3),
                    *r["q"],
                    *[
                        round(x["margin"], 3) if "margin" in x else x["error"]
                        for x in r["grid"]
                    ],
                ]
            )
    arm = Arm(model)
    with (directory / "trials.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "x_mm",
                "y_mm",
                "targets_valid",
                "state",
                "reason",
                "time_s",
                "rise_mm",
                "truth",
                "allowed",
                "min_deg",
            ]
        )
        for i, trials in records.items():
            for t in trials:
                reason = t["reason"]
                writer.writerow(
                    [
                        i,
                        *t["shift"],
                        t["targets_valid"],
                        t["state"],
                        ",".join(reason) if isinstance(reason, list) else reason,
                        t["t"],
                        t["rise_mm"],
                        t["truth"],
                        t["allowed"],
                        round(margin(arm, np.array([t["low"], t["high"]])), 3),
                    ]
                )

    with (directory / "transfer.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "x_mm", "y_mm", "static_transfer_margin_deg"])
        for i in records:
            for shift, item in zip(GRID, rows[i]["grid"], strict=True):
                try:
                    result = (
                        transfer_margin(model, rows[i], shift)
                        if "margin" in item
                        else "pick failed"
                    )
                except ValueError as exc:
                    result = str(exc)
                writer.writerow([i, *shift, result])

    # 도달률, 금지 사건 수, 실제 파지 동반 허가, 최소 여유 순으로 비교한다.
    def rank(i):
        trials = records[i]
        return (
            rows[i]["count"],
            -sum(isinstance(t["reason"], list) for t in trials),
            sum(t["allowed"] and t["truth"] for t in trials),
            rows[i]["worst"],
            rows[i]["idle"],
            -rows[i]["travel"],
        )

    candidate = max(records, key=rank)
    print("Comparison candidate", candidate)
    render(model, rows, [0, candidate], records, directory)
    (directory / "candidate.json").write_text(
        json.dumps(
            {"id": candidate, "yaw": rows[candidate]["yaw"], "q": rows[candidate]["q"]},
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--viewer", action="store_true", help="저장된 비교 후보로 시작")
    parser.add_argument(
        "--id", type=int, help="Viewer에서 search.csv의 후보 번호 선택 (0은 원본)"
    )
    args = parser.parse_args()
    model = mj.MjModel.from_xml_path(str(SCENE))
    if args.viewer:
        import csv

        from mujoco import viewer

        with (args.output / "search.csv").open() as stream:
            table = list(csv.DictReader(stream))
        index = (
            args.id
            if args.id is not None
            else json.loads((args.output / "candidate.json").read_text())["id"]
        )
        if not 0 <= index < len(table):
            parser.error("unknown candidate")
        q = [float(table[index][f"J{i}_rad"]) for i in range(1, 7)]
        model.actuator_ctrlrange[:] = model.jnt_range[model.actuator_trnid[:, 0]]
        print(f"#{index} q (deg)", np.degrees(q).round(2), flush=True)
        viewer.launch(model, reset(model, q))
        return
    rows = search(model)
    # 원본, 1차 후보, 위치 보정 후보, 세부 각도 후보
    selected = [
        i
        for i, r in enumerate(rows)
        if i == 0
        or (
            r["branch"] == "elbow"
            and r["offset"] == (0, 0, 0)
            and -46 <= r["yaw"] <= -42.75
        )
    ]
    offsets = [i for i, r in enumerate(rows) if any(r["offset"])]
    selected.append(
        max(
            offsets, key=lambda i: (rows[i]["count"], rows[i]["worst"], rows[i]["idle"])
        )
    )
    records = {i: validate(rows[i]) for i in sorted(selected)}
    report(model, rows, records, args.output)


if __name__ == "__main__":
    main()
