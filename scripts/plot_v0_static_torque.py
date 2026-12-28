"""v0 로봇팔이 100 g 병을 들고 정지할 때 필요한 관절 토크를 계산하고 그린다."""

import logging
from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np
from check_neck_grasp import BOTTLE
from check_v0_layout import check_pick_and_place_path
from check_v0_scene import SCENE
from matplotlib import pyplot as plt
from matplotlib.font_manager import get_font_names

logger = logging.getLogger(__name__)


def static_torques(model, data, joint_ids):
    """한 자세에서 중력을 버티는 팔·그리퍼 토크와 병의 추가 토크를 구한다.

    Args:
        model: v0 장면의 MuJoCo 모델.
        data: 목표 자세를 설정하고 정지 상태에서 `mj_forward`를 호출한 데이터.
        joint_ids: J1부터 J6까지 순서대로 나열한 팔 관절 ID.

    Returns:
        팔·그리퍼 자체의 토크와 병이 추가하는 토크를 담은 두 배열.
        각 배열의 값은 관절축 방향을 부호로 표시한 N·m이며,
        두 배열을 더하면 병을 든 상태의 총 정적 토크가 된다.
    """
    dofs = model.jnt_dofadr[joint_ids]
    bottle = model.body(BOTTLE).id
    center = data.xipos[bottle]
    weight = model.body_mass[bottle] * model.opt.gravity

    # 자유 물체인 병의 무게는 팔의 qfrc_bias에 포함되지 않는다.
    # 병 무게중심에 작용하는 아래 방향 힘을 그리퍼가 받는 하중으로 관절축에 투영한다.
    load = np.zeros(model.nv)
    mujoco.mj_applyFT(
        model, data, weight, np.zeros(3), center, model.body("gripper_base").id, load,
    )
    # 중력을 버티기 위해 관절이 내는 토크는 투영된 하중과 방향이 반대다.
    payload = -load[dofs]

    # 관절 원점에서 병 무게중심까지의 벡터와 힘을 외적해 같은 값을 검산한다.
    moment = np.cross(center - data.xanchor[joint_ids], -weight)
    np.testing.assert_allclose(
        payload, np.sum(data.xaxis[joint_ids] * moment, axis=1), rtol=0, atol=1e-10,
    )
    return data.qfrc_bias[dofs].copy(), payload


def collect_torques():
    """기존 v0 경로를 검사하고 비교에 사용할 세 자세의 토크를 반환한다.

    반환 딕셔너리는 범례 문구를 키로 사용한다. 각 값은
    `static_torques`가 반환하는 팔·그리퍼 토크와 병의 추가 토크다.
    """
    samples = {phase: [] for phase in ("lift", "transfer", "placement descent")}

    def record(phase, model, data, joint_ids):
        """경로 검사기에서 넘겨받은 표본 중 병을 들고 있는 구간의 토크를 기록한다."""
        if phase in samples:
            if np.any(data.qvel):
                raise RuntimeError("Static torque requires zero joint velocities")
            if not np.isclose(model.body(BOTTLE).mass[0], 0.100, rtol=0, atol=1e-9):
                raise RuntimeError("This comparison requires the v0 100 g bottle")
            samples[phase].append(static_torques(model, data, joint_ids))

    check_pick_and_place_path(SCENE, on_pose=record)
    # 이송의 시작·끝 자세를 제외하고 J2 토크의 절댓값이 가장 큰 표본을 고른다.
    transfer = max(samples["transfer"][1:-1], key=lambda pair: abs(pair[0][1] + pair[1][1]))
    return {
        # 병을 투입 위치에서 수직으로 다 들어 올렸고, 가로 이송은 시작하기 전이다.
        "들어 올리기 완료 (투입 위치 위)": samples["lift"][-1],
        "이송 중 (J2 토크 절댓값 최대)": transfer,
        # 마지막 하강 표본은 병이 칸 바닥에 닿으므로 바로 앞 표본을 사용한다.
        "배치 직전 (병이 칸 바닥에 닿기 전)": samples["placement descent"][-2],
    }


def save_plot(torques, output):
    """관절별 총 토크의 크기를 자세별로 나란히 그려 PNG 파일로 저장한다.

    Args:
        torques: `collect_torques`가 반환한 자세별 토크.
        output: PNG를 저장할 경로.
    """
    plt.switch_backend("Agg")
    joints = np.arange(6)
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    colors = ("#428895", "#12525B", "#B96922")
    for index, ((label, (arm, payload)), color) in enumerate(zip(torques.items(), colors, strict=True)):
        # 각 관절에서 팔·그리퍼와 병의 부호 있는 토크를 먼저 합한 뒤 크기를 그린다.
        bars = ax.bar(joints + (index - 1) * width, abs(arm + payload), width, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_title("myCobot 280 M5  |  Static torque with a 100 g bottle", loc="left", fontweight="bold")
    ax.set_ylabel("Holding torque magnitude (N·m)")
    ax.set_xticks(joints, [f"J{i}" for i in range(1, 7)])
    ax.margins(y=0.24)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    installed_fonts = set(get_font_names())
    korean_fonts = ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "Apple SD Gothic Neo")
    legend_font = next((font for font in korean_fonts if font in installed_fonts), "sans-serif")
    ax.legend(loc="upper right", frameon=False, prop={"family": legend_font})
    ax.set_xlabel(f"v0 reference layout  •  MuJoCo {mujoco.__version__}  •  Gravity only")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    """출력 경로를 받고, 자세별 토크를 콘솔에 표시한 뒤 그래프를 저장한다."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=SCENE.parent.parent / "docs" / "v0-static-torque.png",
    )
    args = parser.parse_args()
    logger.info("event=static_torque scene=%s output=%s", SCENE, args.output)
    torques = collect_torques()
    for label, (arm, payload) in torques.items():
        print(f"\n{label} [N·m]    Arm/gripper   Bottle      Total")
        for joint, (arm_value, bottle_value) in enumerate(zip(arm, payload, strict=True), 1):
            total = arm_value + bottle_value
            print(f"J{joint}                    {arm_value:>+9.6f}  {bottle_value:>+9.6f}  {total:>+9.6f}")
    save_plot(torques, args.output)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
