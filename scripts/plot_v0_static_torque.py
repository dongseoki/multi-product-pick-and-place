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

logger: logging.Logger = logging.getLogger(__name__)

# 이 그래프가 전제로 하는 v0 병의 무게(kg)
BOTTLE_MASS_KG: float = 0.100
# 두 방법으로 구한 토크를 비교할 때 허용할 계산 오차(N·m)
TORQUE_TOLERANCE_NM: float = 1e-10
# 범례의 한글을 표시할 글꼴 후보. 앞에 있는 글꼴을 먼저 쓴다.
KOREAN_FONTS: tuple[str, ...] = (
    "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "Apple SD Gothic Neo",
)
BAR_COLORS: tuple[str, ...] = ("#428895", "#12525B", "#B96922")
BAR_WIDTH: float = 0.24

# (팔과 그리퍼가 스스로 버티는 토크, 병 때문에 더 필요한 토크). 각각 관절 6개의 값(N·m)이다.
TorquePair = tuple[np.ndarray, np.ndarray]


def static_torques(
    model: mujoco.MjModel, data: mujoco.MjData, joint_ids: list[int],
) -> TorquePair:
    """멈춰 있는 자세를 버티려면 각 관절이 얼마나 힘을 줘야 하는지 구한다.

    토크는 물체를 돌리려는 힘의 크기다. 손잡이를 길게 잡을수록 나사가 쉽게 돌듯,
    같은 무게도 관절에서 멀수록 큰 토크가 필요하다.

    Args:
        model: v0 장면의 MuJoCo 모델. 예: `mujoco.MjModel.from_xml_path("scenes/v0.xml")`.
        data: 병을 든 자세에서 멈춘 상태. `mj_forward`까지 계산해 두어야 한다.
            예: 경로 검사기가 콜백에 넘겨주는 `data`.
        joint_ids: 팔 관절 6개의 번호. 어깨 쪽 J1부터 손목 쪽 J6까지의 순서다.
            예: `[0, 1, 2, 3, 4, 5]`.

    Returns:
        `(팔과 그리퍼의 토크, 병이 더하는 토크)`. 각각 관절 6개의 값(N·m)이며 부호는
        도는 방향이다. 둘을 더하면 병을 든 전체 토크가 된다.
        예: 병을 다 들어 올린 자세의 J2 값은 약 `-0.215`와 `-0.050`이다.

    Raises:
        AssertionError: 두 가지 방법으로 구한 병의 토크가 서로 다른 경우.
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
        payload, np.sum(data.xaxis[joint_ids] * moment, axis=1), rtol=0, atol=TORQUE_TOLERANCE_NM,
    )
    return data.qfrc_bias[dofs].copy(), payload


def collect_torques() -> dict[str, TorquePair]:
    """v0 작업 경로를 따라가며 비교할 세 자세의 토크를 모은다.

    Returns:
        그래프 범례에 쓸 자세 이름마다 `static_torques`의 결과를 담은 딕셔너리.
        예: `"들어 올리기 완료 (투입 위치 위)"`를 포함해 세 자세가 들어 있다.

    Raises:
        PathCheckError: 작업 경로가 도달·접촉 검사를 통과하지 못한 경우.
        RuntimeError: 자세가 멈춰 있지 않거나 병의 무게가 100 g이 아닌 경우.
    """
    samples: dict[str, list[TorquePair]] = {phase: [] for phase in ("lift", "transfer", "placement descent")}

    def record(
        phase: str, model: mujoco.MjModel, data: mujoco.MjData, joint_ids: list[int],
    ) -> None:
        """병을 들고 있는 자세이면 토크를 계산해 모아 둔다.

        Args:
            phase: 지금 검사하는 작업 단계의 이름. 예: `"lift"`는 들어 올리는 단계다.
            model: 검사 중인 장면의 MuJoCo 모델. 예: 경로 검사기가 넘겨주는 `model`.
            data: 검사를 통과한 자세의 상태. 예: 경로 검사기가 넘겨주는 `data`.
            joint_ids: 팔 관절 6개의 번호. 예: `[0, 1, 2, 3, 4, 5]`.

        Raises:
            RuntimeError: 자세가 멈춰 있지 않거나 병의 무게가 100 g이 아닌 경우.
        """
        if phase not in samples:
            return
        if np.any(data.qvel):
            raise RuntimeError("Static torque requires zero joint velocities")
        if not np.isclose(model.body(BOTTLE).mass[0], BOTTLE_MASS_KG, rtol=0, atol=1e-9):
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


def save_plot(torques: dict[str, TorquePair], output: Path) -> None:
    """관절마다 필요한 토크의 크기를 자세별 막대로 그려 PNG 파일로 저장한다.

    Args:
        torques: 자세 이름마다 두 토크를 담은 딕셔너리. 예: `collect_torques()`의 반환값.
        output: 저장할 PNG 파일의 경로. 예: `Path("docs/v0-static-torque.png")`.

    Raises:
        OSError: 파일을 저장할 수 없는 경우.
        ValueError: 자세의 수가 준비한 막대 색 3개와 다른 경우. 후보에 있는 한글 글꼴이
            하나도 없어 대신 쓰는 글꼴 이름을 matplotlib이 거부하는 경우에도 발생한다.
    """
    # 각 관절에서 팔·그리퍼와 병의 부호 있는 토크를 먼저 합한 뒤 크기를 그린다.
    plt.switch_backend("Agg")
    joints = np.arange(6)
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for index, ((label, (arm, payload)), color) in enumerate(zip(torques.items(), BAR_COLORS, strict=True)):
        bars = ax.bar(
            joints + (index - 1) * BAR_WIDTH, abs(arm + payload), BAR_WIDTH, label=label, color=color,
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    # 제목, 눈금, 보조선을 정리한다.
    ax.set_title("myCobot 280 M5  |  Static torque with a 100 g bottle", loc="left", fontweight="bold")
    ax.set_ylabel("Holding torque magnitude (N·m)")
    ax.set_xticks(joints, [f"J{i}" for i in range(1, 7)])
    ax.margins(y=0.24)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    # 범례는 한글이므로 컴퓨터에 설치된 한글 글꼴을 찾아 쓴다.
    installed_fonts = set(get_font_names())
    legend_font = next((font for font in KOREAN_FONTS if font in installed_fonts), "sans-serif")
    ax.legend(loc="upper right", frameon=False, prop={"family": legend_font})
    ax.set_xlabel(f"v0 reference layout  •  MuJoCo {mujoco.__version__}  •  Gravity only")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def print_torques(torques: dict[str, TorquePair]) -> None:
    """자세마다 관절 6개의 토크를 표로 출력한다.

    Args:
        torques: 자세 이름마다 두 토크를 담은 딕셔너리. 예: `collect_torques()`의 반환값.
    """
    for label, (arm, payload) in torques.items():
        print(f"\n{label} [N·m]    Arm/gripper   Bottle      Total")
        for joint, (arm_value, bottle_value) in enumerate(zip(arm, payload, strict=True), 1):
            total = arm_value + bottle_value
            print(f"J{joint}                    {arm_value:>+9.6f}  {bottle_value:>+9.6f}  {total:>+9.6f}")


def main() -> None:
    """토크를 계산해 화면에 표로 보여 주고 그래프를 저장한다.

    Raises:
        PathCheckError: 작업 경로가 도달·접촉 검사를 통과하지 못한 경우.
        ValueError: 쓸 수 있는 한글 글꼴이 없어 그래프를 그리지 못한 경우.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=SCENE.parent.parent / "docs" / "v0-static-torque.png",
    )
    args = parser.parse_args()
    logger.info("event=static_torque scene=%s output=%s", SCENE, args.output)
    torques = collect_torques()
    print_torques(torques)
    save_plot(torques, args.output)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging()
    main()
