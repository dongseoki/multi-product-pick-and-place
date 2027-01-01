"""팔의 관절각을 MuJoCo v0 모델에 넣어 손끝(TCP) 자세를 JSON으로 출력한다."""

from argparse import ArgumentParser
import json

import mujoco
import numpy as np

from check_v0_scene import SCENE, goal_points_and_bounds, reset_to_standby

# ROS와 MuJoCo가 함께 쓰는 팔 관절 이름이다. 베이스에서 손끝 순서로 적는다.
ARM_JOINTS: tuple[str, ...] = (
    "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3",
    "joint5_to_joint4", "joint6_to_joint5", "joint6output_to_joint6",
)


def tcp_pose(arm_rad: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """관절각에서 손끝 위치와 방향을 구한다(순기구학).

    Args:
        arm_rad: `ARM_JOINTS` 순서의 팔 관절각 6개(rad).
            예: 대기 자세는 약 `[1.504, -0.404, 1.852, 1.571, -1.638, -3.020]`이다.

    Returns:
        `(위치, 방향)`. 위치는 월드 기준 `[x, y, z]`(m), 방향은 3×3 회전 행렬이다.
        예: 대기 자세의 위치는 약 `[0.194, -0.064, 0.163]`이다.

    Raises:
        ValueError: 관절각이 6개가 아니거나 장면 파일을 읽을 수 없는 경우.
        KeyError: 장면에 필요한 관절이나 물체가 없는 경우.
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    reset_to_standby(model, data)
    for name, angle_rad in zip(ARM_JOINTS, arm_rad, strict=True):
        data.joint(name).qpos = angle_rad
    mujoco.mj_forward(model, data)
    # goal_return은 현재 관절각에서 두 병목 접촉점 사이의 중심이다.
    points, _ = goal_points_and_bounds(model, data)
    return points["goal_return"], data.body("gripper_base").xmat.reshape(3, 3)


def main() -> None:
    """명령줄에서 관절각 6개를 받아 손끝 자세를 출력한다."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm_rad", type=float, nargs=len(ARM_JOINTS), help="팔 관절각 6개(rad)")
    position_m, rotation = tcp_pose(parser.parse_args().arm_rad)
    print(json.dumps({"position_m": position_m.tolist(), "rotation": rotation.tolist()}))


if __name__ == "__main__":
    main()
