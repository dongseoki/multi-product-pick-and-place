"""v0 장면 검사가 정상 장면은 통과시키고 어긋난 장면은 이유와 함께 거부하는지 확인한다."""

from collections.abc import Callable
from math import pi
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest

from check_v0_scene import SCENE, bottle_bottom_waypoints, check_scene, save_png, yaw_matrix


@pytest.fixture
def scene_spec() -> mujoco.MjSpec:
    """시험마다 고쳐 볼 수 있는 v0 장면 설계도를 새로 만든다.

    Returns:
        v0 장면의 설계도. 예: `scene_spec.geom("support").pos`로 받침대의 위치를 고친다.
    """
    if not (SCENE.parent / "_mycobot" / "robot.xml").is_file():
        pytest.skip("먼저 scripts/prepare_v0_robot.py로 v0 모델 생성")
    return mujoco.MjSpec.from_file(str(SCENE))


def raise_bench(spec: mujoco.MjSpec) -> None:
    """작업대 상판을 1 cm 올린다.

    Args:
        spec: 고칠 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
    """
    spec.geom("workbench_top").pos[2] += 0.01


def double_bottle_mass(spec: mujoco.MjSpec) -> None:
    """집을 병의 몸통을 두 배로 무겁게 한다.

    Args:
        spec: 고칠 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
    """
    spec.geom("bottle_body").mass *= 2


def widen_packing_camera(spec: mujoco.MjSpec) -> None:
    """배치부 카메라의 시야각을 허용 범위(40~60도) 밖인 70도로 넓힌다.

    Args:
        spec: 고칠 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
    """
    spec.camera("packing_view").fovy = 70


def move_target_cell(spec: mujoco.MjSpec) -> None:
    """빈 칸의 가운데 표시를 x 방향으로 1 cm 옮긴다.

    Args:
        spec: 고칠 장면 설계도. 예: `mujoco.MjSpec.from_file("scenes/v0.xml")`.
    """
    spec.site("target_cell_center").pos[0] += 0.01


def test_v0_scene_passes(scene_spec: mujoco.MjSpec) -> None:
    """고치지 않은 v0 장면은 모든 검사를 통과하고 1초 뒤의 상태를 돌려준다."""
    # Given: 원본 그대로의 v0 모델 준비
    model = scene_spec.compile()

    # When: 장면 검사 실행
    data = check_scene(model)

    # Then: 1초 동안 시뮬레이션한 상태가 반환됨
    assert data.time == pytest.approx(1.0)


@pytest.mark.parametrize("change, reason", [
    (raise_bench, "Workbench must be 0.880 m"),
    (double_bottle_mass, "Wrong bottle masses"),
    (widen_packing_camera, "packing: wrong angle or FOV"),
    (move_target_cell, "Target center outside expected box cell"),
])
def test_changed_scene_is_rejected_with_reason(
    scene_spec: mujoco.MjSpec, change: Callable[[mujoco.MjSpec], None], reason: str,
) -> None:
    """설계와 다르게 고친 장면은 무엇이 어긋났는지 알리는 오류로 거부한다."""
    # Given: 한 가지를 설계와 다르게 고친 모델 준비
    change(scene_spec)
    model = scene_spec.compile()

    # When: 장면 검사 실행
    with pytest.raises(RuntimeError) as error:
        check_scene(model)

    # Then: 고친 항목에 맞는 이유가 오류에 담김
    assert reason in str(error.value)


def test_waypoints_rise_and_turn_toward_cell() -> None:
    """집을 곳 위로 올라간 뒤 빈 칸 방향으로 도는 경유지를 계산한다."""
    # Given: 로봇에서 같은 거리에 있고 서로 90도 떨어진 집을 곳과 빈 칸
    pickup = np.array([0.2, 0.0, 0.0])
    placement = np.array([0.0, 0.2, 0.01])

    # When: 경유지와 회전각 계산
    approach, lifted, above_cell, turn_rad = bottle_bottom_waypoints(pickup, placement)

    # Then: 접근은 4.5 cm, 들어 올리기는 6 cm 위이고 90도 돌면 빈 칸 위에 도착
    np.testing.assert_allclose(approach, [0.2, 0.0, 0.045])
    np.testing.assert_allclose(lifted, [0.2, 0.0, 0.060])
    np.testing.assert_allclose(above_cell, [0.0, 0.2, 0.060], atol=1e-12)
    assert turn_rad == pytest.approx(pi / 2)
    np.testing.assert_allclose(yaw_matrix(turn_rad) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_saved_png_keeps_colors(tmp_path: Path) -> None:
    """저장한 PNG를 다른 라이브러리로 읽어도 픽셀의 색과 위치가 그대로다."""
    # Given: 픽셀마다 색이 다른 세로 2, 가로 3 크기의 그림 준비
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3) * 10
    path = tmp_path / "colors.png"

    # When: PNG로 저장한 뒤 OpenCV로 다시 읽기
    save_png(path, rgb)
    loaded = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    # Then: 원래 배열과 같음
    np.testing.assert_array_equal(loaded, rgb)
