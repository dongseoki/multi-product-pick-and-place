"""회차 배치의 재현성, v0 물리 경계 및 리셋 상태를 검사한다."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from check_v0_scene import pickup_and_placement_xy_bounds
from src.multi_ppp_application.multi_ppp_application.layout_generator import (
    generate_layout, layout_bounds, prepare_scene, read_layouts,
)

SCENE = Path(__file__).resolve().parents[1] / "scenes/v0.xml"


def test_seeded_layout_is_independent_of_batch_length_and_order(tmp_path):
    """시드와 ID가 같으면 단독 재실행 및 CSV 재생에서 같은 배치를 복원한다."""
    # Given: 10회 배치와 동일한 장면을 사용하는 단독 실행 디렉터리 준비
    batch, single, replay = (tmp_path / name for name in ("batch", "single", "replay"))
    prepare_scene(SCENE, batch, 42, 1, 10)

    # When: 7회차만 재생성하고 다른 시드로 전체 CSV를 재생
    prepare_scene(SCENE, single, 42, 7, 1)
    prepare_scene(SCENE, replay, 43, 1, 10, batch / "layouts.csv")
    layouts = read_layouts(batch / "layouts.csv")
    lower, upper = layout_bounds(ET.parse(SCENE))
    other = generate_layout(43, 7, lower, upper)

    # Then: 동일 시드 또는 CSV 재생은 원본과 같고 다른 시드의 생성 결과는 다름
    assert list(layouts) == list(range(1, 11))
    assert read_layouts(single / "layouts.csv") == {7: layouts[7]}
    assert (batch / "v0.xml").read_bytes() == (replay / "v0.xml").read_bytes()
    assert len(set(layout.xy for layout in layouts.values())) == 10
    assert other != layouts[7]


@pytest.mark.parametrize("seed,first,count", [(-1, 1, 1), (1, 0, 1), (42, 1, 0), (42, 2**32-1, 2)])
def test_bad_batch_rejected_before_writing(tmp_path, seed, first, count):
    """잘못된 시드나 회차 범위는 실행 장면을 만들기 전에 거절한다."""
    # Given: 새 실행 경로 준비
    out = tmp_path / "batch"

    # When: 허용 범위를 벗어난 배치 생성 요청
    with pytest.raises(ValueError):
        prepare_scene(SCENE, out, seed, first, count)

    # Then: 실행 파일이 남지 않음
    assert not out.exists()


@pytest.mark.parametrize("rows", ["", "1,42,0,0,0,0", "1,42,nan,0,0,0", "1,42,0,0,0,0\n" * 2])
def test_bad_replay_is_never_resampled(tmp_path, rows):
    """누락·중복·범위 초과·비유한 좌표를 재추출 없이 차단한다."""
    # Given: 잘못된 재생용 배치 목록 준비
    path = tmp_path / "layouts.csv"
    path.write_text("episode_id,seed,pickup_x,pickup_y,box_x,box_y\n" + rows)

    # When: 저장된 좌표로 실행 장면을 만들도록 요청
    with pytest.raises(ValueError):
        prepare_scene(SCENE, tmp_path / "output", 42, 1, 1, path)

    # Then: 난수로 대체한 장면을 생성하지 않음
    assert not (tmp_path / "output").exists()


@pytest.mark.skipif(not (SCENE.parent / "_mycobot/robot.xml").exists(), reason="v0 모델 필요")
def test_reset_restores_layout_and_standby_without_drift(tmp_path):
    """상태를 오염시킨 뒤 A→B→A로 리셋하면 벨트는 고정되고 병·상자와 대기 상태가 복원된다."""
    # Given: 기준 장면의 물리 경계와 10회 실행용 키프레임 준비
    original = mj.MjModel.from_xml_path(str(SCENE))
    ref = mj.MjData(original)
    mj.mj_resetDataKeyframe(original, ref, original.key("standby").id)
    mj.mj_forward(original, ref)
    pick, cell = pickup_and_placement_xy_bounds(original, ref)
    site = ref.site("target_cell_center").xpos
    box = ref.body("packing_box").xpos
    model = mj.MjModel.from_xml_path(str(prepare_scene(SCENE, tmp_path, 42, 1, 10)))
    data = mj.MjData(model)
    layouts = read_layouts(tmp_path / "layouts.csv")

    # When: 런처의 경계 계산과 각 회차 키프레임 복원 실행
    bounds = layout_bounds(ET.parse(SCENE))
    for episode in [*layouts, 1]:
        data.qpos[:] = 1
        data.ctrl[:] = -0.5
        data.qvel[:] = 1
        data.time = 999
        data.mocap_pos[:] = 1
        mj.mj_resetDataKeyframe(model, data, model.key(f"episode_{episode}").id)
        mj.mj_forward(model, data)

        # Then: 원본 물리 경계, 대기 명령 및 모든 물체의 실제 월드 좌표 확인
        np.testing.assert_allclose(bounds, np.c_[pick, cell - site[:2] + box[:2]])
        xy = layouts[episode].xy
        assert np.all(bounds[0] <= xy) and np.all(xy <= bounds[1])
        shift = np.r_[xy[2:] - box[:2], 0]
        assert data.time == 0 and not data.qvel.any()
        np.testing.assert_array_equal(data.qpos[:12], ref.qpos[:12])
        np.testing.assert_array_equal(data.ctrl, ref.ctrl)
        assert data.ctrl[6] == 0.15
        np.testing.assert_allclose(data.geom("conveyor_belt").xpos, ref.geom("conveyor_belt").xpos)
        np.testing.assert_allclose(data.body("bottle_target").xpos, [*xy[:2], -0.012])
        np.testing.assert_allclose(data.site("target_cell_center").xpos, site + shift)
        bodies = ["packing_box", "bottle_placed_1", "bottle_placed_2", "bottle_placed_3"]
        for body in bodies:
            np.testing.assert_allclose(data.body(body).xpos, ref.body(body).xpos + shift)
            np.testing.assert_allclose(data.body(body).xquat, ref.body(body).xquat)

        # When: 대기 명령을 유지한 채 1초 물리 진행
        mj.mj_step(model, data, nstep=1000)

        # Then: 박스 고정과 관절 오차·속도 확인
        np.testing.assert_allclose(data.body("packing_box").xpos, box + shift)
        np.testing.assert_allclose(data.qpos[:7], ref.ctrl, atol=0.001)
        assert np.max(abs(data.qvel[:7])) < 0.01
