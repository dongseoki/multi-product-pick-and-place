"""v0 대기 자세의 작업 RGB로 직립 병의 현재·안착 후 병목 중심을 추정한다."""

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration, View
from .rgb_camera import Frame

PICK_FLOOR = -0.012
CELL_FLOOR = -0.007
CAP_HEIGHT = 0.150
NECK_HEIGHT = 0.130
CAP_RADIUS = 0.015
WALL_TOP = CELL_FLOOR + 0.040
PITCH = 0.070
LIMIT = 0.002  # 4단계에서 검출에 배분한 수평 오차(m)


@dataclass(frozen=True)
class Target:
    """병목 중심 추정 결과. 손끝 오프셋은 이후 제어 단계에서 적용한다.

    Attributes:
        time_s: 촬영 시각(초). 영상 누락 시 None.
        position_m: 베이스 기준 (x, y, z) 위치(m). 무효이면 None.
        error_m: 영상의 기하 일치도와 픽셀 크기로 추정한 수평 오차(m).
            예를 들어 0.001은 1 mm다. 무효이면 무한대다.
        frame_id: 로봇 베이스 좌표계 이름.
        axis: 직립 병의 축 단위벡터. 원통의 축 주위 회전은 지정하지 않는다.
    """

    time_s: float | None
    position_m: tuple[float, float, float] | None = None
    error_m: float = float("inf")
    frame_id: str = "base"
    axis: tuple[int, int, int] = (0, 0, 1)

    @property
    def valid(self) -> bool:
        """이동 목표로 쓸 수 있는 좌표가 있고 오차가 검출 한도 이내인지 반환한다."""
        return self.position_m is not None and 0 <= self.error_m <= LIMIT


def _caps(rgb, view: View, floor):
    """RGB에서 밝은 빨간 뚜껑 윗면을 찾아 (중심 xy, 오차) 목록을 m로 반환한다.

    view는 촬영 시점의 보정값, floor는 병 바닥 높이(m)다. 투입부에서는
    화면 양쪽에 함께 보이는 배치부 병을 제외한다.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 65, 200), (8, 255, 255))
    if floor == PICK_FLOOR:
        w = mask.shape[1]
        mask[:, : w // 4] = mask[:, 3 * w // 4 :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        if len(contour) < 20:
            continue
        # 손가락에 일부 가려져도 남아 있는 원호가 반원보다 길면
        # 최소 외접원의 중심으로 뚜껑 중심을 복원할 수 있다.
        z = floor + CAP_HEIGHT
        points = np.array([view.on_plane(p, z)[:2] for p in contour[:, 0]], np.float32)
        center, radius = cv2.minEnclosingCircle(points)
        if abs(radius - CAP_RADIUS) > LIMIT:
            continue
        center = np.array(center)
        uv = view.project([*center, z])
        pixel = np.linalg.norm(view.on_plane(uv + [0, 1], z)[:2] - center)
        residual = abs(np.linalg.norm(points - center, axis=1) - CAP_RADIUS)
        error = np.quantile(residual, 0.65) + pixel
        if error <= LIMIT:
            result.append((center, error))
    return result


def _grid(rgb, view, proposal):
    """이웃한 뚜껑으로 예측한 박스 중심 주변에서 외벽과 칸막이의 양쪽 경계를 찾는다.

    rgb는 수직 하향 영상, view는 보정값, proposal은 중심 xy(m)다.
    가로·세로 각각 최대 여섯 경계선의 위치로 보정한 중심 xy와 오차(m)를 반환한다.
    """
    uv = view.project([*proposal, WALL_TOP])
    scale = view.intrinsic[0, 0] / (view.origin[2] - WALL_TOP)
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 20, 55)
    span = round(PITCH * scale)
    x, y = np.rint(uv).astype(int)
    shifts = []
    for center, image, row in [(uv[0], edges, y), (uv[1], edges.T, x)]:
        profile = np.count_nonzero(image[row - span : row + span], axis=0)
        offsets = []
        for wall in (-PITCH, 0, PITCH):
            for side in (-0.0025, 0.0025):
                expected = center + scale * (wall + side)
                indices = np.flatnonzero(
                    abs(np.arange(len(profile)) - expected) <= 0.002 * scale
                )
                if not len(indices) or profile[indices].max() < 0.24 * span:
                    # 벨트 끝에서는 외벽 바깥쪽 한 선이 배경에 묻힐 수 있다.
                    if wall and wall * side > 0:
                        continue
                    raise ValueError("missing wall edge")
                peak = indices[np.argmax(profile[indices])]
                offsets.append((peak - expected) / scale)
        if len(offsets) < 5:
            raise ValueError("missing outer walls")
        shifts.append(offsets)
    shift = np.array([np.median(values) for values in shifts])
    error = (
        max(
            np.max(abs(np.array(values) - mid))
            for values, mid in zip(shifts, shift, strict=True)
        )
        + 1 / scale
    )
    return proposal + shift * [1, -1], error


def _empty_cell(rgb, view, caps):
    """세 뚜껑의 xy·오차와 RGB 격자를 대조해 유일한 빈 칸의 중심 xy와 오차(m)를 구한다."""
    centers = np.array([xy for xy, _ in caps])
    proposal = (centers.max(axis=0) + centers.min(axis=0)) / 2
    origin, error = _grid(rgb, view, proposal)
    cells = origin + PITCH / 2 * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
    distances = np.linalg.norm(centers[:, None] - cells, axis=2)
    empty = set(range(4)) - set(distances.argmin(axis=1))
    if len(empty) != 1 or distances.min(axis=1).max() > 0.0075:
        raise ValueError("ambiguous occupancy")
    xy = cells[empty.pop()]
    # 바닥 중심 주변 30 mm 사각형에 실제 바닥색이 보여야 한다.
    u, v = np.rint(view.project([*xy, CELL_FLOOR])).astype(int)
    r = round(0.015 * view.intrinsic[0, 0] / (view.origin[2] - CELL_FLOOR))
    patch = rgb[v - r : v + r, u - r : u + r]
    if patch.shape[:2] != (2 * r, 2 * r):
        raise ValueError("floor outside frame")
    floor = cv2.inRange(
        cv2.cvtColor(patch, cv2.COLOR_RGB2HSV), (95, 20, 80), (115, 90, 235)
    )
    if np.count_nonzero(floor) < 0.90 * (2 * r) ** 2:
        raise ValueError("floor obscured")
    return xy, error


def _estimate(frame, calibration, name, episode_id, now_s, max_age_s):
    """카메라 이름과 회차·시각(초)을 검사하고 검출 실패 시 위치 없는 Target을 반환한다."""
    invalid = Target(None if frame is None else frame.time_s)
    if frame is None or frame.camera_id != name:
        return invalid
    try:
        view = calibration.view(
            frame, episode_id=episode_id, now_s=now_s, max_age_s=max_age_s
        )
        pick = name == "pickup_view"
        floor = PICK_FLOOR if pick else CELL_FLOOR
        caps = _caps(frame.rgb, view, floor)
        if len(caps) != (1 if pick else 3):
            return invalid
        xy, error = caps[0] if pick else _empty_cell(frame.rgb, view, caps)
    except ValueError:
        return invalid
    if not 0 <= error <= LIMIT:
        return invalid
    return Target(
        frame.time_s, (float(xy[0]), float(xy[1]), floor + NECK_HEIGHT), float(error)
    )


def estimate_pick(
    frame: Frame | None, calibration: Calibration, *, episode_id, now_s, max_age_s
) -> Target:
    """투입부의 유일한 뚜껑에서 현재 병목 중심을 계산한다.

    Args:
        frame: pickup_view 작업 영상. 누락 시 None.
        calibration: 4단계 카메라 보정값.
        episode_id: 현재 회차 번호.
        now_s: 현재 시뮬레이션 시각(초).
        max_age_s: 허용 영상 경과 시간(초). 예를 들어 0.02는 20 ms다.

    Returns:
        베이스 기준 병목 중심(m)을 담은 Target. 검출 실패 시 위치는 None이다.
    """
    return _estimate(frame, calibration, "pickup_view", episode_id, now_s, max_age_s)


def estimate_place(
    frame: Frame | None, calibration: Calibration, *, episode_id, now_s, max_age_s
) -> Target:
    """2×2 박스의 빈 칸에 병이 직립했을 때의 병목 중심을 계산한다.

    Args:
        frame: packing_view 작업 영상. 누락 시 None.
        calibration: 4단계 카메라 보정값.
        episode_id: 현재 회차 번호.
        now_s: 현재 시뮬레이션 시각(초).
        max_age_s: 촬영 후 허용할 최대 경과 시간(초).

    Returns:
        베이스 기준 목표 병목 중심(m)을 담은 Target. 빈 칸이 불확실하면 위치는 None이다.
    """
    return _estimate(frame, calibration, "packing_view", episode_id, now_s, max_age_s)
