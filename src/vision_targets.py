"""v0 대기 자세의 작업 RGB로 직립 병의 현재·안착 후 병목 중심을 추정한다."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration, InvalidFrameError, View
from .rgb_camera import Frame

logger = logging.getLogger(__name__)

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
        """이동 목표로 사용할 위치가 있고 추정 수평 오차가 허용 범위인지 판정한다.

        Returns:
            position_m이 있고 0 <= error_m <= LIMIT이면 True다.

        함수 상세 설명:
            파지·배치 목표를 제어기에 넘기기 전에 if target.valid: 로 확인한다.
            @property로 정의했으므로 괄호 없이 읽는다.

            LIMIT은 v0에서 영상 검출에 배분한 0.002 m(2 mm)다. error_m은
            영상에서 추정한 값이므로 이 판정만으로 실제 파지 오차나 로봇의
            도달 가능성을 보장하지 않는다. 촬영 시각은 추정 단계에서 검사한다.

            참고 자료:
                Python property와 속성 접근
                https://docs.python.org/3/library/functions.html#property
        """
        return self.position_m is not None and 0 <= self.error_m <= LIMIT


def _detect_cap_centers(
    rgb: np.ndarray, view: View, floor: float,
) -> list[tuple[np.ndarray, float]]:
    """밝은 빨간색 뚜껑의 윤곽에서 실제 중심과 수평 오차를 추정한다.

    Args:
        rgb: 원본 작업 영상. (높이, 너비, 3) 모양의 uint8 RGB 배열.
        view: 촬영 시점과 원본 해상도에 맞는 카메라 보정 정보.
        floor: 병이 놓인 바닥의 베이스 기준 높이(m).

    Returns:
        (중심 xy 배열, 추정 오차) 튜플의 목록. 두 값의 단위는 m이며
        조건을 만족하는 윤곽이 없으면 빈 목록이다.

    Raises:
        ValueError: 뚜껑 평면으로의 역투영이나 중심의 재투영에 실패한 경우.

    함수 상세 설명:
        투입부에서는 _detect_cap_centers(frame.rgb, view, PICK_FLOOR)로 호출한다.
        색상·채도·명도(HSV)가 각각 0~8, 65~255, 200~255인 픽셀을
        남긴다. 투입부 영상은 양옆에 보이는 배치부 병을 제외하기 위해
        좌우에서 너비의 1/4씩을 가린다. 박스 이동으로 이 영역 안에 들어온
        배치부 병은 역투영 후 베이스 Y 부호로 구분한다.

        외곽선 점이 20개 이상이면 각 픽셀을 z = floor + CAP_HEIGHT인
        뚜껑 윗면에 역투영한다. 이 평면에서 최소 외접원(Minimum Enclosing
        Circle)을 구하면 원근 효과를 제거한 좌표로 반지름을 비교할 수 있다.
        반지름이 설계값 CAP_RADIUS(15 mm)와 2 mm 넘게 다르면 제외한다.

        윤곽점 p_i와 외접원 중심 c의 거리에 유클리드 노름을 사용한다.

            residual_i = abs(||p_i - c||₂ - CAP_RADIUS)
            error = quantile(residual, 0.65) + pixel

        pixel은 c를 영상에 투영한 뒤 아래로 1 px 옮겨 같은 평면에
        역투영했을 때의 수평 이동 거리(m)다. 일부 가려진 윤곽점의 큰
        잔차가 결과를 좌우하지 않도록 65백분위수를 쓴다. 색 범위와
        분위수는 v0 검출 설정이며 error가 LIMIT 이하인 후보만 남긴다.

        참고 자료:
            OpenCV HSV 범위 마스크와 윤곽선·최소 외접원
            https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
            https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
            NumPy 분위수
            https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
    """
    # 빨간 뚜껑 후보를 영상에서 분리한다.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 65, 200), (8, 255, 255))
    if floor == PICK_FLOOR:
        w = mask.shape[1]
        mask[:, : w // 4] = mask[:, 3 * w // 4 :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result: list[tuple[np.ndarray, float]] = []
    for contour in contours:
        if len(contour) < 20:
            continue
        # 손가락에 일부 가려져도 남아 있는 원호가 반원보다 길면
        # 최소 외접원의 중심으로 뚜껑 중심을 복원할 수 있다.
        z = floor + CAP_HEIGHT
        points = np.array([view.unproject_to_z_plane(p, z)[:2] for p in contour[:, 0]], np.float32)
        center, radius = cv2.minEnclosingCircle(points)
        if abs(radius - CAP_RADIUS) > LIMIT:
            continue
        # v0에서 투입대는 베이스 Y < 0, 박스는 Y > 0이다. 회차별 좌표는 사용하지 않는다.
        if floor == PICK_FLOOR and center[1] >= 0:
            continue
        center = np.array(center)
        uv = view.project([*center, z])
        pixel = np.linalg.norm(view.unproject_to_z_plane(uv + [0, 1], z)[:2] - center)
        residual = abs(np.linalg.norm(points - center, axis=1) - CAP_RADIUS)
        error = np.quantile(residual, 0.65) + pixel
        if error <= LIMIT:
            result.append((center, error))
    return result


def _wall_offsets(
    profile: np.ndarray, center: float, scale: float, span: int,
) -> list[float]:
    """한 축에서 설계 두께와 맞는 벽 경계의 위치 편차(m)를 구한다."""
    # 예상 위치 근처에 충분히 긴 선이 여러 개면 가장 가까운 선을 택한다.
    offsets: list[float] = []
    peaks: np.ndarray = np.flatnonzero(profile >= 0.24 * span)
    half_width_m = 0.0025  # v0의 벽 두께 5 mm
    for wall in (-PITCH, 0, PITCH):
        # 바깥쪽 선은 벨트나 그림자와 겹칠 수 있어 안쪽 선을 먼저 찾는다.
        inside_offset: float | None = None
        first_side = half_width_m if wall < 0 else -half_width_m
        for side in (first_side, -first_side):
            expected = center + scale * (wall + side)
            indices: np.ndarray = peaks[abs(peaks - expected) <= LIMIT * scale]
            if not len(indices):
                if wall * side > 0:
                    continue
                raise ValueError("missing wall edge")
            peak = indices[np.argmin(abs(indices - expected))]
            offset: float = (peak - expected) / scale
            if wall * side < 0:
                inside_offset = offset
            elif inside_offset is not None and abs(offset - inside_offset) > 1 / scale:
                continue
            offsets.append(offset)
    # 벨트 끝에서는 외벽 바깥쪽 한 선까지 누락을 허용한다.
    if len(offsets) < 5:
        raise ValueError("missing outer walls")
    return offsets


def _refine_box_center(
    rgb: np.ndarray, view: View, proposal: np.ndarray,
) -> tuple[np.ndarray, float]:
    """박스 외벽과 칸막이의 경계선으로 박스 중심 추정치를 보정한다.

    Args:
        rgb: v0 배치부를 수직으로 내려다본 원본 RGB 영상.
        view: 영상의 오른쪽이 베이스 +X, 아래쪽이 -Y인 카메라 보정 정보.
        proposal: 뚜껑 위치에서 추정한 박스 중심 xy 배열(m).

    Returns:
        보정한 베이스 기준 중심 xy 배열과 경계선으로 추정한 수평 오차(m).

    Raises:
        ValueError: 중심 투영에 실패하거나 필수 경계선이 누락된 경우.

    함수 상세 설명:
        _find_empty_cell_center에서 이 함수를 호출한다. 병이 칸 중앙에서
        조금 벗어나도 박스 자체의 경계를 기준으로 칸 위치를 구할 수 있다.

        핀홀 모델에서 벽 윗면까지의 깊이가 일정하므로 초점거리 fx(px)를
        깊이(m)로 나누면 벽 윗면의 축척(px/m)을 얻는다.

            scale = fx / (view.origin[2] - WALL_TOP)
            expected = center + scale * (wall + side)

        center는 박스 중심의 u 또는 v 좌표(px)다. 벽 중심의 상대 위치
        wall은 -70, 0, 70 mm이고 두께 5 mm인 벽의 양쪽 경계는
        side = ±2.5 mm다. 식에 대입할 때는 m로 환산한다.

        회색조 영상에서 Canny(20, 55)로 경계를 검출하고 열별로 경계
        픽셀 수를 센다. 전치 영상에도 같은 연산을 적용해 행별 분포를 얻는다.
        각 예상 위치에서 ±2 mm 안에 0.24 * span 이상인 가장 가까운 선을 쓴다.
        span은 한 칸 간격에 해당하는 픽셀 수다. 축마다 여섯 경계 중
        외벽 바깥쪽 한 선까지만 누락을 허용한다. 안쪽 경계와의 거리가
        설계 두께 5 mm에서 1 px보다 많이 벗어난 외곽선도 누락으로 본다.

            offset = (peak - expected) / scale
            shift = (median(offset_u), median(offset_v))
            xy = proposal + [shift_u, -shift_v]

        영상 아래쪽은 베이스 -Y이므로 v 보정량의 부호를 뒤집는다.
        두 축에서 각 경계의 offset과 해당 축 중앙값 사이의 절대 편차 중
        가장 큰 값에 1 px의 실제 길이(1 / scale)를 더해 오차를 추정한다.

        참고 자료:
            OpenCV 핀홀 투영과 Canny 경계 검출
            https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
            https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
            NumPy 중앙값
            https://numpy.org/doc/stable/reference/generated/numpy.median.html
    """
    # 병 세 개로 구한 초기 중심 주변에서 벽의 경계를 찾는다.
    uv = view.project([*proposal, WALL_TOP])
    scale = view.intrinsic[0, 0] / (view.origin[2] - WALL_TOP)
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 20, 55)
    span = round(PITCH * scale)
    x, y = np.rint(uv).astype(int)
    shifts: list[list[float]] = []
    for center, image, row in [(uv[0], edges, y), (uv[1], edges.T, x)]:
        profile = np.count_nonzero(image[row - span : row + span], axis=0)
        shifts.append(_wall_offsets(profile, center, scale, span))
    # 남은 다섯 선 이상으로 중심과 최대 잔차를 계산한다.
    shift = np.array([np.median(values) for values in shifts])
    error = (
        max(
            np.max(abs(np.array(values) - mid))
            for values, mid in zip(shifts, shift, strict=True)
        )
        + 1 / scale
    )
    return proposal + shift * [1, -1], error


def _find_empty_cell_center(rgb, view, caps):
    """세 병의 위치와 칸 바닥색을 대조해 2×2 박스에서 빈 칸 하나를 찾는다.

    Args:
        rgb: 배치부 원본 RGB 영상.
        view: 배치부 영상에 대응하는 카메라 보정 정보.
        caps: _detect_cap_centers가 반환한 (중심 xy, 오차) 세 쌍(m).

    Returns:
        빈 칸의 베이스 기준 중심 xy 배열과 _refine_box_center가 추정한 수평 오차(m).

    Raises:
        ValueError: 격자 검출이나 투영에 실패하거나, 점유 상태가 모호하거나,
            바닥 검사 영역이 잘리거나 바닥색이 충분히 보이지 않는 경우.

    함수 상세 설명:
        _find_empty_cell_center(rgb, view, caps)는 세 병이 서로 다른 칸에 놓였다고
        가정한다. 이때 두 행과 두 열에 모두 병이 있으므로 각 축의 최솟값과
        최댓값의 중점으로 박스 중심을 예측할 수 있다. _refine_box_center로 보정한 중심을
        O라 하면 네 칸의 중심은 O + (±PITCH/2, ±PITCH/2)다.

        각 뚜껑 중심 p_i에서 칸 중심 c_j까지의 거리로 최근접 칸을 정한다.

            D[i, j] = ||p_i - c_j||₂
            occupied_i = argmin_j D[i, j]

        3×4 거리 행렬에서 선택되지 않은 칸이 하나이고 모든 병이 최근접
        칸 중심에서 7.5 mm 이내여야 한다. 뚜껑 검출 누락을 빈 칸으로
        오인하지 않도록 후보 중심을 칸 바닥 높이에서 영상에 투영한다.
        중심 주변 약 30×30 mm 영역에서 HSV 값이 (95, 20, 80)부터
        (115, 90, 235)까지의 범위에 드는 픽셀이 90% 이상이어야 한다.

        참고 자료:
            NumPy 유클리드 거리와 OpenCV 색 범위 검사
            https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
            https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
    """
    centers = np.array([xy for xy, _ in caps])
    proposal = (centers.max(axis=0) + centers.min(axis=0)) / 2
    origin, error = _refine_box_center(rgb, view, proposal)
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


def _estimate_neck_target(frame, calibration, name, episode_id, now_s, max_age_s):
    """촬영 정보를 검증하고 작업별 검출 결과를 병목 중심으로 변환한다.

    Args:
        frame: 원본 작업 영상과 촬영 정보. 누락 시 None.
        calibration: 프레임별 View를 생성하는 카메라 보정 객체.
        name: 작업에 필요한 카메라 이름. 'pickup_view' 또는 'packing_view'.
        episode_id: 현재 실험 회차 번호.
        now_s: 현재 시뮬레이션 시각(초).
        max_age_s: 허용할 최대 영상 경과 시간(초).

    Returns:
        베이스 기준 병목 중심과 수평 오차를 담은 Target. 검출에 실패하면
        위치는 None, 오차는 무한대이며 영상이 있으면 촬영 시각을 보존한다.

    함수 상세 설명:
        estimate_pick과 estimate_place가 공유하는 처리 단계다. 카메라가
        일치하면 calibration.view_for_frame으로 회차와 영상 나이를 확인하고, 같은
        프레임의 보정값으로 뚜껑을 검출한다.

        투입부는 뚜껑이 정확히 하나일 때 그 중심과 오차를 채택한다.
        배치부는 정확히 세 개일 때 _find_empty_cell_center로 구한 빈 칸 중심과
        격자 오차를 쓴다. 두 경우 모두 직립 병의 축이 베이스 +Z와
        평행하므로 수평 위치를 유지한 채 병목 높이를 적용한다.

            position_m = (x, y, floor + NECK_HEIGHT)

        보정이나 검출에서 ValueError가 발생하거나 오차가 0~2 mm 범위를
        벗어나면 위치를 제공하지 않는다. 개수와 오차 기준은 v0 설정이다.

        참고 자료:
            OpenCV 영상 좌표와 3차원 좌표의 관계
            https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """
    invalid = Target(None if frame is None else frame.time_s)
    if frame is None:
        logger.debug(
            "event=target_rejected episode=%s camera=%s sim_time_s=%s reason=frame_missing",
            episode_id, name, now_s,
        )
        return invalid
    if frame.camera_id != name:
        logger.debug(
            "event=target_rejected episode=%s camera=%s frame_time_s=%s "
            "reason=camera_mismatch actual_camera=%s",
            episode_id, name, frame.time_s, frame.camera_id,
        )
        return invalid
    try:
        view = calibration.view_for_frame(
            frame, episode_id=episode_id, now_s=now_s, max_age_s=max_age_s
        )
        pick = name == "pickup_view"
        floor = PICK_FLOOR if pick else CELL_FLOOR
        caps = _detect_cap_centers(frame.rgb, view, floor)
        expected = 1 if pick else 3
        if len(caps) != expected:
            logger.debug(
                "event=target_rejected episode=%s camera=%s frame_time_s=%s "
                "reason=cap_count_mismatch expected=%d detected=%d",
                episode_id, name, frame.time_s, expected, len(caps),
            )
            return invalid
        xy, error = caps[0] if pick else _find_empty_cell_center(frame.rgb, view, caps)
    except InvalidFrameError:
        return invalid
    except ValueError as exc:
        logger.debug(
            "event=target_rejected episode=%s camera=%s frame_time_s=%s reason=%s",
            episode_id, name, frame.time_s, exc,
        )
        return invalid
    if not 0 <= error <= LIMIT:
        logger.debug(
            "event=target_rejected episode=%s camera=%s frame_time_s=%s "
            "reason=invalid_error error_mm=%.4f limit_mm=%.4f",
            episode_id, name, frame.time_s, error * 1000, LIMIT * 1000,
        )
        return invalid
    target = Target(
        frame.time_s, (float(xy[0]), float(xy[1]), floor + NECK_HEIGHT), float(error)
    )
    logger.debug(
        "event=target_estimated episode=%s camera=%s frame_time_s=%s "
        "detected=%d position_m=%s error_mm=%.4f",
        episode_id, name, frame.time_s, len(caps), target.position_m, error * 1000,
    )
    return target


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

    함수 상세 설명:
        대기 자세에서 투입부 병에 접근하기 전에 호출한다. 예를 들어
        7회차의 1.25초에 촬영한 영상을 1.26초에 처리할 수 있다.

            frame = camera.capture("pickup_view")
            target = estimate_pick(
                frame, calibration, episode_id=7, now_s=1.26, max_age_s=0.02
            )
            if target.valid:
                neck_xyz = target.position_m

        직립 병의 뚜껑과 병목은 같은 축 위에 있다. 뚜껑 윤곽은 윗면
        높이에서 역투영하고, 그 중심의 x, y를 병목 위치에 사용한다.

            z_cap  = PICK_FLOOR + CAP_HEIGHT  = -0.012 + 0.150 = 0.138 m
            z_neck = PICK_FLOOR + NECK_HEIGHT = -0.012 + 0.130 = 0.118 m

        반환 위치는 병목 중심이다. 제어 단계에서 손끝 오프셋을 적용한다.

        참고 자료:
            OpenCV 핀홀 모델과 최소 외접원
            https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
            https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
    """
    return _estimate_neck_target(frame, calibration, "pickup_view", episode_id, now_s, max_age_s)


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

    함수 상세 설명:
        대기 자세에서 박스에 놓인 세 병과 빈 칸을 확인할 때 사용한다.

            frame = camera.capture("packing_view")
            target = estimate_place(
                frame, calibration, episode_id=7, now_s=1.26, max_age_s=0.02
            )
            if target.valid:
                settled_neck_xyz = target.position_m

        세 뚜껑으로 박스 위치를 예측하고 벽 경계로 격자를 보정한다.
        점유 판정과 바닥색 검사를 통과한 칸의 중심을 (x, y)로 쓴다.
        병이 직립해 칸 바닥에 닿았을 때의 병목 높이는 다음과 같다.

            z_neck = CELL_FLOOR + NECK_HEIGHT = -0.007 + 0.130 = 0.123 m

        투입부보다 칸 바닥이 5 mm 높아 병목 목표도 5 mm 높다.
        접근 경로의 여유 높이와 손끝 오프셋은 제어 단계에서 정한다.

        참고 자료:
            OpenCV 경계 검출과 바닥색 검사
            https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
            https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
    """
    return _estimate_neck_target(frame, calibration, "packing_view", episode_id, now_s, max_age_s)
