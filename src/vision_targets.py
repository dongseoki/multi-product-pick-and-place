"""v0 대기 자세의 작업 RGB로 직립 병의 현재·안착 후 병목 중심을 추정한다."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration, InvalidFrameError, View
from .rgb_camera import Frame

logger: logging.Logger = logging.getLogger(__name__)

# v0 장면의 설계 치수(m). 높이는 로봇 바닥이 0이다.
PICK_FLOOR_M: float = -0.012
CELL_FLOOR_M: float = -0.007
CAP_HEIGHT_M: float = 0.150  # 병 바닥에서 뚜껑 윗면까지
NECK_HEIGHT_M: float = 0.130  # 병 바닥에서 병목 가운데까지
CAP_RADIUS_M: float = 0.015
WALL_TOP_M: float = CELL_FLOOR_M + 0.040
WALL_HALF_WIDTH_M: float = 0.0025  # 벽 두께 5 mm의 절반
CELL_PITCH_M: float = 0.070  # 이웃한 두 칸의 가운데 사이 거리
MAX_ERROR_M: float = 0.002  # 4단계에서 검출에 배분한 수평 오차

# 색 범위는 (색상 0~179, 채도 0~255, 명도 0~255)의 최솟값과 최댓값이다.
HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]
CAP_HSV: HsvRange = ((0, 65, 200), (8, 255, 255))
FLOOR_HSV: HsvRange = ((95, 20, 80), (115, 90, 235))

# 뚜껑 검출: 윤곽에 필요한 최소 점의 수, 오차를 대표할 분위수
MIN_CAP_CONTOUR_POINTS: int = 20
CAP_RESIDUAL_QUANTILE: float = 0.65
# 벽 검출: 경계선 검출 기준값, 벽으로 볼 선의 최소 길이(칸 간격 대비), 필요한 경계선 수
WALL_EDGE_THRESHOLDS: tuple[int, int] = (20, 55)
MIN_WALL_LINE_RATIO: float = 0.24
MIN_WALL_EDGES: int = 5
# 빈 칸 판정: 병이 칸 가운데에서 벗어나도 되는 거리, 바닥색을 볼 영역의 절반 폭, 필요한 비율
MAX_CELL_OFFSET_M: float = 0.0075
FLOOR_PATCH_HALF_M: float = 0.015
MIN_FLOOR_RATIO: float = 0.90
# 작업마다 보여야 하는 뚜껑의 수. 배치부에는 병 3개가 이미 놓여 있다.
EXPECTED_CAPS: dict[str, int] = {"pickup_view": 1, "packing_view": 3}

# 뚜껑 하나의 (가운데 xy 위치 m, 추정 오차 m)
Cap = tuple[np.ndarray, float]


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
        box_center_m: 영상에서 찾은 박스 가운데의 (x, y)(m). 배치부 추정에만 있다.
        cap_centers_m: 박스에 놓인 뚜껑 3개의 (x, y)(m). 배치부 추정에만 있다.
    """

    time_s: float | None
    position_m: tuple[float, float, float] | None = None
    error_m: float = float("inf")
    frame_id: str = "base"
    axis: tuple[int, int, int] = (0, 0, 1)
    box_center_m: tuple[float, float] | None = None
    cap_centers_m: tuple[tuple[float, float], ...] = ()

    @property
    def valid(self) -> bool:
        """찾은 위치를 로봇의 이동 목표로 써도 되는지 확인한다.

        Returns:
            위치를 찾았고 추정 오차가 2 mm 이하이면 `True`, 아니면 `False`.
            예: 오차가 `0.0013`(1.3 mm)이면 `True`, 위치가 `None`이면 `False`다.

        함수 상세 설명:
            파지·배치 목표를 제어기에 넘기기 전에 if target.valid: 로 확인한다.
            @property로 정의했으므로 괄호 없이 읽는다.

            MAX_ERROR_M은 v0에서 영상 검출에 배분한 0.002 m(2 mm)다. error_m은
            영상에서 추정한 값이므로 이 판정만으로 실제 파지 오차나 로봇의
            도달 가능성을 보장하지 않는다. 촬영 시각은 추정 단계에서 검사한다.

            참고 자료:
                Python property와 속성 접근
                https://docs.python.org/3/library/functions.html#property
        """
        return self.position_m is not None and 0 <= self.error_m <= MAX_ERROR_M


def _detect_cap_centers(
    rgb: np.ndarray, view: View, floor_m: float,
) -> list[Cap]:
    """영상에서 빨간 병뚜껑을 모두 찾아 실제 가운데 위치를 구한다.

    Args:
        rgb: `(세로, 가로, 3)` 모양의 작업 영상. 예: `camera.capture("pickup_view").rgb`.
        view: 이 영상을 찍은 카메라의 정보. 예: `calibration.view_for_frame(...)`의 반환값.
        floor_m: 병이 서 있는 바닥의 높이(m). 로봇 바닥이 0이다.
            예: `PICK_FLOOR_M`(-0.012)은 병을 집는 쪽, `CELL_FLOOR_M`(-0.007)은 박스 쪽이다.

    Returns:
        뚜껑마다 `(가운데의 [x, y] 위치 m, 추정 오차 m)`를 담은 목록. 없으면 빈 목록이다.
        예: 기본 배치의 투입부에서는 약 `[([0.194, -0.064], 0.0013)]`이다.

    Raises:
        ValueError: 픽셀을 실제 위치로 바꾸거나 다시 영상에 나타낼 수 없는 경우.

    함수 상세 설명:
        투입부에서는 _detect_cap_centers(frame.rgb, view, PICK_FLOOR_M)로 호출한다.
        색상·채도·명도(HSV)가 각각 0~8, 65~255, 200~255인 픽셀을
        남긴다. 투입부 영상은 양옆에 보이는 배치부 병을 제외하기 위해
        좌우에서 너비의 1/4씩을 가린다. 박스 이동으로 이 영역 안에 들어온
        배치부 병은 역투영 후 베이스 Y 부호로 구분한다.

        외곽선 점이 20개 이상이면 각 픽셀을 z = floor_m + CAP_HEIGHT_M인
        뚜껑 윗면에 역투영한다. 이 평면에서 최소 외접원(Minimum Enclosing
        Circle)을 구하면 원근 효과를 제거한 좌표로 반지름을 비교할 수 있다.
        반지름이 설계값 CAP_RADIUS_M(15 mm)와 2 mm 넘게 다르면 제외한다.

        윤곽점 p_i와 외접원 중심 c의 거리에 유클리드 노름을 사용한다.

            residual_i = abs(||p_i - c||₂ - CAP_RADIUS_M)
            error = quantile(residual, 0.65) + pixel

        pixel은 c를 영상에 투영한 뒤 아래로 1 px 옮겨 같은 평면에
        역투영했을 때의 수평 이동 거리(m)다. 일부 가려진 윤곽점의 큰
        잔차가 결과를 좌우하지 않도록 65백분위수를 쓴다. 색 범위와
        분위수는 v0 검출 설정이며 error가 MAX_ERROR_M 이하인 후보만 남긴다.

        참고 자료:
            OpenCV HSV 범위 마스크와 윤곽선·최소 외접원
            https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
            https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
            NumPy 분위수
            https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
    """
    mask = _red_cap_mask(rgb, center_only=floor_m == PICK_FLOOR_M)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fitted = (_fit_cap(contour, view, floor_m) for contour in contours)
    return [cap for cap in fitted if cap is not None]


def _red_cap_mask(rgb: np.ndarray, *, center_only: bool) -> np.ndarray:
    """영상에서 뚜껑처럼 밝은 빨간색인 픽셀만 골라낸다.

    Args:
        rgb: `(세로, 가로, 3)` 모양의 영상. 예: `camera.capture("pickup_view").rgb`.
        center_only: `True`이면 가로로 가운데 절반만 남긴다. 병을 집는 쪽 영상의 양옆에
            보이는 박스 속 병을 빼기 위해서다. 예: 투입부는 `True`, 배치부는 `False`.

    Returns:
        영상과 가로세로가 같은 배열. 빨간 픽셀은 255, 나머지는 0이다.
        예: 1920×1080 영상이면 모양은 `(1080, 1920)`이다.
    """
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), *CAP_HSV)
    if center_only:
        width_px = mask.shape[1]
        mask[:, : width_px // 4] = mask[:, 3 * width_px // 4 :] = 0
    return mask


def _fit_cap(contour: np.ndarray, view: View, floor_m: float) -> Cap | None:
    """빨간 영역의 테두리가 뚜껑이 맞는지 확인하고 실제 가운데 위치를 구한다.

    Args:
        contour: 테두리를 따라 놓인 픽셀 위치들. `cv2.findContours`가 찾아 준 모양이다.
            예: 점이 120개이면 모양은 `(120, 1, 2)`다(단순하게 만든 예시).
        view: 이 영상을 찍은 카메라의 정보. 예: `calibration.view_for_frame(...)`의 반환값.
        floor_m: 병이 서 있는 바닥의 높이(m). 예: `-0.012`는 병을 집는 쪽이다.

    Returns:
        `(가운데의 [x, y] 위치 m, 추정 오차 m)`. 뚜껑이 아니거나 오차가 2 mm보다 크면 `None`.
        예: 기본 배치에서는 약 `([0.194, -0.064], 0.0013)`이다.

    Raises:
        ValueError: 픽셀을 실제 위치로 바꾸거나 다시 영상에 나타낼 수 없는 경우.
    """
    if len(contour) < MIN_CAP_CONTOUR_POINTS:
        return None
    # 손가락에 일부 가려져도 남아 있는 원호가 반원보다 길면
    # 최소 외접원의 중심으로 뚜껑 중심을 복원할 수 있다.
    cap_top_m = floor_m + CAP_HEIGHT_M
    points = np.array(
        [view.unproject_to_z_plane(pixel, cap_top_m)[:2] for pixel in contour[:, 0]], np.float32,
    )
    center, radius_m = cv2.minEnclosingCircle(points)
    if abs(radius_m - CAP_RADIUS_M) > MAX_ERROR_M:
        return None
    # v0에서 투입대는 베이스 Y < 0, 박스는 Y > 0이다. 회차별 좌표는 사용하지 않는다.
    if floor_m == PICK_FLOOR_M and center[1] >= 0:
        return None

    # 테두리가 원에서 벗어난 정도에 한 픽셀의 실제 길이를 더해 오차로 본다.
    center = np.array(center)
    uv = view.project([*center, cap_top_m])
    pixel_size_m = np.linalg.norm(view.unproject_to_z_plane(uv + [0, 1], cap_top_m)[:2] - center)
    residual_m = abs(np.linalg.norm(points - center, axis=1) - CAP_RADIUS_M)
    error_m = np.quantile(residual_m, CAP_RESIDUAL_QUANTILE) + pixel_size_m
    return (center, error_m) if error_m <= MAX_ERROR_M else None


def _nearest_line_offset(peaks: np.ndarray, expected_px: float, scale: float) -> float | None:
    """있어야 할 자리에서 가장 가까운 선을 찾아 얼마나 벗어났는지 구한다.

    Args:
        peaks: 충분히 긴 선이 발견된 픽셀 위치들. 예: `np.array([398, 501])`.
        expected_px: 설계대로라면 선이 있어야 할 픽셀 위치. 예: `400.0`.
        scale: 실제 1 m가 영상에서 차지하는 픽셀 수. 예: `1000.0`(단순하게 만든 예시).

    Returns:
        벗어난 거리(m). 2 mm 안에 선이 없으면 `None`.
        예: 위의 예시 값을 넣으면 2픽셀 앞에 있으므로 `-0.002`다.
    """
    nearby = peaks[abs(peaks - expected_px) <= MAX_ERROR_M * scale]
    if not len(nearby):
        return None
    peak = nearby[np.argmin(abs(nearby - expected_px))]
    return (peak - expected_px) / scale


def _wall_offsets(
    profile: np.ndarray, center_px: float, scale: float, span_px: int,
) -> list[float]:
    """박스 벽의 경계선들이 설계 위치에서 얼마나 벗어났는지 한 방향으로 구한다.

    Args:
        profile: 픽셀 위치마다 경계선 점이 몇 개 있는지 센 배열.
            예: `np.count_nonzero(edges, axis=0)`은 세로줄마다 센 값이다.
        center_px: 어림한 박스 가운데의 픽셀 위치. 예: `959.5`.
        scale: 실제 1 m가 영상에서 차지하는 픽셀 수. 예: 1920×1080 영상은 약 `2049`다.
        span_px: 칸 하나의 간격에 해당하는 픽셀 수. 예: 1920×1080 영상은 `143`이다.

    Returns:
        찾은 경계선마다 벗어난 거리(m). 벽 3개의 양쪽 경계이므로 5개 또는 6개다.
        예: 모두 오른쪽으로 1 mm 밀렸으면 모든 값이 약 `0.001`이다.

    Raises:
        ValueError: 꼭 있어야 할 경계선을 찾지 못했거나 찾은 선이 5개보다 적은 경우.
    """
    offsets_m: list[float] = []
    peaks = np.flatnonzero(profile >= MIN_WALL_LINE_RATIO * span_px)
    for wall_m in (-CELL_PITCH_M, 0, CELL_PITCH_M):
        # 바깥쪽 선은 벨트나 그림자와 겹칠 수 있어 안쪽 선을 먼저 찾는다.
        inside_offset_m: float | None = None
        first_side_m = WALL_HALF_WIDTH_M if wall_m < 0 else -WALL_HALF_WIDTH_M
        for side_m in (first_side_m, -first_side_m):
            is_outer_side = wall_m * side_m > 0
            offset_m = _nearest_line_offset(peaks, center_px + scale * (wall_m + side_m), scale)
            if offset_m is None and not is_outer_side:
                raise ValueError("missing wall edge")
            # 안쪽 선과의 간격이 벽 두께와 1픽셀 넘게 다르면 벽의 선이 아니라고 본다.
            if offset_m is None or (
                is_outer_side and abs(offset_m - inside_offset_m) > 1 / scale
            ):
                continue
            if wall_m * side_m < 0:
                inside_offset_m = offset_m
            offsets_m.append(offset_m)
    # 벨트 끝에서는 외벽 바깥쪽 한 선까지 누락을 허용한다.
    if len(offsets_m) < MIN_WALL_EDGES:
        raise ValueError("missing outer walls")
    return offsets_m


def _refine_box_center(
    rgb: np.ndarray, view: View, proposal: np.ndarray,
) -> tuple[np.ndarray, float]:
    """영상에 보이는 박스 벽의 선을 이용해 어림한 박스 가운데 위치를 바로잡는다.

    Args:
        rgb: 박스를 똑바로 위에서 찍은 영상. 예: `camera.capture("packing_view").rgb`.
        view: 이 영상을 찍은 카메라의 정보. 영상의 오른쪽이 +x, 아래쪽이 -y 방향이어야 한다.
            예: `calibration.view_for_frame(...)`의 반환값.
        proposal: 병의 위치로 어림한 박스 가운데의 `[x, y]` 위치(m).
            예: `np.array([0.0698, 0.2105])`.

    Returns:
        `(바로잡은 가운데의 [x, y] 위치 m, 추정 오차 m)`.
        예: 1280×720 영상의 기본 배치에서는 약 `([0.0697, 0.2106], 0.0011)`이다.

    Raises:
        ValueError: 어림한 위치를 영상에 나타낼 수 없거나 벽의 선을 충분히 찾지 못한 경우.

    함수 상세 설명:
        _find_empty_cell_center에서 이 함수를 호출한다. 병이 칸 중앙에서
        조금 벗어나도 박스 자체의 경계를 기준으로 칸 위치를 구할 수 있다.

        핀홀 모델에서 벽 윗면까지의 깊이가 일정하므로 초점거리 fx(px)를
        깊이(m)로 나누면 벽 윗면의 축척(px/m)을 얻는다.

            scale = fx / (view.origin[2] - WALL_TOP_M)
            expected = center + scale * (wall + side)

        center는 박스 중심의 u 또는 v 좌표(px)다. 벽 중심의 상대 위치
        wall은 -70, 0, 70 mm이고 두께 5 mm인 벽의 양쪽 경계는
        side = ±2.5 mm다. 식에 대입할 때는 m로 환산한다.

        회색조 영상에서 Canny(20, 55)로 경계를 검출하고 열별로 경계
        픽셀 수를 센다. 전치 영상에도 같은 연산을 적용해 행별 분포를 얻는다.
        각 예상 위치에서 ±2 mm 안에 0.24 * span_px 이상인 가장 가까운 선을 쓴다.
        span_px는 한 칸 간격에 해당하는 픽셀 수다. 축마다 여섯 경계 중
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
    uv = view.project([*proposal, WALL_TOP_M])
    scale = view.intrinsic[0, 0] / (view.origin[2] - WALL_TOP_M)
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), *WALL_EDGE_THRESHOLDS)
    span_px = round(CELL_PITCH_M * scale)
    x, y = np.rint(uv).astype(int)
    axis_offsets_m: list[np.ndarray] = []
    for center_px, image, row in [(uv[0], edges, y), (uv[1], edges.T, x)]:
        profile = np.count_nonzero(image[row - span_px : row + span_px], axis=0)
        axis_offsets_m.append(np.array(_wall_offsets(profile, center_px, scale, span_px)))

    # 남은 다섯 선 이상으로 중심과 최대 잔차를 계산한다.
    shift_m = np.array([np.median(offsets) for offsets in axis_offsets_m])
    max_residual_m = max(
        np.max(abs(offsets - shift)) for offsets, shift in zip(axis_offsets_m, shift_m, strict=True)
    )
    return proposal + shift_m * [1, -1], max_residual_m + 1 / scale


def _find_empty_cell_center(
    rgb: np.ndarray, view: View, caps: list[Cap],
) -> tuple[np.ndarray, float, np.ndarray]:
    """네 칸짜리 박스에서 비어 있는 칸 하나와 박스의 가운데 위치를 구한다.

    Args:
        rgb: 박스를 위에서 찍은 영상. 예: `camera.capture("packing_view").rgb`.
        view: 이 영상을 찍은 카메라의 정보. 예: `calibration.view_for_frame(...)`의 반환값.
        caps: 박스 안의 병뚜껑 3개. 각각 `(가운데의 [x, y] 위치 m, 추정 오차 m)`이다.
            예: `_detect_cap_centers(rgb, view, CELL_FLOOR_M)`의 반환값.

    Returns:
        `(빈 칸 가운데의 [x, y] 위치 m, 추정 오차 m, 박스 가운데의 [x, y] 위치 m)`.
        예: 1280×720 영상의 기본 배치에서는 약
        `([0.105, 0.176], 0.0011, [0.0697, 0.2106])`이다.

    Raises:
        ValueError: 벽의 선을 찾지 못했거나, 어느 칸이 비었는지 분명하지 않거나, 빈 칸의
            바닥이 화면 밖에 있거나 가려진 경우.

    함수 상세 설명:
        _find_empty_cell_center(rgb, view, caps)는 세 병이 서로 다른 칸에 놓였다고
        가정한다. 이때 두 행과 두 열에 모두 병이 있으므로 각 축의 최솟값과
        최댓값의 중점으로 박스 중심을 예측할 수 있다. _refine_box_center로 보정한 중심을
        O라 하면 네 칸의 중심은 O + (±CELL_PITCH_M/2, ±CELL_PITCH_M/2)다.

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
    # 세 병의 위치로 박스 가운데를 어림한 뒤 벽의 경계로 바로잡는다.
    centers = np.array([xy for xy, _ in caps])
    proposal = (centers.max(axis=0) + centers.min(axis=0)) / 2
    origin, error_m = _refine_box_center(rgb, view, proposal)

    # 병마다 가장 가까운 칸을 정하고, 아무 병도 고르지 않은 칸을 찾는다.
    cells = origin + CELL_PITCH_M / 2 * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
    distances_m = np.linalg.norm(centers[:, None] - cells, axis=2)
    empty = set(range(len(cells))) - set(distances_m.argmin(axis=1))
    if len(empty) != 1 or distances_m.min(axis=1).max() > MAX_CELL_OFFSET_M:
        raise ValueError("ambiguous occupancy")
    xy = cells[empty.pop()]
    _check_floor_visible(rgb, view, xy)
    return xy, error_m, origin


def _check_floor_visible(rgb: np.ndarray, view: View, cell_xy: np.ndarray) -> None:
    """비었다고 본 칸에서 정말 바닥의 색이 보이는지 확인한다.

    뚜껑을 놓쳐서 병이 있는 칸을 빈 칸으로 잘못 보는 일을 막는다.

    Args:
        rgb: 박스를 위에서 찍은 영상. 예: `camera.capture("packing_view").rgb`.
        view: 이 영상을 찍은 카메라의 정보. 예: `calibration.view_for_frame(...)`의 반환값.
        cell_xy: 확인할 칸 가운데의 `[x, y]` 위치(m). 예: `np.array([0.105, 0.176])`.

    Raises:
        ValueError: 확인할 영역이 화면 밖으로 나가거나 바닥색이 90%보다 적게 보이는 경우.
    """
    # 바닥 중심 주변 30 mm 사각형에 실제 바닥색이 보여야 한다.
    u, v = np.rint(view.project([*cell_xy, CELL_FLOOR_M])).astype(int)
    half_px = round(FLOOR_PATCH_HALF_M * view.intrinsic[0, 0] / (view.origin[2] - CELL_FLOOR_M))
    patch = rgb[v - half_px : v + half_px, u - half_px : u + half_px]
    if patch.shape[:2] != (2 * half_px, 2 * half_px):
        raise ValueError("floor outside frame")
    floor = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV), *FLOOR_HSV)
    if np.count_nonzero(floor) < MIN_FLOOR_RATIO * (2 * half_px) ** 2:
        raise ValueError("floor obscured")


def _locate_target_xy(
    rgb: np.ndarray, view: View, name: str,
) -> tuple[np.ndarray, float, list[Cap], np.ndarray | None]:
    """병을 집을 위치 또는 내려놓을 빈 칸의 위치를 영상에서 찾는다.

    Args:
        rgb: 작업 영상. 예: `camera.capture("pickup_view").rgb`.
        view: 이 영상을 찍은 카메라의 정보. 예: `calibration.view_for_frame(...)`의 반환값.
        name: 카메라의 이름. 예: `"pickup_view"`이면 집을 병, `"packing_view"`이면 빈 칸을 찾는다.

    Returns:
        `(찾은 [x, y] 위치 m, 추정 오차 m, 찾은 뚜껑 목록, 박스 가운데의 [x, y] 위치 m)`.
        투입부에는 박스가 없으므로 마지막 값이 `None`이다.
        예: 기본 배치의 투입부에서는 앞의 두 값이 약 `[0.194, -0.064]`, `0.0013`이다.

    Raises:
        ValueError: 뚜껑의 수가 예상과 다르거나, 빈 칸을 정할 수 없거나, 오차가 2 mm보다 큰 경우.
    """
    is_pick = name == "pickup_view"
    caps = _detect_cap_centers(rgb, view, PICK_FLOOR_M if is_pick else CELL_FLOOR_M)
    expected = EXPECTED_CAPS[name]
    if len(caps) != expected:
        raise ValueError(f"cap_count_mismatch expected={expected} detected={len(caps)}")
    box_xy: np.ndarray | None = None
    if is_pick:
        xy, error_m = caps[0]
    else:
        xy, error_m, box_xy = _find_empty_cell_center(rgb, view, caps)
    if not 0 <= error_m <= MAX_ERROR_M:
        raise ValueError(
            f"invalid_error error_mm={error_m * 1000:.4f} limit_mm={MAX_ERROR_M * 1000:.4f}"
        )
    return xy, error_m, caps, box_xy


def _estimate_neck_target(
    frame: Frame | None, calibration: Calibration, name: str,
    episode_id: int, now_s: float, max_age_s: float,
) -> Target:
    """영상이 쓸 만한지 확인한 뒤, 로봇의 손끝이 가야 할 병목의 위치를 구한다.

    실패해도 예외를 내지 않는다. 위치가 없는 결과를 돌려주고 이유는 로그에 남긴다.

    Args:
        frame: 찍은 영상과 그 순간의 기록. 영상이 없으면 `None`.
            예: `camera.capture("pickup_view")`의 반환값.
        calibration: 픽셀을 실제 위치로 바꿀 카메라 보정 정보. 예: `Calibration(model)`.
        name: 이 작업에 필요한 카메라의 이름. 예: `"pickup_view"` 또는 `"packing_view"`.
        episode_id: 지금 진행 중인 회차 번호. 예: `7`.
        now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
        max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

    Returns:
        병목의 위치와 추정 오차를 담은 `Target`.
        예: 기본 배치의 투입부에서는 `position_m`이 약 `(0.194, -0.064, 0.118)`이다.
        실패하면 `position_m`은 `None`, `error_m`은 무한대다.

    함수 상세 설명:
        estimate_pick과 estimate_place가 공유하는 처리 단계다. 카메라가
        일치하면 calibration.view_for_frame으로 회차와 영상 나이를 확인하고, 같은
        프레임의 보정값으로 뚜껑을 검출한다.

        투입부는 뚜껑이 정확히 하나일 때 그 중심과 오차를 채택한다.
        배치부는 정확히 세 개일 때 _find_empty_cell_center로 구한 빈 칸 중심과
        격자 오차를 쓴다. 두 경우 모두 직립 병의 축이 베이스 +Z와
        평행하므로 수평 위치를 유지한 채 병목 높이를 적용한다.

            position_m = (x, y, floor_m + NECK_HEIGHT_M)

        보정이나 검출에서 ValueError가 발생하거나 오차가 0~2 mm 범위를
        벗어나면 위치를 제공하지 않는다. 개수와 오차 기준은 v0 설정이다.

        참고 자료:
            OpenCV 영상 좌표와 3차원 좌표의 관계
            https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """
    # 영상이 없거나 다른 카메라의 영상이면 계산하지 않는다.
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

    # 촬영 순간의 카메라 정보로 위치를 찾는다. 실패한 이유는 로그에 남긴다.
    try:
        view = calibration.view_for_frame(
            frame, episode_id=episode_id, now_s=now_s, max_age_s=max_age_s
        )
        xy, error_m, caps, box_xy = _locate_target_xy(frame.rgb, view, name)
    except InvalidFrameError:
        return invalid
    except ValueError as exc:
        logger.debug(
            "event=target_rejected episode=%s camera=%s frame_time_s=%s reason=%s",
            episode_id, name, frame.time_s, exc,
        )
        return invalid

    # 병이 똑바로 서 있으므로 찾은 위치에 병목의 높이만 더한다.
    floor_m = PICK_FLOOR_M if name == "pickup_view" else CELL_FLOOR_M
    target = Target(
        frame.time_s, (float(xy[0]), float(xy[1]), floor_m + NECK_HEIGHT_M), float(error_m),
        # 박스와 이미 놓인 병은 배치부에서만 장애물로 쓴다.
        box_center_m=None if box_xy is None else (float(box_xy[0]), float(box_xy[1])),
        cap_centers_m=() if box_xy is None else tuple((float(x), float(y)) for (x, y), _ in caps),
    )
    logger.debug(
        "event=target_estimated episode=%s camera=%s frame_time_s=%s "
        "detected=%d position_m=%s error_mm=%.4f",
        episode_id, name, frame.time_s, len(caps), target.position_m, error_m * 1000,
    )
    return target


def estimate_pick(
    frame: Frame | None, calibration: Calibration, *,
    episode_id: int, now_s: float, max_age_s: float,
) -> Target:
    """집을 병의 병목이 지금 어디에 있는지 영상으로 구한다.

    Args:
        frame: 병을 집는 쪽 카메라의 영상. 영상이 없으면 `None`.
            예: `camera.capture("pickup_view")`의 반환값.
        calibration: 픽셀을 실제 위치로 바꿀 카메라 보정 정보. 예: `Calibration(model)`.
        episode_id: 지금 진행 중인 회차 번호. 예: `7`.
        now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
        max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

    Returns:
        병목 가운데의 위치와 추정 오차를 담은 `Target`. 찾지 못하면 `position_m`이 `None`이다.
        예: 기본 배치에서는 `position_m`이 약 `(0.194, -0.064, 0.118)`이다.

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

            z_cap  = PICK_FLOOR_M + CAP_HEIGHT_M  = -0.012 + 0.150 = 0.138 m
            z_neck = PICK_FLOOR_M + NECK_HEIGHT_M = -0.012 + 0.130 = 0.118 m

        반환 위치는 병목 중심이다. 제어 단계에서 손끝 오프셋을 적용한다.

        참고 자료:
            OpenCV 핀홀 모델과 최소 외접원
            https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
            https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
    """
    return _estimate_neck_target(frame, calibration, "pickup_view", episode_id, now_s, max_age_s)


def estimate_place(
    frame: Frame | None, calibration: Calibration, *,
    episode_id: int, now_s: float, max_age_s: float,
) -> Target:
    """빈 칸에 병을 세웠을 때 병목이 있어야 할 위치를 영상으로 구한다.

    Args:
        frame: 박스 쪽 카메라의 영상. 영상이 없으면 `None`.
            예: `camera.capture("packing_view")`의 반환값.
        calibration: 픽셀을 실제 위치로 바꿀 카메라 보정 정보. 예: `Calibration(model)`.
        episode_id: 지금 진행 중인 회차 번호. 예: `7`.
        now_s: 지금의 시뮬레이션 시각(초). 예: `1.26`.
        max_age_s: 찍은 뒤 지나도 되는 가장 긴 시간(초). 예: `0.02`는 20 ms다.

    Returns:
        목표 병목의 위치와 추정 오차를 담은 `Target`. 빈 칸이 분명하지 않으면 `position_m`이
        `None`이다. 예: 기본 배치에서는 `position_m`이 약 `(0.105, 0.176, 0.123)`이다.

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

            z_neck = CELL_FLOOR_M + NECK_HEIGHT_M = -0.007 + 0.130 = 0.123 m

        투입부보다 칸 바닥이 5 mm 높아 병목 목표도 5 mm 높다.
        접근 경로의 여유 높이와 손끝 오프셋은 제어 단계에서 정한다.

        참고 자료:
            OpenCV 경계 검출과 바닥색 검사
            https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
            https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html
    """
    return _estimate_neck_target(frame, calibration, "packing_view", episode_id, now_s, max_age_s)
