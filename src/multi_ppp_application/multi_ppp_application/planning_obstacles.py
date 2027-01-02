"""카메라 추정값과 설계 치수로 경로 계획에서 피할 물체의 모양을 정한다.

시뮬레이터의 물체 좌표는 사용하지 않는다. 회차마다 바뀌는 병과 박스의 위치는 영상에서
추정한 값을 쓰고, 움직이지 않는 설비는 설치할 때 잰 값으로 보고 상수로 적는다.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.vision_targets import Target

# 보정 1 mm + 검출 2 mm + 제어 3 mm. 근거: docs/sensors.md의 수평 오차 배분
SAFETY_MARGIN_M: float = 0.006

# 병의 설계 치수(m). 높이는 병 바닥에서 잰다. 어깨는 몸통과 같은 굵기로 넉넉하게 본다.
BODY_RADIUS_M: float = 0.025
CAP_RADIUS_M: float = 0.015  # 병목(반지름 12 mm)보다 굵은 뚜껑을 기준으로 삼는다.
SHOULDER_TOP_M: float = 0.120
BOTTLE_TOP_M: float = 0.150
NECK_CENTER_M: float = 0.130

# 박스의 설계 치수(m). 높이는 로봇 바닥이 0이다.
CELL_PITCH_M: float = 0.070
WALL_THICKNESS_M: float = 0.005
BOX_WIDTH_M: float = 2 * CELL_PITCH_M + WALL_THICKNESS_M
BOX_BOTTOM_M: float = -0.012
CELL_FLOOR_M: float = -0.007
WALL_TOP_M: float = 0.033

# 컨베이어 벨트의 설치 위치와 폭(m). 박스는 벨트 밖으로 나가지 않는다.
BELT_CENTER_M: tuple[float, float] = (0.0698, 0.2105)
BELT_WIDTH_M: float = 0.200
# 경계에 놓인 박스도 검출 오차 때문에 조금 벗어나 보일 수 있다.
BOX_RANGE_TOLERANCE_M: float = 0.002

PLACED_BOTTLE_COUNT: int = 3


class Shape(Enum):
    """장애물을 나타내는 단순한 모양."""

    BOX = "box"
    CYLINDER = "cylinder"


@dataclass(frozen=True)
class ObstacleTarget:
    """`src.vision_targets` 없이 장애물 생성과 계획에 넘기는 경량 목표 추정값.

    Attributes:
        valid: 이 추정을 제어와 충돌 장면 생성에 써도 되는지 여부.
        position_m: `base` 기준 병목 중심 `(x, y, z)`(m). 무효이면 `None`.
        box_center_m: 배치부 영상에서 찾은 박스 중심 `(x, y)`(m). 투입부는 `None`.
        cap_centers_m: 배치부 영상에서 찾은 놓인 병뚜껑 3개의 `(x, y)`(m).
        frame_id: 기준 좌표계 이름. 기본값은 `'base'`다.
    """

    valid: bool
    position_m: tuple[float, float, float] | None = None
    box_center_m: tuple[float, float] | None = None
    cap_centers_m: tuple[tuple[float, float], ...] = ()
    frame_id: str = "base"


def is_box_in_belt(box_center_m: tuple[float, float]) -> bool:
    """추정한 박스 가운데 좌표가 컨베이어 벨트 허용 범위 안에 있는지 확인한다.

    Args:
        box_center_m: `base` 기준 박스 가운데 `(x, y)`(m). 예: `(0.0698, 0.2105)`.

    Returns:
        좌표가 유한하고 벨트 안쪽 허용 범위(여유 2 mm 포함)에 있으면 `True`, 아니면 `False`.
        예: 벨트 중심 `(0.0698, 0.2105)`이면 `True`, `(0.5, 0.2)`이면 `False`다.
    """
    if len(box_center_m) != 2 or not all(map(math.isfinite, box_center_m)):
        return False
    limit_m = (BELT_WIDTH_M - BOX_WIDTH_M) / 2 + BOX_RANGE_TOLERANCE_M
    offsets_m = [abs(a - b) for a, b in zip(box_center_m, BELT_CENTER_M, strict=True)]
    return max(offsets_m) <= limit_m


@dataclass(frozen=True)
class Obstacle:
    """로봇이 피해야 할 물체 하나. 똑바로 서 있으며 기울어지지 않는다.

    Attributes:
        name: 장애물 이름. 예: `"target_body"`는 집을 병의 몸통이다.
        shape: 직육면체 또는 원통.
        size_m: 여유를 더한 전체 크기(m). 직육면체는 `(x, y, z)` 길이,
            원통은 `(높이, 반지름)`이다.
        center_m: `base` 기준 가운데의 `(x, y, z)` 위치(m).
    """

    name: str
    shape: Shape
    size_m: tuple[float, ...]
    center_m: tuple[float, float, float]


# 작업대에 붙어 움직이지 않는 로봇 베이스와 늘 가까이 있는 설비다.
BASE_SUPPORTS: tuple[str, ...] = ("workbench_top", "robot_mount_plate")

# 설비 이름, 전체 크기(x, y, z), 가운데 위치(m). 크기 근거: docs/scene.md의 구성 표
FIXTURES: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("workbench_top", (0.580, 0.600, 0.040), (0.050, 0.060, -0.052)),
    ("robot_mount_plate", (0.110, 0.150, 0.002), (0.0, 0.0, -0.031)),
    ("bench_leg_fl", (0.040, 0.040, 0.840), (-0.205, -0.205, -0.492)),
    ("bench_leg_fr", (0.040, 0.040, 0.840), (0.305, -0.205, -0.492)),
    ("bench_leg_rl", (0.040, 0.040, 0.840), (-0.205, 0.325, -0.492)),
    ("bench_leg_rr", (0.040, 0.040, 0.840), (0.305, 0.325, -0.492)),
    ("pickup_support", (0.070, 0.070, 0.020), (0.194, -0.0644, -0.022)),
    ("conveyor_belt", (BELT_WIDTH_M, BELT_WIDTH_M, 0.020), (*BELT_CENTER_M, -0.022)),
)


def _box(
    name: str, size_m: tuple[float, float, float], center_m: tuple[float, float, float],
    margin_m: float,
) -> Obstacle:
    """직육면체를 모든 방향으로 여유만큼 키운다.

    Args:
        name: 장애물 이름. 예: `"conveyor_belt"`.
        size_m: 실제 전체 크기 `(x, y, z)`(m). 예: `(0.2, 0.2, 0.02)`.
        center_m: 가운데의 `(x, y, z)` 위치(m). 예: `(0.0698, 0.2105, -0.022)`.
        margin_m: 한쪽 면마다 더할 여유(m). 예: `0.006`은 6 mm다.

    Returns:
        키운 직육면체. 예: 위의 예시 값을 넣으면 크기는 약 `(0.212, 0.212, 0.032)`다.
    """
    x, y, z = (length + 2 * margin_m for length in size_m)
    return Obstacle(name, Shape.BOX, (x, y, z), center_m)


def _bottle_part(
    name: str, xy_m: tuple[float, float], radius_m: float, bottom_m: float, top_m: float,
    margin_m: float,
) -> Obstacle:
    """똑바로 선 병의 한 부분을 원통으로 보고 모든 방향으로 여유만큼 키운다.

    Args:
        name: 장애물 이름. 예: `"target_body"`.
        xy_m: 병 가운데의 `(x, y)` 위치(m). 예: `(0.184, -0.074)`.
        radius_m: 실제 반지름(m). 예: 몸통은 `0.025`다.
        bottom_m: 이 부분의 아랫면 높이(m). 예: `-0.012`는 투입 받침 윗면이다.
        top_m: 이 부분의 윗면 높이(m). 예: `0.108`은 투입 받침에 놓인 병의 어깨 끝이다.
        margin_m: 옆면과 위아래에 더할 여유(m). 예: `0.006`은 6 mm다.

    Returns:
        키운 원통. 예: 위의 예시 값을 넣으면 높이 약 0.132 m, 반지름 약 0.031 m다.
    """
    size_m = (top_m - bottom_m + 2 * margin_m, radius_m + margin_m)
    return Obstacle(name, Shape.CYLINDER, size_m, (*xy_m, (bottom_m + top_m) / 2))


def _box_walls(center_m: tuple[float, float], margin_m: float) -> list[Obstacle]:
    """추정한 박스 가운데를 기준으로 바닥과 벽 여섯 장을 만든다.

    벽을 한 덩어리로 만들면 빈 칸까지 막히므로 한 장씩 나눈다.

    Args:
        center_m: 박스 가운데의 `(x, y)` 위치(m). 예: `(0.0698, 0.2105)`.
        margin_m: 한쪽 면마다 더할 여유(m). 예: `0.006`은 6 mm다.

    Returns:
        박스 바닥 1개와 벽 6개. 예: 첫 항목의 이름은 `"box_floor"`다.
    """
    x, y = center_m
    floor_size_m = (BOX_WIDTH_M, BOX_WIDTH_M, CELL_FLOOR_M - BOX_BOTTOM_M)
    parts = [_box("box_floor", floor_size_m, (x, y, (CELL_FLOOR_M + BOX_BOTTOM_M) / 2), margin_m)]
    height_m = WALL_TOP_M - CELL_FLOOR_M
    z = (WALL_TOP_M + CELL_FLOOR_M) / 2
    # 바깥벽 두 장과 가운데 칸막이가 x와 y 방향으로 각각 있다.
    for i, offset_m in enumerate((-CELL_PITCH_M, 0.0, CELL_PITCH_M)):
        across_x = (WALL_THICKNESS_M, BOX_WIDTH_M, height_m)
        across_y = (BOX_WIDTH_M, WALL_THICKNESS_M, height_m)
        parts.append(_box(f"box_wall_x{i}", across_x, (x + offset_m, y, z), margin_m))
        parts.append(_box(f"box_wall_y{i}", across_y, (x, y + offset_m, z), margin_m))
    return parts


def build_obstacles(
    pick: "Target | ObstacleTarget", place: "Target | ObstacleTarget",
    margin_m: float = SAFETY_MARGIN_M,
) -> list[Obstacle]:
    """한 회차의 카메라 추정값으로 경로 계획에서 피할 물체를 모두 만든다.

    Args:
        pick: 투입부 영상에서 추정한 집을 병의 병목. 예: `estimate_pick(...)`의 반환값.
        place: 배치부 영상에서 추정한 빈 칸과 박스, 놓인 병 3개. 예: `estimate_place(...)`의 반환값.
        margin_m: 물체를 키울 여유(m). 예: 기본값 `0.006`은 6 mm다.

    Returns:
        설비 8개, 박스 7개, 놓인 병 3개, 집을 병 2개로 이루어진 장애물 20개.
        집을 병은 S3에서 병목 접촉만 허용할 수 있도록 몸통과 병목으로 나눈다.
        예: 마지막 두 항목의 이름은 `"target_body"`, `"target_neck"`이다.

    Raises:
        ValueError: 추정이 유효하지 않거나, 좌표가 유한하지 않거나, 놓인 병이 3개가 아니거나,
            박스가 벨트 밖에 있는 경우. 이때는 경로를 계획하지 않아야 한다.
    """
    # 하나라도 믿을 수 없으면 일부만 등록하지 않고 계획 자체를 막는다.
    if not pick.valid or not place.valid or pick.position_m is None or place.box_center_m is None:
        raise ValueError("obstacle estimate is invalid")
    if len(pick.position_m) != 3 or not all(map(math.isfinite, pick.position_m)):
        raise ValueError(f"invalid pick position: {pick.position_m}")
    if len(place.cap_centers_m) != PLACED_BOTTLE_COUNT:
        raise ValueError(f"expected 3 placed bottles, got {len(place.cap_centers_m)}")
    if any(len(xy) != 2 or not all(map(math.isfinite, xy)) for xy in place.cap_centers_m):
        raise ValueError(f"invalid placed bottle coordinates: {place.cap_centers_m}")
    if not is_box_in_belt(place.box_center_m):
        raise ValueError(f"box is outside the belt: center={place.box_center_m}")

    # 움직이지 않는 설비와 영상에서 찾은 박스, 놓인 병을 차례로 넣는다.
    obstacles = [_box(name, size, center, margin_m) for name, size, center in FIXTURES]
    obstacles += _box_walls(place.box_center_m, margin_m)
    for i, xy_m in enumerate(place.cap_centers_m, 1):
        top_m = CELL_FLOOR_M + BOTTLE_TOP_M
        obstacles.append(
            _bottle_part(f"placed_{i}", xy_m, BODY_RADIUS_M, CELL_FLOOR_M, top_m, margin_m))

    # 집을 병은 추정한 병목 높이에서 바닥을 거꾸로 계산해 두 부분으로 나눈다.
    x, y, neck_z = pick.position_m
    bottom_m = neck_z - NECK_CENTER_M
    shoulder_m, top_m = bottom_m + SHOULDER_TOP_M, bottom_m + BOTTLE_TOP_M
    obstacles.append(
        _bottle_part("target_body", (x, y), BODY_RADIUS_M, bottom_m, shoulder_m, margin_m))
    obstacles.append(
        _bottle_part("target_neck", (x, y), CAP_RADIUS_M, shoulder_m, top_m, margin_m))
    return obstacles
