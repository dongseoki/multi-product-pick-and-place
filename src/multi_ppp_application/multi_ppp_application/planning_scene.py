"""장애물 목록을 MoveIt의 계획 환경에 등록할 메시지로 바꾼다."""

from collections.abc import Iterable

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject, PlanningScene,
)
from shape_msgs.msg import SolidPrimitive

from .planning_obstacles import BASE_SUPPORTS, Obstacle, Shape

FRAME_ID: str = 'base'
# 작업대에 고정된 로봇 링크. 여유를 더한 작업대와 항상 겹친다.
BASE_LINK: str = 'g_base'
PRIMITIVE_TYPES: dict[Shape, int] = {
    Shape.BOX: SolidPrimitive.BOX, Shape.CYLINDER: SolidPrimitive.CYLINDER,
}


def collision_object(obstacle: Obstacle) -> CollisionObject:
    """장애물 하나를 MoveIt에 추가하라는 메시지로 바꾼다.

    Args:
        obstacle: 여유를 더한 장애물. 예: `build_obstacles(pick, place)[0]`은 작업대다.

    Returns:
        `base` 좌표계에서 위치를 나타낸 추가 메시지. 예: 작업대면 `id`가 `'workbench_top'`이다.
    """
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, obstacle.center_m)
    pose.orientation.w = 1.0
    message = CollisionObject(id=obstacle.name, operation=CollisionObject.ADD)
    message.header.frame_id = FRAME_ID
    message.pose = pose
    message.primitives = [SolidPrimitive(
        type=PRIMITIVE_TYPES[obstacle.shape], dimensions=list(map(float, obstacle.size_m)))]
    message.primitive_poses = [Pose()]
    return message


def allow_base_supports(current: AllowedCollisionMatrix) -> AllowedCollisionMatrix:
    """로봇 베이스와 작업대의 겹침만 충돌 검사에서 제외한다. 팔의 검사는 유지한다.

    MoveIt은 이 표를 통째로 바꾸므로, 기존 예외를 지우지 않도록 현재 표에 덧붙인다.

    Args:
        current: 서버가 지금 쓰는 충돌 예외 표. 예: `/get_planning_scene` 응답의 표.

    Returns:
        베이스와 `BASE_SUPPORTS`의 겹침을 허용한 새 표. `current`는 바뀌지 않는다.
        예: 이미 허용된 표를 다시 넣어도 이름이 중복되지 않는다.
    """
    allowed = {
        (row, column)
        for row, entry in zip(current.entry_names, current.entry_values, strict=True)
        for column, enabled in zip(current.entry_names, entry.enabled, strict=True) if enabled
    }
    for name in BASE_SUPPORTS:
        allowed |= {(BASE_LINK, name), (name, BASE_LINK)}
    names = list(dict.fromkeys([*current.entry_names, BASE_LINK, *BASE_SUPPORTS]))
    rows = [AllowedCollisionEntry(enabled=[(a, b) in allowed for b in names]) for a in names]
    return AllowedCollisionMatrix(
        entry_names=names, entry_values=rows,
        default_entry_names=current.default_entry_names,
        default_entry_values=current.default_entry_values)


def planning_scene_diff(obstacles: Iterable[Obstacle], current: PlanningScene) -> PlanningScene:
    """등록된 장애물을 이번 회차의 장애물로 바꿀 메시지를 만든다.

    Args:
        obstacles: 이번 회차의 장애물. 예: `build_obstacles(pick, place)`의 반환값.
        current: 서버의 현재 계획 환경. 등록된 물체의 이름과 충돌 예외 표가 필요하다.
            예: `/get_planning_scene` 응답의 `scene`.

    Returns:
        `/apply_planning_scene` 서비스에 한 번에 보낼 변경 내용.
        예: 이름이 같은 장애물은 새 위치로 바뀌고, 이번에 없는 장애물은 지워진다.
    """
    added = [collision_object(obstacle) for obstacle in obstacles]
    names = {item.id for item in added}
    # 전부 지웠다가 다시 넣으면 MoveIt이 그 물체의 충돌 예외까지 지운다. 없어진 것만 지운다.
    removed = [
        CollisionObject(header=item.header, id=item.id, operation=CollisionObject.REMOVE)
        for item in current.world.collision_objects if item.id not in names
    ]
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    scene.world.collision_objects = removed + added
    scene.allowed_collision_matrix = allow_base_supports(current.allowed_collision_matrix)
    return scene
