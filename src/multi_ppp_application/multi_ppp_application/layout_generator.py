"""회차별 물체 위치를 뽑고 이번 실행에 쓸 MuJoCo 장면 파일을 만든다."""

from collections.abc import Iterable
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class Layout:
    """한 회차의 병과 상자 위치. 바닥 가운데를 월드 좌표계(장면 전체의 기준)로 잰 값(m)이다.

    Attributes:
        episode_id: 회차 번호.
        pickup_x: 집을 병의 x 위치(m).
        pickup_y: 집을 병의 y 위치(m).
        box_x: 포장 상자의 x 위치(m).
        box_y: 포장 상자의 y 위치(m).
    """

    episode_id: int
    pickup_x: float
    pickup_y: float
    box_x: float
    box_y: float

    @property
    def xy(self) -> tuple[float, float, float, float]:
        """네 좌표를 무작위로 뽑은 순서 그대로 묶어 돌려준다.

        Returns:
            `(병 x, 병 y, 상자 x, 상자 y)`(m).
            예: 시드 42의 1번 회차는 약 `(0.1999, -0.0695, 0.0646, 0.2178)`이다.
        """
        return (self.pickup_x, self.pickup_y, self.box_x, self.box_y)


def generate_layout(
    seed: int, episode_id: int, lower: np.ndarray, upper: np.ndarray,
) -> Layout:
    """한 회차의 병과 상자 위치를 무작위로 뽑는다.

    회차마다 따로 계산하므로 다른 회차를 건너뛰어도 결과가 바뀌지 않는다.

    Args:
        seed: 무작위 값을 다시 똑같이 만들기 위한 시작 번호. 예: `42`.
        episode_id: 회차 번호. 예: `1`.
        lower: `[병 x, 병 y, 상자 x, 상자 y]`의 최솟값(m).
            예: 약 `[0.184, -0.074, 0.042, 0.183]`.
        upper: 같은 순서로 적은 최댓값(m). 예: 약 `[0.204, -0.054, 0.097, 0.238]`.

    Returns:
        뽑은 위치. 예: 위의 예시 값을 넣으면 병은 약 `(0.1999, -0.0695)`,
        상자는 약 `(0.0646, 0.2178)`에 놓인다.

    Raises:
        ValueError: 시드나 회차 번호가 음수인 경우.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, episode_id])))
    return Layout(episode_id, *map(float, rng.uniform(lower, upper)))


def _numbers(element: ET.Element, attr: str = 'pos') -> np.ndarray:
    """XML 태그에 공백으로 나눠 적힌 숫자들을 배열로 바꾼다.

    Args:
        element: 숫자가 적힌 XML 태그. 예: 병을 받치는 `support` 태그.
        attr: 읽을 속성 이름. 예: `'pos'`는 위치, `'size'`는 크기다.

    Returns:
        숫자 배열. 예: `support`의 `'size'`를 읽으면 `[0.035, 0.035, 0.01]`이다.

    Raises:
        KeyError: 태그에 그 속성이 없는 경우.
        ValueError: 숫자로 바꿀 수 없는 글자가 있는 경우.
    """
    return np.array([float(value) for value in element.attrib[attr].split()])


def _text(values: Iterable[float]) -> str:
    """숫자들을 XML에 적을 수 있도록 공백으로 이어 붙인다.

    Args:
        values: 이어 붙일 숫자들. 예: `[0.1, 2]`.

    Returns:
        공백으로 나눈 문자열. 예: 위의 예시 값을 넣으면 `'0.1 2.0'`이다.
    """
    return ' '.join(str(float(value)) for value in values)


def layout_bounds(root: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """병과 상자를 받침과 벨트 밖으로 벗어나지 않게 놓을 수 있는 위치 범위를 구한다.

    Args:
        root: 장면 XML의 맨 바깥 태그. 예: `ET.parse('scenes/v0.xml').getroot()`.

    Returns:
        `(최솟값, 최댓값)`. 각각 `[병 x, 병 y, 상자 x, 상자 y]`를 월드 좌표계로 나타낸다(m).
        예: v0 장면에서는 약 `[0.184, -0.074, 0.042, 0.183]`과 `[0.204, -0.054, 0.097, 0.238]`이다.

    Raises:
        ValueError: 상자가 v0에서 정한 -90도로 놓여 있지 않거나, 병이나 상자가 너무 커서
            놓을 자리가 없는 경우.
    """
    # 병의 둥근 바닥 전체가 받침 위에 있도록 받침 크기에서 병 반지름을 뺀다.
    support = root.find(".//geom[@name='support']")
    radius = _numbers(root.find(".//default[@class='bottle_body']/geom"), 'size')[0]
    pickup = _numbers(support)[:2]
    margin = _numbers(support, 'size')[:2] - radius
    # 상자는 -90도 돌아가 있으므로 벨트와 벽의 위치도 같은 각도로 돌려서 계산한다.
    box = root.find(".//body[@name='packing_box']")
    belt = box.find("geom[@name='conveyor_belt']")
    if not np.allclose(_numbers(box, 'quat'), [2**-0.5, 0, 0, -2**-0.5]):
        raise ValueError('v0 requires a -90 degree box yaw')
    rotation = np.array([[0, 1], [-1, 0]])
    centre = _numbers(box)[:2] + rotation @ _numbers(belt)[:2]
    half = _numbers(belt, 'size')[:2][::-1]
    # 상자의 바깥벽까지 벨트 안에 들어오는 범위를 구한다.
    walls = [g for g in box.findall('geom') if g.get('name').startswith('box_wall_')]
    offsets = np.array([rotation @ _numbers(g)[:2] for g in walls])
    sizes = np.array([_numbers(g, 'size')[:2][::-1] for g in walls])
    lower = np.r_[pickup - margin, centre - half - (offsets - sizes).min(axis=0)]
    upper = np.r_[pickup + margin, centre + half - (offsets + sizes).max(axis=0)]
    if not np.all(lower <= upper):
        raise ValueError('bottle or box does not fit')
    return lower, upper


def read_layouts(path: str | Path) -> dict[int, Layout]:
    """저장해 둔 배치표에서 회차별 위치를 읽는다.

    무작위 계산 방법이 나중에 바뀌어도 같은 위치를 쓸 수 있도록 저장된 값을 그대로 쓴다.

    Args:
        path: 배치표 CSV 파일 경로. 예: `'batch/layouts.csv'`.

    Returns:
        회차 번호로 위치를 찾는 표. 예: `layouts[1].pickup_x`는 1번 회차의 병 x 위치다.

    Raises:
        FileNotFoundError: 파일이 없는 경우.
        KeyError: 필요한 열이 없는 경우.
        ValueError: 같은 회차가 두 번 나오거나 숫자가 아닌 값이 있는 경우.
    """
    layouts: dict[int, Layout] = {}
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            episode = int(row['episode_id'])
            if episode in layouts:
                raise ValueError(f'duplicate episode {episode}')
            layouts[episode] = Layout(
                episode, *(float(row[k]) for k in ('pickup_x', 'pickup_y', 'box_x', 'box_y'))
            )
    return layouts


def _add_keyframes(root: ET.Element, layouts: Iterable[Layout]) -> None:
    # 상자만 옮기고 벨트는 제자리에 두기 위해 둘을 분리한다.
    """장면 XML에 회차별 물체 배치를 키프레임으로 추가한다.

    새 값을 돌려주지 않고 `root`를 직접 바꾼다.

    Args:
        root: 바꿀 장면 XML의 맨 바깥 태그. 예: `ET.parse('scenes/v0.xml').getroot()`.
        layouts: 추가할 회차별 위치. 예: 1번 회차의 `Layout`을 넣으면 `episode_1`이 생긴다.

    Raises:
        ValueError: 로봇 관절이나 병의 개수·순서가 v0 장면과 다른 경우.
    """
    world = root.find('worldbody')
    box = world.find("body[@name='packing_box']")
    belt = box.find("geom[@name='conveyor_belt']")
    box.remove(belt)
    # 벨트의 원래 위치와 방향은 유지하고, 움직이지 않는 새 부모에 붙인다.
    ET.SubElement(world, 'body', name='belt_frame', pos=box.get('pos'),
                  quat=box.get('quat')).append(belt)
    box.set('mocap', 'true')
    # 대기 자세 키프레임(장면의 한 순간을 저장한 값)을 회차별 배치의 바탕으로 쓴다.
    keys = root.find('keyframe')
    standby = keys.find("key[@name='standby']")
    standby.set('mpos', box.get('pos'))
    standby.set('mquat', box.get('quat'))
    qpos = _numbers(standby, 'qpos')
    # v0 장면에는 로봇 관절값 12개 뒤에 병 4개의 위치·방향이 7개씩 차례로 있어야 한다.
    bodies = [b.get('name') for b in world.findall('body') if b.find('freejoint') is not None]
    if len(qpos) != 40 or bodies != ['bottle_target', 'bottle_placed_1',
                                     'bottle_placed_2', 'bottle_placed_3']:
        raise ValueError('unexpected v0 joint layout')
    # 상자를 옮긴 거리만큼 상자 안의 기존 병 3개도 함께 옮겨 회차별로 저장한다.
    for layout in layouts:
        position = _numbers(box)
        position[:2] = layout.xy[2:]
        state = qpos.copy()
        bottles = state[12:].reshape(4, 7)
        bottles[0, :2] = layout.xy[:2]
        bottles[1:, :2] += position[:2] - _numbers(box)[:2]
        ET.SubElement(keys, 'key', name=f'episode_{layout.episode_id}', qpos=_text(state),
                      ctrl=standby.get('ctrl'), mpos=_text(position), mquat=box.get('quat'))


def prepare_scene(
    source: Path, output: Path, seed: int, first: int, count: int, replay: str = '',
) -> Path:
    """ROS를 켜기 전에 전체 회차의 배치를 정해 실행용 장면 파일로 저장한다.

    설치된 원본 장면은 바꾸지 않는다. 배치표와 실행 설정도 같은 폴더에 남긴다.

    Args:
        source: 원본 장면 파일 경로. 예: `Path('scenes/v0.xml')`.
        output: 결과를 저장할 새 폴더. 예: `Path('log/batch')`.
        seed: 무작위 배치를 다시 똑같이 만들기 위한 시작 번호. 예: `42`.
        first: 첫 회차 번호. 예: `1`.
        count: 준비할 회차 수. 예: `10`.
        replay: 다시 쓸 배치표 경로. 예: `'batch/layouts.csv'`.
            빈 문자열이면 위치를 새로 뽑는다.

    Returns:
        만들어진 장면 파일 경로. 예: `Path('log/batch/v0.xml')`.

    Raises:
        ValueError: 시드·회차 번호·회차 수가 허용 범위를 벗어났거나, 배치표에 필요한 회차가
            없거나, 물체 위치가 놓을 수 있는 범위를 벗어난 경우.
        FileNotFoundError: 원본 장면이나 배치표 파일이 없는 경우.
        FileExistsError: 이미 결과를 만든 폴더를 다시 지정한 경우.
    """
    # 회차별 위치를 새로 뽑거나 저장된 파일에서 읽고, 놓을 수 있는 범위인지 확인한다.
    if not 0 <= seed < 2**63 or first < 1 or count < 1 or first + count > 2**32:
        raise ValueError('invalid seed, start_episode_id or episode_count')
    tree = ET.parse(source)
    lower, upper = layout_bounds(tree.getroot())
    saved = read_layouts(replay) if replay else {}
    layouts: list[Layout] = []
    for episode in range(first, first + count):
        if replay and episode not in saved:
            raise ValueError(f'missing episode {episode}')
        layout = saved[episode] if replay else generate_layout(seed, episode, lower, upper)
        if not (np.all(lower <= layout.xy) and np.all(layout.xy <= upper)):
            raise ValueError(f'layout outside v0 bounds for episode {episode}')
        layouts.append(layout)
    # 설치된 원본은 그대로 두고, 이번 실행 폴더에 장면과 배치표를 저장한다.
    _add_keyframes(tree.getroot(), layouts)
    output.mkdir(parents=True, exist_ok=True)
    assets = source.parent.resolve() / '_mycobot'
    (output / '_mycobot').symlink_to(assets, target_is_directory=True)
    scene = output / 'v0.xml'
    tree.write(scene, encoding='utf-8')
    with (output / 'layouts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['episode_id', 'seed', 'pickup_x', 'pickup_y', 'box_x', 'box_y'])
        for layout in layouts:
            writer.writerow([layout.episode_id, '' if replay else seed, *layout.xy])
    # 나중에 같은 실행을 다시 만들 수 있도록 코드 버전과 설정을 함께 남긴다.
    # Docker는 .git을 따로 연결할 수 있어, git 명령에 맡기지 않고 상위 폴더를 직접 찾는다.
    repo = next((path for path in source.resolve().parents if (path / '.git').exists()), None)
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=repo, stderr=subprocess.DEVNULL,
            text=True).strip() if repo else None
    except (OSError, subprocess.CalledProcessError):
        revision = None
    config = {
        'seed': None if replay else seed, 'replay': str(replay), 'first': first, 'count': count,
        'generator': 'PCG64-v1', 'numpy': np.__version__, 'revision': revision,
        'scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    (output / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    return scene
