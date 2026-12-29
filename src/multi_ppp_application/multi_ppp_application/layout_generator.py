"""Generate independent v0 episode layouts and an executable MJCF for this run."""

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
    """World XY coordinates in metres, measured at the bottle and box bottom centres."""

    episode_id: int
    pickup_x: float
    pickup_y: float
    box_x: float
    box_y: float

    @property
    def xy(self):
        """Return pickup and box centres in PCG64 draw order."""
        return (self.pickup_x, self.pickup_y, self.box_x, self.box_y)


def generate_layout(seed, episode_id, lower, upper):
    """Derive each episode independently so skipping other episodes changes nothing."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, episode_id])))
    return Layout(episode_id, *map(float, rng.uniform(lower, upper)))


def _numbers(element, attr='pos'):
    return np.array([float(value) for value in element.attrib[attr].split()])


def _text(values):
    return ' '.join(str(float(value)) for value in values)


def layout_bounds(root):
    """Compute world bounds from the v0 support and belt, with the box yaw fixed at -90°."""
    support = root.find(".//geom[@name='support']")
    radius = _numbers(root.find(".//default[@class='bottle_body']/geom"), 'size')[0]
    pickup = _numbers(support)[:2]
    margin = _numbers(support, 'size')[:2] - radius
    box = root.find(".//body[@name='packing_box']")
    belt = box.find("geom[@name='conveyor_belt']")
    if not np.allclose(_numbers(box, 'quat'), [2**-0.5, 0, 0, -2**-0.5]):
        raise ValueError('v0 requires a -90 degree box yaw')
    rotation = np.array([[0, 1], [-1, 0]])
    centre = _numbers(box)[:2] + rotation @ _numbers(belt)[:2]
    half = _numbers(belt, 'size')[:2][::-1]
    walls = [g for g in box.findall('geom') if g.get('name').startswith('box_wall_')]
    offsets = np.array([rotation @ _numbers(g)[:2] for g in walls])
    sizes = np.array([_numbers(g, 'size')[:2][::-1] for g in walls])
    lower = np.r_[pickup - margin, centre - half - (offsets - sizes).min(axis=0)]
    upper = np.r_[pickup + margin, centre + half - (offsets + sizes).max(axis=0)]
    if not np.all(lower <= upper):
        raise ValueError('bottle or box does not fit')
    return lower, upper


def read_layouts(path):
    """Load saved coordinates without replaying a potentially changed random generator."""
    layouts = {}
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            episode = int(row['episode_id'])
            if episode in layouts:
                raise ValueError(f'duplicate episode {episode}')
            layouts[episode] = Layout(
                episode, *(float(row[k]) for k in ('pickup_x', 'pickup_y', 'box_x', 'box_y'))
            )
    return layouts


def _add_keyframes(root, layouts):
    world = root.find('worldbody')
    box = world.find("body[@name='packing_box']")
    belt = box.find("geom[@name='conveyor_belt']")
    box.remove(belt)
    # Keep the original local belt transform, but give it its own fixed parent.
    ET.SubElement(world, 'body', name='belt_frame', pos=box.get('pos'),
                  quat=box.get('quat')).append(belt)
    box.set('mocap', 'true')
    keys = root.find('keyframe')
    standby = keys.find("key[@name='standby']")
    standby.set('mpos', box.get('pos'))
    standby.set('mquat', box.get('quat'))
    qpos = _numbers(standby, 'qpos')
    # v0 has 12 articulated joints followed by four free bottles in MJCF order.
    bodies = [b.get('name') for b in world.findall('body') if b.find('freejoint') is not None]
    if len(qpos) != 40 or bodies != ['bottle_target', 'bottle_placed_1',
                                     'bottle_placed_2', 'bottle_placed_3']:
        raise ValueError('unexpected v0 joint layout')
    for layout in layouts:
        position = _numbers(box)
        position[:2] = layout.xy[2:]
        state = qpos.copy()
        bottles = state[12:].reshape(4, 7)
        bottles[0, :2] = layout.xy[:2]
        bottles[1:, :2] += position[:2] - _numbers(box)[:2]
        ET.SubElement(keys, 'key', name=f'episode_{layout.episode_id}', qpos=_text(state),
                      ctrl=standby.get('ctrl'), mpos=_text(position), mquat=box.get('quat'))


def prepare_scene(source, output, seed, first, count, replay=''):
    """Freeze the batch before starting ROS. Never mutate the installed scene."""
    if not 0 <= seed < 2**63 or first < 1 or count < 1 or first + count > 2**32:
        raise ValueError('invalid seed, start_episode_id or episode_count')
    tree = ET.parse(source)
    lower, upper = layout_bounds(tree.getroot())
    saved = read_layouts(replay) if replay else {}
    layouts = []
    for episode in range(first, first + count):
        if replay and episode not in saved:
            raise ValueError(f'missing episode {episode}')
        layout = saved[episode] if replay else generate_layout(seed, episode, lower, upper)
        if not (np.all(lower <= layout.xy) and np.all(layout.xy <= upper)):
            raise ValueError(f'layout outside v0 bounds for episode {episode}')
        layouts.append(layout)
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
    # Docker can mount .git separately, so git discovery from install/ may stop early.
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
