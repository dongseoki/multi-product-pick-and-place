"""Coordinate reset on the MuJoCo process used by ros2_control."""

import json
import logging
from math import isclose
from pathlib import Path

from controller_manager_msgs.srv import ListControllers
from mujoco_ros2_control_msgs.srv import ResetWorld, SetPause, StepSimulation
from multi_ppp_interfaces.srv import CheckStandby
from std_msgs.msg import Float64MultiArray

from .layout_generator import read_layouts

logger = logging.getLogger(__name__)


class SimulationEnvironment:
    """Keep the layout table and simulator diagnostics on the episode side."""

    def __init__(self, node, layouts_file):
        """Connect to the installed simulator and the reset monitor."""
        self.layouts = read_layouts(layouts_file)
        self.metadata = Path(layouts_file).with_name('run_config.json')
        logger.info('event=layouts_saved path=%s', layouts_file)
        prefix = '/mujoco_ros2_control_node/'
        self.pause = node.create_client(SetPause, prefix + 'set_pause')
        self.reset = node.create_client(ResetWorld, prefix + 'reset_world')
        self.step = node.create_client(StepSimulation, prefix + 'step_simulation')
        self.check = node.create_client(CheckStandby, '/simulation/check_standby')
        self.controllers = node.create_client(
            ListControllers, '/controller_manager/list_controllers')
        self.commands = node.create_publisher(
            Float64MultiArray, '/arm_position_controller/commands', 1)
        self.observation = None
        self.stopped = False

    def connected(self):
        """Wait for the simulation services and the position controller subscriber."""
        return self.commands.get_subscription_count() > 0 and all(
            client.service_is_ready()
            for client in (self.pause, self.reset, self.step, self.check, self.controllers)
        )

    def stop(self):
        """Inhibit delayed continuations and request pause without claiming it succeeded."""
        self.stopped = True
        self.observation = None
        if self.pause.service_is_ready():
            self.pause.call_async(SetPause.Request(paused=True))

    async def _call(self, client, request):
        response = await client.call_async(request)
        if self.stopped:
            raise RuntimeError('initialization canceled')
        if hasattr(response, 'success') and not response.success:
            raise RuntimeError(f'{client.srv_name}: {response.message}')
        return response

    async def prepare(self, episode):
        """Return False only while waiting for active controllers, before any reset."""
        status = await self._call(self.controllers, ListControllers.Request())
        active = {c.name for c in status.controller if c.state == 'active'}
        if not {'arm_position_controller', 'joint_state_broadcaster'} <= active:
            return False

        layout = self.layouts[episode]
        key = f'episode_{episode}'
        await self._call(self.pause, SetPause.Request(paused=True))
        before = await self._call(self.check, CheckStandby.Request())
        await self._call(self.reset, ResetWorld.Request(keyframe=key))
        request = CheckStandby.Request(keyframe=key)
        state = await self._call(self.check, request)
        if (not state.ready or state.generation != before.generation + 1 or
                state.first_step_checked):
            raise RuntimeError(state.reason or 'unexpected reset generation or premature step')
        actual = (*state.pickup_xy, *state.box_xy)
        if not all(isclose(a, b, abs_tol=1e-9) for a, b in zip(actual, layout.xy)):
            raise RuntimeError('reset does not match scheduled XY')

        self.commands.publish(Float64MultiArray(data=state.command))
        await self._call(self.step, StepSimulation.Request(steps=1))
        verified = await self._call(self.check, request)
        if not verified.ready or not verified.first_step_checked or (
                verified.generation != state.generation):
            raise RuntimeError(verified.reason or 'unverified first step')
        if before.generation == 0:
            config = json.loads(self.metadata.read_text())
            config['mujoco'] = verified.mujoco_version
            self.metadata.write_text(json.dumps(config, indent=2) + '\n')
        await self._call(self.pause, SetPause.Request(paused=False))
        self.observation = verified
        logger.info(
            'event=standby_ready trial_id=%s generation=%s pickup_xy=%s box_xy=%s hold_rad=%s',
            episode, state.generation, tuple(state.pickup_xy), tuple(state.box_xy),
            tuple(state.command),
        )
        return True
