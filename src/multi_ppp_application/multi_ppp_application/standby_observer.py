"""Serve fresh RGB estimates to Task Manager without exposing simulation truth."""

from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from ament_index_python.packages import get_package_share_path
from multi_ppp_interfaces.srv import CaptureScene, CheckStandby, ObserveStandby
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.client import Client
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from .simulation_environment import SimulationEnvironment

if TYPE_CHECKING:
    from .perception import Estimate, VirtualCamera


def open_camera(scene: Path) -> 'VirtualCamera':
    """Use the installed project modules and uv dependencies alongside Jazzy's rclpy."""
    share: Path = get_package_share_path('multi_ppp_bringup')
    sys.path.extend([str(share / 'python'), (share / 'uv_site.txt').read_text()])
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from .perception import VirtualCamera
    return VirtualCamera(scene)


class StandbyObserver:
    """One in-flight render, one observation service and one reset generation at a time."""

    def __init__(self, node: Node, environment: SimulationEnvironment) -> None:
        """Keep service polling and command refresh independent of rendering."""
        self.env: SimulationEnvironment = environment
        self.worker: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1)
        self.camera: Future[VirtualCamera] = self.worker.submit(
            open_camera, environment.metadata.with_name('v0.xml'))
        self.render: Future[Estimate] | None = None
        self.episode: int | None = None
        self.capture: Client = node.create_client(CaptureScene, '/simulation/capture_scene')
        node.create_service(ObserveStandby, '/standby/observe', self.observe,
                            callback_group=MutuallyExclusiveCallbackGroup())

    def ready(self) -> bool:
        """Propagate camera setup errors before starting the trial clock."""
        if not self.camera.done():
            return False
        self.camera.result()
        return self.capture.service_is_ready()

    def reset(self) -> None:
        """Discard any previous frame, including a late result from a canceled task."""
        self.episode = None
        if self.render is not None:
            self.render.cancel()
        self.render = None

    async def observe(self, request: ObserveStandby.Request,
                      reply: ObserveStandby.Response) -> ObserveStandby.Response:
        """Read simulation time even while rendering so missing frames can time out."""
        state: CheckStandby.Response | None = self.env.observation
        if not state or request.episode_id != self.episode or self.env.stopped:
            reply.failure = 'episode not prepared'
            return reply

        # 제어기를 갱신하고 응답을 기다리는 사이에 회차가 바뀌었는지 확인한다.
        self.env.commands.publish(Float64MultiArray(data=state.command))
        try:
            sample: CaptureScene.Response = await self.capture.call_async(CaptureScene.Request())
        except Exception as error:
            reply.failure = f'snapshot failed: {error}'
            return reply
        if state is not self.env.observation or sample.generation != state.generation:
            reply.failure = 'simulation reset during recognition'
            return reply
        reply.episode_id = request.episode_id
        reply.generation = state.generation
        reply.start_s = state.start_s
        reply.now_s = sample.time_s
        if sample.time_s <= state.start_s:
            return reply

        # 같은 시각의 두 RGB를 한 번에 렌더링한다. 처리 중에는 영상 대기 상태만 반환한다.
        command: np.ndarray = np.asarray(state.command)
        if self.render is None:
            self.render = self.worker.submit(
                self.camera.result().observe, sample, request.episode_id, command)
        elif self.render.done():
            try:
                result: Estimate = self.render.result()
                self._fill(reply, result, sample, command)
            except Exception as error:
                reply.failure = f'camera failed: {error}'
            finally:
                self.render = None
        return reply

    @staticmethod
    def _fill(reply: ObserveStandby.Response, result: 'Estimate',
              sample: CaptureScene.Response, command: np.ndarray) -> None:
        from .perception import at_standby
        if (result.generation, result.episode_id) != (reply.generation, reply.episode_id):
            return
        reply.captured_s = result.captured_s
        reply.joints_ready = result.joints_ready and at_standby(
            np.asarray(sample.qpos[:7]), np.asarray(sample.qvel[:7]), command)
        if result.pick.valid and result.place.valid:
            reply.pick_m = list(result.pick.position_m)
            reply.place_m = list(result.place.position_m)
            reply.pick_error_m = result.pick.error_m
            reply.place_error_m = result.place.error_m
            reply.targets_valid = True

    def close(self) -> None:
        """Release the renderer after any in-flight capture finishes."""
        self.reset()
        try:
            if self.camera.exception() is None:
                self.worker.submit(self.camera.result().close).result()
        finally:
            self.worker.shutdown()
