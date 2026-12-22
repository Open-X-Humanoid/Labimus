"""Task 106 evaluation visuals, using the collection liquid caches and clocks.

The visual completion metric is diagnostic only; SOP success still reads the
physical button/tool state. One environment is supported, like the source cache
player. Neither the simulator timeline nor collision geometry is animated.
"""
from __future__ import annotations

from typing import Any

import torch
from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.metric_term_cfg import MetricTermCfg

from benchmark.evaluation.sop.episode_log import compute_mean


class PipetteTransferAnimation:
    """Compose whichever native cache players the selected scene provides."""

    def __init__(self, aspiration, dispense):
        self.aspiration = aspiration
        self.dispense = dispense
        self.reset()

    def reset(self):
        # C reset hides flask water and loads the pipette; B reset empties it.
        if self.dispense is not None:
            self.dispense.reset()
        if self.aspiration is not None:
            self.aspiration.reset()
        self._phase = 'aspirate' if self.aspiration is not None else 'unavailable'

    def update(self, in_bottle: bool, in_funnel: bool):
        if self._phase == 'aspirate':
            if in_bottle or self.aspiration.clock.started:
                self.aspiration.update()
            else:
                # A rebound that happened outside the bottle must not be replayed on re-entry.
                self.aspiration.clock.pressed_position = None
            if self.aspiration.clock.finished:
                if self.dispense is None:
                    self._phase = 'aspirated'
                else:
                    self.dispense.reset()
                    self._phase = 'dispense'
        elif self._phase == 'dispense' and (in_funnel or self.dispense.clock.started):
            self.dispense.update()

    def status(self):
        if self._phase == 'unavailable':
            return {'phase': 'unavailable', 'aspiration_frame': None, 'dispense_frame': None}
        if self._phase == 'aspirate':
            phase = 'aspirating' if self.aspiration.clock.started else 'empty'
        elif self._phase == 'aspirated':
            phase = 'aspirated'
        else:
            phase = ('filled' if self.dispense.clock.finished else
                     'dispensing' if self.dispense.clock.started else 'loaded')
        return {'phase': phase,
                'aspiration_frame': self.aspiration._last_frame if self.aspiration is not None else None,
                'dispense_frame': self.dispense._last_frame if self.dispense is not None else None}


def create_pipette_transfer_animation(env):
    import omni.usd
    from pxr import Usd
    from benchmark.collection.runtime_behaviors.pipette_dispense import PipetteDispenseRuntimeBehavior
    from benchmark.evaluation.eval_tasks import get_eval_task_spec
    from benchmark.evaluation.sop.protocol_loader import load_protocol_spec
    from benchmark.evaluation.sop.check_methods import _point_in_container_predicate

    if len(env.scene.env_prim_paths) != 1:
        raise ValueError('106 liquid evaluation currently supports exactly one environment')
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(f'{env.scene.env_prim_paths[0]}/generated_scene/grabable_items')
    meshes = [p for p in Usd.PrimRange(root) if p.GetAttribute('liquid:cache')]
    pipette_meshes = [p for p in meshes if p.GetAttribute('liquid:sourcePrim').Get() == '/root/PipetteLiquid']
    flask_meshes = [p for p in meshes if p.GetAttribute('liquid:sourcePrim').Get() == '/root/FlaskLiquid']
    task_name = getattr(env, '_evaluation_task_name', None)
    atomic_b = task_name == '106_B-pipette_liquid_transfer_task'
    atomic_d = task_name == '106_D-pipette_liquid_transfer_task'
    if len(pipette_meshes) > 1 or len(flask_meshes) > 1 or len(meshes) > 2:
        raise RuntimeError('106 liquid evaluation found ambiguous animation caches')
    if not atomic_b and not atomic_d and (len(pipette_meshes) != 1 or len(flask_meshes) != 1 or len(meshes) != 2):
        raise RuntimeError('Full 106 liquid evaluation requires one pipette and one flask animation cache')
    aspiration = PipetteDispenseRuntimeBehavior(env, stage, pipette_meshes, reverse=True) if pipette_meshes else None
    dispense = PipetteDispenseRuntimeBehavior(env, stage, meshes) if len(meshes) == 2 else None
    animation = PipetteTransferAnimation(aspiration, dispense)
    spec = get_eval_task_spec('106-pipette_liquid_transfer_task').sop_success
    steps = {s.name: s for s in load_protocol_spec(spec.protocol_name).steps}
    zones = []
    names = ('pipette_at_bottle',) if atomic_b else (() if atomic_d else ('pipette_at_bottle', 'pipette_at_funnel'))
    for name in names:
        b = spec.bindings[name]
        zones.append(_point_in_container_predicate(
            steps[name], b['asset_name'], b['body_name'], b['container_prim_path'], b.get('point_offset')))
    while len(zones) < 2:
        zones.append(lambda _env: torch.zeros(1, dtype=torch.bool, device=_env.device))
    return animation, zones


class PipetteLiquidRecorder(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self._animation: Any = None
        self._zones = None
        self._first_reset = True

    def _ready(self):
        if self._animation is None:
            self._animation, self._zones = create_pipette_transfer_animation(self._env)
        return self._animation

    def record_post_step(self):
        animation = self._ready()
        in_bottle, in_funnel = [bool(zone(self._env)[0].item()) for zone in self._zones]
        animation.update(in_bottle, in_funnel)
        self._env._pipette_liquid_visual = animation.status()
        return None, None

    def record_pre_reset(self, env_ids):
        # Initial reset is not an episode: emitting data creates a phantom demo.
        if self._first_reset:
            self._first_reset = False
            return None, None
        animation = self._ready()
        return self.name, torch.tensor(
            [float(animation.status()['phase'] == 'filled')], device=self._env.device)

    def record_post_reset(self, env_ids):
        animation = self._ready()
        animation.reset()
        self._env._pipette_liquid_visual = animation.status()
        return None, None


@configclass
class PipetteLiquidRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PipetteLiquidRecorder
    name: str = 'pipette_liquid_visual'


class PipetteLiquidMetric(MetricBase):
    name = 'pipette_liquid_visual_finished'
    recorder_term_name = 'pipette_liquid_visual'

    def get_recorder_term_cfg(self):
        return PipetteLiquidRecorderCfg(name=self.recorder_term_name)

    def get_metric_term_cfg(self):
        return MetricTermCfg(compute_metric_func=compute_mean, params={},
                             recorder_term_name=self.recorder_term_name)
