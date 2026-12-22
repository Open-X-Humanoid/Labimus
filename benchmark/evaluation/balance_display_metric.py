"""Attach collection balance behavior without changing the SOP success criterion."""
from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.metric_term_cfg import MetricTermCfg
from benchmark.evaluation.sop.episode_log import compute_mean
import torch

class BalanceDisplayRecorder(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.name = cfg.name
        self.task_name = cfg.task_name
        self._behavior = None

    def _behavior_ready(self):
        if self._behavior is None:
            from benchmark.collection.runtime_behaviors import create_runtime_behavior
            self._behavior = create_runtime_behavior(self.task_name, self._env)
        return self._behavior

    def record_post_step(self):
        behavior = self._behavior_ready()
        previous = behavior._display_state.get("last_digits")
        behavior.update()
        if previous != behavior._display_state.get("last_digits"):
            import omni.kit.app
            import omni.usd
            omni.usd.get_context().reset_renderer_accumulation()
            before = self._env.sim.get_physics_step_count()
            before_q = self._env.scene["robot"].data.joint_pos.clone()
            old_play = self._env.sim.get_setting("/app/player/playSimulations")
            self._env.sim.set_setting("/app/player/playSimulations", False)
            try:
                for _ in range(16):
                    omni.kit.app.get_app().update()
            finally:
                self._env.sim.set_setting("/app/player/playSimulations", old_play)
            for sensor in self._env.scene.sensors.values():
                if hasattr(sensor.cfg, "data_types"):
                    sensor.update(0.0, force_recompute=True)
            assert before == self._env.sim.get_physics_step_count()
            assert float((self._env.scene["robot"].data.joint_pos-before_q).abs().max()) == 0
        return None, None

    def record_pre_reset(self, env_ids):
        if self._behavior is None:
            return None, None
        return self.name, torch.tensor([float(self._behavior.capture_state()['balance_tared'])], device=self._env.device)

    def record_post_reset(self, env_ids):
        import json
        import omni.kit.app
        from benchmark.collection.runtime_behaviors.balance_display import ensure_balance_display
        behavior = self._behavior_ready()
        behavior.reset()
        before_physics = self._env.sim.get_physics_step_count()
        before_step = self._env._sim_step_counter
        before_q = self._env.scene["robot"].data.joint_pos.clone()
        # Populate all digit meshes in Fabric before hiding the unused digits.
        if not behavior._display_state.get("display_initialized"):
            ensure_balance_display(behavior._env_prim_path, behavior._display_state)
            self._env.sim.render()
            # Populate every digit while it is still visible. A same-physics-step
            # sim.render() may be deduplicated, so pump Kit before hiding digits.
            old_play = self._env.sim.get_setting("/app/player/playSimulations")
            self._env.sim.set_setting("/app/player/playSimulations", False)
            try:
                for _ in range(16):
                    omni.kit.app.get_app().update()
            finally:
                self._env.sim.set_setting("/app/player/playSimulations", old_play)
        behavior._display_state["last_digits"] = None
        behavior._refresh_display()
        self._env.sim.render()
        # Headless visualizer dedupe can skip a same-physics-step render.
        # Pump Kit explicitly with physics disabled; measured 12-frame probe
        # resolves digit visibility/temporal accumulation; use 16 reset frames.
        old_play = self._env.sim.get_setting("/app/player/playSimulations")
        self._env.sim.set_setting("/app/player/playSimulations", False)
        try:
            for _ in range(16):
                omni.kit.app.get_app().update()
        finally:
            self._env.sim.set_setting("/app/player/playSimulations", old_play)
        for sensor in self._env.scene.sensors.values():
            if hasattr(sensor.cfg, "data_types"):
                sensor.reset(env_ids)
                sensor.update(0.0, force_recompute=True)
        audit = {"engine_physics_before": before_physics, "engine_physics_after": self._env.sim.get_physics_step_count(), "physics_step_before": before_step, "physics_step_after": self._env._sim_step_counter,
                 "joint_max_delta": float((self._env.scene["robot"].data.joint_pos-before_q).abs().max().item()),
                 "digits": behavior._display_state.get("last_digits"), "tared": behavior._tared}
        assert audit["engine_physics_before"] == audit["engine_physics_after"]
        assert audit["physics_step_before"] == audit["physics_step_after"] and audit["joint_max_delta"] == 0
        self._env._balance_reset_visual_audit = audit
        print("[BalanceResetVisualAudit] " + json.dumps(audit), flush=True)
        return None, None

@configclass
class BalanceDisplayRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = BalanceDisplayRecorder
    name: str = 'balance_display'
    task_name: str = ''

class BalanceDisplayMetric(MetricBase):
    recorder_term_name = 'balance_display'
    def __init__(self, task_name):
        self.task_name = task_name
        self.name = 'balance_tared_display'
    def get_recorder_term_cfg(self):
        return BalanceDisplayRecorderCfg(name=self.recorder_term_name, task_name=self.task_name)
    def get_metric_term_cfg(self):
        return MetricTermCfg(compute_metric_func=compute_mean, params={}, recorder_term_name=self.recorder_term_name)
