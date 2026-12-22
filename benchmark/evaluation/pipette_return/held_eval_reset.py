"""106-D reset adapter: frozen collection state, unscored physical settling.

Candidate integration. Requires GPU acceptance before formal evaluation.
No additional success criterion or liquid update during policy execution.
"""
import json
from pathlib import Path

def select_held_d_protocol(protocol, step_name, reference):
    from copy import deepcopy
    from benchmark.collection.held_pipette_d import load_reference
    load_reference(reference)
    if step_name != 'place_pipette_back':
        raise ValueError('Held 106-D initialization only authorizes pipette return')
    matches=[s for s in protocol.steps if s.name==step_name]
    if len(matches)!=1:raise ValueError('Ambiguous pipette-return step')
    result=deepcopy(protocol);result.steps=[deepcopy(matches[0])]
    result.steps[0].hold_seconds=0.0;result.steps[0].weight=1.0;result.steps[0].preconditions=[];result.steps[0].postconditions=[]
    result.ordering={'required_sequence':[step_name]}
    return result

def physics_only_step(env, action):
    if getattr(env, '_physics_handles_decimation', False):
        raise ValueError('Held reset is qualified for explicit PhysX substeps only')
    env.action_manager.process_action(action.to(env.device))
    for _ in range(env.cfg.decimation):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.cfg.sim.dt)

def install_held_d_reset(env, reference, output, context):
    from benchmark.adapters.tianyi2 import Tianyi2EnvAdapter
    from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG
    from benchmark.collection.held_pipette_d import HeldPipetteD
    from benchmark.workflow.subtasks import load_or_create_subtask_state
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    adapter=Tianyi2EnvAdapter(env,robot_config=TIANYI2_REVO3_ROBOT_CONFIG,camera_sensor_names=['camera_head'])
    original_reset=env.reset
    def reset(*args,**kwargs):
        result=original_reset(*args,**kwargs)
        if int(env.episode_length_buf.max().item())!=0:raise ValueError('Nonzero scored reset counter')
        class ResetOnly:
            def reset(self): pass
        animation=ResetOnly()
        state=output/'held_state.json'
        load_or_create_subtask_state(state,scene_id=context['scene_id'],usd_path=str(reference),subtask_ids=['D'])
        held=HeldPipetteD(reference,state,env,adapter,animation)
        before=env.episode_length_buf.clone();common=env.common_step_counter
        original_step=env.step
        try:
            env.step=lambda action:physics_only_step(env,action)
            held.restore_and_settle()
        finally:
            env.step=original_step
        if not bool((env.episode_length_buf==before).all()) or env.common_step_counter!=common:
            raise RuntimeError('Settling changed scored episode counters')
        animation.reset()
        env.sim.render()
        for sensor in env.scene.sensors.values():
            sensor.reset();sensor.update(0.,force_recompute=True)
        observation=env.observation_manager.compute(update_history=True)
        env.obs_buf=observation
        context['held_start_reference_sha256']=held.reference_sha
        audit={'reference_sha256':held.reference_sha,'scored_steps_after_settle':int(env.episode_length_buf.max().item()),
               'common_step_counter_unchanged':env.common_step_counter==common,'task':'106-D',
               'native_liquid_recorder_count':0,'extra_policy_time_s':0}
        (output/'held_reset_acceptance.json').write_text(json.dumps(audit,indent=2))
        print('[HeldResetAudit] '+json.dumps(audit),flush=True)
        return (observation,result[1]) if isinstance(result,tuple) else observation
    env.reset=reset
