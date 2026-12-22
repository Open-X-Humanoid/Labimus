"""106-B reset adapter: frozen collection state, unscored physical settling.

Candidate integration. Requires GPU acceptance before formal evaluation.
No additional success criterion or liquid update during policy execution.
"""
import json
from pathlib import Path

def select_held_b_protocol(protocol, step_name, reference):
    from copy import deepcopy
    from benchmark.collection.held_pipette_b import load_reference
    load_reference(reference)
    if step_name != 'press_button_aspirate':
        raise ValueError('Held B initialization only authorizes aspiration')
    matches=[s for s in protocol.steps if s.name==step_name]
    if len(matches)!=1:raise ValueError('Ambiguous native aspiration step')
    result=deepcopy(protocol);result.steps=[deepcopy(matches[0])]
    result.steps[0].weight=1.0;result.steps[0].preconditions=[];result.steps[0].postconditions=[]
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

def install_held_b_reset(env, reference, output, context):
    from benchmark.adapters.tianyi2 import Tianyi2EnvAdapter
    from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG
    from benchmark.collection.held_pipette_b import HeldPipetteB
    from benchmark.workflow.subtasks import load_or_create_subtask_state
    from benchmark.evaluation.pipette_liquid import PipetteLiquidRecorder
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    terms=[v for v in env.recorder_manager._terms.values() if isinstance(v,PipetteLiquidRecorder)]
    if len(terms)!=1:raise ValueError('Exactly one native liquid recorder required')
    adapter=Tianyi2EnvAdapter(env,robot_config=TIANYI2_REVO3_ROBOT_CONFIG,camera_sensor_names=['camera_head'])
    original_reset=env.reset
    def reset(*args,**kwargs):
        result=original_reset(*args,**kwargs)
        if int(env.episode_length_buf.max().item())!=0:raise ValueError('Nonzero scored reset counter')
        animation=terms[0]._ready()
        state=output/'held_state.json'
        load_or_create_subtask_state(state,scene_id=context['scene_id'],usd_path=str(reference),subtask_ids=['B'])
        held=HeldPipetteB(reference,state,env,adapter,animation.aspiration)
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
               'common_step_counter_unchanged':env.common_step_counter==common,'task':'106-B',
               'native_liquid_recorder_count':len(terms),'extra_policy_time_s':0}
        (output/'held_reset_acceptance.json').write_text(json.dumps(audit,indent=2))
        print('[HeldResetAudit] '+json.dumps(audit),flush=True)
        return (observation,result[1]) if isinstance(result,tuple) else observation
    env.reset=reset
