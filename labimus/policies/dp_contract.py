"""DP scheduling invariants, shared by the Labimus and direct Arena adapters.

The diffusion prediction window includes past observation steps. Only the
checkpoint's n_action_steps are returned for execution; replay must never pad
that chunk by holding its last action. No network or sampling logic lives here.
"""


def validate_dp_schedule(config, execution_horizon, temporal_agg=False):
    if type(execution_horizon) is not int or execution_horizon < 1:
        raise ValueError('DP execution horizon must be a positive integer')
    if type(temporal_agg) is not bool:
        raise ValueError('DP temporal_agg must be boolean')
    # Constructor injection is used by lightweight adapter tests. Real native
    # DiffusionPolicy objects always have a config; injected models still face
    # the returned-chunk check before an action can escape the adapter.
    if config is None:
        return None
    values={name:getattr(config,name,None) for name in ('horizon','n_obs_steps','n_action_steps')}
    if any(type(value) is not int or value < 1 for value in values.values()):
        raise ValueError('DP horizon, n_obs_steps and n_action_steps must be positive integers')
    actionable=values['n_action_steps']
    if actionable > values['horizon']-values['n_obs_steps']+1:
        raise ValueError('DP n_action_steps exceeds horizon - n_obs_steps + 1')
    if not temporal_agg and execution_horizon > actionable:
        raise ValueError('DP execution horizon exceeds checkpoint n_action_steps')
    return actionable


def validate_dp_chunk_length(length, config, execution_horizon, temporal_agg=False):
    actionable=validate_dp_schedule(config,execution_horizon,temporal_agg)
    if actionable is not None and length != actionable:
        raise RuntimeError(f'DP chunk length {length} differs from checkpoint n_action_steps={actionable}')
    if not temporal_agg and length < execution_horizon:
        raise RuntimeError(f'DP chunk length {length} cannot cover execution horizon {execution_horizon}')
