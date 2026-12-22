"""ACT execution follows the checkpoint, not a hard-coded every-step ensemble."""
from types import SimpleNamespace


def apply_act_schedule(policy, config, *, temporal_agg_set: bool, horizon_set: bool) -> None:
    """Use chunk execution when the checkpoint leaves temporal ensemble off.

    Explicit constructor arguments still win. A saved null
    ``temporal_ensemble_coeff`` means execute ``n_action_steps`` open loop.
    """
    if config is None:
        return
    if not temporal_agg_set:
        policy.TEMPORAL_AGG = getattr(config, "temporal_ensemble_coeff", None) is not None
    if not horizon_set and not policy.TEMPORAL_AGG:
        steps = getattr(config, "n_action_steps", None)
        if type(steps) is not int or steps < 1:
            raise ValueError("ACT n_action_steps must be a positive integer")
        policy.ACTION_HORIZON = steps


def saved_act_schedule(config) -> SimpleNamespace:
    policy = SimpleNamespace(TEMPORAL_AGG=True, ACTION_HORIZON=1)
    apply_act_schedule(policy, config, temporal_agg_set=False, horizon_set=False)
    return policy
