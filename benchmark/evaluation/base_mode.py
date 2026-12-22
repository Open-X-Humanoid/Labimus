"""Evaluation-only root constraint selection and native runtime confirmation."""


def validate_base_mode(mode):
    if mode not in ('fixed', 'floating'):
        raise ValueError('base_mode must be fixed or floating')
    return mode


def configure_base_mode(env_cfg, mode):
    """Set the root constraint before constructing the simulator articulation."""
    validate_base_mode(mode)
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = mode == 'fixed'


def verify_base_mode(env, requested):
    """Report actual physics, refusing a silently ignored configuration."""
    validate_base_mode(requested)
    actual = 'fixed' if env.unwrapped.scene['robot'].is_fixed_base else 'floating'
    if actual != requested:
        raise ValueError(f'base_mode mismatch: requested {requested}, simulator created {actual}')
    return actual
