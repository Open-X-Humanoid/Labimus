"""Expose real Labimus observation audits for native zero/replay policies.

Native policies already return Arena actions. Never reorder, scale or replace
those actions. Observation conversion runs before the native policy so the
release auditor can validate the same RGB, state and instruction contract.
This is an infrastructure validation bridge, not a learned Labimus policy.
"""


class AuditedNativePolicy:
    def __init__(self, policy, observation_adapter, task_context):
        self._inner_policy = policy
        self._obs_adapter = observation_adapter
        self._task_context = task_context

    def reset(self, *args, **kwargs):
        return self._inner_policy.reset(*args, **kwargs)

    def set_task_description(self, description):
        result = self._inner_policy.set_task_description(description)
        self._task_context.instruction = description
        return result

    def get_action(self, env, observation):
        self._obs_adapter.to_labimus_observation(observation, env, self._task_context)
        return self._inner_policy.get_action(env, observation)


def bridge_native_policy(policy, *, hand, task_id):
    from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
    from labimus.interfaces.observation import TaskContext
    return AuditedNativePolicy(policy, ArenaObservationAdapter(hand=hand),
                               TaskContext(task_id=task_id, instruction=None))
