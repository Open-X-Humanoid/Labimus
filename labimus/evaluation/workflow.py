"""Guard continuous single-policy workflow episodes around the native Arena loop."""
from __future__ import annotations

from dataclasses import dataclass

from labimus.evaluation.protocol import validate_reset_lifecycle


@dataclass
class WorkflowLifecycle:
    instruction: str
    started: int = 0
    completed: int = 0
    raw_resets: int = 0
    initialized: bool = False
    needs_reset: bool = True
    pending_start: bool = False
    waiting_step: bool = False
    instruction_set: bool = False

    def environment_reset(self):
        if self.initialized:raise ValueError('Explicit environment reset inside a workflow is forbidden')
        self.initialized=True

    def policy_reset(self,env_ids):
        if env_ids is not None:
            ids=env_ids.detach().cpu().tolist()
            if ids!=[0]:raise ValueError('Workflow reset must address the single environment0')
        if not self.initialized or not self.needs_reset or self.waiting_step:
            raise ValueError('Policy reset is allowed only at an episode boundary')
        self.raw_resets+=1;self.needs_reset=False;self.pending_start=True

    def set_instruction(self,instruction):
        if instruction!=self.instruction:
            raise ValueError('Workflow requires the same global instruction; stage prompts are forbidden')
        self.instruction_set=True

    def action(self):
        if self.needs_reset or not self.initialized or not self.instruction_set or self.waiting_step:
            raise ValueError('Workflow action requires reset/global instruction and one preceding transition')
        if self.pending_start:self.started+=1;self.pending_start=False
        self.waiting_step=True

    def transition(self,terminated,truncated):
        if not self.waiting_step:raise ValueError('Environment step without a workflow action')
        if tuple(terminated.shape)!=(1,) or tuple(truncated.shape)!=(1,):
            raise ValueError('Workflow evaluation supports a single environment')
        self.waiting_step=False
        if bool((terminated|truncated).item()):
            self.completed+=1;self.needs_reset=True

    def result(self,num_episodes):
        if self.started!=num_episodes or self.completed!=num_episodes or self.waiting_step:
            raise ValueError('Workflow did not complete the requested number of episodes')
        validate_reset_lifecycle('workflow',self.started,num_episodes)
        return dict(episodes_started=self.started,episodes_completed=self.completed,
            effective_episode_resets=self.started,raw_policy_resets=self.raw_resets,
            unused_terminal_resets=self.raw_resets-self.started,mid_episode_resets=0,
            language_mode='global_workflow',global_instruction=self.instruction,
            policy_switches=0,oracle_stage_instructions=False)


class _Environment:
    def __init__(self,env,lifecycle):self.env=env;self.lifecycle=lifecycle
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,*args,**kwargs):
        self.lifecycle.environment_reset();return self.env.reset(*args,**kwargs)
    def step(self,action):
        output=self.env.step(action)
        self.lifecycle.transition(output[2],output[3])
        return output


class _Policy:
    def __init__(self,policy,lifecycle,context):self.policy=policy;self.lifecycle=lifecycle;self.context=context
    def reset(self,env_ids=None):
        self.lifecycle.policy_reset(env_ids);self.policy.reset(env_ids=env_ids)
    def set_task_description(self,instruction):
        self.lifecycle.set_instruction(instruction)
        return self.policy.set_task_description(instruction)
    def get_action(self,env,observation):
        self.lifecycle.action()
        if self.context is not None:
            self.context.update(workflow_episode_index=self.lifecycle.started-1,
                workflow_global_instruction=self.lifecycle.instruction,
                workflow_policy_resets=self.lifecycle.raw_resets)
        return self.policy.get_action(env,observation)


def run_workflow(env,policy,num_episodes,instruction,*,rollout=None,context=None,language_mode="global_workflow"):
    """Return native metrics and lifecycle evidence; always close owned policy.

    No observations, actions, task predicates or reset timing are changed. The
    original runner's unused final reset is reported separately.
    """
    try:
        if type(num_episodes) is not int or num_episodes<1:raise ValueError('Positive episode count required')
        if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Global instruction required')
        if env.unwrapped.num_envs!=1:raise ValueError('Workflow currently requires num_envs=1')
        if language_mode not in ('va','global_workflow'):raise ValueError('Unsupported workflow language mode')
        lifecycle=WorkflowLifecycle(instruction)
        if rollout is None:
            from isaaclab_arena.evaluation.policy_runner import rollout_policy
            rollout=rollout_policy
        metrics=rollout(_Environment(env,lifecycle),_Policy(policy,lifecycle,context),
                        num_steps=None,num_episodes=num_episodes)
        report=lifecycle.result(num_episodes)
        report['language_mode']=language_mode
        return metrics,report
    finally:
        close=getattr(policy,'close',None)
        if close is not None:close()
