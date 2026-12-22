"""One continuous candidate108 episode for a live model or replay policy.

Caller owns env creation/closing and recording. No per-stage reset or instruction
switch. Exceptions are invalid infrastructure episodes, not ordinary task failures.
"""
import math
from dataclasses import asdict
from benchmark.evaluation.continuous_108 import ABCTracker


def run_episode(env,policy,observe,*,dt,duration=60.,settle=1.,on_sample=None):
    if not all(math.isfinite(x) for x in (dt,duration,settle)) or dt<=0 or duration<=settle or settle<0:
        raise ValueError('invalid episode timing')
    if dt>.1:raise ValueError('control step exceeds candidate maximum sample gap')
    tracker=ABCTracker();steps=0
    def record(t,score):
        x=observe(t)
        if score and tracker.status=='running':tracker.update(x)
        if on_sample:on_sample({'observation':asdict(x),'scoring':tracker.report()})
    try:
        policy.reset();obs,_=env.reset()
        record(0.,False) # baseline observed once after reset, before first action
        while steps<math.ceil(duration/dt) and tracker.status=='running':
            obs,_,terminated,truncated,_=env.step(policy.get_action(env,obs));steps+=1
            if bool(terminated.any() if hasattr(terminated,'any') else terminated) or bool(truncated.any() if hasattr(truncated,'any') else truncated):
                tracker._invalid('unexpected_environment_termination');break
            record(steps*dt,steps*dt>=settle)
        result=tracker.finish('time_limit')
    except Exception as exc:
        result=tracker._invalid(type(exc).__name__+': '+str(exc))
    result.update(control_steps=steps,elapsed_s=steps*dt,reset_count=1,
                  scoring_settle_s=settle,time_limit_s=duration)
    return result
