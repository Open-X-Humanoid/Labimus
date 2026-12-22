"""Candidate 108 ABC scorer; explicit evidence, no simulator or legacy side effects.

Positions in metres, quaternions xyzw, timestamps simulation seconds.
Grip input is hand proximity evidence; the tracker additionally requires lift and relative-pose stability.
This module does not certify a sensor adapter or its target geometry.
"""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Observation:
    t: float
    position: tuple
    quaternion: tuple
    lift: float
    left_grip: bool
    right_grip: bool
    left_clearance: float
    right_clearance: float
    left_relative: tuple
    right_relative: tuple
    left_relative_quat: tuple
    right_relative_quat: tuple
    in_target: bool
    airborne: bool


@dataclass(frozen=True)
class Thresholds:
    lift: float = .02
    grip_seconds: float = .5
    clearance: float = .02
    place_seconds: float = .5
    place_motion: float = .002
    place_rotation_deg: float = 5.
    relative_motion: float = .02
    relative_rotation_deg: float = 15.
    max_sample_gap: float = .1


def stable(rows, position, quaternion, distance, angle):
    p=np.asarray([getattr(x,position) for x in rows],dtype=float)
    q=np.asarray([getattr(x,quaternion) for x in rows],dtype=float)
    q=q/np.linalg.norm(q,axis=1,keepdims=True)
    # Pairwise angle, invariant to quaternion sign. Bounded <=61 sample windows.
    dots=np.clip(np.abs(q @ q.T),0,1)
    return bool(np.linalg.norm(np.ptp(p,axis=0))<=distance+1e-10 and
                np.degrees(2*np.arccos(dots)).max()<=angle+1e-8)


class ABCTracker:
    version='108_continuous_abc_candidate_v5'

    def __init__(self, thresholds=None):
        self.cfg=thresholds or Thresholds()
        if any(not np.isfinite(v) or v<=0 for v in asdict(self.cfg).values()):
            raise ValueError('thresholds must be finite positive values')
        self.times=[None]*3;self.window=[];self.last=None
        self.status='running';self.reason=None

    def update(self, x):
        if self.status!='running':raise RuntimeError('episode is terminal; create a new tracker')
        values=[x.t,x.lift,x.left_clearance,x.right_clearance]
        for key in ('position','quaternion','left_relative','right_relative',
                    'left_relative_quat','right_relative_quat'):
            a=np.asarray(getattr(x,key))
            if a.shape!=((4,) if 'quat' in key else (3,)):
                return self._invalid('malformed_pose')
            values.extend(a)
            if 'quat' in key and np.linalg.norm(a)<1e-9:return self._invalid('zero_quaternion')
        if not np.isfinite(values).all():return self._invalid('nonfinite_observation')
        if self.last is not None:
            if x.t<=self.last:return self._invalid('nonmonotonic_time')
            if x.t-self.last>self.cfg.max_sample_gap:self.window=[]
        self.last=x.t
        idx=next((i for i,t in enumerate(self.times) if t is None),3)
        if idx==3:return self.report()
        c=self.cfg
        if idx==0:
            ok=x.left_grip and x.lift>=c.lift and x.airborne
            pos,quat='left_relative','left_relative_quat'
        elif idx==1:
            ok=x.right_grip and x.left_clearance>c.clearance and x.airborne
            pos,quat='right_relative','right_relative_quat'
        else:
            ok=x.in_target and x.left_clearance>c.clearance
            pos,quat='position','quaternion'
        if not ok:self.window=[];return self.report()
        self.window.append(x)
        dwell=c.place_seconds if idx==2 else c.grip_seconds
        while len(self.window)>1 and x.t-self.window[1].t>=dwell-1e-9:self.window.pop(0)
        if x.t-self.window[0].t>=dwell-1e-9 and stable(
            self.window,pos,quat,c.place_motion if idx==2 else c.relative_motion,
            c.place_rotation_deg if idx==2 else c.relative_rotation_deg):
            self.times[idx]=x.t;self.window=[]
            if idx==2:self.status='success'
        return self.report()

    def _invalid(self,reason):
        self.status='invalid';self.reason=reason;self.window=[];return self.report()

    def finish(self,reason='episode_end'):
        if self.status=='running':self.status='failure';self.reason=reason
        return self.report()

    def report(self):
        done=[t is not None for t in self.times]
        failed=('ABC'[sum(done)] if self.status=='failure' else None)
        return dict(protocol=self.version,status=self.status,success=self.status=='success',
                    completed=done,completion_times_s=dict(zip('ABC',self.times)),
                    first_failed_stage=failed,reason=self.reason,thresholds=asdict(self.cfg),
                    acceptance='candidate_not_formal')


def summarize(rows, seeds=(42,43,44), expected_per_seed=50):
    """Unique episode aggregation; provisional rates keep a fixed denominator.

Invalid and pending episodes remain explicit, not disguised as ordinary failures.
Rates match the user's conservative fixed-denominator reporting convention.
"""
    if expected_per_seed<=0 or len(set(seeds))!=len(seeds):raise ValueError('invalid cohort')
    seen=set();groups={s:[] for s in seeds}
    for row in rows:
        key=(row['seed'],row['scene'])
        if key in seen:raise ValueError('duplicate seed+scene')
        if row['seed'] not in groups:raise ValueError('unexpected seed')
        r=row['result']
        if r['protocol']!=ABCTracker.version:raise ValueError('mixed protocol')
        if r['status'] not in ('success','failure','invalid','running'):raise ValueError('unknown status')
        done=r['completed']
        if len(done)!=3 or any(done[i] and not done[i-1] for i in (1,2)):
            raise ValueError('noncumulative stage outcomes')
        if (r['status']=='success')!=bool(all(done)):raise ValueError('inconsistent success')
        seen.add(key);groups[row['seed']].append(r)
    result={}
    for seed,rs in groups.items():
        if len(rs)>expected_per_seed:raise ValueError('too many episodes')
        valid=[r for r in rs if r['status']!='invalid']
        counts=[sum(bool(r['completed'][i]) for r in valid) for i in range(3)]
        result[str(seed)]={'A_AB_ABC_counts':counts,
            'A_AB_ABC_percent':[100*n/expected_per_seed for n in counts],
            'invalid':sum(r['status']=='invalid' for r in rs),
            'pending':expected_per_seed-len(rs)+sum(r['status']=='running' for r in rs),
            'failure':sum(r['status']=='failure' for r in rs),'denominator':expected_per_seed}
    rates=[v['A_AB_ABC_percent'][2] for v in result.values()]
    return {'protocol':ABCTracker.version,'seeds':result,
            'ABC_mean_percent':float(np.mean(rates)),
            'ABC_sample_std_pp':float(np.std(rates,ddof=1)) if len(rates)>1 else None,
            'provisional':any(v['invalid'] or v['pending'] for v in result.values()),
            'acceptance':'candidate_not_formal'}
