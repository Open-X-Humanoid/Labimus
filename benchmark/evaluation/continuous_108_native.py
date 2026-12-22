"""Single-environment candidate observation adapter for Tianyi2 108.

Kinematic evidence only, NOT contact-force truth. Explicit names fail closed.
Heater-relative reference offsets are provisional pending native geometry acceptance.
"""
from types import SimpleNamespace
import numpy as np
from benchmark.evaluation.continuous_108 import Observation, Thresholds


def quat_mul(a,b):
    av,aw=np.asarray(a[:3]),a[3];bv,bw=np.asarray(b[:3]),b[3]
    return np.r_[aw*bv+bw*av+np.cross(av,bv), aw*bw-np.dot(av,bv)]


def relative(p,q,hp,hq):
    inv=np.r_[-hq[:3],hq[3]];v=np.r_[p-hp,0.]
    return quat_mul(quat_mul(inv,v),hq)[:3],quat_mul(inv,q)


class Native108:
    def __init__(self,env):
        if env.num_envs!=1:raise ValueError('candidate108 adapter supports one env only')
        self.env=env;self.name='Round_flask100ml_magnetic_powder_liquid_12'
        self.obj=env.scene[self.name];self.robot=env.scene['robot']
        self.ids={};self.grips={}
        for side in ('left','right'):
            base,_=self.robot.find_bodies(side+'_base_link')
            tips,_=self.robot.find_bodies(side+'_(.*_(tip|touch)_[Ll]ink|base_link)')
            if len(base)!=1 or not tips:raise ValueError('hand binding mismatch')
            self.ids[side]=(base[0],tips)
        self.initial_bottom=None

    @staticmethod
    def arr(x):
        import torch,warp as wp
        if not isinstance(x,torch.Tensor):x=wp.to_torch(x)
        return x.detach().cpu().numpy()

    def sample(self,t):
        from benchmark.evaluation.terminations import _object_aabb,_container_aabb
        from isaaclab.managers import SceneEntityCfg
        e=self.env
        # Use registry prim paths, never match by a substring or fallback object.
        from benchmark.evaluation.eval_tasks import EVAL_TASKS
        binding=EVAL_TASKS['108-pass_flask_with_both_hands'].sop_success.bindings['place_flask']
        lo,hi=_object_aabb(e,SceneEntityCfg(self.name),binding['object_prim_path'])
        cm,cx=_container_aabb(e,binding['container_prim_path'])
        lo,hi=[self.arr(a)[0] for a in (lo,hi)]
        cm,cx=[self.arr(a) for a in (cm,cx)]
        if any(a.shape!=(3,) for a in (lo,hi,cm,cx)):
            raise ValueError("unexpected AABB shape")
        p=self.arr(self.obj.data.root_pos_w)[0];q=self.arr(self.obj.data.root_quat_w)[0]
        bp=self.arr(self.robot.data.body_pos_w)[0];bq=self.arr(self.robot.data.body_quat_w)[0]
        if self.initial_bottom is None:
            self.initial_bottom=float(lo[2])
        data={}
        for side,(idx,tips) in self.ids.items():
            rp,rq=relative(p,q,bp[idx],bq[idx]);gap=np.maximum(np.maximum(lo-bp[tips],bp[tips]-hi),0)
            data[side+'_relative']=tuple(map(float,rp));data[side+'_relative_quat']=tuple(map(float,rq))
            data[side+'_clearance']=float(np.linalg.norm(gap,axis=1).min())
            data[side+'_grip']=data[side+'_clearance']<=.02
        # Reference seated flask bbox offset from bare heater bbox min (legacy geometry study).
        target_min=cm+np.array([.0563,.0393,.0275])-.01
        target_max=cm+np.array([.1211,.1043,.1323])+.01
        inside=bool(np.all(lo>=target_min) and np.all(hi<=target_max))
        lift=float(lo[2]-self.initial_bottom)
        return Observation(t=float(t),position=tuple(map(float,p)),quaternion=tuple(map(float,q)),lift=lift,
                           in_target=inside,airborne=lift>=Thresholds().lift,**data)
