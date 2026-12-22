"""Opt-in candidate adapter; old formal batches retain Native108/v5."""
import json
import os
from dataclasses import replace
from benchmark.evaluation.continuous_108_native import Native108
from benchmark.evaluation.support_surface_108 import world_triangles,placement_evidence


class Native108Support(Native108):
    def __init__(self,env):
        super().__init__(env)
        from benchmark.evaluation.eval_tasks import EVAL_TASKS
        from benchmark.evaluation.terminations import _resolve_env_prim_path
        binding=EVAL_TASKS['108-pass_flask_with_both_hands'].sop_success.bindings['place_flask']
        self.binding=binding
        self.support_triangles=world_triangles(env.scene.stage,_resolve_env_prim_path(binding['container_prim_path'],0))

    def sample(self,t):
        from benchmark.evaluation.terminations import _object_aabb
        from isaaclab.managers import SceneEntityCfg
        x=super().sample(t)
        lo,hi=_object_aabb(self.env,SceneEntityCfg(self.name),self.binding['object_prim_path'])
        lo,hi=self.arr(lo)[0],self.arr(hi)[0]
        evidence=placement_evidence(lo,hi,self.support_triangles)
        path=os.environ.get('LABIMUS_108_SUPPORT_AUDIT')
        if path:
            with open(path,'a') as f:f.write(json.dumps(dict(t=t,object_lo=lo.tolist(),object_hi=hi.tolist(),**evidence))+'\n')
        return replace(x,in_target=evidence['accepted'])
