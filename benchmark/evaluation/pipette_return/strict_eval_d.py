import json
from pathlib import Path
from .pipette_d_strict import StablePlacement
class StrictD:
 def _observe(self):
  import warp as wp
  import torch
  from scipy.spatial.transform import Rotation
  from isaaclab.managers import SceneEntityCfg
  g=self.env.scene[GUN].data;b=self.env.scene['Pipette_base_9'].data
  gp=wp.to_torch(g.root_pos_w)[0].cpu().numpy();gq=wp.to_torch(g.root_quat_w)[0].cpu().numpy()
  bp=wp.to_torch(b.root_pos_w)[0].cpu().numpy();bq=wp.to_torch(b.root_quat_w)[0].cpu().numpy()
  inv=Rotation.from_quat(bq).inv();pos=inv.apply(gp-bp);rot=inv*Rotation.from_quat(gq)
  lo,hi=self.object_aabb(self.env,SceneEntityCfg(GUN),self.binding['object_prim_path'])
  body=wp.to_torch(self.adapter.robot.data.body_pos_w);clear=[]
  for side in ['left','right']:
   ids,_=self.adapter.robot.find_bodies(f'{side}_(.*_(tip|touch)_[Ll]ink|base_link)')
   if not ids:raise RuntimeError('Missing hand detector links: '+side)
   pts=body[:,ids,:];delta=torch.maximum(lo[:,None,:]-pts,pts-hi[:,None,:]).clamp_min(0)
   clear.append(float(torch.linalg.vector_norm(delta,dim=-1).min().item()))
  return dict(position_in_stand=pos.tolist(),quat_in_stand=rot.as_quat().tolist(),axis_in_stand=rot.apply([0,0,1]).tolist(),hand_clearance_m=clear,object_min=lo.cpu().tolist(),object_max=hi.cpu().tolist())

 def __init__(self):
  self.contract=json.loads(Path(__file__).with_name('106_d_placement_contract.json').read_text());assert self.contract['release_clearance']==.01
  self.event=StablePlacement(self.contract,self.contract['hold_seconds']);self.last=None;self.counter=-1
 def __call__(self,env):
  import torch
  from benchmark.adapters.tianyi2 import Tianyi2EnvAdapter
  from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG
  from benchmark.collection.pipette_d_geometry import _object_aabb
  global GUN
  GUN='Pipette_gun_blue_13'
  self.env=env;self.adapter=Tianyi2EnvAdapter(env,robot_config=TIANYI2_REVO3_ROBOT_CONFIG,camera_sensor_names=['camera_head']);self.object_aabb=_object_aabb
  self.binding={'object_prim_path':env.scene.env_prim_paths[0]+'/generated_scene/grabable_items/'+GUN}
  step=int(env.episode_length_buf[0].item())
  if self.last is None or step<self.last:self.event.reset();self.counter=-1
  if step!=self.last:
   self.counter+=1;self.row=self.event.update(self._observe(),self.counter,env.cfg.sim.dt*env.cfg.decimation);self.last=step
   import os
   path=os.environ.get('LABIMUS_D_TRACE')
   if path:
    with open(path,'a') as f:f.write(json.dumps(dict(step=step,**self.row))+'\n')
  return torch.tensor([self.row['success']],device=env.device,dtype=torch.bool)
def build_predicates_d(protocol,bindings):
 assert [s.name for s in protocol.steps]==['place_pipette_back']
 return {'place_pipette_back':StrictD()}
