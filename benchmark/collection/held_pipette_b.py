"""Opt-in 106/H3/B collection initialization. Legacy collection never calls this module."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from benchmark.configs.tianyi2_revo3_robot import (
 LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, LEFT_HAND_TELECORE_KEYS,
 RIGHT_HAND_TELECORE_KEYS, offset_revo3_hand_commands,
)

GROUPS={'left_arm':7,'right_arm':7,'left_hand':21,'right_hand':21}
GUN='Pipette_gun_blue_13'

def validate_scope(task,robot,subtask):
 if str(task) not in ('106','pipette_liquid_transfer_task') or robot!='tianyi2_revo3' or str(subtask).upper()!='B':
  raise ValueError('held-pipette mode requires task 106, robot tianyi2_revo3, subtask B')

def guard_output(reference,output):
 if Path(reference).resolve()==Path(output).resolve():raise ValueError('Reference is immutable; output must be separate')

def _reorder(command,to_physical):
 out=copy.deepcopy(command)
 for side,names,keys in [('left',LEFT_HAND_JOINTS,LEFT_HAND_TELECORE_KEYS),('right',RIGHT_HAND_JOINTS,RIGHT_HAND_TELECORE_KEYS)]:
  source,dest=(keys,names) if to_physical else (names,keys)
  values=command[side+'_hand']
  if len(values)!=21 or not all(math.isfinite(v) for v in values):raise ValueError('Expected finite 21-joint H3 hand')
  out[side+'_hand']=[float(values[source.index(n)]) for n in dest]
 return out

def telecore_to_physical(command):return _reorder(command,True)
def physical_to_telecore(command):return _reorder(command,False)
def apply_offsets(command):return offset_revo3_hand_commands(copy.deepcopy(command),list(LEFT_HAND_TELECORE_KEYS),list(RIGHT_HAND_TELECORE_KEYS))
def live_physical(command,locked):
 # Keep the established collection action-slot order. The legacy function
 # name is retained for installed callers; returned commands are TeleCore-order.
 out=apply_offsets(command)
 for key,value in locked.items():out[key]=list(value)
 return out

def rotate(q,v):
 q=np.asarray(q,dtype=float);q=q/np.linalg.norm(q);v=np.asarray(v,dtype=float)
 t=2*np.cross(q[:3],v);return v+q[3]*t+np.cross(q[:3],t)
def multiply(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
 q=np.r_[a[3]*b[:3]+b[3]*a[:3]+np.cross(a[:3],b[:3]),a[3]*b[3]-np.dot(a[:3],b[:3])]
 return (q/np.linalg.norm(q)).tolist()
def gun_world(hand_position,hand_quat,reference):
 return (np.asarray(hand_position)+rotate(hand_quat,reference['relative_position'])).tolist(),multiply(hand_quat,reference['relative_quat_xyzw'])

def point_in_bottle(point,lo,hi):
 point,lo,hi=[np.asarray(x,dtype=np.float32) for x in (point,lo,hi)]
 tol=np.asarray((-.0124,-.0124,0.,-.0124,-.0124,.03),dtype=np.float32)
 return all(lo[i]-tol[i]<=point[i]<=hi[i]+tol[i+3] for i in range(3))

class BEvent:
 def __init__(self):self.reset()
 def reset(self):self.minimum=math.inf
 def update(self,inside,q):
  if not inside or not math.isfinite(q):self.reset();return False
  q=np.float32(q)
  if q<=np.float32(-.003):self.minimum=min(self.minimum,q)
  success=math.isfinite(self.minimum) and np.float32(q-self.minimum)>=np.float32(.0001)
  if success:self.reset()
  return bool(success)

def load_reference(path):
 raw=Path(path).read_bytes();d=json.loads(raw)
 if d.get('schema')!='labimus_106_b_held_start_v1':raise ValueError('Unexpected reference schema')
 validate_scope(d['task'],d['robot_type'],'B')
 for k,n in GROUPS.items():
  v=d['robot'][k]
  if len(v)!=n or not all(math.isfinite(x) for x in v):raise ValueError('Invalid robot '+k)
 if d['hand_joint_names']!={'left':list(LEFT_HAND_JOINTS),'right':list(RIGHT_HAND_JOINTS)}:raise ValueError('H3 joint mapping differs from frozen contract')
 for key,n in [('relative_position',3),('relative_quat_xyzw',4)]:
  if len(d[key])!=n or not all(math.isfinite(x) for x in d[key]):raise ValueError('Invalid '+key)
 if not math.isclose(sum(x*x for x in d['relative_quat_xyzw']),1,abs_tol=1e-5):raise ValueError('Invalid relative quaternion')
 return d,hashlib.sha256(raw).hexdigest()

class HeldPipetteB:
 """Simulator-backed initializer/scorer. No TeleController or source-side writes."""
 def __init__(self,reference_path,output_path,env,adapter,runtime_behavior):
  guard_output(reference_path,output_path)
  self.reference,self.reference_sha=load_reference(reference_path)
  self.output=Path(output_path);self.env=env;self.adapter=adapter;self.behavior=runtime_behavior
  self.event=BEvent();self.success=False;self.reset_index=0;self.step_index=0;self._bottle_bounds=None
  if not hasattr(runtime_behavior,'clock') or not getattr(runtime_behavior,'_reverse',False):raise ValueError('106-B aspiration liquid behavior required')
  self.output.parent.mkdir(parents=True,exist_ok=True)
  self.events=self.output.with_suffix('.events.jsonl')
  self.reference_path=str(Path(reference_path).resolve())
 def metadata(self):
  return {'atomic_task':'106-B','held_start_reference_sha256':self.reference_sha,'master_hand_order':'TeleCore keys, calibrated targets; replay reorders only','puppet_hand_order':'H3 config physical joint order','held_start_schema':'labimus_106_b_held_start_v1'}
 def command(self):return {k:list(self.reference['robot'][k]) for k in GROUPS}
 def _hand_pose(self):
  import warp as wp
  ids,_=self.adapter.robot.find_bodies('right_base_link')
  if len(ids)!=1:raise ValueError('Exactly one right_base_link required')
  r=self.adapter.robot.data
  return wp.to_torch(r.body_pos_w)[0,ids[0]].tolist(),wp.to_torch(r.body_quat_w)[0,ids[0]].tolist()
 def _observe(self):
  import warp as wp
  from pxr import UsdGeom, Usd
  g=self.env.scene[GUN];ids,_=g.find_bodies('E_body_3');jids,_=g.find_joints('PrismaticJoint_manual_single_channel_adjustable_pipette_down02')
  if len(ids)!=1 or len(jids)!=1:raise ValueError('Ambiguous pipette body/button')
  p=wp.to_torch(g.data.body_pos_w)[0,ids[0]].tolist();q=wp.to_torch(g.data.body_quat_w)[0,ids[0]].tolist()
  tip=(np.asarray(p)+rotate(q,[0,0,-.14039099216461182])).tolist()
  if self._bottle_bounds is None:
   path=self.env.scene.env_prim_paths[0]+'/generated_scene/grabable_items/Bottle_brown_body_7'
   prim=self.env.scene.stage.GetPrimAtPath(path)
   if not prim.IsValid():raise ValueError('Bottle missing')
   cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"],useExtentsHint=True)
   box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
   self._bottle_bounds=(np.asarray(box.GetMin(),dtype=np.float32).tolist(),np.asarray(box.GetMax(),dtype=np.float32).tolist())
  lo,hi=self._bottle_bounds
  return {'tip':tip,'bottle_min':lo,'bottle_max':hi,'in_bottle':point_in_bottle(tip,lo,hi),'plunger':float(wp.to_torch(g.data.joint_pos)[0,jids[0]])}
 def update(self,*,active=False,settling=False):
  o=self._observe()
  if settling:
   self.behavior.reset();self.event.reset();passed=False
  else:
   if o['in_bottle'] or self.behavior.clock.started:self.behavior.update()
   else:self.behavior.clock.pressed_position=None
   passed=self.event.update(o['in_bottle'],o['plunger']) if active else False
   if not active:self.event.reset()
  self.success=self.success or passed
  self.step_index+=1
  record={**o,'step_index':self.step_index,'reset_index':self.reset_index,'phase':'settling' if settling else 'recording' if active else 'idle','B_event':passed,'B_success':self.success}
  with self.events.open('a') as f:f.write(json.dumps(record)+'\n')
  return record
 def restore_and_settle(self):
  import torch
  from benchmark.workflow.subtasks import apply_runtime_state,capture_runtime_state,save_subtask_state,load_subtask_state
  env=self.env;a=self.adapter;root=env.scene.env_prim_paths[0]
  children=env.scene.stage.GetPrimAtPath(root+'/generated_scene/grabable_items').GetChildren()
  guns=[p.GetName() for p in children if 'pipette_gun' in p.GetName().lower()]
  if guns!=[GUN]:raise ValueError('Expected unique existing gun: '+repr(guns))
  before=capture_runtime_state(a,root)
  command=self.command();a.set_collection_posture_targets(self.reference['robot']);a.snap_to_command(command)
  env.sim.forward();env.scene.update(0.0)
  hp,hq=self._hand_pose();gun=copy.deepcopy(self.reference['gun']);gun['world_position'],gun['world_quat_xyzw']=gun_world(hp,hq,self.reference)
  gun['prim_path']=root+'/generated_scene/grabable_items/'+GUN
  apply_runtime_state({'objects':{GUN:gun}},root,env=env)
  after=capture_runtime_state(a,root)
  for k,v in before['objects'].items():
   if k!=GUN and after['objects'][k]!=v:raise RuntimeError('Initializer changed non-gun object '+k)
  self.reset_index+=1;self.step_index=0;self.success=False;self.event.reset();self._bottle_bounds=None;self.behavior.reset()
  # This replay environment consumes physical H3 joint order, as logged by its action manager.
  action=a.build_action_tensor(command)
  steps=math.ceil(.5/(env.cfg.sim.dt*env.cfg.decimation))
  with torch.inference_mode():
   for _ in range(steps):
    a.apply_static_posture_targets();env.step(action);self.update(settling=True)
   env.sim.render();env.scene['camera_head'].update(0.0,force_recompute=True) # Evaluation camera is RGB-only; sensor update above refreshes it.
  self.behavior.reset();self.event.reset()
  actual=capture_runtime_state(a,root)
  data=load_subtask_state(self.output)
  data['states']['B'].update(start=actual,end=None,completed=False)
  data['held_start_contract']=self.metadata()
  save_subtask_state(self.output,data)
  audit={'reference_sha256':self.reference_sha,'reset_index':self.reset_index,'gun_instances':guns,'gun_target':gun,'before':before,'immediate_after':after,'ready_state':actual}
  self.output.with_name('reset_%03d.json'%self.reset_index).write_text(json.dumps(audit,indent=2))
  return command,action
