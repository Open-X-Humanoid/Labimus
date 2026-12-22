"""Measured pipette/stand cross-section checks; no timing threshold is chosen here."""
import numpy as np

def geometry_metrics(observation, contract):
    p=np.asarray(observation['position_in_stand'],dtype=float)
    axis=np.asarray(observation['axis_in_stand'],dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(axis).all() or axis[2]<=0:
        return dict(support_sections_valid=False,lower_penetration_m=float('inf'),upper_penetration_m=float('inf'),mouth_overrun_m=float('inf'))
    axis=axis/np.linalg.norm(axis)
    profile=np.asarray(contract['radial_profile_z_radius'])
    result={};crossings={}
    for name in ('lower','upper'):
        distance=(contract[name+'_plane_z']-p[2])/axis[2]
        center=p+distance*axis
        asset_z=distance+contract['gun_actor_origin_asset_z']
        radius=float(np.interp(asset_z,profile[:,0],profile[:,1]))/axis[2]
        crossings[name]=(center,asset_z,radius)
        result[name+'_center_xy']=center[:2].tolist()
        result[name+'_gun_section_asset_z']=float(asset_z)
        result[name+'_projected_radius_m']=radius
    lower,zlo,rlo=crossings['lower'];upper,zup,rup=crossings['upper']
    lo_delta=lower[:2]-contract['lower_center'];up_delta=upper[:2]-contract['upper_center']
    result['lower_penetration_m']=float(np.linalg.norm(lo_delta)+rlo-contract['lower_radius_inscribed'])
    # Behind the U's centre, its rear semicircle constrains both X and Y.
    # In the open channel, the two side walls constrain Y; the mouth is bounded separately.
    upper_distance=float(np.linalg.norm(up_delta)) if up_delta[0]<0 else abs(float(up_delta[1]))
    result['upper_penetration_m']=upper_distance+rup-contract['upper_half_width']
    result['mouth_overrun_m']=float(upper[0]-contract['upper_mouth_x'])
    result['support_sections_valid']=bool(
        contract['gun_tip_asset_z']<zlo<contract['gun_tip_upper_asset_z']
        and contract['gun_collar_lower_asset_z']<zup<contract['gun_collar_upper_asset_z']
    )
    result['tilt_deg']=float(np.degrees(np.arccos(np.clip(axis[2],-1,1))))
    return result

class StablePlacement:
    """Continuous measured seating, release and pose stability; no success latch."""
    def __init__(self,contract,hold_seconds):
        if hold_seconds<=0:raise ValueError('Hold duration must be positive')
        self.contract=contract;self.hold_seconds=float(hold_seconds);self.reset()
    def reset(self):
        from collections import deque
        self.history=deque();self.last_step=None
    def update(self,observation,step,dt):
        if dt<=0:raise ValueError('dt must be positive')
        g=geometry_metrics(observation,self.contract)
        margin=self.contract['geometry_contact_tolerance_m']
        geometry=bool(g['support_sections_valid'] and all(g[k]<=margin for k in ['lower_penetration_m','upper_penetration_m','mouth_overrun_m']))
        clear=np.asarray(observation['hand_clearance_m'],dtype=float)
        released=bool(clear.shape==(2,) and np.isfinite(clear).all() and np.min(clear)>self.contract['release_clearance'])
        q=np.asarray(observation['quat_in_stand'],dtype=float)
        finite=bool(q.shape==(4,) and np.isfinite(q).all() and np.linalg.norm(q)>0)
        continuous=self.last_step is None or step-self.last_step==1
        if not continuous:self.history.clear()
        self.last_step=step
        eligible=geometry and released and finite
        if not eligible:self.history.clear()
        else:
            q=q/np.linalg.norm(q)
            self.history.append((step,np.asarray(observation['position_in_stand'],dtype=float),q))
            window_steps=int(np.ceil(self.hold_seconds/dt-1e-9))
            while self.history and self.history[0][0]<step-window_steps:self.history.popleft()
        translation=rotation=elapsed=0.
        if self.history:
            elapsed=(step-self.history[0][0])*dt
            positions=np.asarray([x[1] for x in self.history]);quats=np.asarray([x[2] for x in self.history])
            translation=float(np.linalg.norm(np.ptp(positions,axis=0)))
            rotation=float(2*np.arccos(np.clip(np.min(np.abs(quats@quats.T)),0,1)))
        stable=bool(translation<=self.contract['stable_translation_range_m'] and rotation<=self.contract['stable_rotation_range_rad'])
        return {**g,'geometry_seated':geometry,'hands_released':released,'pose_stable':stable,'continuous_seconds':elapsed,'translation_range_m':translation,'rotation_range_rad':rotation,'success':bool(eligible and stable and elapsed+1e-9>=self.hold_seconds)}
