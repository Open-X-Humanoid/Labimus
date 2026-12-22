"""Candidate C geometry: vertical projection onto the actual static heater mesh.

This is geometric proximity, not contact-force evidence. No right-hand condition.
"""
import numpy as np


def placement_evidence(lo, hi, triangles, tolerance=.010):
    lo,hi=np.asarray(lo,float),np.asarray(hi,float)
    tri=np.asarray(triangles,float)
    result=dict(accepted=False,inside_footprint=False,support_z=None,bottom_gap=None,
                bottom_center=((lo+hi)/2).tolist(),height_tolerance=tolerance)
    result['bottom_center'][2]=float(lo[2])
    if not np.isfinite(np.r_[lo,hi]).all() or np.any(hi<lo):return result
    if tri.size==0:return result
    a,b,c=tri[:,0],tri[:,1],tri[:,2];xy=(lo[:2]+hi[:2])/2
    v0=b[:,:2]-a[:,:2];v1=c[:,:2]-a[:,:2];v2=xy-a[:,:2]
    det=v0[:,0]*v1[:,1]-v0[:,1]*v1[:,0]
    valid=np.abs(det)>1e-12
    den=np.where(valid,det,1.)
    u=(v2[:,0]*v1[:,1]-v2[:,1]*v1[:,0])/den
    v=(v0[:,0]*v2[:,1]-v0[:,1]*v2[:,0])/den
    mask=valid & (u>=-1e-8) & (v>=-1e-8) & (u+v<=1+1e-8)
    z=a[:,2]+u*(b[:,2]-a[:,2])+v*(c[:,2]-a[:,2])
    # Highest surface at this XY: do not accept an underside as a support.
    z=z[mask & np.isfinite(z)]
    if not len(z):return result
    support=float(z.max());gap=float(lo[2]-support)
    result.update(inside_footprint=True,support_z=support,bottom_gap=gap,
                  accepted=abs(gap)<=tolerance+1e-9)
    return result


def world_triangles(stage, prim_path):
    from pxr import Usd,UsdGeom
    prim=stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():raise ValueError('Missing heater support prim '+prim_path)
    result=[];cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Mesh):continue
        mesh=UsdGeom.Mesh(child);points=mesh.GetPointsAttr().Get()
        if points is None:continue
        tf=cache.GetLocalToWorldTransform(child)
        pts=np.array([tuple(tf.Transform(p)) for p in points])
        counts=mesh.GetFaceVertexCountsAttr().Get();indices=mesh.GetFaceVertexIndicesAttr().Get();offset=0
        for count in counts:
            ids=indices[offset:offset+count];offset+=count
            for i in range(1,count-1):result.append(pts[[ids[0],ids[i],ids[i+1]]])
    if not result:raise ValueError('No support mesh triangles')
    return np.asarray(result)
