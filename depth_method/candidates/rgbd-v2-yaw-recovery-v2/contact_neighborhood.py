"""Evaluation-only contact-neighbourhood triangles; never used by policy."""
import argparse
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,Gf


def triangle_box_overlap(triangle,center,half):
    tri=triangle-center;edges=np.roll(tri,-1,axis=0)-tri
    axes=[*np.eye(3),np.cross(edges[0],edges[1])]
    axes.extend(np.cross(edge,axis) for edge in edges for axis in np.eye(3))
    for axis in axes:
        if np.linalg.norm(axis)<1e-10:continue
        projected=tri@axis;radius=abs(axis)@half
        if projected.min()>radius or projected.max()<-radius:return False
    return True


def triangle_point_distance(tri,point):
    a,b,c=tri;normal=np.cross(b-a,c-a);norm=np.linalg.norm(normal)
    distances=[]
    if norm>1e-10:
        normal/=norm;projection=point-((point-a)@normal)*normal
        signs=[np.cross(y-x,projection-x)@normal for x,y in [(a,b),(b,c),(c,a)]]
        if min(signs)>=-1e-10:distances.append(abs((point-a)@normal))
    for x,y in [(a,b),(b,c),(c,a)]:
        edge=y-x;t=np.clip((point-x)@edge/max(edge@edge,1e-20),0,1)
        distances.append(np.linalg.norm(point-(x+t*edge)))
    return float(min(distances))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case-folder',type=Path,required=True)
    args=parser.parse_args();folder=args.case_folder.resolve()
    result=json.loads((folder/'result.json').read_text());config=json.loads((folder/'run_config.json').read_text())
    states=np.load(folder/'states_eval_only.npy');pose=states[-1,1:5];yaw=pose[3]
    rotation=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    stage=Usd.Stage.Open(config['scene']);cache=UsdGeom.XformCache();items=[]
    # Saved navigation heading is the robot forward axis, not the static USD
    # orientation. Use the same forward-frame convention as native box_hits.
    shapes=[('base_cube',np.array([-.0105,0.,.15]),np.array([.288,.228,.09])),
            ('upper_cube',np.array([-.03,0.,.65]),np.array([.125,.2375,.385]))]
    spheres=[('front_support',np.array([.21,0.,.03])),('rear_support',np.array([-.23,0.,.03]))]
    for name in sorted({name for pair in result['contacts'] for name in pair}):
        prim=stage.GetPrimAtPath(name)
        if not prim.IsA(UsdGeom.Mesh):continue
        mesh=UsdGeom.Mesh(prim);matrix=cache.GetLocalToWorldTransform(prim)
        points=np.array([list(matrix.Transform(Gf.Vec3d(*map(float,p)))) for p in mesh.GetPointsAttr().Get()])
        points=(points-pose[:3])@rotation
        ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());counts=mesh.GetFaceVertexCountsAttr().Get();offset=0;triangles=[]
        for count in counts:
            face=ids[offset:offset+count];offset+=count
            triangles.extend(points[[face[0],face[j],face[j+1]]] for j in range(1,count-1))
        tri=np.asarray(triangles)
        take=(tri.min(1)[:,0]<.6)&(tri.max(1)[:,0]>-.6)&(tri.min(1)[:,1]<.6)&(tri.max(1)[:,1]>-.6)&(tri.min(1)[:,2]<1.1)&(tri.max(1)[:,2]>-.02)
        local=tri[take];tests=[]
        for label,center,half in shapes:
            for padding in (0.,.004,.01):
                hits=[i for i,t in enumerate(local) if triangle_box_overlap(t,center,half+padding)]
                tests.append(dict(shape=label,padding_m=padding,overlap_triangles=hits))
        for label,center in spheres:
            distances=[triangle_point_distance(t,center) for t in local]
            tests.append(dict(shape=label,radius_m=.03,minimum_surface_distance_m=min(distances) if distances else None,
                nearest_triangle=int(np.argmin(distances)) if distances else None))
        items.append(dict(path=name,local_triangles=local.tolist(),tests=tests))
    output=dict(scope='evaluation_only_last_saved_pose_contact_neighbourhood',policy_input=False,
        time_s=float(states[-1,0]),base_pose_xyz_yaw=pose.tolist(),
        limitations='Last saved pose can precede contact by one physics step. Static box/sphere dimensions from prior USD inspection; no claim of exact contact manifold.',items=items)
    (folder/'contact_neighborhood_eval_only.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(case=folder.name,items=[dict(path=i['path'],triangles=len(i['local_triangles']),tests=i['tests']) for i in items])))


if __name__=='__main__':main()
