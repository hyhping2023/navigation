"""Read-only post-run USD contact inspection. Never imported by navigation."""
import argparse
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics


def main():
    p=argparse.ArgumentParser();p.add_argument('--case-folder',type=Path,required=True);a=p.parse_args()
    folder=a.case_folder.resolve();result=json.loads((folder/'result.json').read_text())
    config=json.loads((folder/'run_config.json').read_text());stage=Usd.Stage.Open(config['scene'])
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
    items=[]
    for name in sorted({name for pair in result['contacts'] for name in pair}):
        prim=stage.GetPrimAtPath(name);bound=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        attrs={str(attr.GetName()):str(attr.Get()) for attr in prim.GetAttributes()
            if any(t in str(attr.GetName()).lower() for t in ['collision','physics','visibility','purpose'])}
        item=dict(path=name,type=prim.GetTypeName(),static_asset_world_bounds=[list(bound.GetMin()),list(bound.GetMax())],attributes=attrs)
        if prim.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(prim);item['vertices']=len(mesh.GetPointsAttr().Get());item['faces']=len(mesh.GetFaceVertexCountsAttr().Get())
        items.append(item)
    output=dict(scope='post_run_evaluation_only_static_USD_inspection',policy_input=False,items=items)
    collider_cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],False,True)
    colliders=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/L1Air/DemoPhysics/Base')):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetAttribute('physics:collisionEnabled').Get() is not False:
            bound=collider_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            colliders.append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),
                static_asset_world_bounds=[list(bound.GetMin()),list(bound.GetMax())],
                contact_offset=prim.GetAttribute('physxCollision:contactOffset').Get(),
                rest_offset=prim.GetAttribute('physxCollision:restOffset').Get()))
    output['robot_colliders_including_hidden']=colliders
    (folder/'contact_geometry_eval_only.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))


if __name__=='__main__':main()
