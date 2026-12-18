"""Export clean lit layers without performance-probe boxes or cameras.

Use Isaac's USD libraries; this is composition validation, not navigation.
"""
import argparse
import json
from pathlib import Path
from pxr import Usd,UsdGeom,UsdLux,UsdPhysics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();receipt={}
    for variant in ['high_detail','isaac_sim']:
        source=Usd.Stage.Open(str(out/f'{variant}_matched.usda'))
        target=out/f'{variant}_lit.usda'
        if target.exists():raise FileExistsError(target)
        source.GetRootLayer().Export(str(target))
        stage=Usd.Stage.Open(str(target))
        stage.RemovePrim('/World/PhysicsProbe');stage.RemovePrim('/World/BenchmarkCamera')
        stage.GetRootLayer().Save()
        prims=list(stage.Traverse())
        lights=[p for p in prims if p.HasAPI(UsdLux.LightAPI)]
        cameras=[p for p in prims if p.IsA(UsdGeom.Camera)]
        bodies=[p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        collisions=[p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
        floor=next(p for p in prims if p.IsA(UsdGeom.Mesh) and '/Floor___solid_gray_blue/' in str(p.GetPath()))
        bound=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(floor).ComputeAlignedBox()
        assert not stage.GetCompositionErrors() and len(lights)==17 and len(collisions)==10 and not cameras and not bodies
        assert abs(bound.GetMax()[2])<1e-6 and str(UsdGeom.GetStageUpAxis(stage))=='Z'
        receipt[variant]=dict(file=str(target),lights=17,light_exposure_ev=[p.GetAttribute('inputs:exposure').Get() for p in lights],
            all_lights_visible=all(str(UsdGeom.Imageable(p).ComputeVisibility())!='invisible' for p in lights),
            static_colliders=len(collisions),dynamic_bodies=len(bodies),cameras=len(cameras),
            test_probes_removed=True,floor_top_z_m=bound.GetMax()[2],up_axis='Z',meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage))
    (out/'lit_scene_readiness.json').write_text(json.dumps(dict(passed=True,scenes=receipt,
        scope='Clean scene USD composition only; no robot/sensor/navigation validation'),indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
