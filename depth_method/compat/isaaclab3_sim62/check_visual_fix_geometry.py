"""Check the corrected static scene and all 20 spawn clearances in Sim 6.2."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    from isaaclab.app import add_launcher_args,launch_simulation
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    add_launcher_args(p);a=p.parse_args();a.headless=True;a.enable_cameras=False
    out=a.output.resolve();root=Path('/workspace/navigation')
    import numpy as np
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    cfg=sim_utils.SimulationCfg(dt=1/120,device='cpu',physics=PhysxCfg(),use_fabric=False)
    with launch_simulation(cfg,a):
        from pxr import Gf,Usd,UsdGeom,UsdPhysics
        import omni.physx
        import carb
        sim=sim_utils.SimulationContext(cfg);sim.stage.GetRootLayer().subLayerPaths.append(str(out/'scene_input.usda'))
        sim.stage.SetEditTarget(sim.stage.GetSessionLayer())
        for prim in sim.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene) and str(prim.GetPath())!='/physicsScene':prim.SetActive(False)
        sim.reset()
        # Initialize native broadphase at the authored rest pose, with zero wheel targets.
        sim.step(render=False)
        query=omni.physx.get_physx_scene_query_interface()
        registration=json.loads((root/'classroom_scene/current_evaluation.json').read_text())
        suite=json.loads((root/registration['cases']).read_text())
        profile=root/'depth_method/candidates/rgbd-v4-target-centered-v17/source/depth_method/config/femto_depth_v4_target_centered_v17.json'
        # Inherited profile includes robot geometry from the frozen parent config.
        import sys
        policy_root=profile.parents[1];sys.path[:0]=[str(policy_root),str(policy_root.parent/'our_method')]
        from femto_dev.stage2_nav3d import load_nav3d
        config=load_nav3d(profile)
        floor=UsdGeom.BBoxCache(0,['default','render','proxy']).ComputeWorldBound(sim.stage.GetPrimAtPath('/World/Room/Floor')).ComputeAlignedRange()
        flo,fhi=np.array(floor.GetMin()),np.array(floor.GetMax());rows=[]
        for case in suite['cases']:
            xy=case['start_xy'];hits=set();queries=0
            def hit(h):
                path=str(h.collision)
                if path.startswith('/World/Workstations/') or (path.startswith('/World/Room/') and path!='/World/Room/Floor'):hits.add(path)
                return True
            for angle in np.linspace(0,2*math.pi,181):
                cs,sn=math.cos(angle),math.sin(angle)
                for i,box in enumerate(config['robot']['collision_boxes_base']):
                    center=np.array(box['center'],float);half=np.array(box['size'],float)/2
                    if i==0:
                        top=center[2]+half[2];center[2]=(top+.02)/2;half[2]=(top-.02)/2
                    x=xy[0]+center[0]*cs-center[1]*sn;y=xy[1]+center[0]*sn+center[1]*cs
                    query.overlap_box(carb.Float3(float(half[0]+.065),float(half[1]+.065),float(half[2])),
                        carb.Float3(float(x),float(y),float(center[2])),carb.Float4(0,0,math.sin(angle/2),math.cos(angle/2)),hit,False);queries+=1
            for dx in np.arange(-.475,.5,.05):
                for dy in np.arange(-.475,.5,.05):
                    if max(abs(dx)-.025,0)**2+max(abs(dy)-.025,0)**2>.5**2:continue
                    query.overlap_box(carb.Float3(.025,.025,(1.15-.02)/2),
                        carb.Float3(float(xy[0]+dx),float(xy[1]+dy),(1.15+.02)/2),carb.Float4(0,0,0,1),hit,False);queries+=1
            support=bool((np.array(xy)-.5>=flo[:2]).all() and (np.array(xy)+.5<=fhi[:2]).all() and abs(fhi[2])<.001)
            rows.append(dict(id=case['id'],passed=not hits and support,rotation_headings=181,
                environment_overlap_hits=sorted(hits),support_verified=support,native_overlap_queries=queries))
        previous=Usd.Stage.Open(str(root/'classroom_scene/evaluations/kitchen20_sim62_20261115_v1/scene_input.usda'))
        bounds=[]
        for name in ['TableA','TableB','MiniFridge','CuttingBoard','Sink','SinkFrame']:
            values=[]
            for stage in [previous,sim.stage]:
                box=UsdGeom.BBoxCache(0,['default','render','proxy']).ComputeWorldBound(stage.GetPrimAtPath('/World/Workstations/'+name)).ComputeAlignedRange()
                values.append([list(box.GetMin()),list(box.GetMax())])
            bounds.append(dict(object=name,old=values[0],new=values[1],max_bound_change_m=float(np.abs(np.array(values[0])-values[1]).max())))
        faucet='/World/Workstations/Sink/Asset/Sink054_spout/Sink054_spout'
        def faucet_center(stage):
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(faucet));m=UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
            return np.array([list(m.Transform(Gf.Vec3d(*map(float,p)))) for p in mesh.GetPointsAttr().Get()]).mean(axis=0)
        old_faucet,new_faucet=faucet_center(previous),faucet_center(sim.stage)
        exact_transform_change=(out/'before/classroom_scene/maps/scanned_kitchen_v1/previous_workstations_static.usda').read_text().replace('float xformOp:rotateZ = 90\n            double3 xformOp:translate = (2.3, 2.7,','float xformOp:rotateZ = 270\n            double3 xformOp:translate = (2.3, 2.7,')==(root/'classroom_scene/maps/scanned_kitchen_v1/previous_workstations_static.usda').read_text()
        result=dict(passed=all(r['passed'] for r in rows) and all(r['max_bound_change_m']<1e-6 for r in bounds)
            and old_faucet[0]<2.3<new_faucet[0] and exact_transform_change,
            scope='Actual Sim 6.2 static geometry queries; not navigation or RGB-D localization acceptance',
            case_count=20,cases=rows,bounds=bounds,old_faucet_mesh_centroid=old_faucet.tolist(),
            new_faucet_mesh_centroid=new_faucet.tolist(),approach_direction_world=[-1,0,0],
            faucet_now_on_far_side_of_basin=True,only_original_layer_change_is_sink_yaw_90_to_270=exact_transform_change,
            original_navigation_scene_sha256=hashlib.sha256((root/registration['scene_usd']).read_bytes()).hexdigest(),
            original_cases_sha256=hashlib.sha256((root/registration['cases']).read_bytes()).hexdigest(),
            suite_revision=suite['revision'],physics_steps=1,nonzero_wheel_commands=0,navigation_runs=0,model_calls=0)
        (out/'geometry_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(passed=result['passed'],native_cases=20,queries=sum(r['native_overlap_queries'] for r in rows),
            bounds_max_change_m=max(r['max_bound_change_m'] for r in bounds))))
        if not result['passed']:raise RuntimeError('Corrected scene geometry validation failed')


if __name__=='__main__':main()
