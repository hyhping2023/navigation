"""Render-only Isaac Lab 3 service; all navigation physics stays in Sim 6.2 PhysX."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    from isaaclab.app import add_launcher_args,launch_simulation
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--camera-template',type=Path,required=True)
    p.add_argument('--backend',choices=['newton_warp','ovrtx','isaacsim_rtx'],required=True)
    p.add_argument('--audit-body-poses',action='store_true')
    p.add_argument('--once',action='store_true');add_launcher_args(p);a=p.parse_args()
    a.headless=True;a.enable_cameras=a.backend=='isaacsim_rtx'
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'renderer_service_source.py').write_bytes(Path(__file__).read_bytes())
    import numpy as np
    import torch
    import warp as wp
    from PIL import Image
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    from contextlib import ExitStack
    started=time.monotonic();stack=ExitStack()
    if a.backend=='isaacsim_rtx':
        cfg=sim_utils.SimulationCfg(dt=1/120,device=a.device,physics=PhysxCfg(),gravity=(0.,0.,0.))
        stack.enter_context(launch_simulation(cfg,a))
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    renderer=(NewtonWarpRendererCfg(enable_shadows=True) if a.backend=='newton_warp' else
        OVRTXRendererCfg(log_level='warn',log_file_path=str(out/'ovrtx.log')) if a.backend=='ovrtx' else
        IsaacRtxRendererCfg(enable_scene_partitioning=False))
    if a.backend!='isaacsim_rtx':
        cfg=sim_utils.SimulationCfg(dt=1/120,device=a.device,physics=NewtonCfg(),gravity=(0.,0.,0.))
    template=json.loads(a.camera_template.read_text())
    template=template.get('camera_metadata',template)
    def camera(label,width,height,types):
        c=template['cameras'][label]
        return CameraCfg(prim_path='{ENV_REGEX_NS}/Comparison'+label,height=height,width=width,
            update_period=0.,update_latest_camera_pose=True,data_types=types,renderer_cfg=renderer,
            spawn=sim_utils.PinholeCameraCfg(focal_length=c['focal_length'],
                horizontal_aperture=c['horizontal_aperture'],vertical_aperture=c['vertical_aperture'],
                clipping_range=(.01,1000.)))
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        environment=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Scene',spawn=sim_utils.UsdFileCfg(usd_path=str(a.scene.resolve())))
        rgb=camera('RGB',1280,720,['rgb'])
        depth=camera('Depth',512,512,['distance_to_image_plane'])
    scene_cfg=SceneCfg(num_envs=1,env_spacing=0.,lazy_sensor_update=False)
    @configclass
    class JobCfg:
        sim=cfg
        scene=scene_cfg
    if a.backend!='isaacsim_rtx':stack.enter_context(launch_simulation(JobCfg(),a))
    with stack:
        from pxr import Gf
        sim=sim_utils.SimulationContext(cfg)
        if a.backend=='isaacsim_rtx':
            from isaaclab.utils import instantiate
            sim.stage.GetRootLayer().subLayerPaths.append(str(a.scene.resolve()))
            rgb_cfg=camera('RGB',1280,720,['rgb']);rgb_cfg.prim_path='/World/ComparisonRGB'
            depth_cfg=camera('Depth',512,512,['distance_to_image_plane']);depth_cfg.prim_path='/World/ComparisonDepth'
            rgb=instantiate(rgb_cfg);depth=instantiate(depth_cfg)
        else:
            scene=InteractiveScene(scene_cfg);rgb=scene['rgb'];depth=scene['depth']
        if a.backend=='isaacsim_rtx':
            from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
            sim.stage.SetEditTarget(sim.stage.GetSessionLayer())
            for prim in sim.stage.Traverse():
                if prim.IsA(UsdPhysics.Scene) and str(prim.GetPath())!='/physicsScene':prim.SetActive(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        sim.reset()
        body_views={};body_world_scales={};pose_audit_samples={};last_pose_audit={};pose_audit_selection=None
        if a.backend=='isaacsim_rtx':
            from isaaclab.sim.views import FrameView
            bindings=[];cache=UsdGeom.XformCache()
            for body in template.get('bodies',{}):
                root=sim.stage.GetPrimAtPath(body)
                if not root:raise RuntimeError('Missing render body: '+body)
                body_world_scales[body]=torch.tensor([list(Gf.Transform(
                    cache.GetLocalToWorldTransform(root)).GetScale())],device=a.device,dtype=torch.float32)
                # Drive the body ancestor, not individual mesh leaves. The SDK
                # upper body is made of instance proxies, which the ordinary
                # PrimRange traversal omits. Keeping its hierarchy intact also
                # preserves the authored millimetre scale and reflected axes.
                body_views[body]=FrameView(body,device=a.device,stage=sim.stage)
                meshes=[p for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
                if a.audit_body_poses:
                    # Instance roots are writable hierarchy nodes; proxy leaves
                    # retain their original scale/reflection below these roots.
                    for prim in Usd.PrimRange(root):
                        if prim.IsInstance() or prim.IsA(UsdGeom.Gprim):
                            relative=(cache.GetLocalToWorldTransform(prim)*
                                      cache.GetLocalToWorldTransform(root).GetInverse())
                            pose_audit_samples[str(prim.GetPath())]=(body,relative)
                bindings.append(dict(body=body,descendant_geometry=len(meshes),
                    instance_proxy_geometry=sum(p.IsInstanceProxy() for p in meshes),
                    update_scope='rigid-body ancestor including all instance descendants'))
            write(out/'body_pose_mapping.json',dict(binding_version=3,bodies=bindings,
                descendant_propagation='explicit complete Fabric hierarchy update after ancestor writes'))
            if a.audit_body_poses:
                import usdrt
                from pxr import UsdUtils
                rt_stage=usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(sim.stage).ToLongInt())
                rt_stage.SynchronizeToFabric()
                for index,path in enumerate(pose_audit_samples):
                    rt_stage.GetPrimAtPath(path).CreateAttribute('navigation:visualAuditIndex',
                        usdrt.Sdf.ValueTypeNames.Int,custom=True).Set(index)
                pose_audit_selection=rt_stage.SelectPrims(require_attrs=[
                    (usdrt.Sdf.ValueTypeNames.Matrix4d,'omni:fabric:worldMatrix',usdrt.Usd.Access.Read),
                    (usdrt.Sdf.ValueTypeNames.Int,'navigation:visualAuditIndex',usdrt.Usd.Access.Read)],device=a.device)
        if a.backend=='isaacsim_rtx':
            import carb
            settings=carb.settings.get_settings()
            # Lab 3.0's depth-only camera disables process-global color capture.
            # This scene also has an RGB camera, so restore color rendering.
            settings.set_bool('/rtx/sdg/force/disableColorRender',False)
            for key,value in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/tonemap/op',4),
                ('/rtx/post/tonemap/filmIso',200),('/rtx/post/aa/op',0),('/rtx/rtpt/maxBounces',4),('/rtx/reflections/enabled',True),('/rtx/indirectDiffuse/enabled',True)]:settings.set(key,value)
        def pose(matrix):
            m=Gf.Matrix4d(*np.asarray(matrix).reshape(-1).tolist());q=m.ExtractRotationQuat()
            return [*m.ExtractTranslation()],[q.GetReal(),*q.GetImaginary()]
        if a.backend!='isaacsim_rtx':
            from isaaclab_newton.physics import NewtonManager
            labels=list(NewtonManager.backend.model.body_label)
            mapping={body:[str(label) for label in labels if str(label).endswith(body.removeprefix('/World'))] for body in template.get('bodies',{})}
            write(out/'body_pose_mapping.json',mapping)
            if not all(len(matches)==1 for matches in mapping.values()):raise RuntimeError('Rigid body render mapping is ambiguous')
        def capture(request):
            nonlocal last_pose_audit
            for label,cam in [('RGB',rgb),('Depth',depth)]:
                pos,quat=pose(request['cameras'][label]['matrix'])
                cam.set_world_poses(torch.tensor([pos],device=a.device),torch.tensor([[*quat[1:],quat[0]]],device=a.device),convention='opengl')
            if a.backend=='isaacsim_rtx':
                for body,matrix in request.get('bodies',{}).items():
                    if body not in body_views:raise RuntimeError('Unmapped render body: '+body)
                    pos,quat=pose(matrix)
                    with body_views[body].xform_world_space_writer() as writer:
                        writer.set_poses(torch.tensor([pos],device=a.device),
                            torch.tensor([[*quat[1:],quat[0]]],device=a.device))
                        # Reusing the previous float32 matrix's decomposed scale
                        # accumulates drift under hundreds of wheel rotations.
                        writer.set_scales(body_world_scales[body])
                # FrameView writes its own world/local matrices while pausing
                # hierarchy change tracking. Explicitly rebuild descendants;
                # otherwise instanced upper-body meshes keep their old worlds.
                wp.synchronize_device(a.device)
                if body_views:
                    hierarchy=next(iter(body_views.values()))._fabric_sel.fabric_hierarchy
                    if not hierarchy.update_world_xforms_gpu(False):
                        raise RuntimeError('Robot descendant transform propagation failed')
                wp.synchronize_device(a.device)
            if a.backend!='isaacsim_rtx' and request.get('bodies'):
                from isaaclab_newton.physics import NewtonManager
                backend=NewtonManager.backend
                data=backend.state_0.body_q.numpy()
                for i,label in enumerate(backend.model.body_label):
                    for original,matrix in request['bodies'].items():
                        if str(label).endswith(original.removeprefix('/World')):
                            pos,quat=pose(matrix);data[i]=[*pos,*quat[1:],quat[0]]
                backend.state_0.body_q.assign(data);backend.state_1.body_q.assign(data)
                NewtonManager.invalidate_body_state()
            torch.cuda.synchronize(a.device);began=time.perf_counter()
            for _ in range(2 if a.backend=='isaacsim_rtx' else 1):
                sim.render()
                if a.backend=='isaacsim_rtx':
                    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
                    ensure_isaac_rtx_render_update(force=True)
                rgb.update(1/120,force_recompute=True);depth.update(1/120,force_recompute=True)
                _=rgb.data.output['rgb'];_=depth.data.output['distance_to_image_plane']
            rgb.update(1/120,force_recompute=True);depth.update(1/120,force_recompute=True)
            color=rgb.data.output['rgb'].torch[0].cpu().numpy()[...,:3].copy()
            z=depth.data.output['distance_to_image_plane'].torch[0].cpu().numpy().squeeze().copy()
            torch.cuda.synchronize(a.device);elapsed=time.perf_counter()-began
            if a.backend=='isaacsim_rtx' and a.audit_body_poses:
                # Read the GPU Fabric arrays. Attribute.Get() reads the stale
                # CPU mirror and cannot validate FrameView's GPU writes.
                pose_audit_selection.PrepareForReuse()
                matrices=wp.fabricarray(pose_audit_selection,'omni:fabric:worldMatrix').numpy()
                indices=wp.fabricarray(pose_audit_selection,'navigation:visualAuditIndex').numpy()
                samples=list(pose_audit_samples.items());records=[]
                for actual,index in zip(matrices,indices):
                    path,(body,relative)=samples[int(index)]
                    expected=np.asarray(relative*Gf.Matrix4d(*np.asarray(request['bodies'][body]).reshape(-1).tolist()))
                    records.append(dict(path=path,world_matrix_max_abs_error=float(abs(actual-expected).max()),
                        translation_error_m=float(np.linalg.norm(actual[3,:3]-expected[3,:3]))))
                maximum=max((r['world_matrix_max_abs_error'] for r in records),default=0.)
                last_pose_audit=dict(passed=maximum<2e-5 and len(records)==len(samples),checked_descendants=len(records),
                    max_world_matrix_error=maximum,records=records)
                if not last_pose_audit['passed']:
                    last_pose_audit['example_actual_matrix']=actual.tolist()
                    last_pose_audit['example_expected_matrix']=expected.tolist()
                    write(out/'body_pose_audit_failure.json',last_pose_audit)
            return color,z,elapsed
        for _ in range(8 if a.backend=='isaacsim_rtx' else 1):color,z,elapsed=capture(template)
        if a.audit_body_poses and not last_pose_audit.get('passed'):
            raise RuntimeError('Robot visual descendants do not follow body pose after warmup')
        # A second pose at the same simulation step must change both buffers.
        from copy import deepcopy
        turned=deepcopy(template)
        for c in turned['cameras'].values():
            m=Gf.Matrix4d(*np.asarray(c['matrix']).reshape(-1).tolist())
            rotation=Gf.Matrix4d(1.);rotation.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),12.))
            pivot=Gf.Matrix4d(1.);pivot.SetTranslate(m.ExtractTranslation())
            c['matrix']=np.asarray(m*pivot.GetInverse()*rotation*pivot).tolist()
        other,other_z,_=capture(turned)
        follow_delta=float(abs(color.astype(float)-other).mean())
        Image.fromarray(color).save(out/'smoke_rgb.png');np.save(out/'smoke_depth.npy',z)
        Image.fromarray(other).save(out/'smoke_turned_rgb.png')
        if not a.once and follow_delta<2:raise RuntimeError(f'{a.backend} camera refresh failed: delta={follow_delta}')
        color,z,elapsed=capture(template)
        if color.std()<1 or not(np.isfinite(z)&(z>.25)&(z<2.88)).any():
            raise RuntimeError('Renderer smoke image/depth invalid')
        Image.fromarray(color).save(out/'smoke_rgb.png');np.save(out/'smoke_depth.npy',z)
        ready=dict(backend=a.backend,passed=True,service_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=a.device,camera_follow_mean_absolute_pixel_change=follow_delta,startup_wall_s=time.monotonic()-started,
            first_capture_s=elapsed,rgb_shape=list(color.shape),depth_shape=list(z.shape),
            physics_role='render-only; no physics stepping; authoritative physics remains Sim 6.2 PhysX',
            original_material_parameters_changed=False,renderer_config=str(renderer),
            robot_visual_binding_version=3,robot_descendant_pose_audit=last_pose_audit,
            camera_pose_convention='original USD world matrix / OpenGL camera frame')
        write(out/'ready.json',ready)
        if a.once:return
        done=set()
        while not(out/'STOP').exists():
            for path in sorted(out.glob('*.request.json')):
                if path.name in done:continue
                stem=path.name.removesuffix('.request.json')
                try:
                    req=json.loads(path.read_text());color,z,elapsed=capture(req)
                    if a.audit_body_poses and not last_pose_audit.get('passed'):
                        raise RuntimeError('Robot visual descendants do not follow requested body pose')
                    if a.audit_body_poses:write(out/(stem+'.pose_audit.json'),last_pose_audit)
                    temp=out/(stem+'.tmp.npz')
                    np.savez(temp,rgb=color,depth=z,render_wall_s=elapsed)
                    temp.replace(out/(stem+'.response.npz'))
                except Exception:write(out/(stem+'.error.json'),dict(error=traceback.format_exc()))
                done.add(path.name)
            time.sleep(.001)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise
