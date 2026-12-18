"""Kit entry: native wheel-driven reference trajectories with synchronized RGB-D."""
import asyncio, json, math, os, time, traceback
from pathlib import Path

def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def wrap(x):return math.atan2(math.sin(x),math.cos(x))

async def run():
    import numpy as np
    from PIL import Image
    import carb, omni.kit.app, omni.physx, omni.timeline, omni.usd
    import omni.replicator.core as rep
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from isaacsim.sensors.experimental.rtx import CameraSensor,RtxCamera
    from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
    from pxr import Gf,PhysxSchema,PhysicsSchemaTools,Usd,UsdGeom
    folder=Path(os.environ['CLASSROOM_OUTPUT']); config=json.loads((folder/'manifest.json').read_text())
    group=os.environ['CLASSROOM_GROUP']; selected=json.loads(os.environ.get('CLASSROOM_CASE_IDS','[]'))
    tasks=[c for c in config['cases'] if c['group']==group and (not selected or c['id'] in selected)]
    app=omni.kit.app.get_app(); timeline=omni.timeline.get_timeline_interface(); started=time.time()
    try:
        write(folder/'progress.json',{'status':'loading','group':group})
        for _ in range(30):await app.next_update_async()
        timeline.stop();timeline.commit()
        context=omni.usd.get_context();ok,error=await context.open_stage_async(config['scene'])
        if not ok:raise RuntimeError(error)
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():raise RuntimeError(str(stage.GetCompositionErrors()))
        write(folder/'stage_units_check.json',{'meters_per_unit':UsdGeom.GetStageMetersPerUnit(stage),'up_axis':str(UsdGeom.GetStageUpAxis(stage))})
        if UsdGeom.GetStageMetersPerUnit(stage)!=1. or UsdGeom.GetStageUpAxis(stage)!='Z':raise RuntimeError('Metric Z-up root stage required')
        from pxr import UsdPhysics
        visual=stage.GetPrimAtPath(config.get('visual_path',config['base_path']+'/Visual'))
        bad=[str(p.GetPath()) for p in Usd.PrimRange(visual) if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        write(folder/'visual_physics_check.json',{'phase':'loaded','unexpected_physics_paths':bad})
        if bad:raise RuntimeError('Visual subtree must be free of native bodies/articulations')
        settings=carb.settings.get_settings()
        for key,value in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),('/rtx/rtpt/maxBounces',3),('/rtx/post/aa/op',0),('/app/runLoops/main/rateLimitEnabled',False),('/physics/updateToUsd',True)]:settings.set(key,value)
        physics=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene'));physics.CreateTimeStepsPerSecondAttr(120);physics.CreateSolverTypeAttr('TGS');physics.CreateEnableGPUDynamicsAttr(False);physics.CreateEnableCCDAttr(True)
        for name in ['Base','LeftWheel','RightWheel']:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(config['robot_root']+'/'+name)).CreateThresholdAttr(0.)
        # Viewport only supplies review stills. Sensor products preserve the metric pixel grid.
        view=get_active_viewport(); view.fill_frame=False;view.texture_resolution=(1280,800);view.camera_path='/World/Cameras/Classroom'
        for _ in range(100):await app.next_update_async()
        async def still(camera,path):
            view.updates_enabled=True;view.camera_path=camera
            for _ in range(30):await app.next_update_async()
            request=capture_viewport_to_file(view,str(path));await request.wait_for_result()
            for _ in range(240):
                if path.exists() and path.stat().st_size:break
                await app.next_update_async();await asyncio.sleep(.01)
            if not path.exists():raise RuntimeError('Missing review image')
        await still('/World/Cameras/Classroom',folder/'classroom_v2.png')
        for i in range(4):UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/Room/LightHousing{i}')).CreateVisibilityAttr().Set('invisible')
        await still('/World/Cameras/Overview',folder/'overview_v2.png');view.updates_enabled=False
        rep.orchestrator.set_capture_on_play(False)
        SM.setup_simulation(dt=1/120,device='cpu');SM.enable_fabric(True)
        timeline.set_auto_update(False);timeline.play();timeline.commit();await app.next_update_async()
        robot=Articulation(config['robot_root']);SM.initialize_physics();indices=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
        bad=[str(p.GetPath()) for p in Usd.PrimRange(visual) if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        write(folder/'visual_physics_check.json',{'phase':'native_physics_initialized','unexpected_physics_paths':bad,'articulation_roots':[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]})
        if bad:raise RuntimeError('Asset auto-configuration re-enabled visual physics')
        write(folder/'robot_dofs.json',list(robot.dof_names))
        if len(robot.dof_names)!=2:raise RuntimeError('Expected only the two native wheel DOFs')
        robot.set_dof_velocity_targets([[0.,0.]],dof_indices=indices)
        for _ in range(120):SM.step(update_fabric=True)
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            sensor=CameraSensor(RtxCamera(config['camera_path'],tick_rate=0,reset_xform_op_properties=False),resolution=(480,640),annotators=['rgb','distance_to_image_plane'])
            product=sensor.render_product.GetPrim();product.ApplyAPI('OmniRtxPostDebugSettingsAPI_1');product.ApplyAPI('OmniRtxSettingsRtAdvancedAPI_1');product.GetAttribute('omni:rtx:post:aa:op').Set('none');product.GetAttribute('omni:rtx:rtpt:spp').Set(4)
        for _ in range(50):await app.next_update_async()
        async def render():
            before=SM.get_simulation_time()
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                await rep.orchestrator.step_async(delta_time=0.,rt_subframes=2,pause_timeline=False)
            if abs(SM.get_simulation_time()-before)>1e-6:raise RuntimeError('Rendering advanced physical time')
        await render();await render()
        def state():
            p,q=robot.get_world_poses();p=p.numpy()[0].copy();q=q.numpy()[0].copy();v,w=robot.get_velocities()
            yaw=math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
            return p,q,yaw,v.numpy()[0].copy(),w.numpy()[0].copy()
        query=omni.physx.get_physx_scene_query_interface()
        def obstacle(path):return (path.startswith('/World/Room/') and path!='/World/Room/Floor') or path.startswith('/World/Students/') or path.startswith('/World/Workstations/')
        def box_hits(xy,yaw=0.,reservation=False):
            hits=set()
            def callback(hit):
                if obstacle(str(hit.collision)):hits.add(str(hit.collision))
                return True
            if reservation:boxes=[((0,0,.565),(.405,.405,.52))]
            else:boxes=[((-.0105,0,.15),(.288,.228,.09)),((-.03,0,.65),(.125,.2375,.385))]
            for center,half in boxes:
                x=xy[0]+center[0]*math.cos(yaw)-center[1]*math.sin(yaw);y=xy[1]+center[0]*math.sin(yaw)+center[1]*math.cos(yaw)
                query.overlap_box(carb.Float3(*half),carb.Float3(float(x),float(y),center[2]),carb.Float4(0.,0.,math.sin(yaw/2),math.cos(yaw/2)),callback,False)
            return sorted(hits)
        certifications=[]
        for c in tasks:
            sampled=[]
            for a,b in zip(c['oracle_path_xy'],c['oracle_path_xy'][1:]):sampled.extend(np.linspace(a,b,max(2,int(math.dist(a,b)/.04)+2)).tolist())
            failures=[]
            for xy in sampled:
                hits=box_hits(xy,reservation=True)
                if hits:failures.append({'xy':xy,'hits':hits})
            for yaw in np.linspace(-math.pi,math.pi,25):
                hits=box_hits(c['start_xy'],float(yaw))
                if hits:failures.append({'yaw':float(yaw),'hits':hits})
            cert={'id':c['id'],'route_samples':len(sampled),'spawn_headings':25,'failures':failures};certifications.append(cert)
        write(folder/'native_geometry_certification.json',certifications)
        if any(c['failures'] for c in certifications):raise RuntimeError('Native geometry certification failed; no rollout authorized')
        current_contacts=[];current_time=0.
        def on_contacts(headers,data):
            for h in headers:
                paths=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                if any(p.startswith(config['robot_root']) for p in paths) and any(obstacle(p) for p in paths):current_contacts.append({'time_s':current_time,'actors':paths})
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
        results=[]
        for case_number,c in enumerate(tasks):
            episode=folder/'episodes'/c['id'];(episode/'rgb').mkdir(parents=True,exist_ok=False);(episode/'depth_mm').mkdir()
            write(episode/'task.json',c);write(folder/'progress.json',{'status':'initializing','case':c['id'],'done':len(results)})
            yaw=c['start_yaw'];robot.set_world_poses(positions=[[*c['start_xy'],0.]],orientations=[[math.cos(yaw/2),0,0,math.sin(yaw/2)]])
            robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
            robot.set_dof_positions([[0,0]],dof_indices=indices);robot.set_dof_velocities([[0,0]],dof_indices=indices);robot.set_dof_velocity_targets([[0,0]],dof_indices=indices)
            for _ in range(120):SM.step(update_fabric=True)
            p,q,yaw,v,w=state()
            drift=float(np.linalg.norm(p[:2]-c['start_xy']))
            if drift>.03 or abs(p[2])>.04:raise RuntimeError('Invalid initialization '+str(p))
            write(episode/'initialization.json',{'expected':c,'actual_position':p.tolist(),'actual_quaternion_wxyz':q.tolist(),'drift_m':drift})
            current_contacts.clear();rows=[];observations=[];commands=[];command=np.zeros(2);waypoint=1;stable=0.;outcome='timeout';overlaps=[];frame=0
            path=c['oracle_path_xy'];goal=np.asarray(c['goal_xy']);wall_start=time.time()
            for control in range(180*30+1):
                current_time=control/30.;p,q,yaw,v,w=state();distance=float(np.linalg.norm(p[:2]-goal));error_yaw=wrap(c['goal_yaw']-yaw)
                rows.append([control*4,current_time,*map(float,p),*map(float,q),*map(float,v),*map(float,w),*map(float,robot.get_dof_positions(dof_indices=indices).numpy()[0]),*map(float,robot.get_dof_velocities(dof_indices=indices).numpy()[0]),*map(float,command)])
                if control%4==0:
                    hit=box_hits(p[:2],yaw)
                    if hit:overlaps.append({'time_s':current_time,'hits':hit})
                if current_contacts or overlaps:outcome='collision';break
                if not np.isfinite(p).all() or abs(p[2])>.05:outcome='unstable';break
                if control%3==0:
                    await render()
                    def array(payload):return payload.numpy() if hasattr(payload,'numpy') else np.asarray(payload)
                    rgb=array(sensor.get_data('rgb')[0])[...,:3].astype(np.uint8).copy();depth=array(sensor.get_data('distance_to_image_plane')[0]).squeeze().copy()
                    valid=np.isfinite(depth)&(depth>=.2)&(depth<=8.)
                    if rgb.shape!=(480,640,3) or depth.shape!=(480,640) or rgb.mean()<5 or valid.mean()<.1:
                        diagnostics={'rgb_shape':list(rgb.shape),'depth_shape':list(depth.shape),'rgb_mean':float(rgb.mean()),'valid_depth_fraction':float(valid.mean()),'base_position':p.tolist(),'base_quaternion':q.tolist(),'time_s':current_time}
                        write(episode/'sensor_failure.json',diagnostics)
                        Image.fromarray(rgb).save(episode/'sensor_failure_rgb.png')
                        raise RuntimeError('Invalid RGB-D frame: '+json.dumps(diagnostics))
                    mm=np.zeros((480,640),np.uint16);mm[valid]=np.rint(depth[valid]*1000).astype(np.uint16)
                    Image.fromarray(rgb).save(episode/'rgb'/f'{frame:06d}.png',compress_level=1);Image.fromarray(mm).save(episode/'depth_mm'/f'{frame:06d}.png',compress_level=1)
                    observations.append({'index':frame,'physics_step':control*4,'time_s':current_time,'rgb':f'rgb/{frame:06d}.png','depth_mm':f'depth_mm/{frame:06d}.png','position':p.tolist(),'quaternion_wxyz':q.tolist(),'yaw_rad':float(yaw),'valid_depth_fraction':float(valid.mean()),'applied_vw':command.tolist()});frame+=1
                    if frame%50==0:
                        write(folder/'progress.json',{'status':'recording','case':c['id'],'done':len(results),'sim_time_s':current_time,'frames':frame,'distance_m':distance,'wall_seconds':time.time()-wall_start})
                desired=np.zeros(2)
                if current_time>=.4:
                    while waypoint<len(path)-1 and np.linalg.norm(np.asarray(path[waypoint])-p[:2])<.035:waypoint+=1
                    delta=np.asarray(path[waypoint])-p[:2];d=float(np.linalg.norm(delta))
                    if waypoint==len(path)-1 and distance<.05:
                        desired[1]=np.clip(2*error_yaw,-.55,.55) if abs(error_yaw)>.025 else 0.
                    else:
                        error=wrap(math.atan2(delta[1],delta[0])-yaw);desired[1]=np.clip(2*error,-.55,.55)
                        if abs(error)<.12:desired[0]=min(.22,.9*d)
                if distance<.075 and abs(error_yaw)<math.radians(8) and np.linalg.norm(v[:2])<.015 and abs(w[2])<.035:stable+=1/30
                else:stable=0.
                if stable>=.6:outcome='reference_goal_reached';break
                command+=np.clip(desired-command,-np.array([.25,1.2])/30,np.array([.25,1.2])/30)
                rates=[(command[0]-command[1]*.3260039520263672/2)/.06493695735931398,(command[0]+command[1]*.3260039520263672/2)/.06493695735931398]
                commands.append({'time_s':current_time,'desired_vw':desired.tolist(),'applied_vw':command.tolist(),'wheel_rad_s':rates,'waypoint':waypoint})
                robot.set_dof_velocity_targets([rates],dof_indices=indices);SM.step(steps=4,update_fabric=True)
                if control%90==0:await app.next_update_async()
            robot.set_dof_velocity_targets([[0,0]],dof_indices=indices)
            for _ in range(120):SM.step(update_fabric=True)
            final,finalq,finalyaw,finalv,finalw=state()
            finaldist=float(np.linalg.norm(final[:2]-goal));finalangle=abs(wrap(c['goal_yaw']-finalyaw))
            if outcome=='reference_goal_reached' and (finaldist>.075 or finalangle>math.radians(8)):outcome='post_brake_goal_outside_tolerance'
            actual_length=sum(math.dist(a[2:4],b[2:4]) for a,b in zip(rows,rows[1:]))
            report={'id':c['id'],'group':group,'target':c['target'],'source_station':c['source_station'],'outcome':outcome,'frames':frame,'duration_s':current_time,'position_error_m':finaldist,'yaw_error_deg':math.degrees(finalangle),'actual_length_m':actual_length,'reference_length_m':c['path_length_m'],'contacts':current_contacts.copy(),'overlaps':overlaps,'initialization_drift_m':drift,'final_position':final.tolist(),'final_yaw_rad':float(finalyaw),'wall_seconds':time.time()-wall_start,'minimum_valid_depth_fraction':min(o['valid_depth_fraction'] for o in observations),'score_scope':'Known-map/native-pose reference controller only; not a depth-policy result'}
            np.save(episode/'states.npy',np.asarray(rows));write(episode/'state_columns.json',['physics_step','time_s','x','y','z','qw','qx','qy','qz','vx','vy','vz','wx','wy','wz','left_q','right_q','left_dq','right_dq','applied_v','applied_w'])
            (episode/'observations.jsonl').write_text(''.join(json.dumps(o,allow_nan=False)+'\n' for o in observations));(episode/'commands.jsonl').write_text(''.join(json.dumps(o,allow_nan=False)+'\n' for o in commands));write(episode/'result.json',report);results.append(report);write(folder/'results.json',results)
        write(folder/'completion_receipt.json',{'status':'complete','group':group,'case_count':len(results),'reference_goal_reached':sum(r['outcome']=='reference_goal_reached' for r in results),'frames':sum(r['frames'] for r in results),'wall_seconds':time.time()-started,'composition_errors':[],'timing':'Rendering paused physical time; 120 Hz explicit native physics','scope':config['scope']})
        write(folder/'progress.json',{'status':'complete','cases':len(results)})
    except Exception:
        write(folder/'failure.json',{'error':traceback.format_exc(),'wall_seconds':time.time()-started})
        print(traceback.format_exc(),flush=True)
    finally:
        app.post_quit()

import builtins
if not getattr(builtins,'_classroom_rgbd_job_started',False):
    builtins._classroom_rgbd_job_started=True
    asyncio.ensure_future(run())
