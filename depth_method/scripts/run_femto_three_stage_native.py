"""Isaac entry: native wheel-driven startup using camera-only pose estimates.

Scene geometry and GT are confined to spawn certification and evaluation.
This evaluates speed and depth maps, optionally with real RGB semantic inference.
"""
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


async def run():
    import carb
    import numpy as np
    import omni.kit.app,omni.physx,omni.timeline,omni.usd
    import omni.replicator.core as rep
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from PIL import Image
    from pxr import Gf,PhysxSchema,PhysicsSchemaTools,Usd,UsdGeom,UsdPhysics
    out=Path(os.environ['FEMTO_STARTUP_OUTPUT']);job=json.loads((out/'run_config.json').read_text())
    manifest=json.loads(Path(job['cases']).read_text());case=next(c for c in manifest['cases'] if c['id']==job['case_id'])
    def write(name,data):(out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    app=omni.kit.app.get_app();began=time.time()
    try:
        write('progress.json',{'status':'loading','case':case['id']})
        root=Path(job['policy_root']);sys.path.insert(0,str(root))
        from femto_dev.navigation import FemtoReceiver,NativeFrame
        from femto_dev.three_stage import ThreeStagePolicy as FemtoPolicy,load_three_stage
        config=load_three_stage(root/'config/femto_three_stage_v1.json')
        close_profile=job.get('goal_profile') in ['close_v1','close_aligned_v2']
        aligned_profile=job.get('goal_profile')=='close_aligned_v2'
        if close_profile:
            from femto_dev.close_approach import CloseApproachPolicy as FemtoPolicy,load_close
            config=load_close()
            if aligned_profile:
                from femto_dev.aligned_close import AlignedClosePolicy as FemtoPolicy,load_aligned_close
                config=load_aligned_close()
        speed=float(job['speed_rad_s'])
        if not 0 < speed <= .8:raise ValueError('Unregistered speed')
        config['development']['startup']['angular_speed_rad_s']=speed
        config['execution']['angular_speed_rad_s']=max(.4,speed)
        write('derived_config.json',config)
        from femto_dev.inference import FileSemanticDetector,save_map_snapshot
        detector=FileSemanticDetector(out/'inference') if job['semantic_detector'] else None
        for _ in range(30):await app.next_update_async()
        timeline=omni.timeline.get_timeline_interface();timeline.stop();timeline.commit()
        context=omni.usd.get_context();ok,error=await context.open_stage_async(job['scene'])
        if not ok:raise RuntimeError(error)
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        if stage.GetCompositionErrors():raise RuntimeError(str(stage.GetCompositionErrors()))
        close_eval=None
        if close_profile:
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
            table_box=bounds.ComputeWorldBound(stage.GetPrimAtPath('/World/Workstations/TableB')).ComputeAlignedBox()
            board_box=bounds.ComputeWorldBound(stage.GetPrimAtPath('/World/Workstations/CuttingBoard')).ComputeAlignedBox()
            surface_x=float(table_box.GetMin()[0]);center_y=float((board_box.GetMin()[1]+board_box.GetMax()[1])/2)
            close_eval={'scope':'GT_setup_and_post_execution_scoring_only_not_policy_input','surface_definition':'TableB_world_BBox_minX_plane','surface_x':surface_x,'center_y':center_y,'requested_front_gap_m':.12,'goal_xy':[surface_x-config['robot']['footprint_xy_m'][2]-.12,center_y]}
            write('close_goal_definition_eval_only.json',close_eval)
        settings=carb.settings.get_settings()
        for k,v in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),('/rtx/post/aa/op',0),('/rtx/rtpt/maxBounces',2),('/app/runLoops/main/rateLimitEnabled',False)]:settings.set(k,v)
        PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(120)
        base='/World/L1Air/DemoPhysics/Base';robot_root='/World/L1Air/DemoPhysics'
        for n in ['Base','LeftWheel','RightWheel']:PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(robot_root+'/'+n)).CreateThresholdAttr(0.)
        for _ in range(60):await app.next_update_async()
        rep.orchestrator.set_capture_on_play(False)
        SM.setup_simulation(dt=1/120,device='cpu');SM.enable_fabric(True)
        timeline.set_auto_update(False);timeline.play();timeline.commit();await app.next_update_async()
        robot=Articulation(robot_root);SM.initialize_physics();dofs=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
        if len(robot.dof_names)!=2:raise RuntimeError('Unexpected robot DOFs')
        query=omni.physx.get_physx_scene_query_interface()
        def obstacle(path):return path.startswith(('/World/Students/','/World/Workstations/')) or (path.startswith('/World/Room/') and path!='/World/Room/Floor')
        def box_hits(xy,yaw,extra=0.):
            hits=set()
            def cb(hit):
                if obstacle(str(hit.collision)):hits.add(str(hit.collision))
                return True
            for center,half in [((-.0105,0,.15),(.288,.228,.09)),((-.03,0,.65),(.125,.2375,.385))]:
                x=xy[0]+center[0]*math.cos(yaw)-center[1]*math.sin(yaw);y=xy[1]+center[0]*math.sin(yaw)+center[1]*math.cos(yaw)
                query.overlap_box(carb.Float3(half[0]+extra,half[1]+extra,half[2]),carb.Float3(float(x),float(y),center[2]),carb.Float4(0,0,math.sin(yaw/2),math.cos(yaw/2)),cb,False)
            return sorted(hits)
        cert=[]
        for setup in manifest['cases']:
            failures=[]
            for angle in np.linspace(0,2*math.pi,181):
                hits=box_hits(setup['start_xy'],float(angle),.065)
                if hits:failures.append({'angle':float(angle),'hits':hits})
            cert.append({'id':setup['id'],'tested_headings':181,'margin_and_drift_padding_m':.065,'failures':failures})
        write('native_spawn_certification.json',cert)
        if any(c['failures'] for c in cert):raise RuntimeError('Dataset spin certification failed')
        clear_hits=[]
        def clear_hit(hit):
            if obstacle(str(hit.collision)):clear_hits.append(str(hit.collision))
            return True
        query.overlap_box(carb.Float3(.5,.5,.55),carb.Float3(float(case['start_xy'][0]),float(case['start_xy'][1]),.60),carb.Float4(0,0,0,1),clear_hit,False)
        write('start_clear_volume_certification_eval_only.json',{'half_xy_m':.5,'z_range_m':[.05,1.15],'hits':clear_hits,'covers_authorized_radius_m':.5,'GT_certificate_not_sent_to_policy':True})
        if clear_hits:raise RuntimeError('Authorized departure region contains an environment collision proxy')
        yaw=case['start_yaw'];robot.set_world_poses(positions=[[*case['start_xy'],0]],orientations=[[math.cos(yaw/2),0,0,math.sin(yaw/2)]])
        robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
        robot.set_dof_positions([[0,0]],dof_indices=dofs);robot.set_dof_velocities([[0,0]],dof_indices=dofs);robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
        for _ in range(120):SM.step(update_fabric=True)
        product=rep.create.render_product(base+'/FemtoBoltMount/RGB',(1280,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
        dp=rep.create.render_product(base+'/FemtoBoltMount/Depth',(512,512));depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(dp)
        for _ in range(40):await app.next_update_async()
        async def render():
            before=SM.get_simulation_time();await rep.orchestrator.step_async(delta_time=0.,rt_subframes=2,pause_timeline=False)
            if abs(SM.get_simulation_time()-before)>1e-6:raise RuntimeError('Rendering advanced simulation')
        await render();await render()
        def array(x):return x.numpy() if hasattr(x,'numpy') else np.asarray(x)
        def state():
            p,q=robot.get_world_poses();p=p.numpy()[0].copy();q=q.numpy()[0].copy();v,w=robot.get_velocities()
            angle=math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
            return p,q,angle,v.numpy()[0].copy(),w.numpy()[0].copy()
        p,q,angle,v,w=state();origin=p.copy();last_yaw=angle;true_rotation=0.;max_drift=0.
        policy=FemtoPolicy(config,case.get('warmup_category') or case['target'],detector,peek_side=job.get('peek_side',0)) if close_profile else FemtoPolicy(config,case.get('warmup_category') or case['target'],detector)
        receiver=FemtoReceiver(config,policy.epoch)
        (out/'rgb').mkdir();(out/'depth_mm').mkdir();(out/'maps').mkdir();handover_s=None;stage2_since=None;last_status=None;leg_results=[];contacts=[];rows=[];decisions=[];frames=0;outcome='experiment_timeout';start_wall=time.time()
        def contact(headers,data):
            for h in headers:
                paths=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                if any(x.startswith(robot_root) for x in paths) and any(obstacle(x) for x in paths):contacts.append(paths)
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
        with (out/'decisions.jsonl').open('w') as log:
            for tick in range(int(30*job['duration_s'])+1):
                t=tick/30;p,q,angle,v,w=state();true_rotation+=math.atan2(math.sin(angle-last_yaw),math.cos(angle-last_yaw));last_yaw=angle
                max_drift=max(max_drift,float(np.linalg.norm(p[:2]-origin[:2])))
                if contacts or box_hits(p[:2],angle):outcome='collision';break
                if tick%3==0:
                    await render();color=array(rgb.get_data())[...,:3].astype(np.uint8).copy();z=array(depth.get_data()).squeeze().astype(np.float32).copy()
                    valid=np.isfinite(z)&(z>=.25)&(z<=2.88);z[~valid]=np.nan
                    frame=NativeFrame(color,z,t,t,t,frames)
                    result=policy.step_native(frame,receiver.applied.copy())
                    if frames%5==0:save_map_snapshot(policy,out/'maps'/f'{frames:06d}.npz',frames)
                    if policy.target.fix is not None:
                        fix=policy.target.fix
                        result['measured_target']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in fix.items()}
                        result['measured_goal_se2']=policy.target.goal().tolist()
                    result['checker_reason']=policy.checker.last_reason
                    result['actual_semantic_calls']=detector.calls if detector else 0
                    result['elapsed_wall_s']=time.time()-start_wall;result['native_actuation']=True
                    log.write(json.dumps(result)+'\n');log.flush();decisions.append(result)
                    if not receiver.offer(result,t):raise RuntimeError('Receiver rejected a fresh policy packet')
                    Image.fromarray(color).save(out/'rgb'/f'{frames:06d}.png',compress_level=1)
                    mm=np.zeros(z.shape,np.uint16);mm[valid]=np.rint(z[valid]*1000).astype(np.uint16);Image.fromarray(mm).save(out/'depth_mm'/f'{frames:06d}.png',compress_level=1)
                    frames+=1
                    write('progress.json',{'status':'running','case':case['id'],'sim_s':t,'frames':frames,'stage':result['stage'],'policy_status':result['status'],'measured_rotation_rad':result['measured_panorama_rotation_rad'],'true_rotation_eval_only_rad':true_rotation})
                    if result['stage']>=2 and handover_s is None:handover_s=t
                    if result['stage']==2 and job['scope']=='startup':outcome='panorama_handover';break
                    if result['stage']>=2:
                        if result['status']!=last_status:stage2_since=t;last_status=result['status']
                        if t-stage2_since>=8. and not np.any(result['command_vw']):outcome='navigation_safe_stop_'+result['status'];break
                    if result['terminal'] and result['status']=='arrived_rgbd_confirmed' and case.get('warmup_category') and policy.leg==0:
                        leg_results.append({'category':policy.category,'outcome':result['status'],'sim_s':t})
                        source_center=np.asarray(case['source_arrival_zone_xy']);source_zone_ok=np.linalg.norm(p[:2]-source_center)<=.08
                        clearance_hits=[]
                        def source_hit(hit):
                            if obstacle(str(hit.collision)):clearance_hits.append(str(hit.collision))
                            return True
                        query.overlap_box(carb.Float3(.5,.5,.55),carb.Float3(float(p[0]),float(p[1]),.60),carb.Float4(0,0,0,1),source_hit,False)
                        write('warm_source_certification_eval_only.json',{'source_zone_ok':bool(source_zone_ok),'clear_start_box_half_xy_m':.5,'hits':clearance_hits,'GT_certificate_not_sent_to_policy':True})
                        if not source_zone_ok or clearance_hits:outcome='warm_source_not_in_verified_clear_region';break
                        policy.set_goal(case['target']);receiver=FemtoReceiver(config,policy.epoch);last_status=None;stage2_since=None;continue
                    if result['terminal']:outcome=result['status'];break
                applied=receiver.tick(t,float(np.linalg.norm(v[:2])),float(w[2]))
                robot.set_dof_velocity_targets([receiver.wheel_rates(applied)],dof_indices=dofs)
                rows.append([t,*p.tolist(),angle,*applied.tolist()]);SM.step(steps=4,update_fabric=True)
                if tick%15==0:await app.next_update_async()
        robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
        for _ in range(120):SM.step(update_fabric=True)
        np.save(out/'states_eval_only.npy',np.asarray(rows))
        np.savez_compressed(out/'final_voxel_map.npz',free_at=policy.grid.free_at,occupied=policy.grid.occupied,seen=policy.grid.seen,source_budget=policy.grid.source_budget,current_pose=policy.grid.current_pose,pose_budget=policy.grid.pose_budget,time_s=policy.grid.time,prior_anchor=policy.checker.anchor)
        ep,eq,ey,ev,ew=state();goal_xy=np.asarray(case['evaluation_goal_xy']);expected_yaw=math.pi/2 if case['target']=='fridge' else 0.
        if close_profile:goal_xy=np.asarray(close_eval['goal_xy'])
        position_error=float(np.linalg.norm(ep[:2]-goal_xy));yaw_error=abs(math.atan2(math.sin(ey-expected_yaw),math.cos(ey-expected_yaw)))
        if not close_profile:write('scoring_eval_only.json',{'GT_position_error_m':position_error,'GT_yaw_error_rad':yaw_error,'GT_end_xy':ep[:2].tolist(),'reference_xy':goal_xy.tolist(),'reference_yaw':expected_yaw,'strict_success':outcome=='arrived_rgbd_confirmed' and position_error<=.08 and yaw_error<=.12 and not contacts,'practical_success':outcome=='arrived_rgbd_confirmed' and position_error<=.15 and yaw_error<=.2 and not contacts,'only_used_after_policy_execution':True})
        if close_profile:
            rot=np.array([[math.cos(ey),-math.sin(ey)],[math.sin(ey),math.cos(ey)]])
            body_corners=[]
            for box in config['robot']['collision_boxes_base']:
                body_corners.extend((np.asarray(box['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*np.asarray(box['size'])[:2]/2)@rot.T+ep[:2])
            gap=float(close_eval['surface_x']-np.asarray(body_corners)[:,0].max());lateral=abs(float(ep[1]-close_eval['center_y']))
            write('scoring_eval_only.json',{'scoring_protocol':'aligned_close_v2_3deg_heading' if aligned_profile else 'new_close_surface_goal_v1_not_old_8cm_reference_score','GT_position_error_m':position_error,'GT_yaw_error_rad':yaw_error,'GT_end_xy':ep[:2].tolist(),'reference_xy':goal_xy.tolist(),'reference_yaw':expected_yaw,'GT_nearest_body_front_gap_m':gap,'GT_lateral_error_m':lateral,'GT_surface_x':close_eval['surface_x'],'strict_success':outcome=='arrived_rgbd_confirmed' and .075<=gap<=.18 and lateral<=.08 and yaw_error<=(math.radians(3) if aligned_profile else .12) and not contacts,'practical_success':outcome=='arrived_rgbd_confirmed' and .05<=gap<=.25 and lateral<=.15 and yaw_error<=.20 and not contacts,'only_used_after_policy_execution':True})
        save_map_snapshot(policy,out/'maps'/f'{frames-1:06d}.npz',frames-1)
        if job.get('goal_profile') in ['close_v1','close_aligned_v2']:
            # This camera is created after navigation and scoring have ended.
            # It only illustrates the terminal robot/table alignment; neither
            # its pixels nor its transform are supplied to the policy.
            try:
                overview=rep.create.camera(position=(.1,2.8,2.4),look_at=(1.65,4.1,.6),focal_length=24)
                overview_product=rep.create.render_product(overview,(1280,720))
                overview_rgb=rep.AnnotatorRegistry.get_annotator('rgb');overview_rgb.attach(overview_product)
                for _ in range(8):await app.next_update_async()
                await render();await render()
                Image.fromarray(array(overview_rgb.get_data())[...,:3].astype(np.uint8)).save(out/'terminal_external_eval_only.png')
                write('terminal_visualization_receipt.json',{'created_after_navigation_and_scoring':True,'policy_input':False,'extra_sensor_for_navigation':False,'pose_source':'rendered_native_scene_for_evaluation_only'})
            except Exception:
                write('terminal_visualization_failure.json',{'error':traceback.format_exc(),'navigation_and_scoring_already_completed':True})
        result={'scope':'native_'+job['scope']+'_development_regression','case':case['id'],'outcome':outcome,'sim_seconds':t,'frames':frames,'contacts':contacts,'max_native_center_drift_m':max_drift,'native_rotation_rad_evaluation_only':true_rotation,'last_decision':decisions[-1] if decisions else None,'lidar_used':False,'GT_pose_or_scene_geometry_input_to_policy':False,'declared_start_rotation_prior_used':True,'user_authorized_cleared_start_departure_prior_used':True,'prior_written_to_camera_map':False,'native_startup_executions':1,'complete_navigation_executions':int(job['scope']=='navigation'),'semantic_detector_executed':detector is not None,'semantic_calls':detector.calls if detector else 0,'semantic_transport_wall_s':detector.wall_seconds if detector else 0,'panorama_handover_s':handover_s,'speed_rad_s':speed,'leg_results':leg_results,'wall_seconds':time.time()-began}
        write('result.json',result);write('completion_receipt.json',{'status':'complete','case':case['id'],'outcome':outcome,'source_time_clock':'synchronous simulation; inference pauses physical time','native_startup_executions':1,'complete_navigation_executions':int(job['scope']=='navigation')});write('progress.json',{'status':'complete','outcome':outcome})
    except Exception:
        write('failure.json',{'error':traceback.format_exc(),'wall_seconds':time.time()-began});print(traceback.format_exc(),flush=True)
    finally:app.post_quit()


import builtins
if not getattr(builtins,'_femto_native_startup_started',False):
    builtins._femto_native_startup_started=True;asyncio.ensure_future(run())
