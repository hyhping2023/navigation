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


def load_budget_contract(policy_root):
    """Load this job's frozen helper without relying on Isaac's scripts package."""
    import importlib.util
    path=Path(policy_root)/'scripts/navigation_budget_contract.py'
    spec=importlib.util.spec_from_file_location('frozen_nav_evaluation_budget',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        close_profile=True
        from femto_dev.stage2_nav3d import Nav3DPolicy as FemtoPolicy,Nav3DReceiver as FemtoReceiver,load_nav3d
        from evaluation.full36 import score_surface,task_score
        from femto_dev.stage2_nav3d import load_job_navigation_config
        config=load_job_navigation_config(root,job)
        from femto_dev.synchronous_execution import validate as validate_synchronous_execution
        control_contract=validate_synchronous_execution(config)
        write('control_execution.json',dict(control_contract,status='configured',control_ticks=0))
        if config['development']['stage2_navigation'].get('depth_v2'):
            from rgbd_v2.policy import DepthV2Policy as FemtoPolicy
        if config['development']['stage2_navigation'].get('v3',{}).get('enabled'):
            from rgbd_v3.policy import CircularNavigationPolicy as FemtoPolicy
            from rgbd_v3.receiver import V3Receiver as FemtoReceiver
        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
            from rgbd_v4.policy import TargetCenteredPolicy as FemtoPolicy
            from rgbd_v4.receiver import V4Receiver as FemtoReceiver
            if config['development']['stage2_navigation'].get('operable'):
                from rgbd_v4.operable import OperablePolicy as FemtoPolicy
                if config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v18':
                    from rgbd_v4.view_refresh_policy import ViewRefreshPolicy as FemtoPolicy
                elif config['development']['stage2_navigation']['revision'] in ('rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38'):
                    from rgbd_v4.navigation_core import NavigationPolicy
                    FemtoPolicy=NavigationPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v36':
                    from rgbd_v4.basin_depth_policy import BasinDepthContinuityPolicy
                    FemtoPolicy=BasinDepthContinuityPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v35':
                    from rgbd_v4.basin_sim_policy import BasinSimPolicy
                    FemtoPolicy=BasinSimPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v34':
                    from rgbd_v4.basin_front_policy import BasinFrontReferencePolicy
                    FemtoPolicy=BasinFrontReferencePolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v33':
                    from rgbd_v4.basin_parked_policy import BasinParkedArrivalPolicy
                    FemtoPolicy=BasinParkedArrivalPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v32':
                    from rgbd_v4.basin_arrival_policy import BasinArrivalPolicy
                    FemtoPolicy=BasinArrivalPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v31':
                    from rgbd_v4.basin_pose_policy import BasinPosePolicy
                    FemtoPolicy=BasinPosePolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v30':
                    from rgbd_v4.basin_acquisition_policy import BasinAcquisitionPolicy
                    FemtoPolicy=BasinAcquisitionPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v29':
                    from rgbd_v4.basin_policy import BasinPolicy
                    FemtoPolicy=BasinPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v27':
                    from rgbd_v4.transfer_observation_policy import TransferObservationPolicy
                    FemtoPolicy=TransferObservationPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v26':
                    from rgbd_v4.direct_faucet_policy import DirectFaucetPolicy
                    FemtoPolicy=DirectFaucetPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v25':
                    from rgbd_v4.faucet_entry_policy import FaucetEntryPolicy
                    FemtoPolicy=FaucetEntryPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v24':
                    from rgbd_v4.faucet_policy import FaucetPolicy
                    FemtoPolicy=FaucetPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v23':
                    from rgbd_v4.route_policy import RoutePolicy
                    FemtoPolicy=RoutePolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v22':
                    from rgbd_v4.observation_policy import ObservationPolicy
                    FemtoPolicy=ObservationPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v21':
                    from rgbd_v4.unified_policy import UnifiedWorkareaPolicy
                    FemtoPolicy=UnifiedWorkareaPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v20':
                    from rgbd_v4.edge_recovery_policy import EdgeRecoveryPolicy as FemtoPolicy
                elif config['development']['stage2_navigation']['revision']=='rgbd-v4-target-centered-dev-v19':
                    from rgbd_v4.range_aware_policy import RangeAwareViewPolicy as FemtoPolicy
        speed=float(job['speed_rad_s'])
        if not 0 < speed <= .8:raise ValueError('Unregistered speed')
        config['development']['startup']['angular_speed_rad_s']=speed
        config['execution']['angular_speed_rad_s']=max(.4,speed)
        write('derived_config.json',config)
        if config['development']['stage2_navigation'].get('v3',{}).get('enabled'):
            from rgbd_v3.configuration import validate
            validate(config)
        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
            from rgbd_v4.configuration import validate
            validate(config)
        from femto_dev.inference import FileSemanticDetector
        from femto_dev.stage2_nav3d_recording import save_map_snapshot
        detector=FileSemanticDetector(out/'inference') if job['semantic_detector'] else None
        if config['development']['stage2_navigation'].get('task_goal_reporting'):
            if detector is None:raise ValueError('Task navigation native run requires live semantic inference')
            write('navigation_stack.json',dict(
                policy_class=FemtoPolicy.__name__,map_backend='two_plane',
                semantic_backend='live_SAM3_1_current_RGB_request_response',
                task_goal_source='measured_RGBD_target_and_finite_support_surface',
                planner='two_plane_SE2_with_task_pose_connection',
                controller='three_stage_native_receiver_wheel_velocity_targets',
                execution_clock='synchronous_simulation',physical_hardware_connected=False,
                archived_detection_replay=False,full_height_fallback=False))
            if config['development']['stage2_navigation']['depth_v2']['backend_mode']=='full_height_single_map':
                stack=json.loads((out/'navigation_stack.json').read_text())
                stack.update(map_backend='full_height_single_xy_map',planner='full_height_single_cuboid_SE2',
                    body_bounds_m=config['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'],
                    nominal_full_height_checked=True,measurement_uncertainty_certified=False,
                    free_rule=config['development']['stage2_navigation']['depth_v2']['full_height_map']['free_rule'],
                    full_volume_free_proof=config['development']['stage2_navigation']['depth_v2'].get('require_full_padded_height',True))
                write('navigation_stack.json',stack)
        for _ in range(30):await app.next_update_async()
        timeline=omni.timeline.get_timeline_interface();timeline.stop();timeline.commit()
        context=omni.usd.get_context();ok,error=await context.open_stage_async(job['scene'])
        if not ok:raise RuntimeError(error)
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        if config['development']['stage2_navigation'].get('operable',{}).get('single_physics_scene'):
            from rgbd_v4.scene_owner import prepare as prepare_physics_owner
            write('physics_owner_session.json',prepare_physics_owner(stage))
        # Extend only the temporary simulation time range for the explicitly
        # authorized multi-goal budget; never edit the registered scene asset.
        stage.SetEndTimeCode(load_budget_contract(root).session_end_time_code(stage.GetEndTimeCode(),job['duration_s'],stage.GetTimeCodesPerSecond()))
        if stage.GetCompositionErrors():raise RuntimeError(str(stage.GetCompositionErrors()))
        bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
        def bbox(path):
            b=bounds.ComputeWorldBound(stage.GetPrimAtPath('/World/Workstations/'+path)).ComputeAlignedBox()
            return np.asarray(b.GetMin()),np.asarray(b.GetMax())
        ta=bbox('TableA');tb=bbox('TableB');board=bbox('CuttingBoard');fridge=bbox('MiniFridge');sink=bbox('Sink');sf=bbox('SinkFrame')
        definitions={
            'board':dict(category='board',normal=[-1.,0.],surface_xy=[float(tb[0][0]),float((board[0][1]+board[1][1])/2)],reference='TableB_bbox_front_and_board_tangent_center'),
            'fridge':dict(category='fridge',normal=[0.,-1.],surface_xy=[float((fridge[0][0]+fridge[1][0])/2),float(min(ta[0][1],fridge[0][1]))],reference='outer_front_of_TableA_and_fridge; tangent_fridge_center'),
            'sink':dict(category='sink',normal=[-1.,0.],surface_xy=[float(min(sink[0][0],sf[0][0])),float((sink[0][1]+sink[1][1])/2)],reference='outer_sink_and_standalone_frame_front')}
        write('station_goal_definitions_eval_only.json',{'scope':'setup_and_post_execution_scoring_only; never_policy_input','definitions':definitions})
        v4_bounds=dict(board=board,fridge=fridge,sink=sink)
        v4_workareas=dict(board=[tb],fridge=[ta,fridge],sink=[sink,sf])
        v4_leg_scores=[];operable_leg_scores=[]
        settings=carb.settings.get_settings()
        for k,v in [('/rtx/rendermode','RealTimePathTracing'),('/rtx/post/tonemap/op',4),('/rtx/post/tonemap/filmIso',200),('/rtx/post/aa/op',0),('/rtx/rtpt/maxBounces',2),('/app/runLoops/main/rateLimitEnabled',False)]:settings.set(k,v)
        system_settings=config['development']['stage2_navigation'].get('depth_v2',{}).get('system',{})
        if config['development']['stage2_navigation'].get('depth_v2',{}).get('simulation_measurement_contract'):
            settings.set('/rtx/rendermode','RayTracedLighting')
        PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(120)
        base='/World/L1Air/DemoPhysics/Base';robot_root='/World/L1Air/DemoPhysics'
        for n in ['Base','LeftWheel','RightWheel']:PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(robot_root+'/'+n)).CreateThresholdAttr(0.)
        for _ in range(60):await app.next_update_async()
        rep.orchestrator.set_capture_on_play(False)
        motion_sensors=None
        if config['development']['stage2_navigation'].get('operable'):
            from rgbd_v4.native_motion import NativeMotionSensors
            motion_sensors=NativeMotionSensors(base,None,None)
            write('motion_sensor_setup.json',dict(source='Isaac_IMU_sensor_and_joint_encoders',imu_mount_parent=base,mount_translation_m=[0,0,0],mount_rotation_identity=True,physics_hz=120,world_pose_or_orientation_exported=False,hardware_calibration_verified=False))
        SM.setup_simulation(dt=1/120,device='cpu');SM.enable_fabric(True)
        timeline.set_auto_update(False);timeline.play();timeline.commit();await app.next_update_async()
        robot=Articulation(robot_root);SM.initialize_physics();dofs=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
        if len(robot.dof_names)!=2:raise RuntimeError('Unexpected robot DOFs')
        if config['development']['stage2_navigation'].get('operable'):
            from rgbd_v4.clock_contract import configure as configure_physics_clock,assert_step
            write('physics_clock.json',configure_physics_clock(stage,SM))
        if motion_sensors is not None:motion_sensors.robot=robot;motion_sensors.dofs=dofs
        query=omni.physx.get_physx_scene_query_interface()
        def obstacle(path):return path.startswith(('/World/Students/','/World/Workstations/')) or (path.startswith('/World/Room/') and path!='/World/Room/Floor')
        def box_hits(xy,yaw,extra=0.):
            hits=set()
            def cb(hit):
                if obstacle(str(hit.collision)):hits.add(str(hit.collision))
                return True
            boxes=[((-.0105,0,.15),(.288,.228,.09)),((-.03,0,.65),(.125,.2375,.385))]
            if config['development']['stage2_navigation'].get('depth_v2',{}).get('backend_mode') in ('two_plane','full_height_single_map'):
                # Evaluation checks the full nominal body independently of the
                # two planning planes, including the configured 20 mm bottom.
                boxes=[(b['center'],np.asarray(b['size'])/2) for b in config['robot']['collision_boxes_base']]
                if config['development']['stage2_navigation']['depth_v2']['backend_mode']=='full_height_single_map':
                    # Preserve the previous candidate's independent 20 mm
                    # evaluation proxy. The new audited planning box is not
                    # allowed to redefine or relax historical collision scores.
                    center=np.array(boxes[0][0],float);half=np.array(boxes[0][1],float)
                    top=center[2]+half[2];center[2]=(top+.02)/2;half[2]=(top-.02)/2
                    boxes[0]=(center,half)
            for center,half in boxes:
                x=xy[0]+center[0]*math.cos(yaw)-center[1]*math.sin(yaw);y=xy[1]+center[0]*math.sin(yaw)+center[1]*math.cos(yaw)
                query.overlap_box(carb.Float3(half[0]+extra,half[1]+extra,half[2]),carb.Float3(float(x),float(y),center[2]),carb.Float4(0,0,math.sin(yaw/2),math.cos(yaw/2)),cb,False)
            return sorted(hits)
        cert=[]
        for setup in [case]:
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
        step=.05
        for dx in np.arange(-.5+step/2,.5,step):
            for dy in np.arange(-.5+step/2,.5,step):
                if max(abs(dx)-step/2,0)**2+max(abs(dy)-step/2,0)**2>.5**2:continue
                query.overlap_box(carb.Float3(step/2,step/2,.55),carb.Float3(float(case['start_xy'][0]+dx),float(case['start_xy'][1]+dy),.60),carb.Float4(0,0,0,1),clear_hit,False)
        write('start_clear_volume_certification_eval_only.json',{'cover':'conservative_5cm_boxes_covering_0p50m_disk','z_range_m':[.05,1.15],'hits':sorted(set(clear_hits)),'covers_authorized_radius_m':.5,'GT_certificate_not_sent_to_policy':True})
        if clear_hits:raise RuntimeError('Authorized departure disk contains an environment collision proxy')
        v2=config['development']['stage2_navigation'].get('depth_v2',{})
        if v2.get('verified_start',{}).get('enabled',False):
            # New user-authorized condition. Scene queries stay in setup;
            # policy receives only a fixed protocol certificate, no GT pose/map.
            import hashlib
            low,high=v2['verified_start']['z_bounds_m'];start_hits=[]
            def start_hit(hit):
                if obstacle(str(hit.collision)):start_hits.append(str(hit.collision))
                return True
            for dx in np.arange(-.5+step/2,.5,step):
                for dy in np.arange(-.5+step/2,.5,step):
                    if max(abs(dx)-step/2,0)**2+max(abs(dy)-step/2,0)**2>.5**2:continue
                    query.overlap_box(carb.Float3(step/2,step/2,(high-low)/2),
                        carb.Float3(float(case['start_xy'][0]+dx),float(case['start_xy'][1]+dy),(high+low)/2),
                        carb.Float4(0,0,0,1),start_hit,False)
            floor_prim=stage.GetPrimAtPath('/World/Room/Floor')
            floor_bound=bounds.ComputeWorldBound(floor_prim).ComputeAlignedBox()
            flo,fhi=np.asarray(floor_bound.GetMin()),np.asarray(floor_bound.GetMax())
            # Only a solid, horizontal USD Cube is accepted as continuous
            # support. A mesh bounding box cannot prove the absence of holes.
            matrix=np.asarray(UsdGeom.Xformable(floor_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            solid_floor=bool(floor_prim.IsA(UsdGeom.Cube) and np.max(abs(matrix[:3,:3]-np.diag(np.diag(matrix[:3,:3]))))<1e-9)
            floor_covers=bool((np.asarray(case['start_xy'])-.5>=flo[:2]).all() and
                              (np.asarray(case['start_xy'])+.5<=fhi[:2]).all() and abs(fhi[2])<=.001)
            receipt=dict(scope='setup_only_new_user_authorized_start_condition',
                radius_m=.5,z_bounds_m=[low,high],hits=sorted(set(start_hits)),
                floor_primitive_type=floor_prim.GetTypeName(),floor_bounds_m=[flo.tolist(),fhi.tolist()],
                solid_horizontal_floor=solid_floor,support_verified=solid_floor and floor_covers,
                verified=not start_hits and solid_floor and floor_covers,
                original_initial_pose_preserved=True,certificate_rolls=False,scene_geometry_sent_to_policy=False)
            write('verified_start_setup_eval_only.json',receipt)
            if not receipt['verified']:raise RuntimeError('New fixed 20 mm startup certificate failed setup verification')
            v2['verified_start_certificate']=dict(revision='rgbd-v2-verified-start-20mm-v1',verified=True,
                radius_m=.5,z_bounds_m=[low,high],support_verified=True,
                setup_receipt_sha256=hashlib.sha256((out/'verified_start_setup_eval_only.json').read_bytes()).hexdigest(),
                fixed_at_original_start=True,contains_GT_coordinates=False)
            write('derived_config.json',config)
        if config['development']['stage2_navigation'].get('v3',{}).get('enabled'):
            from rgbd_v3.configuration import validate
            validate(config)
        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
            from rgbd_v4.configuration import validate
            validate(config)
        yaw=case['start_yaw'];robot.set_world_poses(positions=[[*case['start_xy'],0]],orientations=[[math.cos(yaw/2),0,0,math.sin(yaw/2)]])
        robot.set_velocities(linear_velocities=[[0,0,0]],angular_velocities=[[0,0,0]])
        robot.set_dof_positions([[0,0]],dof_indices=dofs);robot.set_dof_velocities([[0,0]],dof_indices=dofs);robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
        for _ in range(120):SM.step(update_fabric=True)
        product=rep.create.render_product(base+'/FemtoBoltMount/RGB',(1280,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
        dp=rep.create.render_product(base+'/FemtoBoltMount/Depth',(512,512));depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(dp)
        for _ in range(40):await app.next_update_async()
        async def render():
            before=SM.get_simulation_time();await rep.orchestrator.step_async(delta_time=0.,
                rt_subframes=system_settings.get('native_render_subframes',2),pause_timeline=False)
            if abs(SM.get_simulation_time()-before)>1e-6:raise RuntimeError('Rendering advanced simulation')
            if config['development']['stage2_navigation'].get('operable'):
                from rgbd_v4.clock_contract import configure as configure_physics_clock
                configure_physics_clock(stage,SM)
        await render();await render()
        if motion_sensors is not None:
            write('imu_clock_calibration.json',motion_sensors.calibrate_clock(SM))
        def array(x):return x.numpy() if hasattr(x,'numpy') else np.asarray(x)
        def state():
            p,q=robot.get_world_poses();p=p.numpy()[0].copy();q=q.numpy()[0].copy();v,w=robot.get_velocities()
            angle=math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
            return p,q,angle,v.numpy()[0].copy(),w.numpy()[0].copy()
        p,q,angle,v,w=state();origin=p.copy();last_yaw=angle;true_rotation=0.;max_drift=0.
        policy=FemtoPolicy(config,case.get('warmup_category') or case['target'],detector,peek_side=job.get('peek_side',0)) if close_profile else FemtoPolicy(config,case.get('warmup_category') or case['target'],detector)
        if hasattr(policy,'set_followup_goal'):
            policy.set_followup_goal(case['target'] if case.get('warmup_category') else None)
        if job.get('restore_session'):policy.restore_session(job['restore_session'])
        receiver=FemtoReceiver(config,policy.epoch)
        if config['development']['stage2_navigation'].get('v3',{}).get('enabled'):
            stack=json.loads((out/'navigation_stack.json').read_text())
            stack.update(policy_class=type(policy).__name__,planner='v3_circular_2d_transit_committed_rectangular_entry',
                reverse_scope='stage3_retrace_exit_only',semantic_relevance='BLIP2_current_RGB_three_sectors',
                semantic_transport='bounded_async_source_attached',independent_control_process=False)
            write('navigation_stack.json',stack)
        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
            stack=json.loads((out/'navigation_stack.json').read_text())
            stack.update(policy_class=type(policy).__name__,planner='v4_circular_transit_and_short_straight_approach',task_goal_source='same_frame_SAM_mask_and_measured_depth',reverse_scope='executed_entry_and_transit_tail_only',semantic_relevance='BLIP2_current_RGB_three_sectors',independent_control_process=False,arrival_protocol='image_centered_near_target_v1',precise_surface_normal_required=False)
            write('navigation_stack.json',stack)
        (out/'rgb').mkdir();(out/'depth_mm').mkdir();(out/'depth_f32').mkdir();(out/'maps').mkdir();handover_s=None;stage2_since=None;last_status=None;leg_results=[];contacts=[];rows=[];decisions=[];frames=0;outcome='experiment_timeout';start_wall=time.time()
        def contact(headers,data):
            for h in headers:
                paths=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                if any(x.startswith(robot_root) for x in paths) and any(obstacle(x) for x in paths):contacts.append(paths)
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
        motion_log=(out/'motion_samples.jsonl').open('w') if motion_sensors is not None else None
        if motion_sensors is not None:motion_sensors.sample(0.)
        if hasattr(policy,'record_packet'):
            write('decision_record_schema.json',dict(schema='navigation_diagnostics_shared_fields_v1',
                reader='rgbd_v4.navigation_diagnostics.read_decisions',
                legacy_export='python -m rgbd_v4.navigation_diagnostics --input decisions.jsonl --output decisions_expanded.jsonl',
                actuator_packets_unchanged=True))
        with (out/'decisions.jsonl').open('w') as log:
            for tick in range(int(30*job['duration_s'])+1):
                t=tick/30;p,q,angle,v,w=state();true_rotation+=math.atan2(math.sin(angle-last_yaw),math.cos(angle-last_yaw));last_yaw=angle
                max_drift=max(max_drift,float(np.linalg.norm(p[:2]-origin[:2])))
                if contacts or box_hits(p[:2],angle):outcome='collision';break
                if tick%3==0:
                    await render();color=array(rgb.get_data())[...,:3].astype(np.uint8).copy();z=array(depth.get_data()).squeeze().astype(np.float32).copy()
                    valid=np.isfinite(z)&(z>=.25)&(z<=2.88);z[~valid]=np.nan
                    samples=motion_sensors.consume() if motion_sensors is not None else None
                    frame=NativeFrame(color,z,t,t,t,frames,samples)
                    if motion_log is not None:
                        motion_log.write(json.dumps(dict(sequence=frames,time_s=t,samples=samples))+'\n');motion_log.flush()
                    result=policy.step_native(frame,receiver.applied.copy())
                    if frames%5==0:save_map_snapshot(policy,out/'maps'/f'{frames:06d}.npz',frames)
                    if policy.target.fix is not None:
                        fix=policy.target.fix
                        result['measured_target']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in fix.items()}
                        result['measured_goal_se2']=policy.target.goal().tolist()
                    result['checker_reason']=policy.checker.last_reason
                    result['actual_semantic_calls']=detector.calls if detector else 0
                    result['elapsed_wall_s']=time.time()-start_wall;result['native_actuation']=True
                    archived=policy.record_packet(result) if hasattr(policy,'record_packet') else result
                    log.write(json.dumps(archived)+'\n');log.flush();decisions.append(result)
                    if not receiver.offer(result,t):raise RuntimeError('Receiver rejected a fresh policy packet')
                    Image.fromarray(color).save(out/'rgb'/f'{frames:06d}.png',compress_level=1)
                    mm=np.zeros(z.shape,np.uint16);mm[valid]=np.rint(z[valid]*1000).astype(np.uint16);Image.fromarray(mm).save(out/'depth_mm'/f'{frames:06d}.png',compress_level=1)
                    np.save(out/'depth_f32'/f'{frames:06d}.npy',z)
                    frames+=1
                    write('progress.json',{'status':'running','case':case['id'],'sim_s':t,'frames':frames,'stage':result['stage'],'policy_status':result['status'],'measured_rotation_rad':result['measured_panorama_rotation_rad'],'true_rotation_eval_only_rad':true_rotation})
                    if result['stage']>=2 and handover_s is None:handover_s=t
                    if result['stage']==2 and job['scope']=='startup':outcome='panorama_handover';break
                    # Nav3D owns progress/recovery budgets across status changes.
                    # Do not interrupt a certified observation with the old
                    # eight-second same-label watchdog.
                    if result['terminal'] and result['status']=='arrived_rgbd_confirmed' and case.get('warmup_category') and policy.leg==0:
                        evaluation=score_surface([*p[:2],angle],definitions[policy.category],config['robot']['collision_boxes_base'],result['status'],contacts)
                        leg_results.append({'category':policy.category,'outcome':result['status'],'sim_s':t,'evaluation':evaluation})
                        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
                            from evaluation.target_centered import score as score_v4
                            v4_leg_scores.append(dict(sim_s=t,**score_v4([*p[:2],angle],policy.category,v4_bounds[policy.category],v4_workareas[policy.category],config,result['status'],contacts)))
                        if config['development']['stage2_navigation'].get('operable'):
                            from evaluation.operable import geometry_score
                            operable_leg_scores.append(dict(sim_s=t,**geometry_score([*p[:2],angle],policy.category,v4_bounds[policy.category],v4_workareas[policy.category],definitions[policy.category],config,result['status'],contacts)))
                        write('continuous_handover_eval_only.json',{'source_evaluation':evaluation,'new_start_prior_added':False,'original_prior_anchor_retained':True,'GT_metric_not_input_to_policy':True,'teleport':False})
                        policy.set_goal(case['target']);receiver=FemtoReceiver(config,policy.epoch);last_status=None;stage2_since=None;result=dict(result,terminal=False)
                    if result['terminal']:outcome=result['status'];break
                feedback=motion_sensors.feedback() if motion_sensors is not None else (float(np.linalg.norm(v[:2])),float(w[2]))
                applied=receiver.tick(t,*feedback)
                robot.set_dof_velocity_targets([receiver.wheel_rates(applied)],dof_indices=dofs)
                rows.append([t,*p.tolist(),angle,*applied.tolist()])
                if motion_sensors is None:SM.step(steps=4,update_fabric=True)
                else:
                    for substep in range(4):
                        before_step=SM.get_simulation_time();SM.step(update_fabric=True)
                        assert_step(before_step,SM.get_simulation_time());motion_sensors.sample(t+(substep+1)/120)
                if tick%15==0:await app.next_update_async()
        if motion_log is not None:motion_log.close()
        robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
        for _ in range(120):SM.step(update_fabric=True)
        if hasattr(policy,'shutdown'):
            closed=policy.shutdown()
            write('semantic_shutdown.json',dict(worker_joined=closed))
        final_control_contract=validate_synchronous_execution(config)
        if final_control_contract['control_loop_pid']!=control_contract['control_loop_pid']:
            raise RuntimeError('Synchronous control ownership changed')
        write('control_execution.json',dict(final_control_contract,status='completed',control_ticks=len(rows)))
        np.save(out/'states_eval_only.npy',np.asarray(rows))
        np.savez_compressed(out/'final_voxel_map.npz',free_at=policy.grid.free_at,occupied=policy.grid.occupied,seen=policy.grid.seen,source_budget=policy.grid.source_budget,current_pose=policy.grid.current_pose,pose_budget=policy.grid.pose_budget,time_s=policy.grid.time,prior_anchor=policy.checker.anchor,
            dirty_map_cells=getattr(policy.grid,'dirty_mask',np.zeros_like(policy.grid.occupied)))
        policy.save_session(out/'saved_session')
        ep,eq,ey,ev,ew=state()
        final_score=score_surface([*ep[:2],ey],definitions[case['target']],config['robot']['collision_boxes_base'],outcome,contacts)
        if policy.category!=case['target']:
            final_score['strict_success']=False;final_score['practical_success']=False
        write('scoring_eval_only.json',task_score(final_score,leg_results,bool(case.get('warmup_category'))))
        if config['development']['stage2_navigation'].get('v4',{}).get('enabled'):
            from evaluation.target_centered import score as score_v4
            v4_final=score_v4([*ep[:2],ey],case['target'],v4_bounds[case['target']],v4_workareas[case['target']],config,outcome,contacts)
            v4_complete=not case.get('warmup_category') or bool(v4_leg_scores)
            write('v4_scoring_eval_only.json',dict(scoring_protocol='projected_3d_asset_bounds_audit_v1' if config['development']['stage2_navigation']['v4'].get('target_center_definition') else 'image_centered_near_target_v1',audit_only=bool(config['development']['stage2_navigation']['v4'].get('target_center_definition')),success=bool(v4_complete and policy.category==case['target'] and v4_final['success'] and all(s['success'] for s in v4_leg_scores)),source_completed=v4_complete,source_scores=v4_leg_scores,final_score=v4_final,GT_policy_input=False))
        if config['development']['stage2_navigation'].get('operable'):
            from evaluation.operable import geometry_score
            final_geometry=geometry_score([*ep[:2],ey],policy.category,v4_bounds[policy.category],v4_workareas[policy.category],definitions[policy.category],config,outcome,contacts)
            write('operable_geometry_eval_only.json',dict(scoring_protocol='workarea_front_aligned_v1',source_scores=operable_leg_scores,final_score=final_geometry,GT_policy_input=False,visible_working_region_review_required=True))
        save_map_snapshot(policy,out/'maps'/f'{frames-1:06d}.npz',frames-1)
        if True:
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
        result={'scope':'native_rgbd_nav3d_original36_development' if len(manifest['cases'])==36 else 'native_rgbd_nav3d_targeted_development','policy_revision':config['development']['stage2_navigation']['revision'],'case':case['id'],'outcome':outcome,'sim_seconds':t,'frames':frames,'contacts':contacts,'max_native_center_drift_m':max_drift,'native_rotation_rad_evaluation_only':true_rotation,'last_decision':decisions[-1] if decisions else None,'lidar_used':False,'GT_pose_or_scene_geometry_input_to_policy':False,'declared_start_rotation_prior_used':True,'user_authorized_cleared_start_departure_prior_used':True,'prior_written_to_camera_map':False,'native_startup_executions':1,'complete_navigation_executions':int(job['scope']=='navigation'),'semantic_detector_executed':detector is not None,'semantic_calls':detector.calls if detector else 0,'semantic_transport_wall_s':detector.wall_seconds if detector else 0,'panorama_handover_s':handover_s,'speed_rad_s':speed,'leg_results':leg_results,'wall_seconds':time.time()-began}
        write('result.json',result);write('completion_receipt.json',{'status':'complete','case':case['id'],'outcome':outcome,'source_time_clock':'synchronous simulation; inference pauses physical time','native_startup_executions':1,'complete_navigation_executions':int(job['scope']=='navigation')});write('progress.json',{'status':'complete','outcome':outcome})
    except Exception:
        write('failure.json',{'error':traceback.format_exc(),'wall_seconds':time.time()-began})
        write('progress.json',{'status':'infrastructure_failure','complete_navigation':False,
            'reason':'native_exception','failure_evidence':'failure.json'})
        print(traceback.format_exc(),flush=True)
    finally:app.post_quit()


import builtins
if not getattr(builtins,'_femto_native_startup_started',False):
    builtins._femto_native_startup_started=True;asyncio.ensure_future(run())
