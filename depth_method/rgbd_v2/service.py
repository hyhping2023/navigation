"""One process owns SLAM, measured mapping and task state; no driver access."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
from femto_dev.navigation import NativeFrame
from femto_dev.inference import FileSemanticDetector
from femto_dev.stage2_nav3d_recording import save_map_snapshot
from .full_policy import DepthV2SystemPolicy
from .system import atomic_json,clock_domain


def serve(folder):
    folder=Path(folder);root=folder.parent;policy=None;archive=None
    try:
        job=json.loads((folder/'worker_config.json').read_text())
        root=Path(job.get('archive_root',root));artifact=Path(job.get('artifact_folder',folder))
        if job['clock_domain']!=clock_domain():raise ValueError('Capture and worker clock domains differ')
        detector=FileSemanticDetector(root/'inference') if job['detector'] else None
        policy=DepthV2SystemPolicy(job['config'],job['category'],detector)
        runtime=job['config']['development']['stage2_navigation']['depth_v2'].get('runtime_execution',{})
        if runtime.get('asynchronous_map_archive',False):
            from .archive_queue import BoundedArchive
            archive=BoundedArchive(runtime.get('archive_queue_capacity',8))
        active_source={}
        if runtime.get('early_execution_publication',False):
            def publish_execution(packet):
                source=active_source['source']
                if packet['epoch']!=source['task_epoch'] or packet['observation_sequence']!=source['sequence']:
                    raise RuntimeError('Execution source differs from current certified frame')
                packet.update(observation_wall_monotonic_s=source['capture_wall_s'],
                    decision_wall_monotonic_s=time.perf_counter(),source_clock_domain=source['clock_domain'])
                atomic_json(folder/'latest_execution.json',packet)
            policy.execution_sink=publish_execution
        if job.get('restore_session'):policy.restore_session(job['restore_session'])
        policy.epoch=job['epoch']
        processed=-1;last_time=-1.;skipped=0;last_goal_epoch=policy.epoch
        (root/'maps').mkdir(exist_ok=True)
        atomic_json(folder/'ready.json',dict(clock_domain=clock_domain(),epoch=policy.epoch))
        if artifact!=folder:atomic_json(artifact/'ready.json',dict(clock_domain=clock_domain(),epoch=policy.epoch))
        with (artifact/'processed_decisions.jsonl').open('w') as log:
            while not (folder/'STOP').exists():
                goal_path=folder/'goal_request.json'
                if goal_path.exists():
                    goal=json.loads(goal_path.read_text())
                    if goal['epoch']!=last_goal_epoch:
                        policy.set_goal(goal['category']);policy.epoch=goal['epoch'];last_goal_epoch=policy.epoch
                path=folder/'latest_frame.json'
                if not path.exists():time.sleep(.005);continue
                source=json.loads(path.read_text());seq=source['sequence']
                if seq<=processed or source['task_epoch']!=policy.epoch:time.sleep(.005);continue
                if source['clock_domain']!=clock_domain() or source['time_s']<=last_time:
                    raise ValueError('Non-causal source or incompatible capture clock')
                rgb_path=root/'rgb'/f'{seq:06d}.png';depth_path=root/'depth_f32'/f'{seq:06d}.npy'
                if job.get('hot_frame_transport',False):
                    from .frame_transport import read_frame
                    arrays=read_frame(folder,source)
                    if arrays is None:continue
                    color,depth=arrays
                else:color,depth=np.asarray(Image.open(rgb_path).convert('RGB')),np.load(depth_path)
                frame=NativeFrame(color,depth,
                                  source['time_s'],source['time_s'],source['time_s'],int(seq))
                source_rgb_digest=hashlib.sha256(np.ascontiguousarray(color).tobytes()).hexdigest() if job.get('hot_frame_transport',False) else None
                source_depth_digest=hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest() if job.get('hot_frame_transport',False) else None
                skipped+=max(0,seq-processed-1);processed=seq;last_time=source['time_s']
                active_source['source']=source
                packet=policy.step_native(frame,source['applied_vw'])
                # Preserve the timestamp recorded before capture by the driver.
                # Policy ingress and inference completion do not renew it.
                packet['policy_ingress_wall_monotonic_s']=packet['observation_wall_monotonic_s']
                packet['observation_wall_monotonic_s']=source['capture_wall_s']
                packet['decision_wall_monotonic_s']=time.perf_counter()
                packet['system_capture_age_s']=packet['decision_wall_monotonic_s']-source['capture_wall_s']
                packet['source_clock_domain']=source['clock_domain']
                packet['dropped_source_frames']=skipped
                packet['source_rgb_sha256']=source_rgb_digest or hashlib.sha256(rgb_path.read_bytes()).hexdigest()
                packet['source_depth_sha256']=source_depth_digest or hashlib.sha256(depth_path.read_bytes()).hexdigest()
                packet['source_artifact_hash_scope']='canonical_numpy_array_bytes' if job.get('hot_frame_transport',False) else 'archived_file_bytes'
                packet['actual_semantic_calls']=0 if detector is None else detector.calls
                packet['checker_reason']=policy.checker.last_reason
                packet['source_time_clock']='capture_clock_with_continuous_physics_and_separate_inference_process'
                packet['category']=policy.category
                if policy.target.fix is not None:
                    packet['measured_target']={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in policy.target.fix.items()}
                    packet['measured_goal_se2']=policy.target.goal().tolist()
                atomic_json(folder/'latest_result.json',packet)
                log.write(json.dumps(packet)+'\n');log.flush()
                interval=policy.system.get('map_snapshot_interval_frames',5)
                if (interval>0 and seq%interval==0) or packet['terminal']:
                    if archive is None:save_map_snapshot(policy,root/'maps'/f'{seq:06d}.npz',seq)
                    else:
                        from femto_dev.stage2_nav3d_recording import snapshot_arrays
                        archive.submit(np.savez_compressed,root/'maps'/f'{seq:06d}.npz',**snapshot_arrays(policy,seq))
                atomic_json(folder/'progress.json',dict(processed_sequence=seq,stage=policy.stage,
                    status=packet['status'],source_age_s=packet['system_capture_age_s'],dropped_source_frames=skipped))
            if archive is not None:archive.close()
            if policy.previous_pose is not None:
                # One complete final diagnostic, after control has stopped.
                # Execution-only rejections do not contain a full gap inventory.
                optimization=policy.checker.optimization
                if optimization.get('complete_shutdown_diagnostic',False):
                    policy.checker.assess(policy.grid.current_pose)
                policy.save_session(root/'saved_session')
                save_map_snapshot(policy,root/'maps'/f'{processed:06d}.npz',processed)
                np.savez_compressed(root/'final_voxel_map.npz',free_at=policy.grid.free_at,occupied=policy.grid.occupied,
                    seen=policy.grid.seen,source_budget=policy.grid.source_budget,current_pose=policy.grid.current_pose,
                    pose_budget=policy.grid.pose_budget,time_s=policy.grid.time,prior_anchor=policy.checker.anchor)
            atomic_json(folder/'completion.json',dict(processed_sequence=processed,skipped_frames=skipped,
                semantic_calls=0 if detector is None else detector.calls,stopped=True))
    except Exception:
        atomic_json(folder/'worker_failure.json',dict(error=traceback.format_exc()))
        raise
    finally:
        try:
            if archive is not None:archive.close()
        finally:
            if policy is not None:policy.shutdown()
