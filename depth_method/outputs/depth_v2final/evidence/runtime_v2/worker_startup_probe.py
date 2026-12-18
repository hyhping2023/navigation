"""Three fresh camera workers: original20s ready bound, zero-command fixture."""
from pathlib import Path
import json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'depth_method'),str(R/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.system import NavigationWorkerClient
config=load_nav3d(R/'depth_method/config/femto_depth_v2_runtime_execution_v2.json')
results=[]
for trial in (1,2,3):
    root=H/f'cold_worker_{trial:02d}';root.mkdir();client=None;error=None;ready_s=None;full=None;execution=None
    began=time.perf_counter()
    try:
        client=NavigationWorkerClient(root/'system',config,'board',[sys.executable],R/'depth_method/scripts/serve_depth_v2_system.py')
        deadline=began+20.
        while not (root/'system/ready.json').exists():
            client.poll()
            if time.perf_counter()>deadline:raise TimeoutError('Original20s worker readiness limit')
            time.sleep(.01)
        ready_s=time.perf_counter()-began
        captured=time.perf_counter()
        client.submit(0,0.,captured,[0.,0.],np.zeros((720,1280,3),np.uint8),np.full((512,512),1.6,np.float32))
        frame_deadline=time.perf_counter()+10.
        while full is None or execution is None:
            if execution is None:execution=client.poll_execution()
            if full is None:full=client.poll()
            if time.perf_counter()>frame_deadline:raise TimeoutError('First zero-frame processing')
            time.sleep(.005)
        assert execution['epoch']==full['epoch']==client.epoch
        assert execution['command_vw']==full['command_vw']==[0.,0.]
        assert execution['observation_wall_monotonic_s']==full['observation_wall_monotonic_s']==captured
        assert execution['decision_wall_monotonic_s']<=full['decision_wall_monotonic_s']
    except Exception:error=traceback.format_exc()
    finally:
        if client is not None:client.close()
    result=dict(trial=trial,ready_wall_s=ready_s,error=error,passed=error is None,
        execution_before_full_report_s=None if execution is None or full is None else full['decision_wall_monotonic_s']-execution['decision_wall_monotonic_s'],
        execution_message_bytes=None if execution is None else len(json.dumps(execution)),
        full_report_bytes=None if full is None else len(json.dumps(full)),new_native_navigation=0,new_model_calls=0)
    results.append(result);print(json.dumps(result),flush=True)
    (H/'worker_startup_progress.json').write_text(json.dumps(results,indent=2)+'\n')
(H/'worker_startup_result.json').write_text(json.dumps(dict(trials=results,passed=all(r['passed'] for r in results),automatic_retry=False,scope='Fresh process, existing OS/library caches not flushed; full candidate config, detector disabled, synthetic blank first frame, no motion/model/native navigation.'),indent=2)+'\n')
sys.exit(0 if all(r['passed'] for r in results) else 1)
