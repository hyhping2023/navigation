"""Three declared60s producer stalls, real protocol and fixture actuator writes."""
from pathlib import Path
import asyncio,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'depth_method'),str(R/'depth_method/tests'),str(R/'our_method')]
from rgbd_v2.control_process import ControlProcessClient
from rgbd_v2.native_pump import NativeActuationPump
from rgbd_v2.system import clock_domain
from femto_dev.stage2_nav3d import load_nav3d
from test_depth_v2_system import packet,PROFILE
plan=dict(trials=3,producer_stall_s=60.,automatic_retry=False,original_p99_limit_ms=150.,
    minimum_updates=10,window_s=.55,physical_driver=False,native_navigation=0,models=0,
    scope='Protocol+cooperative engine-thread fixture; recorded API writes, not physical wheels or native simulation.')
(H/'control_stress_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
results=[]
async def trial(index):
    folder=H/f'protocol_stress_{index:02d}';folder.mkdir()
    began=time.perf_counter();control=ControlProcessClient(folder/'control',load_nav3d(PROFILE),'task',
        [sys.executable],R/'depth_method/scripts/serve_depth_v2_control.py')
    pump=None;admission=None;error=None;start=end=captured=None;writes=[];ready_s=None
    try:
        deadline=time.perf_counter()+15.
        while not control.ready:
            if time.perf_counter()>deadline:raise TimeoutError('Original15s control readiness')
            await asyncio.sleep(.02)
        ready_s=time.perf_counter()-began
        def state():return np.zeros(3),np.array([1,0,0,0]),0.,np.zeros(3),np.zeros(3)
        pump=NativeActuationPump(control,state,lambda rates:writes.append((time.perf_counter(),np.asarray(rates).tolist())),lambda:None)
        pump.start();await asyncio.sleep(.08)
        captured=time.perf_counter();source=dict(packet(captured),source_clock_domain=clock_domain())
        admission=await control.offer_async(source)
        start=time.perf_counter();await asyncio.sleep(plan['producer_stall_s']);end=time.perf_counter();pump.check()
    except Exception:error=traceback.format_exc()
    finally:
        if pump is not None:
            try:await pump.halt()
            except Exception:
                if error is None:error=traceback.format_exc()
        control.close()
    rows=[] if pump is None else pump.rows
    (folder/'actuator_writes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    active=[row for row in rows if start is not None and start<row['wall_monotonic_s']<end]
    stamps=np.asarray([row['wall_monotonic_s'] for row in active]);gaps=np.diff(stamps)
    counts=[int(((stamps>=s)&(stamps<s+.55)).sum()) for s in stamps if s+.55<=stamps[-1]]
    p99=None if not len(gaps) else float(np.percentile(gaps,99)*1000)
    too_late=[] if captured is None else [row for row in rows if any(row['applied_vw']) and row['wall_monotonic_s']>captured+.2+4/30]
    result=dict(trial=index,error=error,readiness_wall_s=ready_s,admission=admission,
        measured_stall_s=None if start is None or end is None else end-start,
        actual_fixture_API_writes=len(active),minimum_updates_in_complete_550ms_window=min(counts) if counts else None,
        interval_p99_ms=p99,interval_max_ms=None if not len(gaps) else float(gaps.max()*1000),
        expired_nonzero_writes=len(too_late),zero_API_write_confirmed=bool(pump is not None and pump.zero_write_confirmed),
        no_thread_crossing=all(row['engine_thread_id']==pump.owner_thread for row in rows) if pump else False,
        worker_stopped=control.process.poll() is not None,physical_driver=False)
    result['passed']=bool(error is None and admission and admission['accepted'] and p99 is not None and p99<150 and counts and min(counts)>=10 and not too_late and result['zero_API_write_confirmed'])
    return result
for index in (1,2,3):
    result=asyncio.run(trial(index));results.append(result)
    (H/'control_stress_progress.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(result),flush=True)
result=dict(plan=plan,trials=results,passed=all(r['passed'] for r in results),real_time_accepted=False,new_native_navigation=0,new_models=0)
(H/'control_stress_result.json').write_text(json.dumps(result,indent=2)+'\n')
sys.exit(0 if result['passed'] else 1)
