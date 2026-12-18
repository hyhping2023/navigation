"""Real raw depth, original adapter versus exact bounded projection reuse."""
from pathlib import Path
import hashlib,importlib.util,json,sys,time
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2];B=H.with_name('depth_v2_arrival_region_20261106_v18')
sys.path[:0]=[str(R/'depth_method'),str(R/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
p=H/'before_source/depth_method/femto_dev/navigation.py'
spec=importlib.util.spec_from_file_location('femto_dev.original_adapter_cache_audit',p)
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
c=load_nav3d(R/'depth_method/config/femto_depth_v2_runtime_execution_v2.json')
a,b=old.NativeAdapter(c),NativeAdapter(c);rgb=np.zeros((720,1280,3),np.uint8);rows=[]
for trial in (1,2,3):
    folder=B/f'run_{trial:02d}/native/door_cold_start_09';decisions=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()]
    for q in (0,180,len(decisions)-1):
        path=folder/'depth_f32'/f'{q:06d}.npy';depth=np.load(path);t=decisions[q]['observation_time_s'];frame=NativeFrame(rgb,depth,t,t,t,q)
        for repeat in range(3):
            wall=time.perf_counter();cpu=time.process_time();before=a.project(frame)
            old_time=dict(wall_s=time.perf_counter()-wall,cpu_s=time.process_time()-cpu)
            wall=time.perf_counter();cpu=time.process_time();after=b.project(frame)
            new_time=dict(wall_s=time.perf_counter()-wall,cpu_s=time.process_time()-cpu)
            assert all(np.array_equal(x,y,equal_nan=True) for x,y in zip(before,after))
            rows.append(dict(trial=trial,sequence=q,repeat=repeat,old=old_time,new=new_time,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
result=dict(passed=True,real_frames=9,queries=27,repeated_queries=[r for r in rows if r['repeat']>0],all_queries=rows,
    old_adapter_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    current_adapter_sha256=hashlib.sha256((R/'depth_method/femto_dev/navigation.py').read_bytes()).hexdigest(),
    all_valid_pixels_equal=True,cache_capacity=2,cache_entries=len(b._projection_cache),
    cache_current_bytes=sum(array.nbytes for result in b._projection_cache.values() for array in result),
    new_native_navigation=0,new_models=0,scope='Camera projection arrays only. RGB content does not enter project(); no navigation score or feature reduction.')
(H/'adapter_cache_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['passed','real_frames','queries','cache_entries','cache_current_bytes']}))
