"""Full post-run diagnosis of the new native sources, with no actuation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.system_audit import RecordedGraph


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def run(root):
    out=root/'complete_causal_diagnosis';out.mkdir(exist_ok=False)
    frozen=json.loads((root/'native_round/frozen_source_sha256.json').read_text())
    differences=[name for name,digest in frozen.items() if sha(ROOT/name)!=digest]
    if differences:raise ValueError('Diagnostic runtime differs from native frozen source: '+repr(differences))
    cases=[]
    for name in ['door_cold_start_05','workarea_random_cold_start_06']:
        folder=root/'native_round/native'/name
        config=json.loads((folder/'derived_config.json').read_text())
        # More diagnostic time/records after stopping, never a runtime lease.
        settings=config['development']['stage2_navigation']['depth_v2']
        settings['traversability']['soft_query_budget_s']=30.
        settings['traversability']['maximum_audit_records']=4096
        graph=RecordedGraph();grid=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
        rows=[json.loads(line) for line in (folder/'system/processed_decisions.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['tracking']['tracked']];inputs={};began=perf_counter()
        for path in [folder/'derived_config.json',folder/'system/processed_decisions.jsonl']:
            inputs[str(path.relative_to(ROOT))]=sha(path)
        for ordinal,row in enumerate(rows):
            graph.update(row['slam']);seq=row['observation_sequence'];stamp=row['observation_time_s']
            rp=folder/'rgb'/f'{seq:06d}.png';dp=folder/'depth_f32'/f'{seq:06d}.npy'
            inputs[str(rp.relative_to(ROOT))]=sha(rp);inputs[str(dp.relative_to(ROOT))]=sha(dp)
            raw=NativeFrame(np.asarray(Image.open(rp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
            grid.integrate(adapter.aligned_depth_grid(raw),row['estimated_pose_se2'])
            if ordinal%25==0:print(json.dumps({'case':name,'replayed':ordinal+1}),flush=True)
        checker=DepthV2Checker(grid,settings);checker.anchor=np.asarray(rows[-1]['prior_anchor_se2'])
        report=checker.assess(rows[-1]['estimated_pose_se2']);diagnosis=checker.diagnostic(report)
        result=dict(case=name,scope='post_stop_full_diagnosis_same_new_native_sources_not_new_execution',
            tracked_sources=len(rows),sequence=rows[-1]['observation_sequence'],
            observation_time_s=rows[-1]['observation_time_s'],runtime_soft_budget_s=1.,diagnostic_soft_budget_s=30.,
            diagnostic_record_limit=4096,diagnosis=diagnosis,index=grid.height_slices.stats(),
            elapsed_wall_s=perf_counter()-began,inputs_sha256=inputs,native_executions=0,
            unknown_filled=False,error_shrunk=False,ground_truth_used=False)
        write(out/(name+'.json'),result);cases.append(result)
    write(out/'audit.json',dict(cases=cases,frozen_runtime_source_differences=differences,
        runtime_source_files=len(frozen),native_executions=0,script_sha256=sha(Path(__file__).resolve())))
    print(json.dumps({'done':str(out)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root.resolve())
