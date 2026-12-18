"""Alternated frozen-v1/v2 queries on the same old measured RGB-D timeline."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(Path(__file__).resolve().parent)]
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from femto_dev.stage2_nav3d import load_nav3d
from audit_depth_v2_traversability import RecordedGraph


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);loaded=importlib.util.module_from_spec(spec)
    sys.modules[name]=loaded;spec.loader.exec_module(loaded);return loaded


def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def run(output,before,profile,source):
    output.mkdir(exist_ok=False)
    old_layers=module('rgbd_v2._benchmark_v1_layers',before/'depth_method/rgbd_v2/layered_map.py')
    old_adapter=module('rgbd_v2._benchmark_v1_adapter',before/'depth_method/rgbd_v2/legacy_adapter.py')
    old_proofs=module('rgbd_v2._benchmark_v1_required',before/'depth_method/rgbd_v2/traversability.py')
    old_adapter.LayeredMap=old_layers.LayeredMap;old_adapter.Snapshot=old_layers.Snapshot
    inputs={};cases=[]
    def remember(p):inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [profile,Path(__file__).resolve(),before/'depth_method/rgbd_v2/layered_map.py',
              before/'depth_method/rgbd_v2/legacy_adapter.py',before/'depth_method/rgbd_v2/traversability.py']:
        remember(p)
    for name in ['door_cold_start_05','workarea_random_cold_start_06']:
        folder=source/name;config=json.loads((folder/'derived_config.json').read_text());candidate=load_nav3d(profile)
        config['robot']=candidate['robot'];config['mapping']['z_min_m']=candidate['mapping']['z_min_m']
        config['development']['stage2_navigation']['depth_v2']=candidate['development']['stage2_navigation']['depth_v2']
        graph=RecordedGraph();grid=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
        rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['tracking']['tracked']];integration=[]
        for p in [folder/'decisions.jsonl',folder/'derived_config.json']:remember(p)
        for ordinal,row in enumerate(rows):
            seq=row['observation_sequence'];stamp=row['observation_time_s'];graph.update(row['slam'])
            rp=folder/'rgb'/f'{seq:06d}.png';dp=folder/'depth_f32'/f'{seq:06d}.npy'
            remember(rp);remember(dp)
            frame=NativeFrame(np.asarray(Image.open(rp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
            began=perf_counter();grid.integrate(adapter.aligned_depth_grid(frame),row['estimated_pose_se2'])
            integration.append(perf_counter()-began)
            if ordinal%10==0:print(json.dumps({'case':name,'processed':ordinal+1}),flush=True)
        pose=np.asarray(rows[-1]['estimated_pose_se2']);anchor=rows[-1]['prior_anchor_se2'];settings=config['development']['stage2_navigation']['depth_v2']
        trials=[]
        for repeat in range(5):
            for variant in (['v1','v2'] if repeat%2==0 else ['v2','v1']):
                checker=(old_adapter.DepthV2Checker(grid,settings) if variant=='v1' else DepthV2Checker(grid,settings))
                if variant=='v1':checker.required=old_proofs.RequiredVolumeAssessment(checker)
                checker.anchor=None if anchor is None else np.asarray(anchor)
                began=perf_counter();checker.sync();sync=perf_counter()-began
                began=perf_counter()
                report=(checker.assess(pose) if variant=='v1' else checker.assess_execution(pose))
                query=perf_counter()-began
                trials.append(dict(repeat=repeat,variant=variant,sync_s=sync,query_s=query,valid=bool(report['valid']),
                    reason=report['reason'],assessment_complete=report.get('assessment_complete',True),
                    heading_mask_builds=checker.layers.stats()['oriented_mask_builds']))
        assert not any(t['valid'] for t in trials),'The known measured uncertainty blocker must veto both versions'
        assert len({t['reason'] for t in trials})==1
        # Full final diagnosis uses the new version, with the original budget.
        checker=DepthV2Checker(grid,settings);checker.anchor=None if anchor is None else np.asarray(anchor)
        full=checker.assess(pose)
        case=dict(case=name,original_tracked_frames=len(rows),last_sequence=rows[-1]['observation_sequence'],
            trials=trials,validity_agreement=True,full_diagnosis=checker.diagnostic(full),
            integration_s_new_only=integration,new_only_integration_is_not_speed_comparison=True)
        for variant in ['v1','v2']:
            selected=[t for t in trials if t['variant']==variant]
            case[variant]={'sync_median_ms':float(np.median([t['sync_s'] for t in selected])*1000),
                'query_median_ms':float(np.median([t['query_s'] for t in selected])*1000),
                'sync_plus_query_median_ms':float(np.median([t['sync_s']+t['query_s'] for t in selected])*1000)}
        case['rejection_query_reduction_fraction']=1-case['v2']['query_median_ms']/case['v1']['query_median_ms']
        cases.append(case);write(output/(name+'.json'),case)
    result=dict(scope='component_queries_on_same_old_causal_timelines_not_native_or_end_to_end_speed',
        original_capture_geometry_mm=60,counterfactual_nominal_geometry_mm=20,native_executions=0,
        repetitions_per_variant_per_case=5,order='alternating',
        source_index_shared_identical_between_variants=True,full_v1_query_compared_to_v2_execution_rejection=True,
        both_rejected_results_not_success_certificates=True,cases=cases,inputs_sha256=inputs)
    write(output/'benchmark.json',result);print(json.dumps({'done':str(output)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--before',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--source',type=Path,
        default=ROOT/'depth_method/outputs/depth_v2_system_20261101_v1/native_round_v2/native')
    a=p.parse_args();run(a.output.resolve(),a.before.resolve(),a.config.resolve(),a.source.resolve())
