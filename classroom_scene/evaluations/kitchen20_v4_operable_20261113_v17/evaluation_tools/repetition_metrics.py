"""Export actual trigger counts and timings when each frozen repetition ends."""
from pathlib import Path
import json,time
import numpy as np
PRIMARY=Path(__file__).resolve().parents[1]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    folders=[PRIMARY.with_name(PRIMARY.name+f'_repeat_{i:02d}') for i in [1,2]]
    pending=list(folders);began=time.monotonic()
    while pending:
        for out in pending.copy():
            folder=out/'runs/kitchen20_12/native/kitchen20_12'
            if not (folder/'result.json').exists():continue
            a=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
            keys=sorted(set().union(*(r['computation_timings_s'] for r in a)))
            stats={}
            for k in keys:
                v=np.array([r['computation_timings_s'].get(k,0.) for r in a])
                stats[k]=dict(mean_s=float(v.mean()),p95_s=float(np.quantile(v,.95)),maximum_s=float(v.max()))
            write(out/'computation_breakdown.json',dict(scope='actual_synchronous_simulation_computation_not_realtime',timings=stats))
            consensus={r['v4']['target_track']['association']['sequence'] for r in a
                if r['v4']['target_track'].get('association',{}).get('reason')=='same_instance_stopped_view_consensus_pending'}
            write(out/'actual_branch_coverage.json',dict(scope='actual_trigger_counts_not_all_component_acceptance',
                frames=len(a),normal_loop_queries_suspended_frames=sum(r['slam']['normal_loop_queries_suspended'] for r in a),
                graph_corrections=max(r['geometry_epoch'] for r in a),same_instance_consensus_pending_sources=sorted(consensus),
                map_correction_temporal_restore_native_triggered=any(r['geometry_epoch'] for r in a),
                components_with_zero_native_triggers_are_not_claimed_fully_native_validated=True))
            (out/'METRICS_READY').touch();print(out.name,flush=True);pending.remove(out)
        if time.monotonic()-began>14400:raise TimeoutError('Repetitions not complete')
        if pending:time.sleep(5)
if __name__=='__main__':main()
