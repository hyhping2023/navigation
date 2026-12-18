"""Actual v19 observation arbitration and metric readiness, without new inference."""
from collections import Counter
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
def read(path):return json.loads(path.read_text())
def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    nonmetric=[];bad=[];ready=[];geometry=[];seen=set()
    observation_statuses={'v18_brake_for_complete_view','v18_wait_for_stopped_complete_view',
                          'v18_observation_action_selected','v18_turn_toward_cropped_target',
                          'v18_view_retreat'}
    for r in rows:
        target=r['v4']['target_track'];view=target.get('latest_view')
        if r['stage']!=2:continue
        if view and view.get('metric_ready'):ready.append(r)
        if target.get('source_sequence') is None and view and not view.get('metric_ready',False):
            nonmetric.append(r)
            if r['status'] in observation_statuses:bad.append(r['observation_sequence'])
        for event in r['v4'].get('geometry_events',[]):
            key=(r['leg'],event['revision'])
            if key not in seen:geometry.append(dict(leg=r['leg'],**event));seen.add(key)
    actions=Counter('forward' if r['command_vw'][0]>0 else 'reverse' if r['command_vw'][0]<0
                    else 'turn' if r['command_vw'][1] else 'stop' for r in nonmetric)
    receipts=[read(p) for p in (CASE/'inference').glob('*.receipt.json')]
    result=dict(passed=not bad,scope='Actual recorded v19 decisions, no counterfactual trajectory.',
                navigation_runs_from_audit=0,model_calls_from_audit=0,
                nonmetric_observation_decision_frames=len(nonmetric),nonmetric_actions=dict(actions),
                unexpected_nonmetric_stop_frames=len(bad),unexpected_sequences=bad,
                metric_ready_decision_frames=len(ready),first_metric_ready_s=None if not ready else ready[0]['observation_time_s'],
                first_geometry_commit_s=None if not geometry else geometry[0]['time_s'],geometry_commits=geometry,
                target_categories=dict(Counter(r['category'] for r in receipts)),
                explanation='Map/localization/route stops remain valid. Only the removed observation-confirmation override is prohibited without a metric candidate.')
    (OUT/'range_behavior_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='geometry_commits'}))
    assert result['passed']

if __name__=='__main__':main()
