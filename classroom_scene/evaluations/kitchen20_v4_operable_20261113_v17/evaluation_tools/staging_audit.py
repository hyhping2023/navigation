"""Compare actual goal changes, without treating a predicted view as evidence."""
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def rows(folder):return [json.loads(s) for s in (folder/'runs/kitchen20_12/native/kitchen20_12/decisions.jsonl').open()]

def metrics(folder,validate=False):
    data=rows(folder);issues=[];legs=[]
    previous={};events={};commits={};reconnects=[]
    for r in data:
        v=r['v4'];formal=v.get('formal_staging_region');leg=r['leg']
        if formal:
            key=(leg,formal['plan_id']);revision=r['slam'].get('correction_revision',0)
            if key in previous:
                old,old_revision=previous[key]
                if revision==old_revision and (np.linalg.norm(np.array(old['center'])-formal['center'])>1e-7 or
                        abs(np.remainder(old['yaw']-formal['yaw']+np.pi,2*np.pi)-np.pi)>1e-7):
                    issues.append(dict(sequence=r['observation_sequence'],reason='same_plan_moved_without_graph_correction'))
                if old['source_time_s']!=formal['source_time_s']:
                    issues.append(dict(sequence=r['observation_sequence'],reason='commitment_source_restamped'))
            previous[key]=(formal,revision);commits.setdefault(key,dict(leg=leg,first_seen_s=r['observation_time_s'],**formal))
        for event in v.get('staging_plan_events',[]):
            events[(leg,event['event'],event['time_s'],event.get('plan_id'))]=dict(leg=leg,**event)
        if r['status']=='v4_reconnect_route_from_current_pose':
            item=dict(time_s=r['observation_time_s'],leg=leg,formal=formal,view=v.get('observation_waypoint'))
            reconnects.append(item)
        path=v.get('transit_path')
        if validate and v.get('transit_role')=='target' and path and formal and not v.get('view_correction'):
            if np.linalg.norm(np.asarray(path[-1])[:2]-formal['center'])>1e-7:
                issues.append(dict(sequence=r['observation_sequence'],reason='route_does_not_end_at_committed_goal'))
    for leg in sorted({r['leg'] for r in data}):
        a=[r for r in data if r['leg']==leg];goals=[];previous_goal=None
        for r in a:
            region=r['v4'].get('staging_region')
            if region and region.get('center') is not None:
                point=tuple(np.round(region['center'],7))
                if point!=previous_goal:
                    goals.append(dict(time_s=r['observation_time_s'],point=list(point),
                        purpose=region.get('purpose','legacy_combined_staging_or_view'),status=r['status']))
                    previous_goal=point
        legs.append(dict(leg=leg,category=a[0]['goal_category'],route_goals=goals,route_goal_count=len(goals),
            formal_commit_count=sum(k[0]==leg for k in commits),
            lateral_moves=sum(r['status']=='v4_lateral_staging_observation_selected' for r in a),
            separate_outward_moves=sum(r['status'] in ('v4_widen_pending_view','v4_widen_staging_view') for r in a)))
    return dict(report=folder.name,sim_seconds=read(folder/'runs/kitchen20_12/native/kitchen20_12/result.json')['sim_seconds'],
        legs=legs,committed_plans=list(commits.values()),events=list(events.values()),
        soft_reconnects=reconnects,issues=issues,passed=not issues)

def main():
    current=metrics(OUT,True)
    parents=[OUT.with_name('kitchen20_v4_operable_20261113_v16'+suffix) for suffix in ['', '_repeat_01','_repeat_02']]
    comparison=dict(scope='actual_recorded_goal_changes_not_controlled_wallclock_speedup',
        current=current,previous=[metrics(p) for p in parents],prediction_is_not_identity_or_free_space=True)
    (OUT/'staging_plan_audit.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2)+'\n')
    assert current['passed'],current['issues']
    print(json.dumps(dict(passed=True,legs=current['legs']),ensure_ascii=False))

if __name__=='__main__':main()
