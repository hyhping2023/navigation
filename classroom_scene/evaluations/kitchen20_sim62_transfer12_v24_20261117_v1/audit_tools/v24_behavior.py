"""Audit recorded v24 geometry provenance and receiver-applied action budgets."""
from collections import Counter
import numpy as np

def audit(rows, case):
    from workarea_provenance import WorkareaAudit
    workarea=WorkareaAudit(rows,case)
    by_seq={r['observation_sequence']:r for r in rows}
    issues=[];events=[];pairs=[];commits=[];applications=[];surfaces=[]
    seen_events=set();seen_pairs=set();seen_commits=set();seen_actions=set();seen_surfaces=set()
    versions={};counts={}
    def check(kind,sequence,checks):
        if not all(checks.values()):issues.append(dict(kind=kind,sequence=sequence,checks=checks))
        return all(checks.values())
    def stopped_pair(seqs,leg,now):
        q=[by_seq[s] for s in seqs if s in by_seq]
        valid=len(seqs)==len(q)==len(set(seqs))==2
        checks=dict(two_distinct_sources=valid,causal=valid and max(seqs)<=now,
            same_leg=valid and all(p['leg']==leg for p in q),
            stopped=valid and all(np.max(np.abs(p['receiver_applied_vw']))<=.005 for p in q),
            independently_spaced=valid and .2-1e-8<=q[-1]['observation_time_s']-q[0]['observation_time_s']<=2.+1e-8)
        if valid:
            d=np.array(q[1]['estimated_pose_se2'])-q[0]['estimated_pose_se2']
            checks['stationary_pose']=bool(np.linalg.norm(d[:2])<=.01+1e-8 and abs(np.arctan2(np.sin(d[2]),np.cos(d[2])))<=.01+1e-8)
        return checks,q
    complete_mask=workarea.complete
    for r in rows:
        seq=r['observation_sequence'];leg=r['leg'];v=r['v4'];stamp=r['observation_time_s']
        version=v.get('geometry_version',0)
        check('geometry_version',seq,dict(monotonic=version>=versions.get(leg,0)))
        versions[leg]=version
        for event in v.get('geometry_events',[]):
            key=(leg,event['version'])
            if key in seen_events:continue
            seen_events.add(key)
            valid=check('geometry_event',seq,dict(causal=event['time_s']<=stamp,
                recognized=event['reason'] in ('complete_target_geometry_changed','associated_front_geometry_changed'),
                version_current_or_prior=0<event['version']<=version,
                target_revision_current_or_prior=event['target_revision']<=v['target_track'].get('geometry_revision',0)))
            events.append(dict(leg=leg,event=event,passed=valid))
        a=v['target_track'].get('association',{})
        if a.get('reason') in ('stopped_complete_pair_committed','stopped_faucet_pair_committed'):
            seqs=a['confirmation_sequences'];key=(leg,tuple(seqs))
            if key not in seen_commits:
                seen_commits.add(key);checks,q=stopped_pair(seqs,leg,seq)
                checks.update(complete_workarea_and_raw_ancestor_provenance=all(complete_mask(s) for s in seqs),
                    original_times=a['confirmation_times_s']==[p['observation_time_s'] for p in q],
                    within_stopped_window=all(p['observation_time_s']>=a['observation_window_s'] for p in q))
                commits.append(dict(leg=leg,sequences=seqs,checks=checks,passed=check('complete_geometry_commit',seq,checks)))
        local=v.get('local_surface_edge',{})
        if local.get('reason')=='stopped_surface_edge_pair':
            seqs=local['sequences'];key=(leg,tuple(seqs))
            if key not in seen_pairs:
                seen_pairs.add(key);checks,q=stopped_pair(seqs,leg,seq)
                checks['original_source_time']=bool(q and local['source_time_s']==q[-1]['observation_time_s'])
                pairs.append(dict(leg=leg,sequences=seqs,checks=checks,passed=check('stopped_front_pair',seq,checks)))
        edge=v.get('workarea_edge',{});assoc=edge.get('surface_association',{})
        if assoc.get('valid'):
            key=(leg,assoc['current_sequence'],assoc['semantic_sequence'])
            if key not in seen_surfaces:
                seen_surfaces.add(key);src=by_seq.get(assoc['semantic_sequence']);dep=by_seq.get(assoc['current_sequence'])
                checks=dict(causal=assoc['semantic_sequence']<=assoc['current_sequence']<=seq,
                    actual_source_times=bool(src and dep and assoc['semantic_time_s']==src['observation_time_s'] and assoc['current_time_s']==dep['observation_time_s']),
                    source_age_preserved=abs(assoc['semantic_age_s']-(assoc['current_time_s']-assoc['semantic_time_s']))<1e-7,
                    original_semantic_workarea_provenance=workarea.surface_valid(assoc['semantic_sequence']),
                    same_category=assoc['category']==r['goal_category'],
                    current_target_surface_points=assoc['associated_points']>=40 and assoc['source_points']>0,
                    no_restamp=assoc['semantic_time_restamped'] is False,
                    not_free_space=assoc['free_space_authority'] is False)
                surfaces.append(dict(leg=leg,evidence=assoc,passed=check('associated_surface_source',seq,checks),checks=checks))
        recovery=v['recovery']
        for e in recovery.get('events',[]):
            if e['event']!='applied':continue
            key=(leg,e['action_id'])
            if key in seen_actions:continue
            seen_actions.add(key)
            actual=next((q for q in rows if q['leg']==leg and abs(q['observation_time_s']-e['applied_s'])<1e-8),None)
            previous=None if actual is None else by_seq.get(actual['observation_sequence']-1)
            cmd=np.asarray([0.,0.] if previous is None else previous['command_vw'])
            applied=np.asarray([0.,0.] if actual is None else actual['receiver_applied_vw'])
            axis=0 if cmd[0]!=0 else 1
            previous_action={} if previous is None else (previous['v4']['recovery'].get('active') or {})
            checks=dict(causal=e['selected_s']<=e['issued_s']<e['applied_s']<=stamp,
                request_certified=bool(previous and previous['all_early_brakes_certified'] and np.any(cmd)),
                matching_action=previous_action.get('id')==e['action_id'] and previous_action.get('kind')==e['action'],
                matching_actual_feedback=bool(applied[axis]*cmd[axis]>0 and abs(applied[axis])>.005),
                correct_basis=e['budget_basis']=='receiver_applied_nonzero_command_after_certified_request')
            applications.append(dict(leg=leg,event=e,command=cmd.tolist(),applied=applied.tolist(),checks=checks,passed=check('actual_recovery_charge',seq,checks)))
        charged=sum(k[0]==leg for k in seen_actions)
        check('recovery_budget',seq,dict(actual_application_count=recovery['attempts']==charged,
            bounded=0<=recovery['attempts']<=recovery['maximum_attempts']==3,
            correct_basis=recovery['budget_basis']=='receiver_applied_nonzero_command'))
        counts[leg]=recovery['attempts']
    episodes=[]
    ids={(r['leg'],a['id']) for r in rows if (a:=r['v4']['recovery'].get('active')) and a['kind']=='view_turn'}
    for leg,action_id in sorted(ids):
        active=[r for r in rows if r['leg']==leg and (r['v4']['recovery'].get('active') or {}).get('id')==action_id]
        applied=[e for e in applications if e['leg']==leg and e['event']['action_id']==action_id]
        finishes=[]
        for r in rows:
            if r['leg']!=leg:continue
            for e in r['v4']['recovery'].get('events',[]):
                if e['event']=='finished' and e['action_id']==action_id and e not in finishes:finishes.append(e)
        issued=next((r['v4']['recovery']['active']['issued_s'] for r in active if r['v4']['recovery']['active']['issued_s'] is not None),None)
        end=next((r for r in rows if finishes and r['leg']==leg and abs(r['observation_time_s']-finishes[0]['time_s'])<1e-8),None)
        checks=dict(single_application_charge=len(applied)<=1,
            rotational_commands_only=all(abs(r['command_vw'][0])<1e-9 and abs(r['command_vw'][1])<=.2+1e-8 for r in active),
            one_finish_event=len(finishes)<=1,
            original_whole_episode_bound=issued is None or (end or active[-1])['observation_time_s']-issued<=24.+1e-7)
        if finishes and finishes[0]['reason']=='observation_view_restored':
            view=end['v4']['target_track']['latest_view']
            checks.update(restored_from_fresh_metric_view=bool(view and view['complete_view'] and view['metric_ready'] and 0<=end['observation_time_s']-view['time_s']<=2.),
                stopped_before_finish=bool(np.max(np.abs(end['receiver_applied_vw']))<=.005))
        episodes.append(dict(leg=leg,action_id=action_id,issued_s=issued,finish=finishes,
            active_frames=len(active),checks=checks,passed=check('continuous_view_episode',active[-1]['observation_sequence'],checks)))
    reverse=[r for r in rows if r['stage']==2 and r['command_vw'][0]<0]
    for r in reverse:
        route=r['v4']['stage2_reverse']
        check('stage2_reverse_scope',r['observation_sequence'],dict(authorized=bool(route['active']),
            bounded=0<route['path_length_m']<=.35 and abs(r['command_vw'][0])<=.06 and abs(r['command_vw'][1])<=.4,
            certified=r['all_early_brakes_certified'] and r['tracking']['tracked']))
    return dict(passed=not issues,issues=issues,geometry_commits=events,complete_target_pairs=commits,
        associated_stopped_front_pairs=pairs,associated_surface_sources=surfaces,actual_recovery_applications=applications,
        final_recovery_count_by_leg=counts,stage2_reverse_nonzero_frames=len(reverse),
        stage2_reverse_first_s=None if not reverse else reverse[0]['observation_time_s'],
        stage2_reverse_last_s=None if not reverse else reverse[-1]['observation_time_s'],
        status_counts=dict(Counter(r['status'] for r in rows)),continuous_view_episodes=episodes,
        recomputed_workarea_provenance=list(workarea.details.values()),recomputed_faucet_provenance=workarea.faucet.details,
        observation='Actual recorded provenance and receiver feedback only. Unexercised branches are not navigation acceptance; complete lease replay is separate.')
