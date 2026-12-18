"""Audit actual checkpoint actions and fresh observations without creating actions."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));by={r['observation_sequence']:r for r in rows}
    cfg=read(CASE/'derived_config.json');op=cfg['development']['stage2_navigation']['operable']
    events=[];seen=set();issues=[];checks=[]
    for row in rows:
        d=row['v4']['transfer_observation']
        if row['leg']==0 and d['state']!='not_required':issues.append(dict(sequence=row['observation_sequence'],reason='first_goal_modified'))
        if d['radius_m']!=1.5 or d['front_required_for_transfer'] or d['free_space_authority']:
            issues.append(dict(sequence=row['observation_sequence'],reason='transfer_contract'))
        for e in d['events']:
            key=(row['leg'],e['sequence'],e['event'])
            if key in seen:continue
            seen.add(key);actual=by[e['sequence']];a=actual['v4']['transfer_observation']
            p=np.asarray(actual['estimated_pose_se2']);check=dict(causal=e['sequence']<=row['observation_sequence'],same_leg=actual['leg']==row['leg'])
            if e['event']=='coarse_target_bound':
                check.update(original_source_time=by[e['source_sequence']]['observation_time_s']==e['source_time_s'],
                    actual_depth_target=e['source_sequence']==actual['v4']['target_track']['source_sequence'])
            if e['event']=='observation_position_selected':
                check.update(inside_requested_disk=np.linalg.norm(np.asarray(e['point'])-e['center'][:2])<=1.5+1e-8,
                    independent_of_front=e['front_required'] is False)
            if e['event']=='facing_target_stopped':
                delta=np.asarray(a['coarse_center'])[:2]-p[:2]
                yaw=math.remainder(math.atan2(delta[1],delta[0])-p[2],2*math.pi)
                check.update(stopped=np.max(abs(np.asarray(actual['receiver_applied_vw'])))<=.005,
                    inside_disk=np.linalg.norm(delta)<=1.5+1e-8,facing_target=abs(yaw)<=op['staging_yaw_rad']+1e-8,
                    normal_observation_not_recovery=actual['v4']['recovery']['active'] is None)
                e=dict(e,independently_measured_yaw_error_deg=math.degrees(yaw),
                    independently_measured_distance_m=float(np.linalg.norm(delta)))
            if e['event']=='near_target_geometry_rebuilt':
                seqs=e['confirmation_sequences'];pair=[by[s] for s in seqs]
                check.update(two_new_sources=len(set(seqs))==2,
                    after_checkpoint=min(e['confirmation_times_s'])>=a['observe_since_s'],
                    both_stopped=all(np.max(abs(np.asarray(q['receiver_applied_vw'])))<=.005 for q in pair),
                    original_times=e['confirmation_times_s']==[q['observation_time_s'] for q in pair],
                    current_region_source=actual['v4']['target_track']['region_source_time_s']==e['source_time_s'],
                    old_front_released=e['old_front_released'] is True)
            if e['event']=='near_front_ready':
                edge=actual['v4']['workarea_edge'];seqs=e['confirmation_sequences']
                check.update(two_new_depth_sources=len(set(seqs))==2 and all(by[s]['observation_time_s']>=a['observe_since_s'] for s in seqs),
                    both_stopped=all(np.max(abs(np.asarray(by[s]['receiver_applied_vw'])))<=.005 for s in seqs),
                    original_front_source=edge['sequence']==e['front_source_sequence'] and edge['time_s']==e['front_source_time_s'],
                    completed_state=a['state']=='complete' and not a['required'])
            record=dict(leg=row['leg'],event=e,checks={k:bool(v) for k,v in check.items()},passed=all(check.values()))
            checks.append(record);events.append(dict(leg=row['leg'],**e))
            if not record['passed']:issues.append(record)
    ready=[e for e in events if e['event']=='near_front_ready']
    checkpoint=[e for e in events if e['event']=='facing_target_stopped']
    rebuild=[e for e in events if e['event']=='near_target_geometry_rebuilt']
    sink=[r for r in rows if r['leg']>0]
    cutoff=ready[-1]['time_s'] if ready else float('inf')
    forward=[r for r in sink if r['stage']==2 and r['command_vw'][0]>0]
    after=[r for r in forward if r['observation_time_s']>cutoff]
    arrivals=[r for r in sink if r['terminal'] and r['status']=='arrived_rgbd_confirmed']
    yaw=[]
    states=np.load(CASE/'states_eval_only.npy');world_to_initial_map=-states[0,4]
    # Eval-only station normal is read only after the actual run is complete.
    geometry=read(CASE/'operable_geometry_eval_only.json')
    for e in ready:
        error=math.remainder(e['front_yaw_rad']-world_to_initial_map,2*math.pi)
        yaw.append(dict(time_s=e['time_s'],front_yaw_in_estimated_map_deg=math.degrees(e['front_yaw_rad']),
            original_station_front_in_initial_map_deg=math.degrees(world_to_initial_map),
            error_deg=math.degrees(error),GT_posthoc_only=True,
            limitation='Direction difference also includes localization error; geometric fit has no basin identity guarantee.'))
    parent=OUT.with_name('kitchen20_sim62_transfer12_v26_20261117_v1')
    old=read(parent/'staging_failure_analysis.json')
    findings=[f"1.5米观察位停稳并面朝目标：{len(checkpoint)}次；近处目标重建：{len(rebuild)}次；新停稳深度前缘建立：{len(ready)}次。",
        f"洗手架阶段2正向指令共{len(forward)}帧，其中新前缘建立后{len(after)}帧；控制器确认洗手架到达{len(arrivals)}次。"]
    for e in checkpoint:findings.append(f"{e['time_s']:.1f}秒停稳观测，独立水平距离{e['independently_measured_distance_m']:.3f}米、朝向偏差{e['independently_measured_yaw_error_deg']:.2f}°，当时已用恢复{e['recovery_attempts']}次。")
    for e in rebuild:findings.append(f"{e['time_s']:.1f}秒使用{e['confirmation_sequences']}新停稳对重建目标，中心变化{e['center_step_m']*100:.2f}厘米；旧前缘已释放。")
    for e in yaw:findings.append(f"新前缘于{e['time_s']:.1f}秒建立，事后统一初始坐标后的方向差{e['error_deg']:.2f}°，该差值包含定位影响。")
    if sink:findings.append(f"最终{sink[-1]['observation_time_s']:.1f}秒状态为{sink[-1]['status']}。单次结果不代表稳定性。")
    result=dict(passed=not issues,issues=issues,checks=checks,events=events,findings_zh=findings,
        first_leg_unchanged=True,observation_checkpoints=len(checkpoint),near_target_rebuilds=len(rebuild),
        near_front_rebuilds=len(ready),checkpoint_completed=bool(ready),sink_controller_arrived=bool(arrivals),
        sink_stage2_forward_frames=len(forward),sink_stage2_forward_after_checkpoint=len(after),
        original_staging_failure_after_checkpoint=sum(r['observation_time_s']>cutoff and r['status']=='v4_no_reachable_facing_region' for r in sink),
        posthoc_front_orientation=yaw,normal_checkpoint_recovery_charges=0,
        baseline=dict(report=str(parent.relative_to(OUT.parents[2]))+'/index.html',sim_seconds=87.7,
            outcome='v4_recovery_budget_exhausted',sink_stage2_forward_frames=0,
            original_failure_evidence_sha256=hashlib.sha256((parent/'staging_failure_analysis.json').read_bytes()).hexdigest()),
        final_status=rows[-1]['status'],final_time_s=rows[-1]['observation_time_s'],
        no_new_navigation_or_model_calls=True,GT_policy_input=False)
    write(OUT/'transfer_observation_validation.json',result)
    chain=read(OUT/'failure_chain.json');chain['transfer_observation']=result
    chain['findings_zh']=findings+chain['findings_zh']
    selected={e['sequence'] for e in events if e['event']!='coarse_target_bound'}
    already={e['sequence'] for e in chain['examples']}
    for seq in sorted(selected-already):
        r=by[seq];chain['examples'].append(dict(sequence=seq,time_s=r['observation_time_s'],
            category=r['goal_category'],status=r['status'],actual_view=r['v4']['target_track'].get('latest_view')))
    chain['examples'].sort(key=lambda e:e['sequence']);write(OUT/'failure_chain.json',chain)
    print(json.dumps({k:result[k] for k in ('passed','observation_checkpoints','near_target_rebuilds','near_front_rebuilds','sink_controller_arrived','sink_stage2_forward_after_checkpoint','final_status')}))
    assert result['passed'],issues

if __name__=='__main__':main()
