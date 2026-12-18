"""Clarify checkpoint correction and exact-map staging refusals after auditing."""
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    path=OUT/'transfer_observation_validation.json';original=read(path)
    write(OUT/'transfer_observation_validation_before_enrichment.json',original)
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));by={r['observation_sequence']:r for r in rows}
    refinements=[]
    for event in original['events']:
        if event['event']!='near_target_geometry_rebuilt':continue
        r=by[event['sequence']];coarse=np.asarray(r['v4']['transfer_observation']['coarse_center'])
        near=np.asarray(event['center']);pose=np.asarray(r['estimated_pose_se2'])
        refinements.append(dict(sequence=event['sequence'],time_s=event['time_s'],
            coarse_center_at_current_map=coarse.tolist(),near_center=near.tolist(),
            coarse_to_near_horizontal_correction_m=float(np.linalg.norm(near[:2]-coarse[:2])),
            distance_to_refreshed_center_m=float(np.linalg.norm(near[:2]-pose[:2])),
            raw_event_center_step_m=event['center_step_m'],
            raw_event_center_step_scope='Relative to the region AFTER the ordinary tracker committed the current stopped pair; not the far-to-near correction.',
            below_original_four_cm_correction_branch_exercised=bool(np.linalg.norm(near[:2]-coarse[:2])<=.04)))
    original['checkpoint_correction_clarification']=refinements
    original['findings_zh']=[f for f in original['findings_zh'] if '中心变化' not in f]
    for e in refinements:
        original['findings_zh'].append(f"{e['time_s']:.1f}秒近处测量相对本轮绑定的远处粗目标水平修正{e['coarse_to_near_horizontal_correction_m']*100:.2f}厘米；此时到新测量中心{e['distance_to_refreshed_center_m']:.3f}米。原事件中的0厘米是相对同帧已提交区域的显式重建步长，不是远近观测差。")
        if not e['below_original_four_cm_correction_branch_exercised']:
            original['findings_zh'].append('本轮远近测量修正超过4厘米；不足4厘米时仍显式重建的分支有工程测试证据，未在本轮单独实测。')
    if (OUT/'staging_failure_analysis.json').exists():
        staging=read(OUT/'staging_failure_analysis.json');assert staging['passed']
        original['exact_staging_refusal_probes']=[dict(sequence=p['sequence'],time_s=p['time_s'],
            rejection_counts=p['rejection_counts'],current_circle_clear=p['current_circle_clear']) for p in staging['probes']]
        original['exact_staging_refusal_sha256']=sha(OUT/'staging_failure_analysis.json')
        for p in staging['probes']:
            counts=p['rejection_counts'];original['findings_zh'].append(
                f"{p['time_s']:.1f}秒原时刻地图独立复算：当前机器人规划圆{'可通行' if p['current_circle_clear'] else '受阻'}；15个近处停车候选拒绝分布为{json.dumps(counts,ensure_ascii=False)}。")
    write(path,original)
    chain=read(OUT/'failure_chain.json')
    chain['findings_zh']=[f for f in chain['findings_zh'] if not ('近处目标重建' in f or '秒停稳观测' in f or '中心变化' in f or '新前缘于' in f or '洗手架阶段2正向指令共' in f or f.startswith('最终108.7秒'))]
    chain['findings_zh']=original['findings_zh']+chain['findings_zh']
    chain['transfer_observation']=original;write(OUT/'failure_chain.json',chain)
    write(OUT/'diagnosis_enrichment_validation.json',dict(passed=True,raw_navigation_events_edited=False,
        raw_audit_preserved='transfer_observation_validation_before_enrichment.json',
        raw_audit_sha256=sha(OUT/'transfer_observation_validation_before_enrichment.json'),
        refinements=refinements,scope='Post-run clarification of coordinate correction and exact saved-map refusals. No new navigation, inference or policy changes.'))
    print(json.dumps(dict(passed=True,refinements=refinements),ensure_ascii=False))
if __name__=='__main__':main()
