from pathlib import Path
import json
O=Path(__file__).resolve().parents[1];C=O/'runs/kitchen20_12';read=lambda p:json.loads(p.read_text())
chain=read(O/'failure_chain.json');d=read(O/'faucet_measurement_analysis.json');rows=list(map(json.loads,(C/'decisions.jsonl').open()))
findings=[f"近处水龙头测量独立复算：{d['near_field_reason_counts']}。其中17次是RGB检测和有效深度仍存在，但中位高度差超过本候选4厘米关联门限；不是深度超量程。",
 '107.4秒水龙头完整可见、得分约0.897、296个有效深度点；相对首次校准中位高度差−5.00厘米，被高度关联门限拒绝。相邻视角的点云中位点不是固定的结构点，这一关联方式仍需改进。',
 '133秒补看已完成真实停稳锚点确认，但后续前缘对正将水龙头带到画面右边缘外。末端原始RGB证实这一可见性冲突；仅更换跟踪锚点还不能解决停靠位置、前缘朝向与目标可见性的协调。',
 '本任务实际执行两次：v24因实际入口漏传独立水龙头观测而未启用锚点，119.9秒失败；修复入口后的v25实际启用锚点，140.5秒失败。两份结果、来源、完整视频和调用数分别保留，不合并为两次有效锚点试验。']
chain['findings_zh']+=findings;chain['faucet_measurement_analysis']=d
have={e['sequence'] for e in chain['examples']}
views={}
for r in rows:
 v=r['v4']['target_track'].get('latest_view')
 if v:views.setdefault(v['sequence'],v)
for seq in [1049,1052,1074,1329,1349,1405]:
 if seq not in have:chain['examples'].append(dict(sequence=seq,time_s=rows[seq]['observation_time_s'],category=rows[seq]['goal_category'],status=rows[seq]['status'],actual_view=views.get(seq)))
chain['examples'].sort(key=lambda e:e['sequence']);(O/'failure_chain.json').write_text(json.dumps(chain,ensure_ascii=False,indent=2)+'\n')
print('Actual trial and rejection evidence appended')
