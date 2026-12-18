"""Actual two-leg report with both manually reviewed arrival images."""
import base64,hashlib,html,json,os,re,subprocess
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];case=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/runs/kitchen20_12';read=lambda p:json.loads(p.read_text());quality=read(case/'continuous_quality_validation.json');assert quality['passed'];out=O/'continuous.html'
subprocess.run([str(R/'our_method/.venv/bin/python'),str(O/'build_case_report.py'),'--case',str(case),'--media',str(O/'continuous_actual.webm'),'--output',str(out),'--review',str(case/'continuous_quality_validation.json')],env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1'),check=True)
photos=[];table=[]
legacy=read(case/'scoring_eval_only.json')
legacy_text=f"<p>原任务旧严格评分：{int(legacy['strict_success'])}/1；旧实用评分：{int(legacy['practical_success'])}/1；独立可见工作区及5°前缘验收：{int(quality['passed'])}/1。旧严格要求间距7.5–18厘米、横向偏差≤8厘米、偏角≤3°；本次两段间距约22厘米，案板偏角3.03°，所以旧严格仍未通过。当前工作区验收沿用15–30厘米与5°标准，两种结果分列保留。</p>"
for a in quality['arrivals']:
 image=case/'rgb'/f'{a["sequence"]:06d}.png';assert hashlib.sha256(image.read_bytes()).hexdigest()==a['manual_review']['rgb_sha256'];caption=f"{a['category']} · 原始{a['time_s']:.1f}秒RGB，间距{a['physical_gap_m']*100:.2f}厘米、偏角{a['physical_front_yaw_deg']:.2f}°。"
 if a['category']=='board':caption+='独立复核木质工作面，排除把手和挂环。'
 photos.append('<figure><img style="width:100%;height:auto" alt="'+html.escape(caption)+'" src="data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()+'"><figcaption>'+html.escape(caption)+'</figcaption></figure>')
 table.append(f'<tr><td>{a["category"]}</td><td>{a["time_s"]:.1f}s</td><td>{a["physical_gap_m"]*100:.2f}cm</td><td>{a["physical_front_yaw_deg"]:.2f}°</td><td>{"通过" if a["passed"] else "未通过"}</td></tr>')
c=quality['continuous_transfer'];section=f'''<h2>两段实际到达与连续交接</h2><table><tr><th>目标</th><th>到达</th><th>真实间距</th><th>物理前缘偏角</th><th>独立可见工作区验收</th></tr>{''.join(table)}</table><p>两段保持同一物理会话、图坐标、初始先验与深度历史。交接估计XY步差{c['estimated_xy_step_m']:.3g}米，实际物理XY步差{c['physical_xy_step_m']:.3g}米；无传送、无新增先验。到达与交接反馈均实际停稳，下一目标首条非零指令仍须原退出路径权限及全部提前制动认证。</p>{''.join(photos)}'''
section=section.replace('</h2>','</h2>'+legacy_text,1)
doc=out.read_text();doc=re.sub(r'<title>.*?</title>','<title>v36 原case12连续闭环：案板→洗手台</title>',doc,count=1);doc=doc.replace('<h1>v36：统一盆体实测中心的实际验证</h1>','<h1>v36 原case12：案板→洗手台连续闭环</h1>');assert '<h2>本次实现</h2>' in doc;doc=doc.replace('<h2>本次实现</h2>',section+'<h2>本次实现</h2>',1);out.write_text(doc)
(O/'continuous_report_content_receipt.json').write_text(json.dumps(dict(passed=True,html_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),arrival_photos=len(photos),quality_source=str((case/'continuous_quality_validation.json').relative_to(R))),indent=2)+'\n')
print(json.dumps(dict(report=str(out),photos=len(photos))))
