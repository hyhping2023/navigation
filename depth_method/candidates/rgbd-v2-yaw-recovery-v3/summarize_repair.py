"""Consolidate completed local evidence; keep the frozen release selected."""
import hashlib
import html
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[3]
EVALUATIONS=ROOT/'classroom_scene/evaluations'


def read(p):return json.loads(p.read_text())
def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    definitions=[('冻结基线','kitchen20_nav5_20261108_v2',1470),
        ('修复候选v1','kitchen20_yaw_recovery_20261108_v2',1490),
        ('修复候选v2','kitchen20_yaw_recovery_20261108_v3',1506),
        ('修复候选v3','kitchen20_yaw_recovery_20261108_v4',1514)]
    cohorts=[];all_cases=[]
    for label,name,checks in definitions:
        folder=EVALUATIONS/name;summary=read(folder/'navigation_summary.json')
        assert (folder/'browser_validation.json').exists(),name+' lacks browser validation'
        assert read(folder/'browser_validation.json')['passed']
        audited=read(folder/'audits/audit_summary.json')
        actual=[r for r in summary['cases'] if r['complete_result']]
        assert all(next(a for a in audited['cases'] if a['case']==r['case'])['passed'] for r in actual)
        cases=[]
        startup=read(folder/'startup_validation.json') if (folder/'startup_validation.json').exists() else None
        for r in actual:
            source=folder/'runs'/r['case']/'native'/r['case']
            result=read(source/'result.json');score=read(source/'scoring_eval_only.json')
            detail=next(c for c in startup['cases'] if c['case']==r['case']) if startup else {}
            item=dict(case=r['case'],policy=result['policy_revision'],outcome=result['outcome'],
                sim_seconds=result['sim_seconds'],frames=result['frames'],semantic_calls=result['semantic_calls'],
                startup_completed=r['stage2'],stage3=r['stage3'],strict=score['strict_success'],
                practical=score['practical_success'],collision=bool(result['contacts']) or result['outcome']=='collision',
                source_station=r['source_station'],source_completed=r['source_completed'],second_leg_started=r['second_leg_started'],
                report=str((folder/'index.html').relative_to(ROOT)),startup_details=detail)
            cases.append(item);all_cases.append(item)
        cohort=dict(label=label,path=str(folder.relative_to(ROOT)),policy=summary['policy'],engineering_passed=checks,
            executed=len(cases),startup_completed=sum(c['startup_completed'] for c in cases),
            strict=sum(c['strict'] for c in cases),practical=sum(c['practical'] for c in cases),
            collisions=sum(c['collision'] for c in cases),frames=sum(c['frames'] for c in cases),
            semantic_calls=sum(c['semantic_calls'] for c in cases),cases=cases,
            source_and_full_brake_replay_passed=True)
        cohorts.append(cohort)
    latest=cohorts[-1];assert latest['executed']==1
    out=EVALUATIONS/'kitchen20_yaw_repair_20261108';out.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__),out/'summary_generator.py')
    aggregate=dict(scope='repeated_development_runs_across_distinct_sources_not_independent_tasks',
        scene='scanned_kitchen_v1',frozen_release='rgbd-v2final',default_release_changed=False,
        latest_development_candidate='rgbd-v2-yaw-recovery-dev-v3',total_actual_runs=len(all_cases),
        unique_initial_cases=len({c['case'] for c in all_cases}),
        frames=sum(c['frames'] for c in all_cases),semantic_calls=sum(c['semantic_calls'] for c in all_cases),
        original_scores_or_failures_rewritten=False,real_time_accepted=False,hardware_accepted=False,
        complete_navigation_accepted=False,cohorts=cohorts)
    write(out/'summary.json',aggregate)
    table=[]
    for c in cohorts:
        values=[c['label'],str(c['engineering_passed']),str(c['executed']),f"{c['startup_completed']}/{c['executed']}",
            f"{c['strict']}/{c['executed']}",str(c['collisions']),str(c['frames'])]
        row='<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)
        row+='<td><a href="../'+Path(c['path']).name+'/index.html">完整视频／点云／地图</a></td></tr>';table.append(row)
    detail=[]
    for c in cohorts[1:]:
        for r in c['cases']:
            d=r['startup_details'];values=[c['label'],r['case'],r['outcome'],d.get('stage2_first_s'),d.get('stage3_first_s'),d.get('total_tracking_loss_frames'),
                round(d.get('max_position_error_m_evaluation_only',0),3),round(d['computation_max_s'],2) if 'computation_max_s' in d else '—']
            detail.append('<tr>'+''.join('<td>'+html.escape('—' if v is None else str(v))+'</td>' for v in values)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>教室导航 · 转角定位修复报告</title><style>body{font:16px/1.75 system-ui;margin:0;background:#edf3f7;color:#183344}main{max-width:1160px;margin:auto;padding:24px}.card{background:white;border-radius:14px;padding:24px;margin-bottom:20px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #dce6ec;white-space:nowrap}a{color:#1264a2}h1{font-size:28px}code{overflow-wrap:anywhere}.warning{border-left:5px solid #c66b24}@media(max-width:600px){main{padding:12px}.card{padding:16px}h1{font-size:23px}}</style><main><section class="card"><h1>教室导航 · 转角定位修复报告</h1><p>当前地图 scanned_kitchen_v1。冻结发布仍为 rgbd-v2final；修复代码以独立候选运行，原评分、时间预算和全部失败保留。</p></section><section class="card"><h2>已实现的修复</h2><ol><li>在原物理转角范围内搜索配准初值，保持原匹配数、比例、残差与可观测性门槛。</li><li>弱结构视角按需保留更多真实深度像素，法向量只算一次，不补洞或制造深度。</li><li>可观测深度允许建立初始参考；深度不足时，受控原地旋转可用实际RGB匹配和相机安装偏置测量转角。</li><li>阶段二／三只有连续零线速度输出及接收端反馈、保守停稳时间与可信参考同时满足时才采用转角约束；前进立即恢复完整SE2。</li></ol><p>最新候选1514项全套检查通过。原777帧、薄结构03的229帧、上一候选12的386帧因果回放共1392/1392帧跟踪有效；这些不是1392次导航。评价真值仅在配准结束后读取。</p></section><section class="card warning"><h2>验收边界</h2><p>启动或受控转向恢复不等于完整导航通过。不同候选反复使用相同初态，不能合成一个独立任务成功率。旧02、09碰撞保留；后续仍需解决移动中的定位误差、目标接近效率及碰撞证据。同步推理暂停物理，实时与实机均未验收。</p></section><section class="card"><h2>按版本分开统计</h2><div class="scroll"><table><thead><tr><th>来源</th><th>全套检查</th><th>实际执行</th><th>进入阶段二</th><th>完整严格</th><th>碰撞例数</th><th>观测帧</th><th>交互报告</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table></div><p>候选v1的12未启动，不计一次导航；首次1488/1489工程失败也未启动原生。其失败源码和记录保留。转移例必须先完成源工作区，未达源工作区不能算已执行第二段。</p></section><section class="card"><h2>修复执行明细</h2><div class="scroll"><table><tr><th>来源</th><th>用例</th><th>终态</th><th>阶段二秒</th><th>阶段三秒</th><th>失跟帧</th><th>最大位置误差米（事后）</th><th>单次计算最大秒</th></tr>'''+''.join(detail)+'''</table></div></section><section class="card"><p><a href="summary.json">全部原始指标索引</a> · <a href="../kitchen20_yaw_recovery_20261108_v4/index.html">最新候选完整HTML</a></p><p>所有视频、同帧SAM、点云和地图嵌入各版本的HTML。灰色与地面规则未改；没有通过抬高地板点或降低碰撞门槛换取通行。</p></section></main></html>'''
    (out/'index.html').write_text(page)
    before=out/'registration_before';before.mkdir()
    for path in ['classroom_scene/current_evaluation.json','AGENTS.md','classroom_scene/index.html','depth_method/README.md']:
        source=ROOT/path
        if source.exists():shutil.copy2(source,before/path.replace('/','__'))
    current=read(ROOT/'classroom_scene/current_evaluation.json')
    current.setdefault('baseline_evaluation',current['latest_evaluation'])
    current.update(report=str((out/'index.html').relative_to(ROOT)),navigation_runs=len(all_cases),
        semantic_model_calls=aggregate['semantic_calls'],unique_navigation_initial_cases=aggregate['unique_initial_cases'],
        navigation_runs_scope=aggregate['scope'],policy_parameters_changed_scope='frozen_released_baseline_only',
        development_candidate=aggregate['latest_development_candidate'],development_reports=[c['path'] for c in cohorts[1:]])
    current['latest_evaluation']=dict(path=latest['path'],policy=latest['policy'],candidate_not_default=True,
        cases=[r['case'] for r in latest['cases']],completed_results=latest['executed'],strict=latest['strict'],
        practical=latest['practical'],collisions=latest['collisions'],frames=latest['frames'],
        stage2_cases=latest['startup_completed'],stage3_cases=sum(r['stage3'] for r in latest['cases']),
        all_causal_safety_replays_passed=True,engineering_tests_passed=1514,
        algorithm_changed=True,original_thresholds_changed=False,default_release_changed=False)
    write(ROOT/'classroom_scene/current_evaluation.json',current)
    c2=cohorts[2];c3=latest['cases'][0]
    note=f'''\n- **转角定位修复开发已执行，默认发布未替换**：汇总见[修复总报告](classroom_scene/evaluations/kitchen20_yaw_repair_20261108/index.html)。最新独立候选 `rgbd-v2-yaw-recovery-dev-v3`，入口 `depth_method/candidates/rgbd-v2-yaw-recovery-v3/run.py`，353份冻结来源；从原rgbd-v2final分支修复有界实测转角、多密度真实深度采样、深度起始参考和带相机安装偏置的RGB转角补救，并将同一测量模型用于满足连续零线速度输出／反馈、原制动参数推导的0.35秒停稳及可信参考条件的阶段二／三原地转向。前进仍做原完整SE2，定位／碰撞门槛、地图、起点证书、预算和评分不放宽。1514/1514全套检查、1392/1392存档帧因果回放通过；回放真值仅事后评价，不算新导航。\n- 候选v1（评测v2）1490项检查后实际01／02／03／09四例：启动3/4，完整严格0/4，02／09碰撞，01无可认证进展，03薄结构失跟；12因GPU资源未启动。候选v2（评测v3）1506项后03／12均进入阶段二（18.1／18.0秒）；03全程定位有效但120秒超时，12在阶段二原SE2虚假平移后38.5秒失跟终止，完整严格{c2['strict']}/2、碰撞{c2['collisions']}/2，原记录保留。最新v3（评测v4）仅另行执行12一次，终态 `{c3['outcome']}`，{c3['sim_seconds']:.1f}秒，严格{int(c3['strict'])}/1、碰撞{int(c3['collision'])}/1、失跟{c3['startup_details'].get('total_tracking_loss_frames')}帧，{c3['startup_details'].get('stage2_first_s')}秒进入阶段二、{c3['startup_details'].get('stage3_first_s')}秒进入阶段三；源工作区尚未确认，第二段未启动。\n- 各实际执行的来源、同帧SAM及完整提前制动因果回放通过，报告均内嵌完整视频／点云／地图并完成浏览器核验。累计{len(all_cases)}次新地图实际执行复用5个初态且跨版本，不是12个独立案例或20例全测。全套工程门通过不等于完整导航／实时验收；旧碰撞、移动定位误差和规划长尾保留。默认深度仍为rgbd-v2final，雷达v8final未改。评测登记更新后，后续运行须在新目录重新prepare以绑定当前登记SHA；旧准备与实际运行快照不重写。\n'''
    agents=ROOT/'AGENTS.md';text=agents.read_text();marker='<!-- current-classroom-map-20261108:end -->'
    assert marker in text and '转角定位修复开发已执行' not in text
    text=text.replace('新地图首轮五例已执行（最新实际结果）','新地图冻结版首轮五例已执行（原始基线）')
    text=text.replace('后续看实际成绩应查本五例报告及','该轮成绩查本五例报告，后续开发成绩查修复总报告及')
    agents.write_text(text.replace(marker,note+marker))
    readme=ROOT/'depth_method/README.md'
    readme.write_text(readme.read_text()+'\n独立教室转角定位修复候选：[`rgbd-v2-yaw-recovery-dev-v3`](candidates/rgbd-v2-yaw-recovery-v3/README.md)。[完整开发报告](../classroom_scene/evaluations/kitchen20_yaw_repair_20261108/index.html)保留各版本结果和失败。默认冻结发布未替换，完整导航与实时仍未验收。\n')
    home=ROOT/'classroom_scene/index.html'
    if home.exists():
        content=home.read_text().replace('最新五例导航','冻结版首轮五例导航')
        notice='<aside style="padding:16px;background:#e8f2fa;color:#183344"><a href="evaluations/kitchen20_yaw_repair_20261108/index.html">最新转角定位修复开发报告：按版本查看完整视频、点云与地图</a>；默认发布未替换，完整导航未验收。</aside>'
        if '<body>' in content:content=content.replace('<body>','<body>'+notice,1)
        home.write_text(content)
    write(out/'registration_receipt.json',dict(default_release_changed=False,
        updates_sha256={p:sha(ROOT/p) for p in ['AGENTS.md','classroom_scene/current_evaluation.json','depth_method/README.md','classroom_scene/index.html']},
        previous_registration_preserved='registration_before',navigation_scores_rewritten=False,
        summary_generator_sha256=sha(out/'summary_generator.py')))
    print(json.dumps(dict(report=str(out/'index.html'),actual_runs=len(all_cases),unique_cases=aggregate['unique_initial_cases'])))


if __name__=='__main__':main()
