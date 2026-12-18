"""Finish all original R16 test cases, preserving strict/practical failures."""
import argparse
from datetime import datetime,timezone
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from rgbnav.evaluation import read_json,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,required=True)
    root=p.parse_args().evaluation.resolve();project=Path(__file__).resolve().parents[1]
    write_json(root/'three_stage_ten_report_process.json',dict(pid=os.getpid()))
    while not (root/'final_completion.json').exists():
        s=root/'finalizer_status.json'
        if s.exists() and read_json(s).get('phase')=='error':raise RuntimeError(read_json(s))
        time.sleep(5)
    manifest=read_json(root/'manifest.json');assert len(manifest['cases'])==10
    assert all(sha256(project/k)==v for k,v in manifest['evaluation_source_sha256'].items())
    for script,extra in [('analyze_startup.py',['--baseline',manifest['baseline_evaluation']]),
                         ('analyze_practical.py',[]),('audit_laser_runtime.py',[])]:
        subprocess.run([sys.executable,'-m','r16_tools.'+script.removesuffix('.py'),
                        '--evaluation',str(root),*extra],check=True)
    final=read_json(root/'final_completion.json');a=read_json(root/'startup_analysis.json')
    practical=read_json(root/'practical_analysis.json');baseline=read_json(project/manifest['baseline_evaluation']/'practical_analysis.json')
    scored={row['case']:row for row in practical['records']};rows=[];table=[];phase_tables=[]
    for r in a['records']:
        case=next(c for c in manifest['cases'] if c['id']==r['case'])
        score=scored[r['case']]['practical']['passed'];phases=r['task_stage_transitions']
        align=next((p['time_s'] for p in phases if p['index']==3),None)
        result=read_json(root/'episodes'/r['case']/'result.json')
        rec=dict(case=r['case'],target=case['task']['target']['name'],outcome=r['outcome'],
            strict=result['outcome']=='success',practical=score,collision=r['collision'],
            duration_sim_s=r['duration_sim_s'],navigation_start_s=r['first_navigation_time_s'],
            alignment_start_s=align,position_cm=r['position_error_m']*100,
            reference_heading_deg=r['heading_error_rad']*180/3.141592653589793,
            panorama_completed=r['startup']['panorama_completed'],
            observation_probes=r['startup']['observation_probe_steps'],relocations=r['startup']['relocations'])
        rows.append(rec)
        nav='—' if rec['navigation_start_s'] is None else f"{rec['navigation_start_s']:.1f}"
        alignment='—' if align is None else f'{align:.1f}'
        table.append(f"<tr><td>{rec['case']}</td><td>{rec['target']}</td><td>{html.escape(rec['outcome'])}</td>"
            f"<td>{rec['strict']}</td><td>{score}</td><td>{nav}</td><td>{alignment}</td>"
            f"<td>{rec['duration_sim_s']:.1f}</td><td>{rec['position_cm']:.2f}</td>"
            f"<td>{rec['reference_heading_deg']:.2f}</td><td>{int(rec['collision'])}</td></tr>")
        phase_tables.append('<p><strong>'+rec['case']+'</strong>：'+
            ' → '.join(f"{p['time_s']:.1f}s 阶段{p['index']}" for p in phases)+'</p>')
    totals=dict(strict=sum(x['strict'] for x in rows),practical=sum(x['practical'] for x in rows),
        collisions=sum(x['collision'] for x in rows),panoramas=sum(x['panorama_completed'] for x in rows),
        navigation_cases=sum(x['navigation_start_s'] is not None for x in rows),
        alignment_cases=sum(x['alignment_start_s'] is not None for x in rows))
    assert totals['strict']==final['strict_successes'] and totals['practical']==practical['practical_successes']
    shared=next(x for x in rows if x['case']=='task_000096_a00')
    prior096=read_json(project/'outputs/development_v76_three_stage096_r16_20261024/episodes/task_000096_a00/result.json')
    write_json(root/'three_stage_ten_analysis.json',dict(totals=totals,records=rows,
        baseline_r16=dict(strict=baseline['original_strict_successes'],practical=baseline['practical_successes'],collisions=baseline['collisions']),
        prior_r16_096=dict(outcome=prior096['outcome'],position_cm=prior096['position_error_m']*100,
                           duration_sim_s=prior096['duration_sim_s']),current_r16_096=shared,
        same_runtime_and_config_as_validated_096=True,held_out_improvement_claim=False,
        source_cases=24,tested_original_cases=10,failures_preserved=True))
    backup=root/'report_before_three_stage_ten';backup.mkdir(exist_ok=True)
    for name in ('index.html','browser_validation.json','final_completion.json'):shutil.copy2(root/name,backup/name)
    article=f'''<article id="three-stage-ten" style="padding:22px;margin:24px 0;background:white;border:2px solid #246d76">
    <h2>R16 三阶段方案：原十个 test case 全量复测</h2>
    <p><strong>严格 {totals['strict']}/10；实用 {totals['practical']}/10；实际碰撞 {totals['collisions']}/10。
    完成全景/进入导航 {totals['navigation_cases']}/10，进入末端对齐 {totals['alignment_cases']}/10。
    地图回放：{final['map_replay_passed']}。</strong>失败与原评分全部保留，不能将内部停靠信号当作评分成功。</p>
    <ol><li>起步寻点与环视：仅允许膨胀带少量未知；车体和完整刹停扫掠须已知自由，普通占据余量保持。
    5–15cm补扫最多3次，速度≤0.12m/s、起点半径≤0.45m、平移预算0.60m。
    候选完整转圈同样检查真实车体和普通占据余量；完成整圈且当前起点严格检查通过后才能进入第二阶段。</li>
    <li>恢复原雷达地图规划、探索和接近机制，撤销起步许可。原有有界局部脱困仍按原配置单独检查。</li>
    <li>中轴线位置与姿态对齐：保持C1边缘、一次有界位置修正、最终法线/视觉中心及两张当前停稳图像确认。</li></ol>
    <p>运行前冻结{len(manifest['evaluation_source_sha256'])}个源文件与R16配置，回归记录见preflight.json；原初始化/参考哈希、120秒上限、
    1280×960/2子帧、原8cm/0.12rad严格评分和预先声明20cm/0.30rad实用评分保持；不调参、不自动重跑失败。</p>
    <div style="overflow:auto"><table><tr><th>Case</th><th>目标</th><th>结果</th><th>严格</th><th>实用</th>
    <th>导航开始s</th><th>对齐开始s</th><th>总时长s</th><th>位置cm</th><th>参考朝向°</th><th>碰撞</th></tr>{''.join(table)}</table></div>
    <h3>实际三阶段切换</h3>{''.join(phase_tables)}
    <p>最终R16基准同十例：严格{baseline['original_strict_successes']}/10、实用{baseline['practical_successes']}/10、碰撞{baseline['collisions']}/10。
    R16已用096单例验证仍为开发证据；该例此前位置{prior096['position_error_m']*100:.2f}cm，本轮{shared['position_cm']:.2f}cm。
    这是原24例中的既有十例复测，不是完整24例或新的独立留出集；当前默认方案为R16。</p>
    <p><a href="three_stage_ten_analysis.json">十例阶段/对照分析</a><a href="startup_analysis.json">起步路径证书</a>
    <a href="curved_path_audit.json">完整原地图复核（含失败）</a><a href="practical_analysis.json">实用评分</a>
    <a href="README.md">结果与复现</a></p></article>'''
    source=(root/'index.html').read_text();assert '</style>' in source
    (root/'index.html').write_text(source.replace('</style>','</style>'+article,1))
    subprocess.run(['node','scripts/check_report.js',str(root)],check=True)
    final.update(practical_successes=totals['practical'],three_stage_totals=totals,
        html_sha256=sha256(root/'index.html'),html_bytes=(root/'index.html').stat().st_size,
        report_contains_all_ten_three_stage_evidence=True,promoted_to_default=False,
        completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(root/'final_completion.json',final)
    write_json(root/'three_stage_ten_report_status.json',dict(phase='completed',totals=totals,
        map_replay_passed=final['map_replay_passed'],html_sha256=final['html_sha256']))
    print(json.dumps(final,ensure_ascii=False))


if __name__=='__main__':main()
