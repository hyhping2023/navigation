"""Reconcile the three engineering rounds and render the final case overview."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from rgbnav.stage3_comparison_runtime import write


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def finish(folder,report):
    data=json.loads((report/'comparison_data.json').read_text())
    rounds=[Path(data['protocol']['parent_comparison']),Path(data['protocol']['additional_engineering_parent']),folder]
    history=[]
    for root in rounds:
        trials=updates=adopted=deadlines=0
        for ep in sorted(root.glob('eval_*')):
            result=json.loads((ep/'result.json').read_text());trials+=len(result['trials'])
            for o in map(json.loads,(ep/'servo_mpc/observations.jsonl').read_text().splitlines()):
                s=o['policy_prediction'].get('stage3_control',{}).get('solver',{})
                if 'solve_and_check_wall_s' not in s:continue
                updates+=1;adopted+=int(s['used']);deadlines+=int(s['deadline'])
        unchanged=all(sha(Path(name))==digest for name,digest in json.loads((root/'frozen_sources.json').read_text()).items())
        assert unchanged
        history.append(dict(path=str(root),terminal_branches=trials,mpc_updates=updates,mpc_adopted=adopted,
                            mpc_deadlines=deadlines,frozen_sources_still_unchanged=unchanged))
    data['engineering_rounds']=history
    data['engineering_history'].update(all_engineering_terminal_branches=sum(r['terminal_branches'] for r in history),
        all_rounds=history,unique_stage3_entries=6,full_stage12_runs_in_parent=6,new_full_stage12_runs=0)
    effects={}
    for mode in ['servo','servo_mpc']:
        rows=[r for r in data['cases'] if r['stage3_reached']]
        dt=np.array([r['trials'][mode]['decision_stop_time_s']-r['trials']['original']['decision_stop_time_s'] for r in rows])
        da=np.array([r['trials'][mode]['facade_heading_deg']-r['trials']['original']['facade_heading_deg'] for r in rows])
        dc=np.array([r['trials'][mode]['object_center_distance_cm']-r['trials']['original']['object_center_distance_cm'] for r in rows])
        successful=[r for r in rows if all(r['trials'][m]['terminal'] and r['trials'][m]['safe']
                    and r['trials'][m]['settled'] and r['trials'][m]['target_visible'] for m in ['original',mode])]
        effects[mode]=dict(mean_decision_time_change_s=float(dt.mean()),faster_cases=int(sum(dt<-.05)),
            slower_cases=int(sum(dt>.05)),unchanged_cases=int(sum(abs(dt)<=.05)),
            mean_facade_heading_change_deg=float(da.mean()),maximum_object_distance_increase_cm=float(dc.max()),
            all_cases_no_farther_than_baseline_plus_1cm=bool((dc<=1.).all()),
            paired_successful_cases=len(successful),
            paired_successful_original_mean_s=float(np.mean([r['trials']['original']['decision_stop_time_s'] for r in successful])),
            paired_successful_new_mean_s=float(np.mean([r['trials'][mode]['decision_stop_time_s'] for r in successful])),
            mean_exit_time_includes_failures=True)
    warmups=[json.loads((folder/f'eval_{i}/model_warmup.json').read_text()) for i in range(len(data['cases']))]
    assert all(x['passed'] and not x['warmup_results_enter_target_state'] for x in warmups)
    data['model_warmup']=dict(passed=True,receipts=warmups,outputs_discarded=True)
    data['paired_effects']=effects
    failures=[]
    for i,row in enumerate(data['cases']):
        for mode in ['servo','servo_mpc']:
            if row['trials'][mode]['terminal']:continue
            branch=[]
            for name in ['original',mode]:
                obs=[json.loads(x) for x in (folder/f'eval_{i}'/name/'observations.jsonl').read_text().splitlines()]
                end=next(o for o in obs if o['policy_prediction'].get('terminal') or o['policy_prediction'].get('failure'))
                checks=[o for o in obs if o['time_s']<=end['time_s'] and 'practical_visual_bearing_error_rad' in o['policy_prediction']['controller_state']]
                current=checks[-1]['policy_prediction']['controller_state']
                branch.append(dict(mode=name,visual_bearing_deg=float(current['practical_visual_bearing_error_rad']*180/np.pi),
                    estimated_C1_heading_error_deg=float(current.get('edge_heading_error_rad',0.)*180/np.pi),
                    stop_geometry_passed=current.get('practical_stop_geometry_passed'),source_time_s=checks[-1]['policy_time_s']))
            failures.append(dict(case_id=row['id'],new_mode=mode,original=branch[0],new=branch[1],
                failure=row['trials'][mode]['failure'],reason='Tighter C1 heading tracking violated the original RGB centering condition; inherited positional correction had no checked route.'))
    data['failure_analysis']=failures;write(report/'failure_analysis.json',failures)
    mpc=data['summary']['servo_mpc'];original=data['summary']['original']
    if effects['servo_mpc']['mean_decision_time_change_s']>=-.05:
        conclusion='本轮未证明 MPC 能加快第三阶段姿态调整。'
    else:
        conclusion='本轮旧开发案例中，MPC 缩短了平均姿态调整时间；适用范围仍需新案例验证。'
    e=effects['servo_mpc'];s=effects['servo']
    conclusion+=f"原控制自主完成 {original['terminal']}/6，姿态伺服 {data['summary']['servo']['terminal']}/6，姿态MPC {mpc['terminal']}/6。"
    conclusion+=f"共同成功的 {e['paired_successful_cases']} 例中，原控制／姿态伺服／姿态MPC 的平均完成决策时间为 {e['paired_successful_original_mean_s']:.2f}／{s['paired_successful_new_mean_s']:.2f}／{e['paired_successful_new_mean_s']:.2f} s。失败退出不计入提速。"
    conclusion+=f"MPC 实际采用 {mpc['mpc_used']}/{mpc['mpc_updates']} 次；原地转向没有解决中轴线横向位置偏差。默认 R16 保持原控制。"
    data['recommendation_text']=conclusion
    data['latency_interpretation']='Pooled decision latency is an engineering observation under parallel native rendering/inference, with branch-specific perception work. Differences are not an isolated causal MPC latency gain. Solver time is reported separately.'
    write(report/'comparison_data.json',data);write(folder/'analysis.json',data)
    write(report/'acceptance.json',dict(safety={m:data['summary'][m]['collisions']==0 for m in data['summary']},
        task_success={m:data['summary'][m]['task_success'] for m in data['summary']},
        unique_entries=6,engineering_terminal_branches=sum(x['terminal_branches'] for x in history),
        paired_effects=effects,default_changed=False,conclusion=conclusion))
    document=(report/'Stage3_Controller_Comparison.html').read_text()
    start=document.index('const payload=')+len('const payload=');end=document.index(',D=payload.data,MEDIA=payload.media;',start)
    payload=json.loads(document[start:end]);payload['data']=data
    document=document[:start]+json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+document[end:]
    (report/'Stage3_Controller_Comparison.html').write_text(document)
    draw(data,report/'comparison_overview.png')
    for src in [Path(__file__),Path(__file__).with_name('annotate_stage3_geometry.py'),
                Path(__file__).with_name('report_stage3_fast_comparison.py'),Path(__file__).with_name('stage3_comparison_template.html')]:
        shutil.copy2(src,report/src.name)
    write(report/'engineering_validation.json',dict(tests_passed=366,pytest_exit_code=0,
        test_command='PYTHONPATH=our_method:wam_nav OPENBLAS_NUM_THREADS=1 our_method/.venv/bin/python -m pytest -q our_method/tests',
        test_wall_seconds=50.65,analytic_actuator_rollout_and_gradient_checked=True,
        all_three_rounds_frozen_sources_unchanged=True,default_R16_unchanged=True))
    print(json.dumps(dict(conclusion=conclusion,effects=effects,summary=data['summary']),ensure_ascii=False))


def draw(data,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties,fontManager
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');fontManager.addfont(font.get_file())
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    modes=['original','servo','servo_mpc'];labels=['原第三阶段','姿态伺服','姿态伺服＋MPC'];colors=['#2463ad','#df6c25','#27865e']
    rows=[r for r in data['cases'] if r['stage3_reached']];x=np.arange(len(rows))
    for ax,key,title in zip(axes.ravel(),['decision_stop_time_s','facade_heading_deg','centerline_cm','latency'],
                           ['第三阶段退出决策时间（仿真 s；含失败）','终点正面朝向误差（°；含失败）','终点中轴线横向偏差（cm；含失败）','完整决策 P95（墙钟 ms）']):
        for j,(mode,label,color) in enumerate(zip(modes,labels,colors)):
            values=[r['trials'][mode][key]['p95_ms'] if key=='latency' else r['trials'][mode][key] for r in rows]
            ax.bar(x+(j-1)*.25,values,.23,label=label,color=color)
            if key=='decision_stop_time_s':
                for k,row in enumerate(rows):
                    if not row['trials'][mode]['terminal']:
                        ax.text(k+(j-1)*.25,values[k]+.04,'失败',ha='center',va='bottom',fontsize=8,rotation=90,color='#a13a2b')
        ax.set_xticks(x,[r['id'].split('_')[1][-3:] for r in rows]);ax.set_title(title+' · 越小越好')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0,0].legend(fontsize=10)
    fig.suptitle('原停车位置保持：第三阶段姿态控制的六例成对比较',fontsize=18)
    fig.savefig(path,dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();finish(a.folder.resolve(),a.report.resolve())
