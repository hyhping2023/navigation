"""Combine three same-source runs into one offline video/cloud/map review."""
import base64,gzip,hashlib,html,json,re,subprocess,sys,time
from pathlib import Path
PRIMARY=Path(__file__).resolve().parents[1];ROOT=PRIMARY.parents[2]
OUT=PRIMARY.with_name(PRIMARY.name+'_stability')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    folders=[PRIMARY]+[PRIMARY.with_name(PRIMARY.name+f'_repeat_{i:02d}') for i in [1,2]]
    began=time.monotonic()
    while not all((p/'delivery_receipt.json').exists() for p in folders):
        if time.monotonic()-began>14400:raise TimeoutError('Frozen repetition reports not delivered')
        time.sleep(5)
    OUT.mkdir(exist_ok=False)
    manifest=[];payloads=[];runs=[];source_receipts=[];base=None;case_rows=[]
    source_manifest=read(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json')
    for index,folder in enumerate(folders):
        plan=read(folder/'experiment_plan.json');receipt=read(folder/'delivery_receipt.json')
        score=read(folder/'v4_task_scores.json');summary=read(folder/'navigation_summary.json')
        assert receipt['passed'] and plan['revision']=='rgbd-v4-target-centered-dev-v17'
        assert read(folder/'runs/kitchen20_12/frozen_source_sha256.json')==source_manifest
        assert plan['cases']==['kitchen20_12'] and plan['engineering_reexecuted']==(index==0)
        assert score['completed']==summary['completed_results']==1
        source= (folder/'index.html').read_text()
        raw=re.search(r'id="payload-0">(.*?)</script>',source,re.S).group(1)
        movie=re.search(r'id="video-0">(.*?)</script>',source,re.S).group(1)
        data=json.loads(gzip.decompress(base64.b64decode(raw)))
        label='主轮' if index==0 else f'冻结复测{index}'
        name='kitchen20_12 · '+label
        data['summary'].update(case=name,actual_case_id='kitchen20_12',repetition_label=label,
            source_report=str((folder/'index.html').relative_to(ROOT)))
        packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        payloads.append(f'<script type="application/octet-stream" id="payload-{index}">'+base64.b64encode(packed).decode()+'</script>\n')
        payloads.append(f'<script type="application/octet-stream" id="video-{index}">'+movie+'</script>\n')
        row=summary['cases'][0];task=score['cases'][0]
        manifest.append(dict(index=index,name=name,group='transfer',strict=bool(row['strict']),
            practical=bool(row['practical']),collision=bool(row['contacts']),outcome=row['outcome'],
            sim_seconds=row['sim_seconds'],frames=row['frames']))
        case_rows.append(dict(row,case=name,actual_case_id='kitchen20_12',source_report=str(folder.relative_to(ROOT))))
        run=dict(label=label,case='kitchen20_12',source_report=str(folder.relative_to(ROOT)),
            task_success=task['success'],strict=summary['strict'],practical=summary['practical'],
            collisions=summary['collisions'],sim_seconds=row['sim_seconds'],semantic_calls=summary['semantic_calls'],
            engineering_reexecuted=plan['engineering_reexecuted'],reviewed_arrivals=task['reviewed_arrivals'],
            source_receipt_sha256=sha(folder/'delivery_receipt.json'),
            computation=read(folder/'computation_breakdown.json')['timings'])
        run['second_leg_started']=row['second_leg_started']
        run['execution_scope']='两段均执行' if row['second_leg_started'] else '源未到，第二段未开始'
        runs.append(run);source_receipts.append(dict(report=str(folder.relative_to(ROOT)),sha256=sha(folder/'index.html')))
        if index==0:base=source
    start=base.index('<script type="application/octet-stream" id="payload-0">')
    movie_start=base.index('<script type="application/octet-stream" id="video-0">',start)
    end=base.index('</script>',movie_start)+len('</script>')
    prefix,suffix=base[:start],base[end:]
    suffix=re.sub(r'const MANIFEST=\[.*?\],\$=id',lambda m:'const MANIFEST='+json.dumps(manifest,ensure_ascii=False)+',$=id',suffix,count=1,flags=re.S)
    table=[]
    for r in runs:
        href='../'+Path(r['source_report']).name+'/index.html'
        table.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['label'],r['execution_scope'],'通过' if r['task_success'] else '未通过',r['sim_seconds'],r['strict'],r['practical'],r['collisions'],r['semantic_calls']])+f'<td><a href="{href}">原始报告</a></td></tr>')
    passed=sum(r['task_success'] for r in runs)
    intro=f'<section class="card"><h2>第十六修订 · 同一初态三次连续转移任务尝试</h2><p>新工作区前缘对正合同 {passed}/3；每次均需案板与洗手台两段通过。482份运行来源、模型、地图、初态、参数和独立评分保持。主轮执行2268项完整工程检查；两次复测仅复用已逐项核对的原回执。</p><p>这是同一case的三次冻结重复，独立初态仅1个。原严格和实用评分并列，旧失败保留；实时、硬件与机械臂操作仍未验收。下方选择器可切换三次完整视频、同帧SAM、三维点云、近期／长期地图和控制时间线。</p><div style="overflow:auto"><table><tr><th>运行</th><th>实际执行范围</th><th>新合同</th><th>仿真秒</th><th>原严格</th><th>原实用</th><th>接触</th><th>SAM</th><th>证据</th></tr>'+''.join(table)+'</table></div><p><a href="../kitchen20_v4_operable_20261113_v9/index.html">前修订洗手台单目标通过及连续转移失败报告（单列，不计入三次复测）</a></p></section>'
    if not all(r['task_success'] for r in runs):
        intro+='<section class="card"><h3>未通过记录保留</h3><p>未通过的实际终态、第二段是否启动及原评分见上表；只按本修订各次原始结果统计，不用旧版失败原因代替本次诊断。</p></section>'
    marker='<section class="card"><h2>深度V4：工作区区域保持与前缘对正</h2>'
    assert marker in prefix;prefix=prefix.replace(marker,intro+marker,1)
    prefix=prefix.replace('<h3>本轮实际结果</h3>','<h3>主轮详细结果（冻结复测见上表与选择器）</h3>',1)
    prefix=prefix.replace('本轮计划执行1例','主轮一次与两次同源复测，共3次执行')
    (OUT/'index.html').write_text(prefix+''.join(payloads)+suffix)
    summary=dict(planned=3,completed_results=3,cases=case_rows,
        strict=sum(r['strict'] for r in runs),practical=sum(r['practical'] for r in runs),
        collisions=sum(r['collisions'] for r in runs),semantic_calls=sum(r['semantic_calls'] for r in runs))
    write(OUT/'navigation_summary.json',summary)
    stability=dict(passed=passed==3,protocol='workarea_front_aligned_v1',revision='rgbd-v4-target-centered-dev-v17',
        runs=runs,complete_runs=3,new_task_successes=passed,unique_initial_cases=1,
        immutable_source_files=len(source_manifest),source_manifest_sha256=sha(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json'),
        real_time_accepted=False,hardware_accepted=False,arm_operation_validated=False,
        automatic_retries=0,automatic_parameter_tuning=False)
    write(OUT/'stability_summary.json',stability)
    write(OUT/'embedded_report_receipt.json',dict(output=str(OUT/'index.html'),
        sha256=sha(OUT/'index.html'),bytes=(OUT/'index.html').stat().st_size,
        data_cases=3,planned_cases=3,source_reports=source_receipts,
        external_media_required=False,new_navigation_runs=0,display_aliases_do_not_create_new_cases=True))
    # Keep the main report's evidence links valid in this derived report;
    # each repetition also retains its own explicitly linked original report.
    for name in ['engineering','audits','v4_execution_validation.json','v4_task_scores.json',
                 'startup_validation.json','actual_branch_coverage.json','physics_owner_offline_audit.json',
                 'computation_breakdown.json','review_summary_fragment.html','archived_failure_replay.json','archived_pending_view_replay.json','archived_entry_heading_replay.json','archived_completed_view_support_probe.json','archived_completed_view_handover_replay.json']:
        p=PRIMARY/name
        if p.exists() and not (OUT/name).exists():(OUT/name).symlink_to(p,target_is_directory=p.is_dir())
    subprocess.run(['node',str(PRIMARY/'evaluation_tools/check_report.cjs'),str(OUT)],cwd=ROOT,check=True,
        stdout=(OUT/'browser.log').open('w'),stderr=subprocess.STDOUT)
    write(OUT/'delivery_receipt.json',dict(passed=True,scope='derived_same_source_stability_report_no_new_navigation',
        source_reports=source_receipts,report_sha256=sha(OUT/'index.html'),browser_sha256=sha(OUT/'browser_validation.json'),
        stable_on_repeated_case=stability['passed'],new_navigation_runs=0,new_model_calls=0))
    print(json.dumps(dict(report=str(OUT/'index.html'),stable_on_repeated_case=stability['passed'],cases=3)),flush=True)

if __name__=='__main__':main()
