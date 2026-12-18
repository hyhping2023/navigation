"""Publish an audited development result to the workspace navigation index."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def read(path): return json.loads(path.read_text())
def write(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();root=Path(__file__).resolve().parents[3]
    summary=read(out/'navigation_summary.json');startup=read(out/'startup_validation.json')
    gate=read(out/'engineering/engineering_gate.json');audit=read(out/'audits/audit_summary.json')
    browser=read(out/'browser_validation.json');comparison=read(out/'speed_comparison.json')
    if not (summary['completed_results']==1 and gate['all_checks_passed'] and audit['passed'] and browser['passed']):
        raise RuntimeError('Cannot register an incomplete or unaudited result')
    before=out/'registration_before';before.mkdir(exist_ok=False)
    names=['AGENTS.md','classroom_scene/current_evaluation.json','depth_method/README.md','classroom_scene/index.html']
    for name in names:
        target=before/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,target)
    rel=str(out.relative_to(root));item=startup['cases'][0];nav=summary['cases'][0]
    p=root/'classroom_scene/current_evaluation.json';registration=read(p)
    assert registration['policy_release']=='rgbd-v2final' and registration['selected_scene']=='scanned_kitchen_v1'
    registration['previous_development_evaluation']=registration['latest_evaluation']
    prior_path='classroom_scene/evaluations/kitchen20_transit_speed_20261109_v4'
    additional_runs=1
    if prior_path not in registration['development_reports']:
        prior=read(root/prior_path/'navigation_summary.json')
        registration['navigation_runs']+=prior['completed_results']
        registration['semantic_model_calls']+=prior['semantic_calls']
        registration['development_reports'].append(prior_path);additional_runs+=prior['completed_results']
    registration['navigation_runs']+=1;registration['semantic_model_calls']+=summary['semantic_calls']
    registration['development_candidate']=summary['policy'];registration['development_reports'].append(rel)
    registration['report']=rel+'/index.html'
    registration['latest_evaluation']=dict(path=rel,policy=summary['policy'],candidate_not_default=True,
        cases=[nav['case']],completed_results=1,strict=summary['strict'],practical=summary['practical'],
        collisions=summary['collisions'],frames=nav['frames'],stage2_cases=summary['stage2_cases'],
        stage3_cases=summary['stage3_cases'],all_causal_safety_replays_passed=summary['all_safety_replays_passed'],
        engineering_tests_passed=gate['passed'],algorithm_changed=True,speed_parameters_changed=True,
        original_localization_or_collision_thresholds_changed=False,default_release_changed=False)
    write(p,registration)
    phase3='未进入阶段三' if item['stage3_first_s'] is None else f"{item['stage3_first_s']:.1f}秒进入阶段三"
    text=(f"\n- **阶段二速度优化最新开发候选**：`{summary['policy']}`，入口 `depth_method/candidates/rgbd-v2-transit-speed-v4/run.py`，360份冻结来源，继承上述v3定位修复。未知目标探索保留原0.12米/秒、0.6米子目标和0.3米前视；已建立三维目标的接近段才使用最高0.15米/秒、最长0.9米子目标及0.35米前视。原搜索几何保持，快速段固定虚拟方向前视避免子目标末端急转，方向参考不授权越过实际子目标。全部提前制动覆盖余量按实际速度重算，阶段三仍为0.03米/秒／0.2弧度每秒，预停靠转向空间、地图、定位／碰撞门槛、起点证书、45／120秒预算和原评分保持。{gate['passed']}/{gate['total']}完整工程检查通过，无过滤或豁免。前置速度v1为1532/1534、v2为1533/1535，均原生0；修复深度侧控制依赖后1536项通过，首次SAM资源链接初始化失败亦为导航0。速度v3实际12一次在47.8秒首次配准拒绝、55.8秒失跟终止，559帧／66SAM／零接触／严格0/1，完整报告保留于速度评测v4；本版不改写该失败。\n"
        f"- [速度优化完整报告]({rel}/index.html)内嵌本轮完整视频、点云、地图与控制时间线，来源／同帧SAM／全部提前制动回放及浏览器检查通过。本候选仅同初态12一次实际执行：`{item['outcome']}`，{item['sim_seconds']:.1f}仿真秒，{nav['frames']}帧，严格{summary['strict']}/1、实用{summary['practical']}/1、碰撞{summary['collisions']}/1、失跟{item['total_tracking_loss_frames']}帧；{phase3}，源工作区确认={nav['source_completed']}、第二段已开始={nav['second_leg_started']}。最大位置误差峰值{item['max_position_error_m_evaluation_only']*100:.2f}厘米（原24.42厘米），位置精度退化，不能称为完整导航或定位稳定验收。结果与速度／阶段耗时对照见`speed_comparison.json`，不把不同观察路线的耗时差全部解释为车速提升。累计{registration['navigation_runs']}次新地图执行仍只复用5个初态、跨版本，剩余15个初态未执行；默认深度rgbd-v2final、雷达v8final保持，实时和硬件仍未验收。\n")
    p=root/'AGENTS.md';content=p.read_text().replace('最新独立候选 `rgbd-v2-yaw-recovery-dev-v3`','该轮独立候选 `rgbd-v2-yaw-recovery-dev-v3`')
    marker='<!-- current-classroom-map-20261108:end -->';assert marker in content
    p.write_text(content.replace(marker,text+marker,1))
    p=root/'depth_method/README.md'
    with p.open('a') as stream:
        stream.write(f"\n阶段二速度优化开发候选：[`rgbd-v2-transit-speed-dev-v4`](candidates/rgbd-v2-transit-speed-v4/README.md)，未知目标探索保留0.12米/秒／0.6米，目标定位后的接近段最高0.15米/秒／0.9米，修正末端追点急转，阶段三仍0.03米/秒。完整工程检查{gate['passed']}/{gate['total']}；同初态12一次实际运行结果为`{item['outcome']}`，严格{summary['strict']}/1。位置误差峰值升至{item['max_position_error_m_evaluation_only']*100:.2f}厘米，完整导航仍未通过。详见[完整报告](../{rel}/index.html)。默认发布rgbd-v2final保持。\n")
    p=root/'classroom_scene/index.html';content=p.read_text()
    notice=(f'<p style="padding:12px;background:#edf5fb;border-radius:8px">最新开发评测：<a href="{rel.removeprefix("classroom_scene/")}/index.html">阶段二速度优化完整报告</a>；同初态12一次，终态 {item["outcome"]}，严格 {summary["strict"]}/1。默认发布仍为rgbd-v2final，全部20例尚未执行。</p>')
    closing='</body>' if '</body>' in content else '</html>' if '</html>' in content else None
    p.write_text(content.replace(closing,notice+closing,1) if closing else content+notice)
    shutil.copy2(Path(__file__),out/'registration_source.py')
    write(out/'registration_receipt.json',dict(registration_source_sha256=sha(out/'registration_source.py'),default_release_changed=False,navigation_scores_rewritten=False,
        previous_registration_preserved='registration_before',updates_sha256={name:sha(root/name) for name in names},
        report_sha256=sha(out/'index.html'),actual_new_navigation_runs=additional_runs,unique_initial_cases_remain=5))
    print(json.dumps(dict(report=rel+'/index.html',navigation_runs=registration['navigation_runs'],
        default_release_changed=False,strict=summary['strict'])),flush=True)


if __name__=='__main__': main()
