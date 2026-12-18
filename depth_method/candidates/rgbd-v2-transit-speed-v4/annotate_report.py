"""Expose the measured localization regression beside the speed comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();plan=read(out/'experiment_plan.json')
    old_dir=Path(plan['baseline_case_directory']).parents[3]
    old=read(old_dir/'startup_validation.json')['cases'][0]
    new=read(out/'startup_validation.json')['cases'][0]
    comparison=dict(scope='same_initial_case_post_run_accuracy_comparison_not_independent_tasks',
        baseline=dict(max_position_error_m=old['max_position_error_m_evaluation_only'],
            max_yaw_error_deg=old['max_yaw_error_deg_evaluation_only'],tracking_loss_frames=old['total_tracking_loss_frames']),
        candidate=dict(max_position_error_m=new['max_position_error_m_evaluation_only'],
            max_yaw_error_deg=new['max_yaw_error_deg_evaluation_only'],tracking_loss_frames=new['total_tracking_loss_frames']),
        policy_GT_input=False,original_scores_changed=False,
        global_position_accuracy_regressed=new['max_position_error_m_evaluation_only']>old['max_position_error_m_evaluation_only'],
        complete_navigation_passed=False,default_release_changed=False)
    write(out/'localization_comparison.json',comparison)
    path=out/'index.html';before=sha(path);document=path.read_text()
    assert 'id="localizationAccuracy"' not in document
    card=(f'<section class="card" id="localizationAccuracy"><h2>提速结果与定位退化</h2>'
        f'<p>同初态单次开发对照：阶段三 {old["stage3_first_s"]:.1f} → {new["stage3_first_s"]:.1f} 秒；'
        f'位置误差峰值 {comparison["baseline"]["max_position_error_m"]*100:.2f} → {comparison["candidate"]["max_position_error_m"]*100:.2f} 厘米；'
        f'航向误差峰值 {comparison["baseline"]["max_yaw_error_deg"]:.2f} → {comparison["candidate"]["max_yaw_error_deg"]:.2f} 度。'
        f'本轮失跟 {new["total_tracking_loss_frames"]} 帧、零接触，但全局位置精度退化，120秒完整任务仍失败。不能将跟踪有效、阶段提前或回放通过当作完整导航稳定；本候选不替换默认冻结版。</p>'
        '<p>上述误差由运行结束后的物理轨迹评价，未输入策略；不同观察路线也影响本次对照。'
        '<a href="localization_comparison.json">定位精度对照JSON</a></p></section>')
    marker='<section class="card"><h2>新教室地图 · 目标定位后加速</h2>'
    assert marker in document
    path.write_text(document.replace(marker,card+marker,1))
    receipt=out/'embedded_report_receipt.json';shutil.copy2(receipt,out/'embedded_report_receipt_before_accuracy_annotation.json')
    data=read(receipt);data.update(sha256=sha(path),bytes=path.stat().st_size,accuracy_regression_explicit=True)
    write(receipt,data)
    source=out/'report_source';shutil.copy2(Path(__file__),source/'annotate_report.py')
    hashes=read(out/'report_source_sha256.json');hashes['annotate_report.py']=sha(source/'annotate_report.py')
    write(out/'report_source_sha256.json',hashes)
    write(out/'report_annotation_receipt.json',dict(before_sha256=before,after_sha256=sha(path),
        presentation_and_post_run_metrics_only=True,new_navigation_runs=0,scores_changed=False))
    print(json.dumps(comparison),flush=True)


if __name__=='__main__':main()
