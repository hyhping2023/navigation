"""Standalone final-selection report; no navigation or inference is launched."""
from pathlib import Path
import hashlib
import html
import json

FINAL=Path(__file__).resolve().parent
ROOT=FINAL.parents[2]
def read(p):return json.loads(p.read_text())
def esc(s):return html.escape(str(s))

def main():
    release=read(FINAL/'release_selection.json')
    cleanup=FINAL/'cleanup_receipt.json'
    progress=read(cleanup if cleanup.exists() else FINAL/'cleanup_progress.json')
    plan=read(FINAL/'cleanup_plan.json')
    files=progress.get('deleted_files',0);size=progress.get('deleted_logical_bytes',0)/1024**3
    status='完成' if progress.get('status')=='complete' else '进行中'
    reference=release['previous_validated_reference']
    oldrows=[]
    for item in plan['eligible']:
        folder=ROOT/'classroom_scene/evaluations'/item['name']
        summary=folder/'navigation_summary.json';score=folder/'v4_task_scores.json'
        data=read(summary) if summary.exists() else {}
        contract=read(score) if score.exists() else {}
        oldrows.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in [item['name'],
            data.get('completed_results','—'),contract.get('successes','—'),data.get('strict','—'),
            data.get('practical','—'),data.get('collisions','—')])+'</tr>')
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>rgbd-v4final 最终冻结版</title><style>
body{font:16px/1.7 system-ui,sans-serif;background:#f4f6fa;color:#192638;margin:0}main{max-width:1100px;margin:auto;padding:24px}section{background:white;border:1px solid #dfe5ed;border-radius:12px;padding:22px;margin:18px 0}h1,h2{line-height:1.3}h2{font-size:22px}a{color:#075ec2}code,pre{background:#edf2f8;padding:3px 6px;border-radius:4px}pre{overflow:auto;padding:16px}.note{border-left:5px solid #df9b24}.ok{color:#167348}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #e0e6ef;text-align:left}.muted{color:#637286}details{margin-top:14px}</style><main>
<h1>深度导航最终版 rgbd-v4final</h1><p>用户于2026-11-13指定，固定底层 v17；本次定版不启动新导航或模型。</p>
<section><h2>固定版本</h2><p><strong>485份冻结运行源码，完整工程检查2284/2284。</strong>原参数和源码SHA256保持，正式预停靠点固定，普通重连只修路线，临时补看位与正式终点分开；视野预测只用于选点。</p><p><a href="../../v4_final_selection.json">最终登记</a> · <a href="release_selection.json">完整冻结清单</a> · <a href="source_sha256.json">485份源码指纹</a> · <a href="README.md">运行说明</a> · <a href="../../../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v17/engineering/engineering_gate.json">原完整工程回执</a></p>
<pre>our_method/.venv/bin/python depth_method/scripts/run_v4final.py --mode verify
our_method/.venv/bin/python depth_method/scripts/run_v4final.py --mode prepare --output depth_method/run/final_case12 --case-id kitchen20_12</pre><p>原run_v4.py也进入此最终版。verify/prepare不运行模型或机器人；实际运行仍需新输出目录和匹配来源的完整工程回执。</p></section>
<section class="note"><h2>验证状态</h2><p><strong>当前 v17 完整导航0次、导航帧0、运动0、SAM推理0。</strong>唯一一次启动因远端临时Python环境缺失而初始化失败；环境现已恢复，失败记录保留，本次没有补跑。工程检查通过与用户定版不表示端到端导航已经验收。</p><p>实时、硬件、机械臂与广泛初态稳定性仍未验收。旧rgbd-v2final登记只为冻结继承依赖及历史复现保留；当前V4最终选择以本页及v4_final_selection.json为准。雷达v8final保持。</p></section>
<section><h2>保留的上一版完整参考</h2><p>v16同一case12“案板→洗手台”三次运行：当前工作面合同3/3、原实用3/3、原严格0/3、接触0。耗时204.6／172.9／175.9仿真秒；三次仍只有1个初态，不能转记为当前v17成绩。</p><p><a href="../../../classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability/index.html">打开三次完整视频、同帧SAM、三维点云、近期／长期地图和控制时间线</a></p></section>
<section><h2>当前运行逻辑</h2><p>单固定RGB-D与SAM3.1；实测IMU／编码器辅助平面关键帧SLAM。实体离地41.321～1035毫米内的深度终点标记障碍；穿过柱体且终点在外的射线提供自由观测，形成5厘米单2D地图，保持4厘米余量与未知不自动放行。</p><p>阶段一在固定起点环视；阶段二按整车外接圆快速到达已承诺的预停靠点，联合考虑目标视野和进场；阶段三用停稳观测及当前深度短进场，保持近似正对、图像居中、间距15～30厘米及0.5秒停稳。多目标沿认证实走轨迹返回较宽裕观察位，再接续下一目标。</p><p>真实扫描教室scanned_kitchen_v1、黑板启动区scanned-kitchen20-v2、17灯EV+6，单目标120秒／双目标240秒／启动45秒。原碰撞、制动、定位和独立评分保持。</p></section>
<section><h2>旧实验清理：__STATUS__</h2><p>清单__EXPERIMENTS__批，已移除__FILES__个文件，文件逻辑体积约__SIZE__GiB。该数值为移除文件体积，不是存储设备实际释放量。</p><p>清除旧视频、逐帧RGB-D／点云／地图、重复运行快照和诊断载荷。原始成绩、失败结论与来源记录保留为小体积摘要，已清理实验不再可重放。v17工程／初始化失败、v16三次完整证据、当前地图预检、冻结算法、原始资产、权重及雷达／memory／WAM保持。</p><p><a href="cleanup_plan.json">精确清理范围</a> · <a href="cleanup_progress.json">进度</a> · <a href="cleanup_receipt.json">实际清理回执</a> · <a href="historical_metadata_verification.json">历史成绩与失败指纹核验</a></p><details><summary>历史成绩摘要（保留原评分，不计为最终版成绩）</summary><div class="table"><table><tr><th>实验</th><th>完整结果</th><th>当轮工作面合同</th><th>原严格</th><th>原实用</th><th>碰撞例数</th></tr>__ROWS__</table></div></details></section>
<p class="muted">此页面是冻结、核验和清理说明，不生成新的导航运行或改写旧成绩。</p></main></html>'''
    document=document.replace('__STATUS__',status).replace('__EXPERIMENTS__',str(len(plan['eligible']))).replace('__FILES__',str(files)).replace('__SIZE__',f'{size:.2f}').replace('__ROWS__',''.join(oldrows))
    if progress.get('counters_are_lower_bounds'):
        document=document.replace('已移除'+str(files)+'个文件','已移除至少'+str(files)+'个文件')
        document=document.replace('文件逻辑体积约', '已计入的文件逻辑体积至少约')
        document=document.replace('该数值为移除文件体积，不是存储设备实际释放量。',
            '清理交接中的部分计数按下界登记；完成以旧载荷实际消失为准。体积是移除文件的逻辑体积，不是存储设备实际释放量。')
    (FINAL/'index.html').write_text(document)
    (FINAL/'summary_receipt.json').write_text(json.dumps(dict(passed=True,report_sha256=hashlib.sha256(document.encode()).hexdigest(),
        final_version='rgbd-v4final',policy=release['underlying_policy'],navigation_runs_added=0,
        cleanup_status=progress.get('status'),historical_scores_rewritten=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(report=str(FINAL/'index.html'),cleanup=status,deleted_files=files)))

if __name__=='__main__':main()
