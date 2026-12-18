"""Verify evidence/history, then append a factual workspace experiment note."""
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    summary=read(OUT/'summary.json');browser=read(OUT/'browser_validation.json')
    assert browser['passed'] and browser['html_sha256']==sha(OUT/'index.html')
    assert summary['new_navigation_runs']==0 and summary['new_offline_model_calls']==79
    assert summary['causal_maps_identical'] and summary['semantic_entry_independent_replays_identical']
    assert summary['paired_old_front_routes']==0 and summary['paired_front_free_routes']==summary['paired_states']==6
    assert summary['static_views_with_metric_detection']==0 and summary['static_views']==2
    assert read(OUT/'static_renderer_shutdown.json')['exited']
    protected=read(OUT/'protected_before.json')
    differences=[n for n,h in protected.items() if not (ROOT/n).is_file() or sha(ROOT/n)!=h]
    assert not differences,differences
    inputs=read(OUT/'local_experiment.json')['inputs_sha256']
    bad_inputs=[n for n,h in inputs.items() if not (ROOT/n).is_file() or sha(ROOT/n)!=h]
    assert not bad_inputs,bad_inputs
    materials=read(OUT/'metal_material_source_audit.json')
    assert materials['passed'] and summary['materials_equal_to_v27']
    write(OUT/'preservation_validation.json',dict(passed=True,protected_files=len(protected),
        changed=[],input_files_verified=len(inputs),input_changes=[],
        current_evaluation_unchanged=True,frozen_v27_source_unchanged=True,
        default_selection_unchanged=True,verification_precedes_workspace_note=True))
    programs={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.py','.js')}
    write(OUT/'experimental_source_sha256.json',programs)
    tooling=read(OUT/'tooling_attempts.json')
    tooling['browser_attempts'].extend([dict(attempt=2,passed=False,log='browser_validation_attempt_02.log',
        cause='Bundled Chromium has no H264 decoder; preserved MP4 and transcoded existing media to VP9 WebM, no model/navigation repeated.'),
        dict(attempt=3,passed=True,log='browser_validation_03.log',
        scope='Desktop/mobile offline images, full VP9 playback, tail seek, no external requests')])
    write(OUT/'tooling_attempts.json',tooling)
    before=(ROOT/'AGENTS.md').read_bytes();(OUT/'AGENTS_before.md').write_bytes(before)
    assert b'depth-v28-basin-local-20261117:begin' not in before
    note='''<!-- depth-v28-basin-local-20261117:begin -->
## v28 盆体与无前缘方案局部实验（2026-11-17，无新闭环）

- 用户要求先做局部实验。独立输出 `depth_method/outputs/v4_basin_local_20261117_v28/`，内有仅供局部探针使用的 `local_policy.py`，未登记正式v28候选或完整运行入口。默认仍v17，全部冻结候选、原场景／任务和历史报告保持。[局部HTML](depth_method/outputs/v4_basin_local_20261117_v28/index.html)。本轮新导航0，离线SAM新增79（77张v27旧RGB＋2张新RTX静态图）；原导航累计89／导航SAM20585不变，评测登记未改。
- 固定提示词 `sink basin`、原0.45阈值、无盆体／水龙头／架子配对。原77次请求29次有盆体检测，原存档水龙头49次；不是逐张标注召回率。普通目标入口与原停稳窗口回放，盆体提交787／1027／1057，首次97.8–99.7秒近处观察窗口提交0；98.2／98.7秒均未检出。102.7／105.7秒为原策略恢复转向后的旧状态，不当作新策略结果。
- 1088帧原因果地图重建，99／102／105／108秒4份原地图占据、自由与原点逐格一致；26项独立旧状态探针。保持原旧前缘几何的受控组件对照中，6个盆体状态原停靠枚举路线0/6，无前缘径向规划6/6；加78.8秒粗定位共7/7有路线。通行候选中1次转向通过原生机身与全部提前制动，6次因原日志定位旋转→平移交接未就绪返回零；另外102.8秒局部视觉候选[0.03,-0.08]物理认证通过，105.8秒仅转向认证通过。均未执行；旧定位等待不证明新策略必然卡住，路线与物理认证不代替完整调度和到达。
- 79.0秒盆体粗参考距离1.337米，按已在观察范围内可原地面朝盆体的分支选当前点，另一个近侧圆弧位置也具原余量路线。两处RTX静态取景均可见盆体，但固定提示词均0检出。人工诊断小区域分别127／133个有效注册深度点，中位1.359／1.347米；人工区域未送入模型或策略。这两张漏检不能解释为量程不足。取景仅假定到达观察位，无路径／物理闭环执行。
- 16/16局部行为检查通过，未重跑完整工程门。裁切仅合成伺服／来源检查，真实裁切掩码关联入口、完整状态机、实际倒车换位、停靠精度与实时／硬件未验收；原型完整step_native仍继承v27，不可作为无前缘完整候选直接启动。当前结论为规划方向有局部证据，盆体固定提示词尚不满足接管条件。
- 26层USD组成、26项材质绑定／39份shader网络与v27一致；两次新相机请求各138个整机后代矩阵通过，未改金属参数。HTML内嵌960×360／5fps／31秒诊断视频：旧v27实际RGB，右侧同帧深度、新离线盆体SAM与真实来源时间、原近期和长期二维地图；155个合成帧无未来来源，明确不是新策略视频。桌面／手机离线4张图、全片播放和尾段跳转通过。
- 所有登记保护来源和本轮读取输入逐字复核保持，随后仅追加本节，旧AGENTS逐字保留。新自有渲染／模型进程均退出，未停止其他任务。首次浏览器夹具误写5张图、实际4张，修正夹具及报告计数元数据；第二次发现浏览器无H264解码器，保留MP4并转码既有视频为VP9 WebM，随后离线播放通过。模型／策略未重跑，两份原失败日志保留。凭证见 `summary.json`、`local_experiment.json`、`perception_replay.json`、`static_perception_validation.json`、`static_depth_review.json`、`preservation_validation.json`、`browser_validation.json` 与 `delivery_receipt.json`。
<!-- depth-v28-basin-local-20261117:end -->

'''
    (ROOT/'AGENTS.md').write_bytes(note.encode()+before)
    assert (ROOT/'AGENTS.md').read_bytes().endswith(before)
    write(OUT/'workspace_note_update.json',dict(passed=True,old_content_preserved_byte_for_byte=True,
        before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=sha(ROOT/'AGENTS.md'),
        authorization='User local experiment; append factual findings only'))
    evidence=[p for p in OUT.iterdir() if p.suffix=='.json' and p.name!='delivery_receipt.json']
    receipt=dict(completed=True,report=str((OUT/'index.html').relative_to(ROOT)),
        html_sha256=sha(OUT/'index.html'),summary=summary,
        evidence_sha256={p.name:sha(p) for p in evidence},
        protected_files_verified=len(protected),input_files_verified=len(inputs),
        only_existing_file_changed='AGENTS.md factual appended experiment note after preservation checks',
        actual_navigation_runs=0,offline_model_calls=79,automatic_navigation_retries=0)
    write(OUT/'delivery_receipt.json',receipt)
    print(json.dumps(dict(completed=True,report=receipt['report'],protected=len(protected),inputs=len(inputs),
        navigation_runs=0,model_calls=79),ensure_ascii=False))

if __name__=='__main__':main()
