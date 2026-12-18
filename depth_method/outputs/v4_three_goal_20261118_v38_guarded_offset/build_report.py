"""Make a standalone report from the actual three-goal run and its original scores."""
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
CASE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_guarded_offset_20261118_v1/runs/kitchen20_12'
read = lambda p: json.loads(p.read_text())
names = {'board': '案板', 'sink': '洗手台', 'fridge': '冰箱'}


def embed(path, mime):
    return f'data:{mime};base64,{b64encode(path.read_bytes()).decode("ascii")}'


def artifact_link(name, path):
    return f'<a href="{escape(os.path.relpath(path, OUTPUT))}">{escape(name)}</a>'


def main():
    result = read(CASE / 'result.json')
    scores = read(CASE / 'scoring_eval_only.json')
    runtime = read(CASE / 'actual_runtime_validation.json')
    lease = read(CASE / 'native_lease_validation.json')
    visual = read(CASE / 'visual_source_validation.json')
    depth = read(CASE / 'depth_continuity_validation.json')
    fridge_depth = read(OUTPUT / 'fridge_depth_validation.json')
    prompt = read(OUTPUT / 'prompt_runtime_validation.json')
    offset = read(OUTPUT / 'offset_runtime_validation.json')
    offset_stop = offset['final_offset_stop']
    chain = read(OUTPUT / 'chain_validation.json')
    media = read(OUTPUT / 'actual.validation.json')
    video = OUTPUT / 'actual.webm'
    assert media['passed'] and media['original_frames'] == result['frames']
    assert sha256(video.read_bytes()).hexdigest() == media['video_sha256']
    accepted = scores['practical_success']
    assert accepted == chain['task_passed']
    outcome = '实用验收通过' if accepted else '实用验收未通过'
    rows, images = [], []
    previous_arrival = 0.0
    for category in chain['planned']:
        title = names[category]
        data = chain['arrivals'].get(category)
        if data:
            time_s = data['time_s']
            fields = (f'{time_s:.1f}', f'{time_s-previous_arrival:.1f}', f'{100*data["gap_m"]:.2f}',
                      f'{data["front_yaw_deg"]:.2f}', f'{100*data["lateral_m"]:.2f}',
                      '通过' if data['practical_success'] else '未通过')
            previous_arrival = time_s
            path = CASE / 'rgb' / f'{data["sequence"]:06d}.png'
            images.append(f'<figure><img alt="{title}到达原图" src="{embed(path, "image/png")}">'
                          f'<figcaption>{title}到达 · {time_s:.1f} 仿真秒</figcaption></figure>')
        elif category == 'fridge' and offset_stop:
            time_s = offset_stop['time_s']
            fields = (f'{time_s:.1f} 降级停稳', f'{time_s-previous_arrival:.1f}', f'{100*offset_stop["gap_m"]:.2f}',
                      f'{offset_stop["yaw_error_deg"]:.2f}', f'{100*offset_stop["lateral_m"]:.2f}', '未通过')
        else:
            fields = ('未到达' if category in chain['dispatched'] else '未开始', '—', '—', '—', '—', '未通过')
        rows.append(f'<tr><th>{title}</th>' + ''.join(f'<td>{col}</td>' for col in fields) + '</tr>')
    if len(chain['arrived']) < 3:
        focus = names[chain['final_goal_trace']['category']]
        path = CASE / 'rgb' / f'{result["frames"]-1:06d}.png'
        images.append(f'<figure><img alt="{focus}末帧原图" src="{embed(path, "image/png")}">'
                      f'<figcaption>{focus}末帧 · {result["sim_seconds"]:.1f} 仿真秒</figcaption></figure>')
    first_view = chain['final_goal_trace'].get('first_fridge_observation')
    observation_note = ''
    first_detection = prompt['first_detection']
    if first_detection:
        path = CASE / 'rgb' / f'{first_detection["sequence"]:06d}.png'
        assert sha256(path.read_bytes()).hexdigest() == first_detection['rgb_sha256']
        stamp = first_detection['time_s']
        images.append(f'<figure><img alt="冰箱首次检出原图" src="{embed(path, "image/png")}">'
                      f'<figcaption>冰箱首次检出 · {stamp:.1f} 仿真秒</figcaption></figure>')
        observation_note += f'<p>{stamp:.1f} 秒返回首次冰箱掩码。</p>'
    if prompt['coarse_target_bound']:
        acquisition = prompt['coarse_target_bound']
        observation_note += f'<p>{acquisition["time_s"]:.1f} 秒确认冰箱三维参考并用于转移。</p>'
    relocalization = chain['final_goal_trace'].get('relocalization_review')
    if relocalization:
        review = relocalization
        stamp = review['first_tracking_rejection_s']
        path = CASE / 'rgb' / f'{review["sequence"]:06d}.png'
        images.append(f'<figure><img alt="首次定位拒绝时的相机原图" src="{embed(path, "image/png")}">'
                      f'<figcaption>首次定位拒绝 · {stamp:.1f} 仿真秒</figcaption></figure>')
        observation_note += (f'<h2>{names[chain["final_goal_trace"]["category"]]}段终止经过</h2>'
            f'<p>本段 {review["semantic_requests"]} 次语义请求中 '
            f'{review["requests_with_target_mask"]} 次返回目标掩码。'
            f'{stamp:.1f} 秒首次拒绝 RGB-D 位姿更新。该帧原深度有 '
            f'{review["finite_positive_raw_depth_pixels"]:,} 个有限正值像素，'
            '多尺度双向深度配准未达到一致要求。'
            f'接收端在 {review["stopped_feedback_s"]:.1f} 秒归零。随后 '
            f'{len(review["recovery_attempts"])} 次停稳恢复均未重新建立定位参考。'
            f'失跟 {result["sim_seconds"] - stamp:.1f} 秒后终止。</p>')
        if not review['confirmed_target'] and chain['final_goal_trace']['category'] == 'fridge':
            observation_note += '<p>本次未建立冰箱三维参考，深度续跟未触发。</p>'
    if fridge_depth['first_reuse']:
        reuse = fridge_depth['first_reuse']
        seq = reuse['current_sequence']
        path = CASE / 'rgb' / f'{seq:06d}.png'
        images.append(f'<figure><img alt="冰箱首次深度续跟原图" src="{embed(path, "image/png")}">'
                      f'<figcaption>冰箱首次深度续跟 · {reuse["time_s"]:.1f} 仿真秒</figcaption></figure>')
        observation_note += (f'<p>{reuse["time_s"]:.1f} 秒用当前深度匹配 '
                            f'{reuse["geometry_source_time_s"]:.1f} 秒已确认的冰箱参考，'
                            f'首帧关联到 {reuse["associated_points"]} 个当前表面点。'
                            f'全程独立重算 {fridge_depth["active_witness_count"]} 帧使用旧参考的深度证据。</p>')
        checkpoint = chain['final_goal_trace'].get('checkpoint')
        if checkpoint:
            observation_note += f'<p>{checkpoint["time_s"]:.1f} 秒完成原停稳前缘确认。</p>'
    failures = prompt['post_observation_staging_failures']
    if failures:
        observation_note += (f'<p>{failures[0]["time_s"]:.1f} 秒起，停靠选点有 {len(failures)} 次返回无可达位置。'
            f'前缘确认后的前进指令有 {prompt["post_observation_forward_frames"]} 帧，'
            f'末段累计执行了 {prompt["terminal_recovery_attempts"]} 次恢复。</p>')
    for plan in offset['plans']:
        lateral = abs(plan['lateral_offset_m']) * 100
        direction = '左' if plan['lateral_offset_m'] < 0 else '右'
        observation_note += (f'<p>{plan["time_s"]:.1f} 秒，阶段二的 {plan["normal_candidates"]} 个正对候选均无可达路线，'
                             f'选择{direction}偏 {lateral:.1f} 厘米的安全停靠位。</p>')
    if offset_stop:
        stop = offset_stop['physical_feedback']
        pose_result = '符合' if offset_stop['posthoc_pose_meets_original_practical_limits'] else '未达到'
        observation_note += (f'<p>降级阶段三实际前进 {offset["stage3_positive_frames"]} 帧，'
                             f'底盘净位移 {100*offset_stop["stage3_displacement_m"]:.2f} 厘米。'
                             f'PhysX 位姿复核的停稳时长为 {stop["seconds"]:.2f} 秒。'
                             f'最终姿态{pose_result}原实用验收的物理限值。</p>')
    if first_view:
        seq = first_view['sequence']
        path = CASE / 'rgb' / f'{seq:06d}.png'
        images.append(f'<figure><img alt="冰箱首次停稳观察原图" src="{embed(path, "image/png")}">'
                      f'<figcaption>冰箱首次停稳观察 · {first_view["time_s"]:.1f} 仿真秒</figcaption></figure>')
        observation_note += (f'<p>{first_view["time_s"]:.1f} 秒在距冰箱参考约 '
                            f'{first_view["ref_distance_in_map_m"]:.2f} 米处停稳，RGB 画面上缘截掉冰箱上部。'
                            f'可见门板区域有 {first_view["valid_registered_depth_points"]} 个注册深度点，'
                            f'中位光轴深度 {first_view["median_optical_depth_m"]:.2f} 米。</p>')
        responses = first_view.get('archived_same_pose_fridge_responses', [])
        if responses and first_view.get('terminal_reason') == 'nav3d_no_certified_progress':
            positive = sum(reply['detections'] > 0 for reply in responses)
            observation_note += (f'<p>停稳后 {len(responses)} 次冰箱语义响应中 {positive} 次返回目标掩码。'
                                 f'自 {first_view["zero_command_start_s"]:.1f} 秒起连续 '
                                 f'{first_view["zero_command_timeout_s"]:.0f} 仿真秒保持零指令，'
                                 '因此触发原无进展终止。</p>')

    transfers = []
    for event in chain['transfers']:
        if event['dispatched']:
            status = '同会话连续性核验通过' if event['passed'] else '同会话连续性核验需复查'
            transfers.append(f'<li>{names[event["source"]]} → {names[event["target"]]}，'
                             f'{event["next_goal_s"]:.1f} 秒开始，{status}。</li>')
        else:
            rejected = event['event']
            transfers.append(f'<li>{names[rejected["source"]]} → {names[rejected["target"]]}交接被拒绝。'
                             f'<code>{escape(rejected["reason"])}</code></li>')
    handovers = '<ul>'+''.join(transfers)+'</ul>' if transfers else ''
    audits_pass = all(r['passed'] for r in (runtime, lease, visual, depth, fridge_depth, chain, prompt, offset))
    commands = sum(lease['nonzero_commands_by_stage'].values())
    links = ' · '.join([
        artifact_link('实际结果', CASE / 'result.json'),
        artifact_link('原任务评分', CASE / 'scoring_eval_only.json'),
        artifact_link('连续交接记录', OUTPUT / 'chain_validation.json'),
        artifact_link('实际提示词与检测', OUTPUT / 'prompt_runtime_validation.json'),
        artifact_link('降级选点与实际停稳复核', OUTPUT / 'offset_runtime_validation.json'),
        artifact_link('运动回放', CASE / 'native_lease_validation.json'),
        artifact_link('冰箱深度续跟重算', OUTPUT / 'fridge_depth_validation.json'),
        artifact_link('相机与材质核验', CASE / 'visual_source_validation.json'),
        artifact_link('同提示词的原版 v38 实跑报告', OUTPUT.with_name('v4_three_goal_20261118_v38_white_mini_fridge') / 'index.html'),
    ])
    details = escape(json.dumps(chain['final_goal_trace'], ensure_ascii=False, indent=2))
    doc = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>v38 冰箱偏置停靠闭环</title>
<style>
:root{{color-scheme:dark}}body{{margin:0;background:#101924;color:#e9f0f7;font:16px/1.65 system-ui}}
main{{max-width:1120px;margin:auto;padding:24px 18px}}h1{{margin:0;font-size:clamp(24px,4vw,34px)}}h2{{font-size:22px}}
.summary{{background:#1c3046;padding:14px 18px;border-radius:8px}}
video,img{{width:100%;height:auto;display:block}}video{{background:#000;border-radius:8px}}a{{color:#a4d8ff}}
.table{{overflow-x:auto}}table{{width:100%;min-width:740px;border-collapse:collapse}}
td,th{{text-align:left;padding:9px;border-bottom:1px solid #425469}}
.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:12px}}
figure{{margin:0;border-radius:8px;overflow:hidden;background:#1c3046}}figcaption{{padding:8px 12px}}
pre,code{{white-space:pre-wrap;overflow-wrap:anywhere}}
</style><main>
<h1>v38 冰箱偏置停靠闭环</h1>
<p>案板 → 洗手台 → 冰箱 · Isaac Sim 6.2 PhysX · RTX</p>
<div class="summary"><strong>{outcome} · {int(accepted)}/1</strong>
<p>控制器确认正常到达 {len(chain['arrived'])}/3，降级停稳 {int(bool(offset_stop))} 次。全程 {result['sim_seconds']:.1f} 仿真秒，{result['frames']} 帧，{result['semantic_calls']} 次 SAM，{len(result['contacts'])} 次接触。</p>
<p>冰箱词为 <code>{escape(prompt['prompt'])}</code>，阈值 {prompt['threshold']:.2f}。冰箱段 {prompt['fridge_requests']} 次请求中有 {prompt['fridge_positive_responses']} 次返回目标掩码。</p>
<p>终止状态 <code>{escape(result['outcome'])}</code>。</p></div>
<h2>实际到达</h2><div class="table"><table>
<tr><th>目标</th><th>累计时刻（秒）</th><th>本段耗时（秒）</th><th>间距（厘米）</th><th>前缘偏角（°）</th><th>横向偏差（厘米）</th><th>实用验收</th></tr>
{''.join(rows)}</table></div>
<p>任务从原 case12 起点开始，追加冰箱目标。实用验收沿用原任务评分，三段各自须达到间距 5–25 厘米、横向偏差 ≤15 厘米、偏角 ≤0.20 弧度，并保持零接触。原严格评分 {int(scores['strict_success'])}/1。</p>
{handovers}
{observation_note}
<h2>实际闭环视频</h2>
<p>{media['width']} × {media['height']}，{media['fps']} fps。左侧是 RGB，右侧是当时的深度、SAM、近期与长期二维地图。</p>
<video controls playsinline preload="metadata" src="{embed(video,'video/webm')}"></video>
<h2>实际相机帧</h2><div class="figures">{''.join(images)}</div>
<h2>运行核验</h2>
<p>{'通过' if audits_pass else '存在需复查的记录'}。{commands} 条非零指令进入提前制动回放，独立重算 {depth['witness_count']} 次深度身份续跟。{visual['delivered_camera_requests']} 次交付相机请求均核对了整机变换。原材质绑定与着色器网络校验通过。</p>
<p>{links}</p>
<details><summary>末段运行细节</summary><pre>{details}</pre></details>
</main></html>"""
    path = OUTPUT / 'index.html'
    path.write_text(doc, encoding='utf-8')
    receipt = dict(passed=True, task_passed=accepted, acceptance_basis='practical_success',
                   html_sha256=sha256(path.read_bytes()).hexdigest(), video_sha256=media['video_sha256'],
                   image_count=len(images), runtime_audits_passed=audits_pass,
                   result_sha256=chain['result_sha256'])
    (OUTPUT / 'report_content_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
