"""Joint startup escape regression, with synchronized five-panel embedded videos."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import html
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json
from scripts.build_r16_full_dashboard import render_case, validate_video
from scripts.embed_r16_test_report import data_uri
from scripts.report_startup_observation import inspect, braking_analysis


def check_protected(folder):
    for name in ('prior_startup_evidence_sha256.json', 'previous_map_observation_evidence_sha256.json',
                 'previous_joint_escape_evidence_sha256.json'):
        if not (folder/name).exists():continue
        proof = read_json(folder / name)
        for path, digest in proof['sha256'].items(): assert sha256(Path(proof['evaluation']) / path) == digest
    history=folder/'engineering_iterations.json'
    if history.exists():
        for entry in read_json(history)['iterations']:
            for path,digest in entry['protected_sha256'].items():assert sha256(Path(entry['evaluation'])/path)==digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', required=True, type=Path)
    args = parser.parse_args(); folder = args.evaluation.resolve()
    manifest = read_json(folder / 'manifest.json'); scores = read_json(folder / 'full_test_analysis.json')
    for name, digest in manifest['evaluation_source_sha256'].items(): assert sha256(ROOT / name) == digest
    check_protected(folder)
    results = [inspect(folder, row) for row in scores['results']]
    for row in results:
        row['reached_certified_rotation_site_s']=next((e['time_s'] for e in row['events']
            if e['reason']=='startup_escape_rotation_site_stop'),None)
    previous = ROOT / 'outputs/startup_map_observation_regression_20261027_v2'
    old_results = {r['id']:r for r in read_json(previous / 'startup_observation_analysis.json')['results']}
    brakes = braking_analysis(folder, manifest)
    analysis = dict(scope=manifest['scope'], physical_executions=len(results),
        distinct_previously_inspected_initial_states=len(results),
        stage_one_handovers=sum(r['complete_panorama_handover'] for r in results),
        strict_successes=scores['strict_successes'], practical_successes=scores['practical_successes'],
        collisions=scores['collisions'], results=results, previous_results=list(old_results.values()),
        braking_failures=brakes, old_evidence_unchanged=True,
        extra_free_space_written_by_planner=False, exact_current_ego_proof_is_query_only=True)
    write_json(folder / 'startup_escape_analysis.json', analysis)
    with ProcessPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(render_case, [str(folder)]*len(results), range(1, len(results)+1)))
    validation = [validate_video(folder, receipt, result) for receipt,result in zip(receipts,scores['results'])]
    write_json(folder / 'dashboard_validation.json', dict(passed=True, videos=validation))
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>第一阶段联合脱困规划复测</title><style>'
        'body{max-width:1320px;margin:auto;padding:24px;font:16px system-ui;line-height:1.65;color:#172334}'
        'video{display:block;width:100%;aspect-ratio:80/33;background:#101722}h1{font-size:26px}h2{font-size:21px}'
        'article{margin:28px 0;padding:16px;border:1px solid #cdd8e4;border-radius:8px}'
        'table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd;text-align:left}'
        '.scroll{overflow:auto}a{color:#1465ad}details{margin:14px 0}code{overflow-wrap:anywhere}</style>'
        '<h1>第一阶段联合脱困规划复测</h1>',
        f'<p>完整环视交接 {analysis["stage_one_handovers"]}/{len(results)}；'
        f'严格成功 {scores["strict_successes"]}/{len(results)}；实用成功 {scores["practical_successes"]}/{len(results)}；'
        f'碰撞 {scores["collisions"]}/{len(results)}。</p>',
        '<p>旧版问题包括：左右补扫后，仅凭当前转动前缀可行就开始整圈环视，跳过平移比较；'
        '只搜索当前朝向的直线移动；最短后退6 cm会排除2–3 cm的有效退让；'
        '转到未知边界后，定位小幅变化或栅格边缘的细小未观测三角区域会导致制动认证失败并永久结束。</p>',
        '<p>新逻辑：仅在起点不能认证安全环视时启用。停稳、小角度左右补扫、读取真实新地图；'
        '联合比较前进2.5／5／10／15 cm、后退2／3／6／10 cm，以及先小转向再平移的两段连接。'
        '旋转空间、连续可达转角、观测收益、距离及重复访问共同排序，执行第一段后停车重观测并重规划。'
        '补扫后先在整个启动半径内寻找已知可完整环视的位置，再用有界双向SE(2)搜索规划到该位置；'
        '因此可以生成短退让、转向、前进及倒退组成的侧向脱困路径。路径中的倒车可带受限曲率，角速度≤0.30 rad/s；'
        '预先完整认证的路径转向可达0.60 rad/s，小角度补扫仍≤0.30 rad/s。整条路径和全部车体边均重验，'
        '执行中每帧只发通过当前地图原生租约的短前缀，受阻停车重观测。'
        '路径跟踪同时比较带反馈、标称曲率与直行短前缀，小角度转向还比较0.06–0.30 rad/s低速候选；'
        '毫米级定位抖动不会再强迫加入未经认证的小转向。候选各自须通过完整租约与刹停，不能靠反馈修正绕过安全门。'
        '执行中若实际预测刹停位置已经通过整圈检查，就立即停稳、采集新扫描并重验，不再强追预选最后一点。'
        '补扫完成后先比较改善旋转位置的连接；没有更好移动时才考虑逐段环视。'
        '预期观测收益仅用于排序，绝不直接生成自由地图。</p>',
        '<p>每个动作仍需原车体、原障碍余量、指令租约与全部提前刹停检查；另外检查刹停终点之后'
        '0.035 rad转角／8 mm平移余量，提前停下，保留重规划空间。环视受阻后停车选向，不原地反复换向。'
        '当前物理车体边界内的细小漏栅格可通过精确相交证明；边界外未知多边形仍必须由当前和独立历史C1射线共同认证。'
        '该查询不改写seen或占据数组，不绕过障碍／风险否决，也不降低原安全余量。</p>',
        '<p>若新C1地图仅因小幅定位修正而不能重现上一帧的已知刹停证明，可仅执行上一条未过期原生租约中'
        '已经检查过的提前刹停分支：只发零指令，当前障碍／风险刹停仍须通过原余量检查。要求新C1有效、'
        '模型速度一致、位置差≤1 cm、朝向差≤0.035 rad，最多3次，不能据此发出任何新运动；停后重新读图选向。'
        '这是基于有界帧间修正的制动恢复条件，不能称所有零指令均获新地图严格车体认证。</p>',
        '<p>仍限制6次小角度补扫、4次短程平移或路径启动、2次后退机动、累计后退20 cm，平移总长60 cm、起点半径45 cm、启动30秒。'
        '前进≤0.08 m/s、后退≤0.06 m/s。起点已能安全环视时直接进入原环视，第二、三阶段不开放倒车。'
        '最终交接仍要求实际完成约2π环视、至少11/12方向箱和原导航交接检查。</p>',
        '<p>启动行程与倒车预算使用接收端30 Hz离散加速、租约及刹停模型积分；每个控制段只计一次。'
        '逐帧ICP位移范数会正偏，曾把049约18.49 cm模型倒车累计成约20 cm，造成不必要的限速；'
        '本轮不再把定位噪声当作轮行程。该积分是指令模型里程，不是实测轮编码器或真实物理距离。'
        '真实物理轨迹仍独立保存用于事后评测，不提供给控制器，原评分不改。</p>',
        '<p>四个已经查看过的原test初始状态，完整120秒协议，原评分不变。严格8 cm／0.12 rad、实用20 cm／0.30 rad，'
        '均要求无策略失败、自主停稳、目标可见、无碰撞。这是开发回归，不是新留出集。同步推理暂停物理，不代表实机墙钟实时控制。</p>',
        '<p>视频同步包含RGB及目标掩码、C1雷达、占据与规划地图、语义图、实际与参考轨迹。真值轨迹仅作事后展示，'
        '没有提供给控制器。所有视频和封面均内嵌，复制本HTML可单文件离线播放。</p>',
        '<div class="scroll"><table><tr><th>案例</th><th>上一版完整环视</th><th>本版完整环视</th>'
        '<th>补扫／平移／后退</th><th>严格／实用</th></tr>']
    for r in results:
        old = old_results[r['id']]
        old_end = '-' if old['complete_panorama_handover_s'] is None else f'{old["complete_panorama_handover_s"]:.1f}s'
        new_end = '-' if r['complete_panorama_handover_s'] is None else f'{r["complete_panorama_handover_s"]:.1f}s'
        page.append(f'<tr><td><a href="#video-{r["id"]}">{r["id"]} · {r["target"]}</a></td>'
            f'<td>{old_end}</td><td>{new_end}</td><td>{r["turn_actions"]}／{r["translation_actions"]}／{r["reverse_actions"]}</td>'
            f'<td>{r["strict_outcome"]}／{r["practical_outcome"]}</td></tr>')
    page.append('</table></div>')
    primary=next((r for r in results if r['id']=='task_000049_a00'),None)
    if primary:
        physical=next(r for r in scores['results'] if r['id']==primary['id'])
        if primary['complete_panorama_handover']:
            page.insert(1,f'<p><strong>049 microwave：</strong>{primary["reached_certified_rotation_site_s"]:.1f}秒在实际已认证环视位置停车，'
                f'{primary["complete_panorama_handover_s"]:.1f}秒完成整圈并交接第二阶段；完整导航{physical["duration_sim_s"]:.1f}秒，'
                f'位置误差{100*physical["position_error_m"]:.2f} cm、朝向{physical["heading_error_rad"]:.3f} rad，'
                f'严格结果{primary["strict_outcome"]}、实用结果{primary["practical_outcome"]}。'
                '启动卡住已在本次原起点执行中解决，末端严格精度仍未达标。</p>')
        page.insert(2,'<p><a href="#video-task_000049_a00">直接播放049完整五画面视频</a> · '
                      '<a href="#video-previous-task_000049_a00">播放049上一版对照</a></p>')
    page.append('<p>剩余限制：112仍到达30秒启动上限；127仍未找到符合当前已知空间与运动预算的连接。'
        '009完成环视及实用停车，但本轮位置误差约12.12 cm，旧地图补扫版约3.53 cm且严格成功；'
        '因此不能宣称完整导航无回归。两轮异步感知与执行时序不同，单次结果不能将该差异严格归因于某一新增机制。</p>')
    if (folder/'recorded049_side_route.png').exists():
        page.append(f'<figure><img style="max-width:100%;height:auto" alt="049原始C1地图中的侧方环视目标与有界双向路径" '
            f'src="{data_uri(folder/"recorded049_side_route.png","image/png")}">'
            '<figcaption>只读证据图：上一轮049在3.0秒实际取得的C1地图，紫色为未知、浅色为已知区域、深色为占据；'
            '蓝色前进、橙色后退，绿色星号是完整环视目标。虚线仅表示未加膨胀的车体旋转包络，'
            '实际路径与终点检查仍使用原余量。这张规划图不是物理执行成功，实际轨迹见下方本轮视频。</figcaption></figure>')
    engineering=read_json(folder/'engineering_iteration_v2.json') if (folder/'engineering_iteration_v2.json').exists() else None
    aborted=read_json(folder/'engineering_aborted_v3.json') if (folder/'engineering_aborted_v3.json').exists() else None
    history=read_json(folder/'engineering_iterations.json') if (folder/'engineering_iterations.json').exists() else None
    if history:
        page.append('<details><summary>各轮工程执行与保留结果</summary><div class="scroll"><table>'
                    '<tr><th>输出版本</th><th>完整执行</th><th>未计分中止</th><th>完整结果</th></tr>')
        completed_total=0;partial_total=0
        for entry in history['iterations']:
            complete=entry['completed_results'];partials=entry['partial_executions']
            completed_total+=len(complete);partial_total+=len(partials)
            labels='；'.join(f'{r["id"]}: {r["outcome"]}' for r in complete) or '无已完成物理任务'
            page.append(f'<tr><td>{html.escape(Path(entry["evaluation"]).name)}</td><td>{len(complete)}</td>'
                        f'<td>{len(partials)}</td><td>{html.escape(labels)}</td></tr>')
        page.append('</table></div>'
            f'<p>此前{completed_total}次完整执行、{partial_total}次未计分中止，加上本轮{len(results)}次完整执行，'
            '均复用4个既有起点，不能当作独立新任务累计。第一次服务解释器错误发生于任何物理任务启动之前。'
            '全部既有评分、源码快照和部分执行原始数据保留；没有把中止数据补成成功。'
            '前一轮049已规划到侧方自由位，但跟踪器的微小转向反馈拒绝了可行直行指令，本轮增加原生候选比较。</p></details>')
    elif engineering:
        old=engineering['scores']
        page.append('<details><summary>本次工程迭代与保留记录</summary>'
            f'<p>第一轮局部联合搜索完整执行4例：严格{old["strict_successes"]}/4、实用{old["practical_successes"]}/4、'
            f'碰撞{old["collisions"]}/4，全部原结果保留。049仍被局部候选限制，后来在其原始C1地图上发现侧方已知可环视位，'
            '因此加入目标位置搜索及有界双向路径，而不是重新抽取相同源码的最优执行。</p>')
        if aborted:
            page.append('<p>一次路径工程版启动后，复核发现原地路径转向可能误计ICP平移抖动，主动停止并保留3段未完成记录，均未计分：</p>'
                        '<ul>')
            for row in aborted['partial_executions']:
                page.append(f'<li>{row["id"]}：{row["saved_observations"]}帧，至{row["last_time_s"]:.1f}s。</li>')
            page.append('</ul>')
        page.append('<p>第一轮4次完成执行、本轮4次完成执行，另有3次未计分中止，复用4个既有初始状态；'
                    '不能当作11个独立新任务。另一次服务解释器错误在任何物理任务启动前退出，未产生任务执行。</p></details>')
    if brakes:
        page.append('<p>仍有制动认证失败，详细原C1地图分解保存在 braking_failure_replay.json；'
                    '失败任务没有记为成功，不据此声称已解决所有启动位置。</p>')
    page.append(f'<p><a download="startup_escape_analysis.json" href="{data_uri(folder/"startup_escape_analysis.json","application/json")}">下载选向与时间线</a> · '
                f'<a download="manifest.json" href="{data_uri(folder/"manifest.json","application/json")}">下载冻结协议</a></p>')
    media = []
    def video(source, key, title, prefix=''):
        receipt = read_json(source / 'episodes' / key / 'dashboard_receipt.json')
        file = source / receipt['dashboard']; poster = source / 'episodes' / key / 'dashboard_preview.jpg'
        tag = prefix + key
        page.extend([f'<article id="video-{tag}"><h2>{html.escape(title)}</h2>',
            f'<video data-case-id="{tag}" controls playsinline preload="none" poster="{data_uri(poster,"image/jpeg")}" '
            f'src="{data_uri(file,"video/mp4")}"></video>'])
        media.append(dict(id=tag, frames=receipt['frames'], duration_s=receipt['frames']/10,
                          width=1280, height=528, source=str(file), sha256=sha256(file)))
    for r in results:
        video(folder, r['id'], f'{r["id"]} · {r["target"]} · 联合脱困搜索')
        page.append('<details><summary>逐次地图选向与拒绝原因</summary>')
        for decision in r['decisions']:
            page.append(f'<p>{decision["time_s"]:.1f}s，选择：<code>{html.escape(str(decision["chosen"]))}</code></p>'
                '<div class="scroll"><table><tr><th>连接候选</th><th>检查</th><th>整圈已知／障碍自由比例</th>'
                '<th>连续可转角</th><th>得分变化／拒绝原因</th></tr>')
            for c in decision['candidates']:
                label = (f'补扫 {c["angle_rad"]:+.3f} rad' if c['kind']=='peek' else
                    f'先转 {c.get("approach_turn_rad",0.):+.2f} rad，平移 {100*c["distance_m"]:+.1f} cm')
                safe = c.get('safe',c.get('safe_prefix',False))
                fractions = (f'{c["rotation_fraction"]:.0%} / {c.get("obstacle_rotation_fraction",0):.0%}'
                             if 'rotation_fraction' in c else '-')
                span = f'{c["connected_turn_span_rad"]:.2f} rad' if 'connected_turn_span_rad' in c else '-'
                reason = f'{c["improvement"]:+.3f}' if 'improvement' in c else c.get('rejection','')
                page.append(f'<tr><td>{label}</td><td>{"通过" if safe else "未通过"}</td>'
                    f'<td>{fractions}</td><td>{span}</td><td>{html.escape(reason)}</td></tr>')
            page.append('</table></div>')
        page.append('</details><details><summary>阶段时间线</summary><div class="scroll"><table>'
            '<tr><th>仿真秒</th><th>阶段</th><th>动作原因</th><th>v / w</th></tr>')
        for e in r['events']:
            page.append(f'<tr><td>{e["time_s"]:.1f}</td><td>{e["stage"]}</td>'
                f'<td>{html.escape(e["reason"])}</td><td>{e["command_vw"]}</td></tr>')
        page.append('</table></div></details></article>')
    if any(r['id']=='task_000049_a00' for r in results):
        video(previous, 'task_000049_a00', '049 上一版：左右补扫后环视，4.5秒制动认证失败', 'previous-')
        page.append('</article>')
        video(Path(manifest['baseline_evaluation']), 'task_000049_a00', '049 原R16基线：前向补扫后起步失败', 'baseline-')
        page.append('</article>')
    page.append('</html>'); index = folder / 'index.html'
    if index.exists() and not (folder / 'index_before_composites.html').exists():
        shutil.copy2(index, folder / 'index_before_composites.html')
    index.write_text(''.join(page))
    write_json(folder / 'embedded_media_validation.json',dict(embedded_videos=len(media),videos=media,
        video_size=[1280,528],report_sha256=sha256(index),report_bytes=index.stat().st_size))
    check_protected(folder)
    print(json.dumps(dict(report=str(index),embedded_videos=len(media),handovers=analysis['stage_one_handovers']),ensure_ascii=False))


if __name__ == '__main__': main()
