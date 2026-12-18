"""Reuse the archived five-panel renderer for a completed R16 full test run."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json
from scripts.embed_r16_test_report import data_uri, EmbeddedMedia


def render_case(folder_name, number):
    from rgbnav import dashboard
    folder = Path(folder_name)
    manifest = read_json(folder / 'manifest.json')
    case = manifest['cases'][number-1]
    result = next(row for row in read_json(folder / 'summary.json')['results'] if row['id']==case['id'])
    episode = folder / 'episodes' / case['id']
    receipt_file = episode / 'dashboard_receipt.json'
    if receipt_file.exists():
        receipt = read_json(receipt_file)
        files = [folder / receipt['dashboard'], *[folder / value for value in receipt['panel_videos'].values()]]
        if (receipt['frames']==result['frames'] and receipt['causal_source_alignment']
                and all(path.is_file() for path in files)
                and sha256(files[0])==receipt['dashboard_sha256']):
            return receipt
    # Presentation-only cache/legend changes; the evaluated renderer's file is unchanged.
    dashboard.font = lru_cache(maxsize=16)(dashboard.font)
    original_title = dashboard.title_panel
    def title_panel(content, title, subtitle=''):
        subtitle = subtitle.replace('blue executed VO / orange planned / green goal',
                                    'blue LiDAR pose / orange plan / green goal')
        return original_title(content, title, subtitle)
    dashboard.title_panel = title_panel
    receipt = dashboard.build_episode(folder, manifest, case, result, number)
    diagnostic = folder / 'policy_outputs' / f"episode_{number:03d}_{result['target_category']}"
    receipt.update(renderer='unchanged rgbnav.dashboard.build_episode',
        renderer_source_sha256=sha256(ROOT / 'rgbnav/dashboard.py'),
        diagnostic_directory=str(diagnostic.resolve()),
        diagnostic_predictions_sha256=sha256(diagnostic / 'predictions.jsonl'),
        legend_correction='Executed estimate is LiDAR ICP, not visual odometry',
        source_rgb_video_unchanged=True)
    write_json(receipt_file, receipt)
    return receipt


def validate_video(folder, receipt, result):
    import cv2
    video = folder / receipt['dashboard']
    capture = cv2.VideoCapture(str(video))
    try:
        assert capture.isOpened(), str(video)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width, height = int(capture.get(3)), int(capture.get(4))
        assert frames==result['frames'] and abs(fps-10)<1e-6
        assert (width,height)==(1280,528)
        for index in {0,frames//2,frames-1}:
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, image = capture.read()
            assert ok and image.shape==(528,1280,3)
        observations = [json.loads(line) for line in
                        (folder/'episodes'/result['id']/'observations.jsonl').read_text().splitlines()]
        assert len(receipt['online_sources'])==frames==len(observations)
        for source, observation in zip(receipt['online_sources'],observations):
            assert abs(source['rgb_time_s']-observation['time_s'])<1e-8
            assert source['diagnostic_time_s'] is not None
            assert source['diagnostic_time_s']<=source['rgb_time_s']+1e-8
        return dict(id=result['id'],passed=True,frames=frames,fps=fps,width=width,height=height,
                    first_middle_last_frames_decoded=True,all_frames_causally_aligned=True)
    finally:
        capture.release()


def embed_composites(folder, receipts, protected):
    report = folder / 'index.html'
    page = report.read_text()
    previous_sha = sha256(report)
    by_id = {row['case']:row for row in receipts}
    replaced = []
    def replace_video(match):
        tag = match.group(0)
        key = re.search(r'data-case-id="([^"]+)"',tag).group(1)
        receipt = by_id[key]
        tag = re.sub(r'\bsrc="[^"]*"',lambda _:f'src="{data_uri(folder/receipt["dashboard"],"video/mp4")}"',tag)
        preview = folder / 'episodes' / key / 'dashboard_preview.jpg'
        tag = re.sub(r'\bposter="[^"]*"',lambda _:f'poster="{data_uri(preview,"image/jpeg")}"',tag)
        replaced.append(key)
        return tag
    page = re.sub(r'<video\b[^>]*>',replace_video,page)
    assert len(replaced)==len(set(replaced))==24
    page = page.replace('grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))',
                        'grid-template-columns:minmax(0,1fr)')
    page = page.replace('aspect-ratio:4/3','aspect-ratio:80/33')
    page = page.replace('<h2>完整导航视频</h2>','<h2>RGB＋雷达＋地图＋轨迹同步视频</h2>')
    page = page.replace('原始 RGB，640×480，10 fps；推理耗时暂停物理，录像使用仿真时间。',
                        '五画面同步合成，1280×528，10 fps；推理耗时暂停物理，录像使用仿真时间。')
    legend = ('<p>视频沿用原十例报告的五画面布局：左侧为实际 RGB 与当前目标掩码；右上依次为 '
              'C1 激光扫描、激光障碍与规划地图；右下为语义相关性图、实际物理轨迹与专家参考。'
              '五个画面已合成同一视频时间轴，播放、暂停和拖动始终同步。</p>'
              '<p>在线地图中灰色为未知、红色为占据、蓝色为已执行激光匹配估计轨迹、橙色为规划路径、'
              '青色为控制预览、绿色为当前导航点。语义图是 BLIP2 余弦相关性，不是目标概率。'
              'RGB 深度只在 SAM 阳性目标区域使用，不参与障碍建图或自由空间清除。</p>'
              '<p>地图与掩码直接读取当时保存的在线输出，按 RGB 时间选择不晚于当前帧的数据；'
              '失败后的刹停尾段保持最近地图，并显示其年龄，旧掩码不叠加到新 RGB。'
              '右下真值轨迹、灰色专家参考与红色评分终点仅用于事后展示，未进入控制。'
              '顶部 v、ω 是策略指令。</p>')
    page = page.replace('<h2>RGB＋雷达＋地图＋轨迹同步视频</h2>',
                        '<h2>RGB＋雷达＋地图＋轨迹同步视频</h2>'+legend)
    page = page.replace('全部 24 段视频、轨迹图和结果数据已内嵌',
                        '全部 24 段五画面合成视频、轨迹图和结果数据已内嵌')
    parser = EmbeddedMedia();parser.feed(page)
    assert len(parser.videos)==24 and all(v['src'].startswith('data:video/mp4;base64,') for v in parser.videos)
    assert all(link.startswith(('data:','#')) for link in parser.links)
    backup = folder/'index_rgb_only_embedded.html'
    if backup.exists():
        raise ValueError('Composite replacement has already archived the preceding report')
    shutil.copy2(report,backup)
    for name in ['embedded_media_validation','report_validation','report_browser_validation']:
        source=folder/(name+'.json')
        if source.exists():shutil.copy2(source,folder/(name+'_rgb_only.json'))
    temporary=folder/'index.composite.tmp.html';temporary.write_text(page);temporary.replace(report)
    media=[dict(id=row['case'],path=row['dashboard'],sha256=row['dashboard_sha256'],
                bytes=(folder/row['dashboard']).stat().st_size,frames=row['frames']) for row in receipts]
    write_json(folder/'embedded_media_validation.json',dict(passed=True,report=str(report),report_sha256=sha256(report),
        previous_report_sha256=previous_sha,previous_report=str(backup),report_bytes=report.stat().st_size,
        embedded_videos=24,video_size=[1280,528],media=media,
        embedded_bytes_match_all_composite_videos=True,original_rgb_videos_unchanged=True,
        single_file_offline=True,scoring_and_raw_inputs_unchanged=protected,
        media_kind='RGB mask + C1 scan + occupancy/planned path + semantic map + physical/reference trajectory',
        generator_sha256=sha256(Path(__file__))))
    write_json(folder/'report_browser_validation.json',dict(passed=False,status='pending_composite_browser_validation'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();folder=args.evaluation.resolve();began=time.monotonic()
    lock=(folder/'.composite_report.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read_json(folder/'manifest.json');summary=read_json(folder/'summary.json')
    assert summary['status']=='completed' and len(summary['results'])==24
    for name,digest in manifest['evaluation_source_sha256'].items():
        assert sha256(ROOT/name)==digest, 'Frozen runtime source changed: '+name
    names=['manifest.json','summary.json','full_test_analysis.json']
    for case in manifest['cases']:
        names += [f'episodes/{case["id"]}/{name}' for name in
                  ['result.json','trajectory.npz','complete.json','front_rgb.mp4']]
    protected={name:sha256(folder/name) for name in names}
    receipts=[]
    try:
        write_json(folder/'composite_report_status.json',dict(phase='rendering',completed_episodes=0,expected_episodes=24))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(render_case,str(folder),number) for number in range(1,25)]
            for future in as_completed(futures):
                receipt=future.result();receipts.append(receipt)
                write_json(folder/'composite_report_status.json',dict(phase='rendering',
                    completed_episodes=len(receipts),expected_episodes=24,last_completed=receipt['case'],
                    wall_seconds=time.monotonic()-began))
                print(json.dumps(dict(completed=receipt['case'],frames=receipt['frames'],
                                      cases=len(receipts))),flush=True)
        receipts.sort(key=lambda row:next(i for i,c in enumerate(manifest['cases']) if c['id']==row['case']))
        write_json(folder/'composite_report_status.json',dict(phase='validating_and_embedding',completed_episodes=24))
        by_id={row['id']:row for row in summary['results']}
        checked=[validate_video(folder,receipt,by_id[receipt['case']]) for receipt in receipts]
        for name,digest in protected.items():assert sha256(folder/name)==digest,name
        for name,digest in manifest['evaluation_source_sha256'].items():assert sha256(ROOT/name)==digest,name
        embed_composites(folder,receipts,protected)
        write_json(folder/'dashboard_validation.json',dict(passed=True,episodes=receipts,
            embedded_media=True,causal_source_alignment=True,scoring_unchanged=True,
            original_rgb_videos_unchanged=True,online_outputs_rerun=False,
            shared_renderer_source_sha256=sha256(ROOT/'rgbnav/dashboard.py')))
        receipt=read_json(folder/'embedded_media_validation.json')
        write_json(folder/'report_validation.json',dict(passed=True,report=str(folder/'index.html'),
            report_sha256=receipt['report_sha256'],table_case_rows=24,videos_checked=24,
            video_size=[1280,528],all_media_and_data_embedded=True,single_file_offline=True,cases=checked,
            browser_validation='report_browser_validation.json',browser_offline_playback_passed=False))
        write_json(folder/'composite_report_status.json',dict(phase='completed',completed_episodes=24,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-began,
            report='index.html',video_size=[1280,528],original_scoring_unchanged=True))
        print(json.dumps(dict(completed=24,report=str(folder/'index.html'))),flush=True)
    except BaseException:
        write_json(folder/'composite_report_status.json',dict(phase='error',traceback=traceback.format_exc()))
        raise
    finally:
        lock.close()


if __name__=='__main__':main()
