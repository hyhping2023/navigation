"""Embed existing R16 report media without rerunning inference or scoring."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json


def data_uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


class EmbeddedMedia(HTMLParser):
    def __init__(self):
        super().__init__()
        self.videos = []
        self.images = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'video':
            self.videos.append(values)
        elif tag == 'img':
            self.images.append(values)
        if tag == 'a':
            self.links.append(values.get('href', ''))


def embed(folder):
    report = folder / 'index.html'
    original = report.read_text()
    if '<video' in original:
        raise ValueError('Report already contains video elements; refusing a second embedding')
    analysis = read_json(folder / 'full_test_analysis.json')
    cases = analysis['results']
    if analysis['status'] != 'completed' or len(cases) != analysis['expected_episodes']:
        raise ValueError('Require a completed full test report')
    score_files = ['manifest.json', 'summary.json', 'full_test_analysis.json']
    score_files += [f'episodes/{case["id"]}/result.json' for case in cases]
    scoring_before = {name: sha256(folder / name) for name in score_files}
    before = sha256(report)
    page = original
    cards, media = [], []
    for case in cases:
        key = case['id']
        escaped = html.escape(key)
        episode = folder / 'episodes' / key
        video = episode / 'front_rgb.mp4'
        poster = episode / 'rgb/frame_000000.png'
        link = f'<a href="episodes/{escaped}/front_rgb.mp4">视频</a>'
        if page.count(link) != 1:
            raise ValueError(f'Expected exactly one video link for {key}')
        page = page.replace(link, f'<a href="#video-{escaped}">播放视频</a>')
        for relative, mime, download in (
                (f'plots/{key}.png', 'image/png', f'{key}_trajectory.png'),
                (f'episodes/{key}/result.json', 'application/json', f'{key}_result.json')):
            old = f'href="{relative}"'
            if page.count(old) != 1:
                raise ValueError('Expected exactly one evidence link: ' + relative)
            page = page.replace(old, f'href="{data_uri(folder / relative, mime)}" download="{download}"')
        cards.append(
            f'<article class="video-card" id="video-{escaped}">'
            f'<h2>{escaped} · {html.escape(case["target_category"])}</h2>'
            f'<p>严格：{html.escape(case["outcome"])} · 实用：{html.escape(case["practical_outcome"])}'
            f' · 仿真 {case["duration_sim_s"]:.1f} s</p>'
            f'<video controls playsinline preload="none" data-case-id="{escaped}" '
            f'data-frames="{case["frames"]}" aria-label="{escaped} 完整导航视频" '
            f'poster="{data_uri(poster, "image/png")}" src="{data_uri(video, "video/mp4")}">'
            '浏览器不支持 HTML5 视频。</video>'
            '<p class="video-note">原始 RGB，640×480，10 fps；推理耗时暂停物理，录像使用仿真时间。</p>'
            '<a href="#results">返回结果表</a></article>')
        media.append(dict(id=key, path=str(video.relative_to(folder)), bytes=video.stat().st_size,
                          sha256=sha256(video), frames=case['frames']))
    for name in ['manifest.json', 'summary.json', 'full_test_analysis.json']:
        page = page.replace(f'href="{name}"',
                            f'href="{data_uri(folder / name, "application/json")}" download="{name}"')
    style = (
        '<style>body{max-width:1600px;margin:24px auto;padding:0 18px;box-sizing:border-box}'
        '.table-scroll{overflow-x:auto;max-width:100%}table{font-size:14px;white-space:nowrap}'
        '.video-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:20px}'
        '.video-card{padding:18px;border:1px solid #d5dde7;border-radius:12px;scroll-margin-top:20px;min-width:0}'
        '.video-card h2{font-size:18px;overflow-wrap:anywhere;margin:0 0 8px}'
        '.video-card p{font-size:14px;overflow-wrap:anywhere}'
        '.video-card video{display:block;width:100%;aspect-ratio:4/3;background:#10151d;object-fit:contain;border-radius:8px}'
        '.video-note{color:#536273}#results{scroll-margin-top:20px}</style>')
    page = page.replace('</style>', '</style>' + style, 1)
    page = page.replace('<table>', '<p>全部 24 段视频、轨迹图和结果数据已内嵌，可单文件离线打开。'
                        '点击结果表中的“播放视频”跳到对应案例。</p>'
                        '<div class="table-scroll" id="results"><table>', 1)
    page = page.replace('</table>', '</table></div>', 1)
    gallery = ('<h2>完整导航视频</h2><div class="video-grid">' + ''.join(cards) + '</div>'
               '<script>document.querySelectorAll("video").forEach(video=>{'
               'video.addEventListener("play",()=>{document.querySelectorAll("video").forEach(other=>{'
               'if(other!==video)other.pause()})})});</script>')
    page = page.replace('</html>', gallery + '</html>')
    parser = EmbeddedMedia()
    parser.feed(page)
    if len(parser.videos) != len(cases):
        raise ValueError('Embedded video count differs from completed cases')
    for video, expected in zip(parser.videos, media):
        if video['data-case-id'] != expected['id']:
            raise ValueError('Embedded video order changed')
        source = video['src']
        if not source.startswith('data:video/mp4;base64,'):
            raise ValueError('Video has an external source')
        digest = hashlib.sha256(base64.b64decode(source.split(',', 1)[1], validate=True)).hexdigest()
        if digest != expected['sha256']:
            raise ValueError('Embedded video bytes differ from original')
        if not video['poster'].startswith('data:image/png;base64,'):
            raise ValueError('Video poster is external')
    if any(not link.startswith(('data:', '#')) for link in parser.links):
        raise ValueError('Report still depends on a separate linked file')
    backup = folder / 'index_before_embedding.html'
    if backup.exists():
        raise ValueError('Pre-embedding backup already exists')
    shutil.copy2(report, backup)
    temporary = folder / 'index.embedded.tmp.html'
    temporary.write_text(page)
    temporary.replace(report)
    for name, digest in scoring_before.items():
        if sha256(folder / name) != digest:
            raise ValueError('Scoring file changed: ' + name)
    receipt = dict(passed=True, report=str(report), report_sha256=sha256(report),
        previous_report_sha256=before, previous_report=str(backup),
        report_bytes=report.stat().st_size, embedded_videos=len(media),
        embedded_video_bytes=sum(row['bytes'] for row in media),
        embedded_bytes_match_all_original_videos=True, single_file_offline=True,
        scoring_files_unchanged=scoring_before, media=media,
        generator_sha256=sha256(Path(__file__)))
    write_json(folder / 'embedded_media_validation.json', receipt)
    validation = folder / 'report_validation.json'
    if validation.exists():
        shutil.copy2(validation, folder / 'report_validation_before_embedding.json')
        prior = read_json(validation)
        prior.update(report_sha256=receipt['report_sha256'], embedded_videos=len(media),
                     all_media_and_data_embedded=True, single_file_offline=True,
                     embedding_validation='embedded_media_validation.json',
                     presentation_updated_without_new_inference=True)
        write_json(validation, prior)
    print(json.dumps({key: receipt[key] for key in ['passed', 'report', 'report_bytes', 'embedded_videos']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    embed(parser.parse_args().evaluation.resolve())
