"""Verify that every embedded startup video and poster matches its source."""
import argparse
import base64
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json
from scripts.embed_r16_test_report import EmbeddedMedia


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    folder = parser.parse_args().evaluation.resolve()
    receipt = read_json(folder / 'embedded_media_validation.json')
    page = folder / 'index.html'
    assert sha256(page) == receipt['report_sha256']
    media = EmbeddedMedia()
    media.feed(page.read_text())
    expected = {row['id']: row for row in receipt['videos']}
    assert len(media.videos) == len(expected) == receipt['embedded_videos']
    checked = []
    for video in media.videos:
        key = video['data-case-id']
        assert key not in checked
        row = expected[key]
        assert video['src'].startswith('data:video/mp4;base64,')
        content = base64.b64decode(video['src'].split(',', 1)[1], validate=True)
        assert hashlib.sha256(content).hexdigest() == row['sha256'] == sha256(Path(row['source']))
        poster = base64.b64decode(video['poster'].split(',', 1)[1], validate=True)
        assert poster == (Path(row['source']).parent / 'dashboard_preview.jpg').read_bytes()
        checked.append(key)
    write_json(folder / 'embedded_bytes_validation.json', dict(
        passed=True, embedded_videos=len(checked), ids=checked,
        all_video_and_poster_bytes_match=True, report_sha256=sha256(page)))
    print(f'Embedded source bytes verified: {len(checked)} videos and posters')


if __name__ == '__main__':
    main()
