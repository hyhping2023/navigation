"""Write the forensic report as one HTML containing the original MP4 bytes."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


# Three-byte alignment means every base64 chunk can be decoded independently.
CHUNK_BYTES = 768 * 1024


def write_report_html(evaluation: Path, data: dict) -> dict:
    template = Path(__file__).with_name('analysis_report_template.html').read_text()
    before, after = template.split('__EMBEDDED_MEDIA__')
    destination = evaluation / 'index.html'
    temporary = destination.with_suffix('.html.tmp')
    videos = []
    for episode in data['episodes']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', episode['id']):
            raise ValueError('Invalid episode identifier')
        path = (evaluation / episode['video']).resolve()
        if not path.is_relative_to(evaluation.resolve()):
            raise ValueError('Video is outside the evaluation directory')
        size = path.stat().st_size
        videos.append({'id': episode['id'], 'source': episode['video'],
                       'bytes': size, 'chunks': (size + CHUNK_BYTES - 1) // CHUNK_BYTES})
    media = {'mode': 'embedded', 'mime_type': 'video/mp4',
             'encoding': 'independent_base64_chunks', 'chunk_bytes': CHUNK_BYTES,
             'videos': videos}
    payload = json.dumps({**data, 'media': media}, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    try:
        with temporary.open('wb') as output:
            output.write(before.replace('__REPORT_DATA__', payload).encode())
            for item in videos:
                digest = hashlib.sha256()
                with (evaluation / item['source']).open('rb') as source:
                    for number in range(item['chunks']):
                        chunk = source.read(CHUNK_BYTES)
                        if not chunk:
                            raise RuntimeError('Video changed while embedding: ' + item['id'])
                        digest.update(chunk)
                        output.write((f'<script type="application/octet-stream" '
                                      f'data-video-episode="{item["id"]}" '
                                      f'data-chunk="{number}">').encode())
                        output.write(base64.b64encode(chunk))
                        output.write(b'</script>\n')
                    if source.read(1):
                        raise RuntimeError('Video grew while embedding: ' + item['id'])
                item['sha256'] = digest.hexdigest()
            output.write(after.encode())
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    manifest = {**media, 'generated_utc': datetime.now(timezone.utc).isoformat(),
                'html': 'index.html', 'html_bytes': destination.stat().st_size,
                'total_video_bytes': sum(item['bytes'] for item in videos),
                'embedded_images': sum(bool(frame.get('image', '').startswith('data:image/'))
                                       for episode in data['episodes'] for frame in episode['keyframes']),
                'raw_evidence_downloads_require_original_directory': True}
    assets = evaluation / 'analysis_assets'
    assets.mkdir(exist_ok=True)
    (assets / 'embedded_media_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    data = json.loads((evaluation / 'analysis_assets' / 'analysis.json').read_text())
    manifest = write_report_html(evaluation, data)
    print(json.dumps({key: manifest[key] for key in
                      ('html', 'html_bytes', 'total_video_bytes', 'embedded_images')}, indent=2))


if __name__ == '__main__':
    main()
