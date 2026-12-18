"""Launch the locally configured Isaac streaming server and XFCE viewer."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

WORKSPACE = Path(__file__).resolve().parents[1]
VIEWER = Path('/home/ubuntu/.local/share/isaacsim-xfce-viewer')
RUNTIME = Path('/home/ubuntu/.local/share/isaacsim-nvidia-580.105.08')
BUILD = Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def responds(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2):
            return True
    except OSError:
        return False


def detached(args, log, **kwargs):
    with open(log, 'a') as output:
        return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True, **kwargs)


def main():
    profile = json.loads((WORKSPACE / 'config/streaming.json').read_text())
    libraries = RUNTIME / 'usr/lib/x86_64-linux-gnu'
    ngx = libraries / 'libnvidia-ngx.so.1'
    if not ngx.exists():
        ngx.symlink_to('libnvidia-ngx.so.580.105.08')
    shutil.copy2(WORKSPACE / 'scripts/streaming_viewer.html', VIEWER / 'index.html')
    connection = {
        'mediaServer': profile.get('public_ip', '127.0.0.1'),
        'signalingPort': profile.get('signal_port', 49100),
        'mediaPort': profile.get('media_port', 47998),
    }
    (VIEWER / 'connection.js').write_text(
        'window.ISAACSIM_STREAM_CONNECTION = ' + json.dumps(connection) + ';\n')
    pattern = '^' + str(BUILD / 'kit/kit') + ' .*isaacsim.exp.full.streaming.kit'
    running = subprocess.run(['pgrep', '-f', pattern], capture_output=True).returncode == 0
    if not running:
        env = os.environ.copy()
        for key in ('DISPLAY', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
                    'http_proxy', 'https_proxy', 'all_proxy'):
            env.pop(key, None)
        env.update(
            LD_PRELOAD=str(VIEWER / 'nvenc-compat/libnvenc_fix.so'),
            LD_LIBRARY_PATH=str(libraries),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(RUNTIME / 'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),
            VK_ICD_FILENAMES=str(RUNTIME / 'nvidia-egl-icd.json'),
        )
        args = [
            str(BUILD / 'isaac-sim.streaming.sh'),
            '--/plugins/carb.tasking.plugin/threadCount=16',
            '--/plugins/omni.tbb.globalcontrol/maxThreadCount=16',
            '--/ngx/enabled=true', '--/rtx/post/aa/op=3',
            '--/app/window/width=1920', '--/app/window/height=1080',
            '--/app/renderer/resolution/width=1920', '--/app/renderer/resolution/height=1080',
            '--/exts/omni.services.livestream.session/quitOnSessionEnded=false',
            '--enable', 'isaacsim.code_editor.python_server',
            '--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',
            f'--/exts/omni.kit.livestream.app/primaryStream/targetFps={profile["fps"]}',
            f'--/exts/omni.kit.livestream.app/primaryStream/publicIp={connection["mediaServer"]}',
            f'--/exts/omni.kit.livestream.app/primaryStream/signalPort={connection["signalingPort"]}',
            f'--/exts/omni.kit.livestream.app/primaryStream/streamPort={connection["mediaPort"]}',
            '--exec', str(WORKSPACE / 'scripts/streaming_bootstrap.py'),
        ]
        Path('/tmp/isaacsim-streaming.log').write_text('')
        proc = detached(args, '/tmp/isaacsim-streaming.log', cwd=BUILD, env=env)
        print('Isaac Sim PID:', proc.pid, flush=True)
    if not responds('http://127.0.0.1:5173/'):
        detached([sys.executable, '-m', 'http.server', '5173', '--bind', '127.0.0.1',
                  '--directory', str(VIEWER)], '/tmp/isaacsim-viewer-http.log')
    if '--server-only' not in sys.argv:
        chrome = str(VIEWER / 'google-chrome/opt/google/chrome/chrome')
        os.execv(chrome, [chrome, '--no-sandbox', '--disable-dev-shm-usage',
                         '--disable-gpu', '--no-first-run',
                         '--autoplay-policy=no-user-gesture-required',
                         '--remote-debugging-port=9222',
                         '--user-data-dir=' + str(VIEWER / 'google-profile'),
                         '--app=http://127.0.0.1:5173/?mediaServer=127.0.0.1',
                         '--start-maximized'])


if __name__ == '__main__':
    main()
