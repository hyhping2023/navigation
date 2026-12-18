"""Open the saved environment from Isaac Sim's Script Editor or --exec.

From Script Editor, run this file through runpy.run_path(path, run_name='__main__').
"""
from pathlib import Path
import asyncio
import json
import os


WORKSPACE = Path(os.environ.get('WORKSPACE_DIR', Path(__file__).resolve().parents[1]))


async def open_scene(scene=None):
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport

    context = omni.usd.get_context()
    app = omni.kit.app.get_app()
    omni.timeline.get_timeline_interface().stop()
    for _ in range(5):
        await app.next_update_async()
    profile = json.loads((WORKSPACE / 'config/streaming.json').read_text())
    if scene is None:
        path = WORKSPACE / profile['scene']
    else:
        path = Path(scene)
        if not path.is_absolute():
            path = WORKSPACE / path
    if context.get_stage_url() != str(path):
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(error)
    viewport = get_active_viewport()
    if path == WORKSPACE / profile['scene']:
        viewport.camera_path = profile['camera']
    else:
        viewport.camera_path = '/World/Cameras/Robot' if 'combined' in path.stem else '/World/Cameras/Overview'
    import runpy
    runpy.run_path(str(WORKSPACE / 'scripts/streaming_bootstrap.py'))['apply_rendering_profile']()
    print(f'Loaded kitchen navigation scene: {path}')


if __name__ == '__main__':
    asyncio.ensure_future(open_scene())
