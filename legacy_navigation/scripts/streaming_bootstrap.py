"""Restore the kitchen scene and rendering profile after a streaming restart."""
import asyncio
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]


def apply_rendering_profile():
    import carb
    from omni.kit.viewport.utility import get_active_viewport

    profile = json.loads((WORKSPACE / 'config/streaming.json').read_text())
    settings = carb.settings.get_settings()
    settings.set('/rtx/rendermode', profile['renderer'])
    settings.set('/rtx/post/tonemap/op', 4)
    settings.set('/rtx/post/tonemap/filmIso', 200)
    settings.set('/rtx/rtpt/maxBounces', profile['max_bounces'])
    # Do not treat an unavailable support flag as proof that DLSS is absent.
    # NGX initializes with the first render; the launcher enables it beforehand.
    if settings.get('/rtx-transient/post/dlss/supported') is not False:
        settings.set('/rtx/post/aa/op', 3)
    settings.set('/rtx/post/dlss/execMode', profile['dlss_mode'])
    settings.set('/app/runLoops/main/rateLimitEnabled', True)
    settings.set('/app/runLoops/main/rateLimitFrequency', profile['fps'])
    settings.set('/exts/omni.kit.livestream.app/primaryStream/targetFps', profile['fps'])
    viewport = get_active_viewport()
    if viewport:
        viewport.fill_frame = True
        viewport.resolution_scale = 1.0
    return profile


async def restore_scene():
    import omni.kit.app
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport

    app = omni.kit.app.get_app()
    for _ in range(10):
        await app.next_update_async()
    profile = apply_rendering_profile()
    context = omni.usd.get_context()
    ok, error = await context.open_stage_async(str(WORKSPACE / profile['scene']))
    if not ok:
        raise RuntimeError(error)
    for _ in range(30):
        await app.next_update_async()
    apply_rendering_profile()
    get_active_viewport().camera_path = profile['camera']
    print('Kitchen streaming profile loaded:', profile, flush=True)


if __name__ == '__main__':
    asyncio.ensure_future(restore_scene())
