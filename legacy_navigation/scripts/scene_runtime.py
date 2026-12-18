"""Load and verify the generated stage in an already running Isaac Sim."""
from pathlib import Path
import json


async def open_and_validate(workspace, physics_seconds=3.0):
    import omni.kit.app
    import omni.ui as ui
    import omni.usd
    import omni.timeline
    import carb
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from omni.kit.viewport.utility import get_active_viewport

    workspace = Path(workspace).resolve()
    output = workspace / 'outputs'
    output.mkdir(exist_ok=True)
    context = omni.usd.get_context()
    previous = context.get_stage()
    backup = workspace / 'generated/session_before_import.usda'
    if previous and previous.GetRootLayer().anonymous and not backup.exists():
        previous.Export(str(backup))
    del previous
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    scene = workspace / 'scenes/kitchen_l1_navigation.usda'
    await context.close_stage_async()
    for path in (scene, workspace / 'generated/kitchen/KitchenRoom.usdc',
                 workspace / 'generated/kitchen/Sink054.usdc'):
        layer = Sdf.Layer.Find(str(path))
        if layer:
            layer.Reload(True)
    result = await context.open_stage_async(str(scene))
    if not result[0]:
        raise RuntimeError(f'Stage load failed: {result}')
    app = omni.kit.app.get_app()
    for _ in range(120):
        await app.next_update_async()
    stage = context.get_stage()
    for path in ('/World/Kitchen/Kitchen_Ground', '/World/Kitchen/Kitchen_Wall001', '/World/L1Air/SDKModel'):
        if not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f'Missing scene prim: {path}')
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    view = get_active_viewport()
    view.camera_path = '/World/Cameras/Interior'
    import runpy
    runpy.run_path(str(workspace / 'scripts/streaming_bootstrap.py'))['apply_rendering_profile']()
    dlss_available = bool(carb.settings.get_settings().get('/rtx-transient/post/dlss/supported'))
    editor = ui.Workspace.get_window('Script Editor')
    if editor:
        editor.visible = False

    # This scene intentionally fixes the SDK geometry while its missing mobile
    # chassis is resolved. Check that the static kitchen stays stable in PhysX.
    timeline.set_time_codes_per_second(60)
    timeline.set_end_time(3600 / 60)
    timeline.play()
    start = timeline.get_current_time()
    for _ in range(600):
        await app.next_update_async()
        if timeline.get_current_time() - start >= physics_seconds:
            break
    elapsed = timeline.get_current_time() - start
    timeline.stop()
    for _ in range(10):
        await app.next_update_async()
    if elapsed < physics_seconds:
        raise RuntimeError(f'Insufficient simulated time: {elapsed}')

    import omni.physx
    query = omni.physx.get_physx_scene_query_interface()
    # PhysX may tear down its query scene after stop: query while paused instead.
    timeline.play()
    for _ in range(5):
        await app.next_update_async()
    timeline.pause()
    floor_hit = query.raycast_closest((-0.9, -0.6, 2.0), (0, 0, -1), 3.0)
    # Probe beside the robot, so its own static SDK collision meshes cannot
    # masquerade as a successful floor test.
    if not floor_hit.get('hit', False):
        raise RuntimeError('No collision floor at robot spawn')
    floor_path = str(floor_hit.get('collision', ''))
    if not (floor_path.startswith('/World/Kitchen/Kitchen_Ground') or floor_path == '/World/FloorCollider'):
        raise RuntimeError(f'Floor probe hit an unexpected obstacle: {floor_path}')
    if abs(floor_hit['position'][2]) > 0.02:
        raise RuntimeError(f'Floor is not at z=0: {floor_hit}')
    report = {
        'scene': str(scene), 'load_success': True,
        'physics_seconds': elapsed,
        'composition_errors': [str(e) for e in stage.GetCompositionErrors()],
        'floor_hit': {k: str(v) for k, v in floor_hit.items()},
        'robot_mode': 'SDK zero-pose geometry; mobile chassis not supplied',
        'colliders': sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()),
        'dlss_available': dlss_available,
        'render_note': 'RT2 preview is grainy when NGX/DLSS is unavailable in the host session.',
    }
    (output / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


async def capture(workspace, camera='Interior'):
    import omni.kit.app
    import omni.kit.viewport.utility

    workspace = Path(workspace).resolve()
    app = omni.kit.app.get_app()
    viewport = omni.kit.viewport.utility.get_active_viewport()
    viewport.camera_path = f'/World/Cameras/{camera}'
    for _ in range(60):
        await app.next_update_async()
    output = workspace / 'outputs' / f'kitchen_{camera.lower()}.png'
    output.parent.mkdir(exist_ok=True)
    capture = omni.kit.viewport.utility.capture_viewport_to_file(viewport, str(output))
    await capture.wait_for_result()
    for _ in range(120):
        if output.is_file():
            break
        await app.next_update_async()
    if not output.is_file():
        raise RuntimeError(f'Failed to capture {output}')
    print(f'Captured {output}')
    return str(output)


async def generate_map(workspace, resolution=0.05, z_min=0.05, z_max=1.4):
    """Export a raw collider map; footprint inflation awaits chassis dimensions."""
    from collections import deque
    import math
    import carb
    import omni.kit.app
    import omni.physx
    import omni.timeline

    workspace = Path(workspace).resolve()
    maps = workspace / 'maps'
    maps.mkdir(exist_ok=True)
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    if not timeline.is_playing():
        timeline.play()
        for _ in range(5):
            await app.next_update_async()
    timeline.pause()
    query = omni.physx.get_physx_scene_query_interface()
    xmin, ymin, xmax, ymax = -2.65, -1.85, 2.80, 2.75
    width = round((xmax - xmin) / resolution)
    height = round((ymax - ymin) / resolution)
    occupied = bytearray(width * height)
    supported = bytearray(width * height)
    hits = set()
    hit_this_cell = False

    def on_hit(hit):
        nonlocal hit_this_cell
        path = str(hit.collision)
        if path.startswith('/World/Kitchen/'):
            hit_this_cell = True
            hits.add(path)
            return False
        return True

    for row in range(height):
        for col in range(width):
            hit_this_cell = False
            query.overlap_box(
                carb.Float3(resolution * 0.49, resolution * 0.49, (z_max - z_min) * 0.5),
                carb.Float3(xmin + (col + 0.5) * resolution, ymin + (row + 0.5) * resolution,
                            (z_min + z_max) * 0.5),
                carb.Float4(0, 0, 0, 1), on_hit, False)
            occupied[row * width + col] = int(hit_this_cell)
            ground = query.raycast_closest(
                (xmin + (col + 0.5) * resolution, ymin + (row + 0.5) * resolution, -0.2),
                (0, 0, 1), 0.3)
            path = str(ground.get('collision', ''))
            supported[row * width + col] = int(
                ground.get('hit', False) and
                (path.startswith('/World/Kitchen/Kitchen_Ground') or path == '/World/FloorCollider'))
        if row % 12 == 0:
            await app.next_update_async()
    spawn = (-0.9, -0.95)
    start = (math.floor((spawn[0] - xmin) / resolution), math.floor((spawn[1] - ymin) / resolution))
    if occupied[start[1] * width + start[0]] or not supported[start[1] * width + start[0]]:
        raise RuntimeError('Robot spawn is occupied or has no supporting floor in the kitchen map')
    reachable = {start}
    queue = deque([start])
    while queue:
        col, row = queue.popleft()
        for x, y in ((col - 1, row), (col + 1, row), (col, row - 1), (col, row + 1)):
            if (0 <= x < width and 0 <= y < height and (x, y) not in reachable
                    and not occupied[y * width + x] and supported[y * width + x]):
                reachable.add((x, y))
                queue.append((x, y))
    if not hits or len(reachable) < 100:
        raise RuntimeError('Collision map is empty or has insufficient reachable floor')
    pixels = bytearray()
    for row in reversed(range(height)):
        for col in range(width):
            pixels.append(0 if occupied[row * width + col] else (254 if (col, row) in reachable else 205))
    (maps / 'kitchen.pgm').write_bytes(f'P5\n{width} {height}\n255\n'.encode() + pixels)
    (maps / 'kitchen.yaml').write_text(
        f'image: kitchen.pgm\nmode: trinary\nresolution: {resolution}\n'
        f'origin: [{xmin}, {ymin}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    candidates = {'spawn': spawn, 'island_front': (0.5, -0.95),
                  'sink_approach': (1.3, 1.2), 'stove_approach': (0.5, 1.35),
                  'fridge_approach': (-1.05, 0.6)}
    goals = []
    for name, (x, y) in candidates.items():
        cell = (math.floor((x - xmin) / resolution), math.floor((y - ymin) / resolution))
        goals.append({'name': name, 'position_m': [x, y], 'raw_map_reachable': cell in reachable})
    report = {'method': 'PhysX overlap_box on static kitchen collision geometry',
              'resolution_m': resolution, 'size_px': [width, height],
              'height_band_m': [z_min, z_max], 'occupied_cells': sum(occupied),
              'cells_without_floor': len(supported) - sum(supported),
              'reachable_cells': len(reachable), 'colliders_hit': len(hits),
              'inflation_applied': False, 'chassis_dimensions_required': True, 'goals': goals}
    (maps / 'map_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report
