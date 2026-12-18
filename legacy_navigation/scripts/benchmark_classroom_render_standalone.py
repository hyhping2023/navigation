"""Minimal fresh Kit process for a single renderer profile."""
import json
import os
from pathlib import Path
import runpy
import time

out = Path(os.environ['CLASSROOM_RENDER_OUTPUT'])
job = json.loads((out / 'job.json').read_text())
started = time.perf_counter()
from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, active_gpu=job['gpu'], physics_gpu=0, multi_gpu=False,
    renderer='RealTimePathTracing', anti_aliasing=3, sync_loads=True, fast_shutdown=True,
    disable_viewport_updates=job['profile'].get('disable_viewport_updates', False),
    extra_args=['--/plugins/carb.tasking.plugin/threadCount=8', '--/plugins/omni.tbb.globalcontrol/maxThreadCount=8',
                '--/app/extensions/excluded/0=isaacsim.robot.policy.examples',
                '--/isaac/startup/ros_bridge_extension=', '--/app/settings/persistent=false']),
    experience='/home/ubuntu/isaacsim/_build/linux-x86_64/release/apps/isaacsim.exp.base.python.kit')
temporary = out / '.bootstrap.json.tmp'
temporary.write_text(json.dumps(dict(app_ready_s=time.perf_counter() - started)) + '\n')
temporary.replace(out / 'bootstrap.json')
runpy.run_path(str(out.parent / 'source/benchmark_classroom_render_native.py'))
while app.is_running() and not (out / 'result.json').exists() and not (out / 'failure.json').exists():
    app.update()
failed = (out / 'failure.json').exists() or not (out / 'result.json').exists()
app.close(wait_for_replicator=True, exit_code=1 if failed else 0)
