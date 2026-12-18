import json
import time
from pathlib import Path

out = Path(__file__).resolve().parent
case = out/'trial/runs/kitchen20_12'
last = None
while True:
    try:
        progress = json.loads((case/'progress.json').read_text())
        snapshot = (progress.get('status'), int(progress.get('sim_s', 0)//20), progress.get('stage'))
        if snapshot != last:
            print(progress, flush=True)
            last = snapshot
    except (FileNotFoundError, ValueError):
        pass
    if (case/'failure.json').exists() or (out/'index.html').exists():
        break
    time.sleep(7)
