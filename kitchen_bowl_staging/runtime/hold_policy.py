"""Stationary negative control using only the public JSON-lines observation."""
import json
import sys

for line in sys.stdin:
    obs = json.loads(line)
    q = [max(lo, min(hi, val)) for val, (lo, hi) in zip(obs["q"], obs["joint_limits"], strict=True)]
    print(json.dumps({"joint_trajectory": [q] * 4}), flush=True)
