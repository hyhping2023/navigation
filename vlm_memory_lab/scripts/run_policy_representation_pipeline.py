"""Own and stop the local inference worker for the saved-frame prompt comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LAB = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--suffix", required=True)
    a = p.parse_args(); runs = LAB / "runs"; queue = runs / f"m4_policy_worker_{a.suffix}"
    output = runs / f"m4_policy_representation_{a.suffix}"
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = "GPU-1cd43954-ea65-e5db-2702-6b686d59f674"
    result = {"exit_code": None, "actions_executed": 0}
    with open(Path(str(queue) + ".log"), "x") as log:
        worker = subprocess.Popen([str(LAB / "envs/vlm-validation/bin/python"), str(LAB / "scripts/vlm_probe_worker.py"),
            "--model-dir", str(LAB / "weights/InternVL3_5-4B-481f6e3-v3"), "--queue-dir", str(queue),
            "--maximum-lifetime-s", "600"], env=env, stdout=log, stderr=subprocess.STDOUT)
        result["owned_worker_pid"] = worker.pid
        try:
            began = time.monotonic()
            while not (queue / "ready.json").exists():
                if worker.poll() is not None or time.monotonic() - began > 60:
                    raise RuntimeError("owned_worker_not_ready")
                time.sleep(.1)
            with open(Path(str(output) + ".log"), "x") as probe_log:
                child = subprocess.run([sys.executable, str(LAB / "scripts/check_policy_representation.py"),
                    "--runtime-dir", str(runs / "m4_vlm_segment_native_20261115_v3"), "--queue-dir", str(queue),
                    "--output-dir", str(output)], stdout=probe_log, stderr=subprocess.STDOUT, timeout=300)
            result["exit_code"] = child.returncode
        finally:
            if queue.exists(): (queue / "shutdown").write_text("owned prompt comparison complete\n")
            try: worker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                worker.terminate(); worker.wait(timeout=10)
            (runs / f"m4_policy_pipeline_{a.suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result)); return result["exit_code"] or 0


if __name__ == "__main__":
    raise SystemExit(main())
