"""Dispatch the three seasoned tasks through the standard idle-GPU runner."""
import fcntl, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

station = Path(__file__).resolve().parent
root = station.parents[1]
out = root / "runs/pi05_seasoning_20261208"
baseline = root / "runs/pi05_robocasa_human300_20261206"
os.chdir(root)

def record(state, **fields):
    filename = station / "status.json"
    temp = filename.with_suffix(".tmp")
    value = dict(state=state, utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), tasks=["D1","D3","D4"], seeds=[11,23,47], expected_episodes=9, output=str(out), **fields)
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(filename)

def run():
    original = json.loads((baseline / "run.json").read_text())
    provenance = json.loads((baseline / "policy_provenance.json").read_text())
    assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in provenance["policy_files"].items())
    repo = "/home/ubuntu/xli/repos/openpi-robocasa"
    assert subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()==provenance["git"]
    eligible = [0,1,3,4,5,6]
    while True:
        idle = [g for g in eligible if subprocess.run(["bash","runtime/on_gpu.sh","--available",str(g)],capture_output=True).returncode==0]
        if idle:
            break
        record("waiting_for_simulator_gpu", eligible_gpu_ids=eligible)
        time.sleep(45)
    # CPU inference is available when only one simulator card is idle.
    # Every episode in this dispatch uses the same frozen weights and backend.
    model_gpu = (1 if 1 in idle else idle[-1]) if len(idle)>1 else None
    sim_gpus = [g for g in idle if g!=model_gpu][:2]
    env = dict(os.environ, JAX_PLATFORMS=("cuda" if model_gpu is not None else "cpu"), OPENPI_DATA_HOME="/home/ubuntu/xli/cache/openpi", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BENCH_GPU_WAIT_S="3600")
    if model_gpu is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = subprocess.check_output(["nvidia-smi","-i",str(model_gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    backend = env["JAX_PLATFORMS"]
    cmd=[sys.executable,"-Bu","run_benchmark.py","--model","policies.pi05_robocasa:act","--model-python","/home/ubuntu/xli/envs/openpi-robocasa/bin/python","--model-name",original["model_name"],"--revision",original["revision"]+";inference="+backend,"--gpus",*map(str,sim_gpus),"--tasks","D1","D3","D4","--seeds","11","23","47","--timeout",str(original["timeout"]),"--decisions",str(original["decisions"]),"--seconds",str(original["seconds"]),"--output",str(out)]
    record("running", simulator_gpus=sim_gpus, inference=backend, model_gpu=model_gpu, command=cmd)
    rc = subprocess.run(cmd,env=env).returncode
    summary_path=out/"summary.json"
    coverage=json.loads(summary_path.read_text())["coverage"] if summary_path.is_file() else {}
    if rc!=0 or coverage.get("completed")!=9:
        record("needs_review", simulator_gpus=sim_gpus, inference=backend, returncode=rc, coverage=coverage)
        return 1
    audit = subprocess.run([sys.executable,"-B","-m","kitchen_eval.audit_food",str(out)]).returncode
    record("complete" if audit==0 else "audit_error",simulator_gpus=sim_gpus,inference=backend,model_gpu=model_gpu,coverage=coverage,food_audit_returncode=audit)
    return audit

with (station/"queue.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        result = run()
    except Exception as error:
        record("error", reason=repr(error))
        raise
    sys.exit(result)
