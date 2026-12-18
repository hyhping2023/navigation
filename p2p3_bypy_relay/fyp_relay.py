"""Pre-upload sealed P3 media from the tail of the A6000 queue through fyp."""
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from upload_baidu import (HDF5_CLOUD, ROOT, SINGLE_UPLOAD_LIMIT, ensure_directory, hashes,
                          read, remote_files, send_hdf5, verified_listing)

SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
       "-oServerAliveInterval=20", "-oServerAliveCountMax=3"]
STATE = Path("/home/data/huangyehua/vlm-agent/outputs/p3_bypy_fyp")
CACHE = Path("/home/data/huangyehua/navigation/p2p3_bypy_relay")
FYP_CACHE = Path("/workspace/navigation/p2p3_bypy_relay")
PRIMARY = ROOT.parent / ("." + ROOT.name + "-bypy-hdf5-v1")
PRIMARY_LOG = Path("/data/sunpenglei/hyh/p2_p3_bypy_20261120/run-full-32/upload.log")
JOBS = 32
CLOUD = HDF5_CLOUD + "/p3"
COPIES = threading.Semaphore(2)


def inventory():
    complete = {p.stem for p in (PRIMARY / "p3").glob("*.json")}
    active = set()
    for path in PRIMARY.glob("packing-*/HDF5_PATHS.tsv"):
        try:
            active.update(re.findall(r"shards/(p3_[a-z]+_\d{4})/", path.read_text()))
        except FileNotFoundError:
            pass
    # Also cover inherited transfers whose original packing directory is gone.
    for line in subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "args="], text=True).splitlines():
        target = re.search(r" upload \S+ " + re.escape(CLOUD) + r"/(p3_[a-z]+_\d{4})/[^ ]+$", line)
        if target:
            active.add(target[1])
    all_sealed = True
    jobs = []
    # Give large files with an earlier primary failure first access to the relay.
    failed = set(re.findall(r"^Retrying p3/(p3_[a-z]+_\d{4}) after ", PRIMARY_LOG.read_text(errors="replace"), re.M))
    for row in reversed(read(ROOT / "manifest.json")["families"]):
        fid = row["family"]
        if not re.fullmatch(r"p3_[a-z]+_\d{4}", fid):
            continue
        if fid in complete:
            continue
        shard = ROOT / "shards" / fid
        seal = shard / "sealed.json"
        if not seal.is_file():
            all_sealed = False
            continue
        if fid in active:
            continue
        data = read(seal)
        if (data["split"], data["episodes"], len(data["media"])) != (row["split"], row["episodes"], 1):
            raise ValueError(f"Invalid seal for {fid}")
        media = data["media"][0]
        src = shard / "families" / fid / "media/part-00000.h5"
        if src.relative_to(shard).as_posix() != media["path"] or src.stat().st_size != media["bytes"]:
            raise ValueError(f"Invalid media for {fid}")
        repair = media["bytes"] > SINGLE_UPLOAD_LIMIT
        jobs.append(dict(family=fid, repair=repair, source=str(src), size=media["bytes"], sha256=media["sha256"]))
    jobs.sort(key=lambda row: (not row["repair"], row["repair"] and row["family"] not in failed))
    return dict(jobs=jobs, primary=sorted(complete | active), all_sealed=all_sealed)


def fyp_upload(fid, md5, size):
    if not re.fullmatch(r"p3_[a-z]+_\d{4}", fid):
        raise ValueError("Invalid family name")
    path = FYP_CACHE / fid / "part-00000.h5"
    if path.stat().st_size != size:
        raise ValueError(f"Wrong cache size for {fid}")
    profile = Path.home() / ".local/state/p2p3-fyp-bypy" / fid
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (profile / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("bypy.json", "bypy.setting.json"):
            config = profile / name
            if not config.exists() and not config.is_symlink():
                config.symlink_to(Path.home() / ".bypy" / name)
        client = [str(Path.home() / ".local/bin/bypy"), "--config-dir", str(profile),
                  "--processes", "1", "--timeout", "120", "--retry", "3"]
        dest = CLOUD + "/" + fid
        ensure_directory(client, dest)
        expected = [size, md5]
        multipart = {}
        if size > SINGLE_UPLOAD_LIMIT:
            block_hash = hashlib.sha256()
            if hashes(path, block_hash)[0] != md5:
                raise ValueError(f"Cache digest differs from staged source for {fid}")
            multipart[path.name] = dict(source_md5=md5, block_list_sha256=block_hash.hexdigest())

        def existing_file():
            return verified_listing(dest, remote_files(client, dest), {path.name: expected}, multipart).get(path.name)

        existing = existing_file()
        if existing is not None and existing != expected:
            raise ValueError(f"Conflicting cloud file for {fid}")
        if existing is None:
            send_hdf5(client, path, dest, path.name, expected)
            if existing_file() != expected:
                raise ValueError(f"Cloud verification failed for {fid}")
        print("H5_VERIFIED", json.dumps(dict(dest=dest, name=path.name, md5=md5, size=size)))


def cooperative_upload(fid, md5, size):
    if not re.fullmatch(r"p3_[a-z]+_\d{4}", fid):
        raise ValueError("Invalid family name")
    marker = FYP_CACHE / fid / "yield-to-primary"
    if not marker.exists():
        cmd = [sys.executable, "-B", __file__, "upload", fid, md5, str(size)]
        with subprocess.Popen(cmd, start_new_session=True) as child:
            while True:
                try:
                    status = child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if not marker.exists():
                        continue
                    # Only this transfer and its own bypy child share this process group.
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    break
                if status:
                    raise SystemExit(status)
                return
    print("H5_YIELDED", fid, flush=True)


def stage(job, path):
    with COPIES:
        sha, md5 = hashlib.sha256(), hashlib.md5()
        partial = path.with_suffix(".partial")
        if path.exists():
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 << 20), b""):
                    sha.update(block)
                    md5.update(block)
            if path.stat().st_size == job["size"] and sha.hexdigest() == job["sha256"]:
                return md5.hexdigest()
            path.unlink()  # Only this relay's disposable cache.
            sha, md5 = hashlib.sha256(), hashlib.md5()
        if shutil.disk_usage(CACHE).free < (80 << 30) + job["size"]:
            raise RuntimeError("Insufficient space for the LAN copy")
        cmd = [*SSH, "a6000", shlex.join(["cat", "--", job["source"]])]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc, partial.open("wb") as out:
            for block in iter(lambda: proc.stdout.read(4 << 20), b""):
                out.write(block)
                sha.update(block)
                md5.update(block)
            rc = proc.wait()
        if rc or partial.stat().st_size != job["size"] or sha.hexdigest() != job["sha256"]:
            raise ValueError(f"LAN verification failed for {job['family']}")
        partial.replace(path)
        return md5.hexdigest()


def transfer(job):
    fid = job["family"]
    path = CACHE / fid / "part-00000.h5"
    path.parent.mkdir(exist_ok=True)
    if (path.parent / "yield-to-primary").exists():
        return
    md5 = stage(job, path)
    cmd = ["python3", "-B", str(FYP_CACHE / "fyp_relay.py"), "cooperative-upload", fid, md5, str(job["size"])]
    result = subprocess.run([*SSH, "fyp", shlex.join(cmd)], text=True, capture_output=True, timeout=10800)
    verified = [line for line in result.stdout.splitlines() if line.startswith("H5_VERIFIED ")]
    if not result.returncode and not verified and "H5_YIELDED " + fid in result.stdout.splitlines():
        path.unlink()
        print("Handed back to A6000", fid, flush=True)
        return
    if result.returncode or len(verified) != 1:
        last = (result.stderr.splitlines() or [""])[-1]
        detail = last if last.startswith(("ValueError: Cloud ", "RuntimeError: PCS meta ", "ValueError: Cache digest ",
                                           "ValueError: Conflicting cloud file ", "BaiduRequestError: ")) else "worker failed"
        raise RuntimeError(f"fyp upload failed for {fid} (exit {result.returncode}): {detail}")
    receipt = json.loads(verified[0].split(" ", 1)[1])
    if receipt != dict(dest=CLOUD + "/" + fid, name=path.name, md5=md5, size=job["size"]):
        raise ValueError(f"Invalid fyp receipt for {fid}")
    receipt.update(family=fid, host="fyp", sha256=job["sha256"], time=time.time())
    target = STATE / "verified" / (fid + ".json")
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt) + "\n")
    temp.replace(target)
    path.unlink()
    print("Verified", fid, flush=True)


def candidates():
    command = "cd /data/sunpenglei/hyh/p2_p3_bypy_20261120 && python3 - inventory"
    snapshot = json.loads(subprocess.check_output([*SSH, "a6000", command], input=Path(__file__).read_bytes(), timeout=90))
    cmd = "~/.local/bin/bypy --timeout 15 --retry 2 list " + CLOUD + " '$t|$f'"
    cloud = subprocess.check_output([*SSH, "fyp", cmd], text=True, timeout=90)
    dirs = {line[2:] for line in cloud.splitlines() if line.startswith("D|")}
    if not dirs:
        raise RuntimeError("Expected the existing P3 cloud directory listing")
    available = [row for row in snapshot["jobs"]
                 if not (STATE / "verified" / (row["family"] + ".json")).exists()
                 and (row["repair"] or row["family"] not in dirs or (CACHE / row["family"] / "part-00000.h5").is_file())]
    return available, set(snapshot["primary"]), snapshot["all_sealed"]


def tail_share(rows, owners):
    # The manifest is in reverse primary order. Count the relay's existing slots
    # when dividing the remaining work, including files it already started staging.
    free = [row for row in rows if row["family"] not in owners]
    repairs = [row for row in free if row["repair"]]
    ordinary = [row for row in free if not row["repair"]]
    share = max(0, (len(ordinary) - len(owners) - len(repairs)) // 2)
    return repairs + ordinary[:share]


def relay():
    (STATE / "verified").mkdir(parents=True, exist_ok=True)
    with (STATE / "service.lock").open("a") as lock, ThreadPoolExecutor(max_workers=JOBS) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = (STATE / "relay.lock").open("a")
        pilot_file = STATE / "pilot.json"
        inherited = {r["family"] for r in read(pilot_file)} if pilot_file.exists() else set()
        pending, attempts, ready = {}, {}, []
        refresh = 0
        while True:
            if time.monotonic() >= refresh:
                try:
                    rows, primary, _ = candidates()
                except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                    if not pending:
                        raise
                    ready = []
                    print("Relay scan unavailable", type(exc).__name__, flush=True)
                else:
                    for fid in primary.intersection(pending):
                        (CACHE / fid / "yield-to-primary").touch()
                    ready = tail_share(rows, pending.keys() | inherited)
                refresh = time.monotonic() + 15
            if inherited:
                try:
                    fcntl.flock(pilot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    inherited.clear()
                    refresh = 0
                except BlockingIOError:
                    errors = Counter(line.split()[1] for line in (STATE / "relay.log").read_text().splitlines()
                                     if line.startswith("error p3_"))
                    inherited = {fid for fid in inherited if errors[fid] < 3 and
                                 not (STATE / "verified" / (fid + ".json")).exists()}
            for job in ready:
                fid = job["family"]
                if len(pending) + len(inherited) >= JOBS:
                    break
                if fid in inherited or fid in pending or attempts.get(fid, 0) >= 3 or (STATE / "verified" / (fid + ".json")).exists():
                    continue
                folder = CACHE / fid
                folder.mkdir(exist_ok=True)
                (folder / "yield-to-primary").unlink(missing_ok=True)
                pending[fid] = pool.submit(transfer, job)
                print("Assigned", fid, flush=True)
                attempts[fid] = attempts.get(fid, 0) + 1
            if not pending:
                if inherited:
                    time.sleep(10)
                    continue
                # Resample at the boundary before recording completion.
                rows, _, all_sealed = candidates()
                unresolved = tail_share(rows, set())
                if unresolved:
                    if all(attempts.get(row["family"], 0) >= 3 for row in unresolved):
                        raise RuntimeError("Relay candidates still need verification after three attempts")
                    refresh = 0
                    continue
                if not all_sealed:
                    time.sleep(60)
                    refresh = 0
                    continue
                (STATE / "relay.done").touch()
                print("Tail queue drained. A6000 completes the remaining bundles.", flush=True)
                return
            finished, _ = wait(pending.values(), timeout=15, return_when=FIRST_COMPLETED)
            for fid in [key for key, task in pending.items() if task in finished]:
                try:
                    pending.pop(fid).result()
                except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                    print("Transfer error", fid, type(exc).__name__, str(exc), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["inventory"]:
        print(json.dumps(inventory()))
    elif sys.argv[1:] == ["sealed"]:
        families = read(ROOT / "manifest.json")["families"]
        print(json.dumps(all((ROOT / "shards" / row["family"] / "sealed.json").is_file() for row in families)))
    elif len(sys.argv) == 5 and sys.argv[1] == "cooperative-upload":
        cooperative_upload(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif len(sys.argv) == 5 and sys.argv[1] == "upload":
        fyp_upload(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1:] == ["relay"]:
        relay()
    else:
        raise SystemExit("Use relay, inventory, sealed, or upload FAMILY MD5 BYTES")
