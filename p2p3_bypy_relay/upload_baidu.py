"""Back up the sealed P2/P3 dataset from its A6000 archive with bypy."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
import fcntl
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlencode


ROOT = Path("/data/sunpenglei/hyh/p3_nav_20261120")
CLOUD = "/vlm-agent/p2_p3_nav_20261120_v1"
HDF5_CLOUD = "/vlm-agent/p2_p3_nav_20261120_hdf5_v1"
P2 = "p2_dataset_annotated_20261118"
BYTES_PER_BLOCK = 4 << 20
SINGLE_UPLOAD_LIMIT = 2 << 30
CATALOG = ["manifest.json", "shared", "combined", "layout_validation.json", "pilot",
           "pilot_manifest.json", "pilot_validation.json", "startup_validation.json",
           "migration_cpu_mujoco", "progress_local.json"]
RESTORE = """下载整个网盘备份目录后，在该目录运行以下 Bash 命令。逐批校验 SHA256SUMS，
解开归档分块，并按 HDF5_PATHS.tsv 将单独存放的 .h5 放回原路径。联合入口的符号链接随归档恢复。
COMPLETE.json 记录全量上传完成时的轨迹数。没有该文件时，网盘上可能只有部分已封存族。

set -euo pipefail
dest=$(mktemp -d "$PWD/restored-XXXXXXXX")
for bundle in catalog p2 p3/* final-state; do
    [ -d "$bundle" ] || continue
    (
        cd "$bundle"
        sha256sum -c SHA256SUMS
        cat data.tar.part-* | tar -xf - -C "$dest"
        if [ -f HDF5_PATHS.tsv ]; then
            while IFS=$'\t' read -r name path; do
                mkdir -p -- "$(dirname "$dest/$path")"
                ln -- "$name" "$dest/$path"
            done < HDF5_PATHS.tsv
        fi
    )
done
python3 "$dest/combined/group.py" "$dest" --status
"""


def read(path):
    return json.loads(path.read_text())


def sealed(root, families):
    ready = {}
    for fid, row in families.items():
        receipt = root / "shards" / fid / "sealed.json"
        if receipt.is_file():
            data = read(receipt)
            if data["episodes"] != row["episodes"] or data["split"] != row["split"]:
                raise ValueError(f"Receipt disagrees with the frozen suite: {fid}")
            ready[fid] = receipt
    return ready


def hashes(path, block_hash=None):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BYTES_PER_BLOCK), b""):
            md5.update(chunk)
            sha256.update(chunk)
            if block_hash is not None:
                block_hash.update(hashlib.md5(chunk).digest())
    return md5.hexdigest(), sha256.hexdigest()


def hdf5_files(root, paths):
    files = sorted(p for item in paths for p in (root / item).rglob("*.h5") if p.is_file() and not p.is_symlink())
    media = {}
    for path in files:
        name = path.name if len(files) == 1 else f"{path.parent.parent.name}--{path.name}"
        if name in media:
            raise ValueError(f"Duplicate cloud HDF5 filename: {name}")
        media[name] = path.relative_to(root)
    return media


def media_manifest(root, paths):
    if paths == [P2]:
        return {Path(P2) / entry["path"]: entry
                for manifest in (root / P2 / "families").glob("*/family.json")
                for entry in read(manifest)["media"]}
    if len(paths) == 1 and paths[0].startswith("shards/"):
        return {Path(paths[0]) / entry["path"]: entry
                for entry in read(root / paths[0] / "sealed.json")["media"]}
    return None


def parts(root, paths, folder, media, frozen=None, multipart=None):
    # GNU tar preserves relative symlinks in combined/. Keep only one bundle on disk.
    exclusions = ["--exclude=" + str(rel) for rel in media.values()]
    tar = ["tar", "--sort=name", "--format=gnu", "--no-wildcards", "--anchored",
           *exclusions, "-C", str(root), "-cf", "-", "--", *paths]
    with subprocess.Popen(tar, stdout=subprocess.PIPE) as proc:
        try:
            subprocess.run(["split", "-b", "128M", "-d", "-a", "5", "-", str(folder / "data.tar.part-")],
                           stdin=proc.stdout, check=True)
        finally:
            proc.stdout.close()
        if proc.wait() != 0:
            raise RuntimeError("tar failed for " + ", ".join(paths))
    listing, checksums = {}, []
    if media:
        (folder / "HDF5_PATHS.tsv").write_text("".join(f"{name}\t{rel}\n" for name, rel in media.items()))
    for path in sorted(folder.iterdir()):
        md5, sha256 = hashes(path)
        listing[path.name] = [path.stat().st_size, md5]
        checksums.append(f"{sha256}  {path.name}\n")
    if frozen is not None and set(media.values()) != set(frozen):
        raise ValueError(f"Archived HDF5 inventory differs from sealed manifests: {paths}")
    for name, rel in media.items():
        path = root / rel
        block_hash = hashlib.sha256() if multipart is not None and path.stat().st_size > SINGLE_UPLOAD_LIMIT else None
        md5, sha256 = hashes(path, block_hash)
        if frozen is not None and (sha256 != frozen[rel]["sha256"] or path.stat().st_size != frozen[rel]["bytes"]):
            raise ValueError(f"Source HDF5 disagrees with sealed manifest: {rel}")
        listing[name] = [path.stat().st_size, md5]
        if block_hash is not None:
            multipart[name] = dict(source_md5=md5, block_list_sha256=block_hash.hexdigest())
        checksums.append(f"{sha256}  {name}\n")
    sums = folder / "SHA256SUMS"
    sums.write_text("".join(checksums))
    listing[sums.name] = [sums.stat().st_size, hashes(sums)[0]]
    return listing


def normalize_pcs_md5(value):
    value = value.lower()
    # PCS list/meta may return a permuted digest with a non-hex marker at index 9.
    if not re.fullmatch(r"[0-9a-f]{9}[g-v][0-9a-f]{22}", value):
        return value
    digits = value[:9] + format(ord(value[9]) - ord("g"), "x") + value[10:]
    unmasked = "".join(format(int(c, 16) ^ (i % 16), "x") for i, c in enumerate(digits))
    return unmasked[8:16] + unmasked[:8] + unmasked[24:] + unmasked[16:24]


def remote_files(client, dest):
    output = subprocess.check_output([*client, "list", dest, "$t|$f|$s|$d"], text=True)
    files = {}
    for line in output.splitlines():
        if line.startswith("F|"):
            _, name, size, md5 = line.split("|")
            files[name] = [int(size), normalize_pcs_md5(md5)]
    return files


def pcs_file_meta(target):
    token = read(Path.home() / ".bypy/bypy.json")["access_token"]
    query = urlencode(dict(method="meta", path=target, access_token=token))
    conn = http.client.HTTPSConnection("pcs.baidu.com", timeout=45)
    try:
        conn.request("GET", "/rest/2.0/pcs/file?" + query)
        response = conn.getresponse()
        payload = json.loads(response.read())
        rows = payload.get("list") if isinstance(payload, dict) else None
        if response.status != 200 or not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise RuntimeError(f"PCS meta failed for {target} (HTTP {response.status})")
        return rows[0]
    except http.client.HTTPException as exc:
        raise RuntimeError(f"PCS meta connection failed for {target}") from exc
    finally:
        conn.close()


def verified_listing(dest, files, expected, multipart):
    """Map multipart object fingerprints to source MD5 only after checking their blocks."""
    verified = files.copy()
    for name, proof in multipart.items():
        row = files.get(name)
        if row is None or row == expected[name]:
            continue
        size, md5 = expected[name]
        target = "/apps/bypy" + dest + "/" + name
        if row[0] != size:
            raise ValueError(f"Cloud size mismatch for {target}")
        meta = pcs_file_meta(target)
        blocks = meta.get("block_list")
        fingerprint = meta.get("md5")
        if (meta.get("path") != target or meta.get("size") != size or meta.get("isdir") or meta.get("isdelete") or
                not isinstance(fingerprint, str) or normalize_pcs_md5(fingerprint) != row[1] or not isinstance(blocks, list) or
                len(blocks) != (size + BYTES_PER_BLOCK - 1) // BYTES_PER_BLOCK):
            raise ValueError(f"Cloud multipart metadata mismatch for {target}")
        digests = [normalize_pcs_md5(b) if isinstance(b, str) else "" for b in blocks]
        if not all(re.fullmatch(r"[0-9a-f]{32}", b) for b in digests):
            raise ValueError(f"Invalid cloud block digest for {target}")
        block_hash = hashlib.sha256(bytes.fromhex("".join(digests))).hexdigest()
        if block_hash != proof["block_list_sha256"] or md5 != proof["source_md5"]:
            raise ValueError(f"Cloud block verification failed for {target}")
        verified[name] = [size, md5]
    return verified


def ensure_directory(client, dest):
    probe = [*client, "meta", dest, "$t|$f"]
    expected = "D|" + dest.rsplit("/", 1)[-1]
    found = subprocess.run(probe, text=True, capture_output=True)
    if expected not in found.stdout.splitlines():
        subprocess.run([*client, "mkdir", dest], check=True)
        if expected not in subprocess.check_output(probe, text=True).splitlines():
            raise ValueError(f"Could not create cloud directory: {dest}")


def upload_file(client, cloud, path):
    expected = [path.stat().st_size, hashes(path)[0]]
    if remote_files(client, cloud).get(path.name) == expected:
        return
    result = subprocess.run([*client, "--verify", "upload", str(path), cloud + "/" + path.name])
    if remote_files(client, cloud).get(path.name) != expected:
        result.check_returncode()
        raise ValueError(f"Cloud verification failed: {path.name}")


def send_hdf5(client, path, dest, name, expected):
    if name.endswith(".h5") and expected[0] > SINGLE_UPLOAD_LIMIT:
        from baidu_multipart import upload_large
        existing = remote_files(client, dest)
        if name in existing:
            block_hash = hashlib.sha256()
            md5, _ = hashes(path, block_hash)
            if md5 != expected[1]:
                raise ValueError(f"Source changed before upload: {path}")
            proof = dict(source_md5=md5, block_list_sha256=block_hash.hexdigest())
            verified_listing(dest, existing, {name: expected}, {name: proof})
            return
        if "--config-dir" in client:
            profile = Path(client[client.index("--config-dir") + 1])
        else:
            target_hash = hashlib.sha256(f"{dest}/{name}".encode()).hexdigest()
            profile = Path.home() / ".bypy/multipart" / target_hash
            profile.mkdir(parents=True, exist_ok=True, mode=0o700)
        upload_large(path, f"{dest}/{name}", expected[1], profile)
        return
    options = ["--slice", "2GB"] if expected[0] <= SINGLE_UPLOAD_LIMIT else []
    result = subprocess.run([*client, "--verify", *options, "upload", str(path), f"{dest}/{name}"])
    if result.returncode and remote_files(client, dest).get(name) != expected:
        result.check_returncode()


class NativeTransfers:
    def __init__(self, pool, jobs, state, handoff):
        self.pool = pool
        self.jobs = jobs
        self.profiles = state / "bypy-profiles"
        self.staging = threading.Semaphore(min(4, jobs))
        self.condition = threading.Condition()
        self.active = 0
        self.inherited = []
        if handoff:
            records = read(handoff)
            if records["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip():
                self.inherited = records["files"]

    def live_inherited(self):
        live = []
        for item in self.inherited:
            try:
                fields = Path(f"/proc/{item['pid']}/stat").read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if fields[0] != "Z" and fields[19] == item["start_ticks"]:
                live.append(item["target"])
        return live

    def send(self, client, path, dest, name, expected):
        target = f"{dest}/{name}"
        with self.condition:
            while True:
                old = self.live_inherited()
                if self.active + len(old) < self.jobs and target not in old:
                    self.active += 1
                    break
                self.condition.wait(timeout=2)
        try:
            # Each writer needs a private bypy cache. Large sliced files also need
            # stable progress files so an interrupted upload can resume on any thread.
            profile_name = (hashlib.sha256(target.encode()).hexdigest() if expected[0] > 2 * 1024**3
                            else threading.current_thread().name)
            profile = self.profiles / profile_name
            profile.mkdir(parents=True, exist_ok=True, mode=0o700)
            for config in ("bypy.json", "bypy.setting.json"):
                shared = Path.home() / ".bypy" / config
                if shared.exists() and not (profile / config).is_symlink() and not (profile / config).exists():
                    (profile / config).symlink_to(shared)
            writer = [*client, "--config-dir", str(profile)]
            # Re-read the object after taking a slot. A previous owner may have
            # completed it while this worker was hashing or waiting for the handoff.
            if any(item["target"] == target for item in self.inherited):
                if remote_files(client, dest).get(name) == expected:
                    return
            send_hdf5(writer, path, dest, name, expected)
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()


def upload(root, state, client, cloud, key, paths, source_stamp, transfers=None):
    receipt = state / (key + ".json")
    dest = f"{cloud}/{key}"
    if receipt.exists():
        saved = read(receipt)
        if saved["source_stamp"] == source_stamp:
            proofs = saved.get("multipart", {})
            expected = saved["files"].copy()
            for name, proof in proofs.items():
                expected[name] = [expected[name][0], proof["source_md5"]]
            if verified_listing(dest, remote_files(client, dest), expected, proofs) == expected:
                return
    ensure_directory(client, dest)
    with tempfile.TemporaryDirectory(prefix="packing-", dir=state) as tmp:
        folder = Path(tmp)
        with transfers.staging if transfers else nullcontext():
            media = hdf5_files(root, paths) if cloud == HDF5_CLOUD else {}
            frozen = media_manifest(root, paths) if cloud == HDF5_CLOUD else None
            multipart = {}
            expected = parts(root, paths, folder, media, frozen, multipart)
        if transfers:
            existing = verified_listing(dest, remote_files(client, dest), expected, multipart)
            sources = {name: root / rel for name, rel in media.items()}
            sources.update({path.name: path for path in folder.iterdir()})
            pending = [transfers.pool.submit(transfers.send, client, path, dest, name, expected[name])
                       for name, path in sources.items() if existing.get(name) != expected[name]]
            # All siblings must release their temporary files before leaving this directory.
            wait(pending)
            for future in pending:
                future.result()
        elif media:
            existing = verified_listing(dest, remote_files(client, dest), expected, multipart)
            for name, rel in media.items():
                if existing.get(name) != expected[name]:
                    send_hdf5(client, root / rel, dest, name, expected[name])
        if not transfers:
            result = subprocess.run([*client, "--verify", "--slice", "256MB", "upload", str(folder), dest])
        files = remote_files(client, dest)
        if verified_listing(dest, files, expected, multipart) != expected:
            if not transfers:
                result.check_returncode()
            raise ValueError(f"Cloud filenames, sizes or MD5 differ: {dest}")
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=receipt.parent, suffix=".tmp", delete=False) as temp:
            json.dump(dict(source_stamp=source_stamp, files=files, multipart=multipart), temp)
            temp.write("\n")
        Path(temp.name).replace(receipt)
        print("Verified", key, flush=True)


def native_payloads(root, state, client, families, ready, follow, p2, transfers):
    tasks = {"p2": ([P2], hashes(root / P2 / "validation.json")[1])}
    complete, retry_at, pending = set(), {}, {}
    next_scan = 0
    with ThreadPoolExecutor(max_workers=transfers.jobs + 1) as bundles:
        while True:
            now = time.monotonic()
            if follow and now >= next_scan:
                ready.update(sealed(root, {k: v for k, v in families.items() if k not in ready}))
                next_scan = now + 60
            for fid, receipt in ready.items():
                key = "p3/" + fid
                if key not in tasks:
                    tasks[key] = (["shards/" + fid], hashes(receipt)[1])
            for key, (paths, stamp) in tasks.items():
                if key not in complete and key not in pending and retry_at.get(key, 0) <= now:
                    pending[key] = bundles.submit(upload, root, state, client, HDF5_CLOUD,
                                                  key, paths, stamp, transfers)
            if not pending:
                if len(complete) == len(tasks) and (not follow or len(ready) == len(families)):
                    break
                time.sleep(10)
                continue
            finished, _ = wait(pending.values(), timeout=60, return_when=FIRST_COMPLETED)
            for key in [k for k, f in pending.items() if f in finished]:
                try:
                    pending.pop(key).result()
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    retry_at[key] = time.monotonic() + 120
                    print(f"Retrying {key} after 120s ({type(exc).__name__})", flush=True)
                else:
                    complete.add(key)
                    print(f"Verified bundles {len(complete)}/{len(tasks)}; sealed P3 {len(ready)}/{len(families)}", flush=True)

    # Rebuild the joint catalog after the last seal so its indexes and links are current.
    upload(root, state, client, HDF5_CLOUD, "catalog", CATALOG, str(time.time_ns()), transfers)
    if len(ready) != len(families):
        return
    with tempfile.TemporaryDirectory(dir=state) as tmp:
        snapshot = Path(tmp)
        names = ["progress_a6000.json", "collection_a6000.log"]
        for name in names:
            shutil.copyfile(root / name, snapshot / name)
        upload(snapshot, state, client, HDF5_CLOUD, "final-state", names, hashes(snapshot / names[0])[1], transfers)
    marker = state / "COMPLETE.json"
    marker.write_text(json.dumps(dict(p2_episodes=p2["episodes"], p2_families=p2["families"],
                                      p3_episodes=sum(f["episodes"] for f in families.values()),
                                      p3_families=len(families)), indent=2) + "\n")
    upload_file(client, HDF5_CLOUD, marker)
    print("Verified complete P2/P3 native HDF5 backup", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "upload"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bypy", type=Path, default=Path.home() / "anaconda3/bin/bypy")
    parser.add_argument("--follow", action="store_true", help="Wait for outstanding P3 seals and upload them.")
    parser.add_argument("--families-file", type=Path, help="Restrict P3 to a fixed JSON list of already sealed family IDs.")
    parser.add_argument("--native-h5", action="store_true", help="Publish each HDF5 as a separately downloadable file.")
    parser.add_argument("--jobs", type=int, help="Concurrent native file uploads (default 32).")
    parser.add_argument("--handoff-file", type=Path, help="Existing uploader PIDs and cloud targets to drain on this host.")
    args = parser.parse_args()
    if (args.jobs is not None or args.handoff_file) and not args.native_h5:
        parser.error("--jobs and --handoff-file require --native-h5")
    jobs = 32 if args.jobs is None else args.jobs
    if jobs < 1:
        parser.error("--jobs must be positive")
    root = args.root.resolve()
    p2 = read(root / P2 / "validation.json")
    manifest = read(root / "manifest.json")
    families = {row["family"]: row for row in manifest["families"]}
    if not p2["passed"] or not p2["complete"] or sum(r["episodes"] for r in families.values()) != manifest["episodes"]:
        raise ValueError("Incomplete P2 validation or invalid P3 manifest")
    ready = sealed(root, families)
    if args.families_file:
        selected = read(args.families_file)
        if args.follow or not isinstance(selected, list) or len(set(selected)) != len(selected) or not set(selected) <= ready.keys():
            parser.error("--families-file requires a unique list of sealed P3 IDs and cannot be used with --follow")
        ready = {fid: ready[fid] for fid in selected}
    print(f"P2: {p2['families']} families, {p2['episodes']} episodes. "
          f"P3: {len(ready)}/{len(families)} sealed, "
          f"{sum(families[f]['episodes'] for f in ready)}/{manifest['episodes']} episodes.", flush=True)
    cloud = HDF5_CLOUD if args.native_h5 else CLOUD
    print("Cloud: /apps/bypy" + cloud, flush=True)
    if args.native_h5:
        print(f"File transfer limit: {jobs}; follow seals: {args.follow}", flush=True)
    if args.action == "plan":
        return
    state = root.parent / ("." + root.name + ("-bypy-hdf5-v1" if args.native_h5 else "-bypy-v1"))
    state.mkdir(mode=0o700, exist_ok=True)
    client = [str(args.bypy), "--retry", "3", "--timeout", "120", "--processes", "1"]
    with (state / "upload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A killed tar/worker can leave its disposable split files behind.
        # The exclusive owner is the only process that creates these staging dirs.
        for folder in state.glob("packing-*"):
            if folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder)
        for dest in [cloud.rsplit("/", 1)[0], cloud, cloud + "/p3"]:
            ensure_directory(client, dest)
        restore = state / "RESTORE.txt"
        restore.write_text(RESTORE)
        if args.native_h5:
            with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="upload") as pool:
                transfers = NativeTransfers(pool, jobs, state, args.handoff_file)
                print(f"Draining {len(transfers.live_inherited())} existing upload owners", flush=True)
                expected = [restore.stat().st_size, hashes(restore)[0]]
                if remote_files(client, cloud).get(restore.name) != expected:
                    transfers.send(client, restore, cloud, restore.name, expected)
                    if remote_files(client, cloud).get(restore.name) != expected:
                        raise ValueError("RESTORE.txt failed remote verification")
                native_payloads(root, state, client, families, ready, args.follow, p2, transfers)
            return
        upload_file(client, cloud, restore)
        upload(root, state, client, cloud, "p2", [P2], hashes(root / P2 / "validation.json")[1])
        # Repack the small catalog on each invocation so updated metadata is included.
        upload(root, state, client, cloud, "catalog", CATALOG, str(time.time_ns()))
        done = set()
        while True:
            for fid in sorted(ready.keys() - done):
                upload(root, state, client, cloud, "p3/" + fid, ["shards/" + fid], hashes(ready[fid])[1])
                done.add(fid)
            if len(done) == len(families):
                with tempfile.TemporaryDirectory(dir=state) as tmp:
                    snapshot = Path(tmp)
                    names = ["progress_a6000.json", "collection_a6000.log"]
                    for name in names:
                        shutil.copyfile(root / name, snapshot / name)
                    upload(snapshot, state, client, cloud, "final-state", names, hashes(snapshot / names[0])[1])
                marker = state / "COMPLETE.json"
                marker.write_text(json.dumps(dict(p2_episodes=p2["episodes"], p3_episodes=manifest["episodes"],
                                                  p3_families=len(done)), indent=2) + "\n")
                upload_file(client, cloud, marker)
                return
            if not args.follow:
                return
            ready = sealed(root, families)
            if not (ready.keys() - done):
                time.sleep(60)


if __name__ == "__main__":
    main()
