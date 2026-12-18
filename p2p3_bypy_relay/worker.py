import fcntl
import json
import os
from pathlib import Path
import sys
from upload_baidu import HDF5_CLOUD, ensure_directory, remote_files, send_hdf5

def main():
    family, md5, nbytes = sys.argv[1:]
    root = Path(__file__).parent
    path = root / family / "part-00000.h5"
    profile = Path.home() / ".local/state/p2p3-fyp-bypy" / family
    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (profile / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("bypy.json", "bypy.setting.json"):
        dest = profile / name
        if not dest.exists():
            dest.symlink_to(Path.home() / ".bypy" / name)
    if path.stat().st_size != int(nbytes):
        raise ValueError("cache size")
    client = [str(Path.home() / ".local/bin/bypy"), "--config-dir", str(profile),
              "--retry", "2", "--timeout", "90", "--processes", "1"]
    dest = HDF5_CLOUD + "/p3/" + family
    expected = [int(nbytes), md5]
    ensure_directory(client, dest)
    existing = remote_files(client, dest).get(path.name)
    if existing and existing != expected:
        raise ValueError("unexpected cloud object")
    if not existing:
        send_hdf5(client, path, dest, path.name, expected)
        if remote_files(client, dest).get(path.name) != expected:
            raise ValueError("cloud verification")
    print("H5_VERIFIED " + json.dumps(dict(family=family, dest=dest, name=path.name, size=int(nbytes), md5=md5)), flush=True)

if __name__ == "__main__":
    main()
