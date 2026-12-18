"""Upload an archive-generated sidecar via the relay's own profile and verify its listing."""
import sys
from pathlib import Path
import re
import upload_baidu as u
folder, fid, name, size, md5 = sys.argv[1:]
assert re.fullmatch(r"p3_gallery_\d{4}", fid)
assert name in ("SHA256SUMS", "HDF5_PATHS.tsv") or re.fullmatch(r"data\.tar\.part-\d{5}", name)
src = Path(folder) / name
expected = [int(size), md5]
if [src.stat().st_size, u.hashes(src)[0]] != expected:
    raise RuntimeError("LAN sidecar mismatch")
profile = Path.home() / ".local/state/p2p3-fyp-bypy" / fid / "sidecars"
profile.mkdir(parents=True, mode=0o700, exist_ok=True)
for name_config in ("bypy.json", "bypy.setting.json"):
    cfg = profile / name_config
    if not cfg.exists() and not cfg.is_symlink():
        cfg.symlink_to(Path.home() / ".bypy" / name_config)
client = [str(Path.home() / ".local/bin/bypy"), "--config-dir", str(profile), "--processes", "1", "--timeout", "120", "--retry", "3"]
dest = u.HDF5_CLOUD + "/p3/" + fid
current = u.remote_files(client, dest).get(name)
if current is not None and current != expected:
    raise ValueError("Existing cloud sidecar differs from archive: " + fid + "/" + name)
if current is None:
    u.send_hdf5(client, src, dest, name, expected)
    if u.remote_files(client, dest).get(name) != expected:
        raise RuntimeError("Cloud sidecar mismatch")
