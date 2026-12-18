"""Upload large HDF5 files with Baidu's precreate, superfile2 and create APIs."""
import hashlib
import http.client
import json
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

from upload_baidu import BYTES_PER_BLOCK, normalize_pcs_md5


CONTROL = "pan.baidu.com"
UPLOAD = "d.pcs.baidu.com"


class BaiduRequestError(RuntimeError):
    pass


def upload_large(path, dest, md5, profile):
    size = path.stat().st_size
    with path.open("rb") as stream:
        blocks = [hashlib.md5(buf).hexdigest() for buf in iter(lambda: stream.read(BYTES_PER_BLOCK), b"")]
    full_path = "/apps/bypy" + dest
    form = dict(path=full_path, size=size, isdir=0, rtype=0, block_list=json.dumps(blocks))
    checkpoint = profile / "multipart.json"
    temporary = checkpoint.with_suffix(".tmp")
    session = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
    token = json.loads((Path.home() / ".bypy/bypy.json").read_text())["access_token"]
    api = http.client.HTTPSConnection(CONTROL, timeout=120)
    data = http.client.HTTPSConnection(UPLOAD, timeout=120)

    def post(conn, method, fields=None, block=None, query=None):
        params = {"method": method, "access_token": token, **(query or {})}
        if block is None:
            endpoint = "/rest/2.0/xpan/file?"
            body = urlencode(fields).encode()
            content_type = "application/x-www-form-urlencoded"
        else:
            endpoint = "/rest/2.0/pcs/superfile2?"
            boundary = uuid.uuid4().hex
            header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="block"\r\n'
                      'Content-Type: application/octet-stream\r\n\r\n').encode()
            body = header + block + f"\r\n--{boundary}--\r\n".encode()
            content_type = "multipart/form-data; boundary=" + boundary
        for attempt in range(3):
            try:
                conn.request("POST", endpoint + urlencode(params), body, {"Content-Type": content_type})
                response = conn.getresponse()
                payload = response.read()
                result = json.loads(payload)
                error = result.get("errno") or result.get("error_code")
                if error or not 200 <= response.status < 300:
                    raise BaiduRequestError(f"{method} HTTP {response.status}, code {error}")
                return result
            except (ValueError, OSError, http.client.HTTPException, BaiduRequestError):
                conn.close()
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def save():
        temporary.write_text(json.dumps(session))
        temporary.replace(checkpoint)

    try:
        if (session.get("dest") != dest or session.get("md5") != md5 or
                time.time() - session.get("created", 0) > 24 * 3600):
            pre = post(api, "precreate", {**form, "autoinit": 1})
            if pre.get("return_type") == 2:
                checkpoint.unlink(missing_ok=True)
                return  # The caller checks the complete cloud file.
            missing = pre.get("block_list", list(range(len(blocks))))
            if not isinstance(missing, list) or not all(type(i) is int and 0 <= i < len(blocks) for i in missing):
                raise ValueError("Invalid missing-block list from Baidu")
            session = dict(dest=dest, md5=md5, created=time.time(), uploadid=pre["uploadid"],
                           missing=missing, completed=0)
            save()
        with path.open("rb") as stream:
            while session["completed"] < len(session["missing"]):
                i = session["missing"][session["completed"]]
                stream.seek(i * BYTES_PER_BLOCK)
                block = stream.read(BYTES_PER_BLOCK)
                result = post(data, "upload", block=block, query=dict(type="tmpfile", path=full_path,
                              uploadid=session["uploadid"], partseq=i))
                if normalize_pcs_md5(result.get("md5", "")) != blocks[i]:
                    raise ValueError("Baidu block verification failed")
                session["completed"] += 1
                save()
        post(api, "create", {**form, "uploadid": session["uploadid"]})
        checkpoint.unlink(missing_ok=True)
    except BaiduRequestError:
        # A rejected session may have expired. A fresh precreate on the next
        # attempt asks Baidu which blocks are still required.
        checkpoint.unlink(missing_ok=True)
        raise
    finally:
        api.close()
        data.close()
