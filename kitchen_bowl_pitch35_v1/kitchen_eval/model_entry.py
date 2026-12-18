"""Host a participant's Python callable in its own interpreter using the public HTTP protocol."""

import argparse
from contextlib import contextmanager
import importlib
import importlib.util
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback


def load_callable(entry):
    sys.path.insert(0, str(Path.cwd()))
    location, separator, name = entry.rpartition(":")
    if not separator or not location or not name:
        raise ValueError("Expected module:callable or /path/to/model.py:callable")
    if location.endswith(".py"):
        path = Path(location).resolve(strict=True)
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("_kitchen_submission", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    function = getattr(module, name)
    if not callable(function):
        raise TypeError("Model entry must be callable")
    return function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry")
    parser.add_argument("ready", type=Path)
    args = parser.parse_args()
    predict = load_callable(args.entry)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/act":
                self.send_error(404)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8 * 1024 * 1024:
                    raise ValueError("Invalid observation size")
                observation = json.loads(self.rfile.read(size))
                payload = json.dumps(predict(observation), allow_nan=False).encode()
                code = 200
            except Exception:
                traceback.print_exc()
                payload = b'{"error":"Model entry failed; see model.log"}'
                code = 500
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        tmp = args.ready.with_suffix(".tmp")
        tmp.write_text(f"http://127.0.0.1:{server.server_port}/act")
        tmp.replace(args.ready)
        server.serve_forever()


@contextmanager
def serve_model(entry, python, folder, timeout):
    """One persistent model process per invocation; its working directory is the caller's."""
    with tempfile.TemporaryDirectory() as td, (Path(folder) / "model.log").open("ab") as log:
        ready = Path(td) / "ready"
        proc = subprocess.Popen(
            [python, "-u", str(Path(__file__).resolve()), entry, str(ready)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + timeout
            while not ready.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Model import failed (exit {proc.returncode}); see {folder}/model.log"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError("Model startup timed out; see model.log")
                time.sleep(0.05)
            yield ready.read_text()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
