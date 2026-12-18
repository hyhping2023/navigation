"""Small local IPC protocol separating Isaac's Python from the trained PyTorch environment."""

from __future__ import annotations

import json
import socket
import struct

import numpy as np


def receive_exact(connection: socket.socket, size: int) -> bytes:
    parts = bytearray()
    while len(parts) < size:
        block = connection.recv(size - len(parts))
        if not block:
            raise EOFError("Policy peer disconnected")
        parts.extend(block)
    return bytes(parts)


def send_json(connection: socket.socket, payload: dict) -> None:
    data = json.dumps(payload, allow_nan=False).encode()
    connection.sendall(struct.pack("!I", len(data)) + data)


def receive_json(connection: socket.socket) -> dict:
    size = struct.unpack("!I", receive_exact(connection, 4))[0]
    if not 1 <= size <= 16384:
        raise ValueError("Invalid IPC metadata length")
    return json.loads(receive_exact(connection, size))


class PolicyClient:
    def __init__(self, path: str):
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(60)
        self.connection.connect(path)

    def reset(self, category: int) -> dict:
        send_json(self.connection, {"op": "reset", "category": category})
        return self._response()

    def step(self, rgb: np.ndarray, depth: np.ndarray, previous: np.ndarray) -> dict:
        rgb, depth = np.ascontiguousarray(rgb), np.ascontiguousarray(depth, dtype="<u2")
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or depth.shape != (480, 640):
            raise ValueError("Policy inputs must be 640x480 RGB uint8 and millimeter depth uint16")
        send_json(self.connection, {"op": "step", "previous_action": np.asarray(previous).tolist()})
        self.connection.sendall(rgb.tobytes())
        self.connection.sendall(depth.tobytes())
        return self._response()

    def _response(self) -> dict:
        response = receive_json(self.connection)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self) -> None:
        try:
            send_json(self.connection, {"op": "close"})
        except OSError:
            pass
        self.connection.close()
