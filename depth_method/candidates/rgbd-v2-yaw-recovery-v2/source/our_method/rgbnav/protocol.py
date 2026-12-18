"""Length-framed JSON and numeric NPZ packets; no pickle or arbitrary objects."""

from __future__ import annotations

import io
import json
import socket
import struct
import numpy as np

MAX_PACKET_BYTES = 16 * 1024 * 1024


def receive_exact(connection: socket.socket, length: int) -> bytes:
    result = bytearray()
    while len(result) < length:
        block = connection.recv(length-len(result))
        if not block:
            raise EOFError("Adapter peer disconnected")
        result.extend(block)
    return bytes(result)


def send_packet(connection: socket.socket, metadata: dict, arrays: dict | None = None):
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8), **(arrays or {}))
    packet = stream.getvalue()
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Adapter packet too large")
    connection.sendall(struct.pack("!I", len(packet))+packet)


def receive_packet(connection: socket.socket) -> tuple[dict, dict]:
    length = struct.unpack("!I", receive_exact(connection, 4))[0]
    if not 0 < length <= MAX_PACKET_BYTES:
        raise ValueError("Invalid adapter packet length")
    with np.load(io.BytesIO(receive_exact(connection, length)), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
        arrays = {key: archive[key].copy() for key in archive.files if key != "metadata"}
    return metadata, arrays
