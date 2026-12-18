#!/usr/bin/env python3
"""Serve the fixed trained policy over a user-private Unix socket on the simulator host."""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.navigation_policy_ipc import receive_exact, receive_json, send_json
from training.inference import PolicyRunner
from training.sim_evaluation import sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runner = PolicyRunner(args.policy, device=args.device, stop_threshold=args.stop_threshold)
    if args.socket.exists():
        raise FileExistsError(f"Refusing to replace an existing policy socket: {args.socket}")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(args.socket))
    os.chmod(args.socket, 0o600)
    server.listen(1)
    server.settimeout(180)
    write_json(args.ready, {"pid": os.getpid(), "torch": torch.__version__, "device": str(runner.device),
                            "policy_sha256": sha256(args.policy), "socket": str(args.socket)})
    try:
        connection, _ = server.accept()
        connection.settimeout(600)
        category = None
        with connection:
            while True:
                request = receive_json(connection)
                operation = request.get("op")
                if operation == "close":
                    break
                if operation == "reset":
                    category = request["category"]
                    if not isinstance(category, int) or not 0 <= category < len(runner.artifact["categories"]):
                        raise ValueError("Invalid category")
                    runner.reset()
                    send_json(connection, {"reset": True})
                elif operation == "step":
                    if category is None:
                        raise ValueError("Reset the policy before stepping")
                    previous = np.asarray(request["previous_action"], dtype=np.float32)
                    if previous.shape != (2,) or not np.isfinite(previous).all():
                        raise ValueError("Invalid previous command")
                    rgb = np.frombuffer(receive_exact(connection, 480 * 640 * 3), dtype=np.uint8).copy().reshape(480, 640, 3)
                    depth = np.frombuffer(receive_exact(connection, 480 * 640 * 2), dtype="<u2").copy().reshape(480, 640)
                    output = runner.step(torch.from_numpy(rgb).permute(2, 0, 1)[None],
                                         torch.from_numpy(depth)[None, None], torch.from_numpy(previous)[None],
                                         torch.tensor([category], dtype=torch.long))
                    action = output["action"][0].cpu().float().numpy()
                    probability = float(output["stop_probability"][0].item())
                    if not np.isfinite(action).all() or not np.isfinite(probability):
                        raise RuntimeError("Policy produced nonfinite outputs")
                    send_json(connection, {"action": action.tolist(), "stop_probability": probability})
                else:
                    raise ValueError(f"Unknown operation: {operation}")
    finally:
        server.close()
        args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
