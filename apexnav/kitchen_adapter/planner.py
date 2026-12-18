"""Numeric RPC client to the isolated original ApexNav C++ planning core."""

from __future__ import annotations
import math
import socket
from pathlib import Path
import time
import numpy as np
from .contracts import Geometry, Plan
from .geometry import camera_intrinsics, masked_points
from .protocol import send_packet, receive_packet


class PlannerClient:
    def __init__(self, path: str, config: dict):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.settimeout(120)
        self.socket.connect(path)
        self.config = config
        self.intrinsics = camera_intrinsics(config["camera"])
        self.reset()

    def reset(self):
        self.sequence = 0
        self.session = str(time.time_ns())

    def step(self, geometry: Geometry, detections: list, itm_score: float, category: str, recovery=None) -> Plan:
        if not geometry.tracked:
            raise ValueError("Untracked geometry cannot update the planner map")
        self.sequence += 1
        arrays = {"depth_m": geometry.depth_m.astype(np.float32),
                  "map_from_camera": geometry.map_from_camera, "map_from_base": geometry.map_from_base}
        objects = []
        params = self.config["geometry"]
        for index, detection in enumerate(detections):
            points = masked_points(geometry.depth_m, detection.mask, self.intrinsics,
                geometry.map_from_camera, params["min_depth_m"], params["max_depth_m"])
            arrays[f"cloud_{index}"] = points
            objects.append({"score": detection.score, "label_index": detection.label_index})
        send_packet(self.socket, {"op":"plan", "sequence":self.sequence, "reset":self.sequence == 1,
            "geometry_source":geometry.source,"objects":objects,"itm_score":float(itm_score),
            "recovery":recovery,
            "include_maps":self.config.get("diagnostics",{}).get("save_planner_maps",False),
            "confidence_threshold":self.config["categories"][category]["confidence"]}, arrays)
        result, snapshots = receive_packet(self.socket)
        if "error" in result:
            raise RuntimeError(result["error"])
        if result["sequence"] != self.sequence:
            raise RuntimeError("Stale planner response")
        path = np.asarray(result["path_xy"], dtype=float).reshape(-1, 2)
        target = np.asarray(result["target_xy"], dtype=float) if result["target_reliable"] else None
        result_code = result["exploration_result"]
        mode = "target" if result["target_reliable"] else "explore"
        if not len(path):
            mode = "no_frontier" if result_code in (4, 5) else "no_path"
        final_yaw = math.atan2(*(target-path[-1])[::-1]) if target is not None and len(path) else None
        diagnostics = {key:result[key] for key in ("sequence","path_version","path_event","frontier_centers",
            "clearance_forward_m","clearance_backward_m","rotation_safe","obstacle_distance_m")}
        diagnostics["session"] = self.session
        diagnostics["recovery_request"] = recovery
        if snapshots:
            root = Path(__file__).resolve().parents[1]
            directory = root/self.config["diagnostics"]["snapshot_root"]/self.session
            directory.mkdir(parents=True,exist_ok=True)
            destination = directory/f"plan_{self.sequence:06d}.npz"
            np.savez_compressed(destination, **snapshots, map_from_base=geometry.map_from_base,
                path_xy=path, target_xy=np.empty(0) if target is None else target,
                frontier_centers=np.asarray(result["frontier_centers"]).reshape(-1,2))
            diagnostics["map_snapshot"] = str(destination.relative_to(root))
        return Plan(path, mode, target, final_yaw, result["target_reliable"],
            result["clearance_forward_m"], result["clearance_backward_m"], result["rotation_safe"],result["path_complete"],
            result["path_version"],diagnostics)

    def close(self):
        self.socket.close()
