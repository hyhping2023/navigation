"""Loopback RGB-only policy service; can be reached on fyp through SSH -R."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import socket
import os
from .contracts import Action, Observation, load_config
from .protocol import receive_packet, send_packet


class PolicyClient:
    def __init__(self, host="127.0.0.1",port=19553,timeout=180,continuous=False):
        self.connection=socket.create_connection((host,port),timeout=timeout)
        self.continuous=continuous

    def health(self):
        return self._call({"op":"health"})

    def reset(self,category):
        return self._call({"op":"reset","category":category})

    def step(self,observation):
        if hasattr(observation,'lidar_points'):
            return self._call({'op':'step','time_s':observation.time_s,'lidar_time_s':observation.lidar_time_s},
                {'rgb':observation.rgb,'lidar_points':observation.lidar_points})
        if self.continuous:
            return self._call({"op":"step","time_s":observation.time_s},{"rgb":observation.rgb})
        return self._call({"op":"step","time_s":observation.time_s,
            "previous_action":int(observation.previous_action)}, {"rgb":observation.rgb})

    def _call(self,metadata,arrays=None):
        send_packet(self.connection,metadata,arrays)
        result,_=receive_packet(self.connection)
        if "error" in result: raise RuntimeError(result["error"])
        return result

    def close(self): self.connection.close()


def serve_connection(connection,policy):
    while True:
        try: request,arrays=receive_packet(connection)
        except EOFError: return
        try:
            if request.get("op")=="health":
                if set(request)!={"op"} or arrays: raise ValueError("Health accepts no observations")
                response={"ready":True,"pid":os.getpid()}
                if hasattr(policy,'config'):
                    response.update(config_sha256=hashlib.sha256(json.dumps(policy.config,sort_keys=True).encode()).hexdigest(),
                                    method_revision=policy.config.get('method_revision'))
            elif request.get("op")=="reset":
                if set(request)!={"op","category"} or arrays: raise ValueError("Reset only accepts the goal category")
                response=policy.reset(request["category"])
            elif request.get("op")=="step":
                continuous=hasattr(policy,"config") and policy.config["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1")
                keys={"op","time_s"} if continuous else {"op","time_s","previous_action"}
                laser=hasattr(policy,'config') and policy.config.get('lidar',{}).get('enabled',False)
                expected_arrays={'rgb','lidar_points'} if laser else {'rgb'}
                if laser:keys=keys|{'lidar_time_s'}
                if set(request)!=keys or set(arrays)!=expected_arrays:
                    raise ValueError("Policy accepts only RGB, timestamp and previous action token")
                if laser:
                    from .lidar_contracts import LidarObservation
                    observation=LidarObservation(arrays['rgb'],float(request['time_s']),Action.PAUSE,
                        arrays['lidar_points'],float(request['lidar_time_s']))
                else:observation=Observation(arrays["rgb"],float(request["time_s"]),Action(request.get("previous_action",4)))
                response=policy.step(observation)
            else: raise ValueError("Unknown policy operation")
            send_packet(connection,response)
        except Exception as error:
            send_packet(connection,{"error":type(error).__name__+": "+str(error)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--diagnostics",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--port",type=int,default=19553)
    parser.add_argument("--ready",type=Path)
    args=parser.parse_args()
    if args.ready: args.ready.unlink(missing_ok=True)
    import torch
    import cv2
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    from .geometry import create_geometry
    from .perception import SAM31
    from .policy import Policy
    config=load_config(args.config)
    geometry=create_geometry(config,args.device)
    perception=None if config["planner"]["geometric_only"] else SAM31(config,args.device)
    if config.get('target_depth',{}).get('enabled'):
        from .target_depth import TargetDepthPerception
        from .moge_depth import MoGe2Depth
        perception=TargetDepthPerception(config,perception,MoGe2Depth(config,args.device))
    if config["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1"):
        from .continuous_policy import ContinuousPolicy
        from .semantic import SemanticRelevance
        policy=ContinuousPolicy(config,geometry,perception,SemanticRelevance(config,args.device),args.diagnostics)
    else:
        policy=Policy(config,geometry,perception,args.diagnostics)
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind(("127.0.0.1",args.port)); server.listen(2)
        ready={"ready":True,"pid":os.getpid(),"host":"127.0.0.1","port":args.port,"device":args.device,
            "observation_keys":["rgb","time_s"] if config["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1") else ["rgb","time_s","previous_action"],"oracle_used_for_control":False,
            "model":perception.receipt if perception else None,
            "config_sha256":hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            "method_revision":config.get('method_revision'),
            "depth_model":getattr(getattr(geometry,'depth_model',None),'receipt',None)}
        if config.get('lidar',{}).get('enabled'):
            ready.update(observation_keys=['rgb','time_s','lidar_points','lidar_time_s'],
                occupancy_source=('C1_laser_with_RGB_low_obstacle_veto' if config.get('rgb_height_guard',{}).get('enabled') else 'physx_c1_laser_only'),lidar_config=config['lidar'],
                pose_source='RGB delta + local laser scan matching')
        if config['geometry']['backend']=='laser_icp':
            ready.update(pose_source='C1_only_local_scan_matching',rgb_depth_estimation_enabled=False,
                rgb_used_for_localization=False,rgb_roles=['semantic_identity','bearing','current_visibility'],
                dense_depth_output='disabled; depth diagnostic arrays contain NaN',
                laser_range_is_not_full_height_depth=True)
            if config.get('target_depth',{}).get('enabled'):
                ready.update(rgb_depth_estimation_enabled=True,
                    target_depth_model=perception.depth.receipt,
                    rgb_depth_scope='SAM_positive_target_only',rgb_depth_used_for_occupancy=False,
                    rgb_roles=['semantic_identity','SAM_gated_target_depth','bearing','current_visibility'],
                    dense_depth_output='geometry depth arrays remain NaN; target-only depth saved separately')
        if args.ready:
            args.ready.parent.mkdir(parents=True,exist_ok=True)
            args.ready.write_text(json.dumps(ready,indent=2)+"\n")
        print(json.dumps(ready),flush=True)
        while True:
            connection,_=server.accept()
            with connection: serve_connection(connection,policy)


if __name__=="__main__": main()
