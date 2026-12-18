"""Loopback RGB-only policy service; can be reached on fyp through SSH -R."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import socket
import os
from .contracts import Action, Observation, load_config
from .protocol import receive_packet, send_packet


class PolicyClient:
    def __init__(self, host="127.0.0.1",port=19543,timeout=180):
        self.connection=socket.create_connection((host,port),timeout=timeout)

    def health(self):
        return self._call({"op":"health"})

    def reset(self,category):
        return self._call({"op":"reset","category":category})

    def step(self,observation):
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
            elif request.get("op")=="reset":
                if set(request)!={"op","category"} or arrays: raise ValueError("Reset only accepts the goal category")
                response=policy.reset(request["category"])
            elif request.get("op")=="step":
                if set(request)!={"op","time_s","previous_action"} or set(arrays)!={"rgb"}:
                    raise ValueError("Policy accepts only RGB, timestamp and previous action token")
                response=policy.step(Observation(arrays["rgb"],float(request["time_s"]),Action(request["previous_action"])))
            else: raise ValueError("Unknown policy operation")
            send_packet(connection,response)
        except Exception as error:
            send_packet(connection,{"error":type(error).__name__+": "+str(error)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--planner-socket",required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--port",type=int,default=19543)
    parser.add_argument("--ready",type=Path)
    args=parser.parse_args()
    if args.ready: args.ready.unlink(missing_ok=True)
    import torch
    import cv2
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    from .geometry import create_geometry
    from .perception import Perception
    from .planner import PlannerClient
    from .policy import NavigationPolicy
    config=load_config(args.config)
    geometry=create_geometry(config,args.device)
    planner=PlannerClient(args.planner_socket,config)
    try:
        policy=NavigationPolicy(config,geometry,Perception(config,args.device),planner)
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            server.bind(("127.0.0.1",args.port)); server.listen(1)
            ready={"ready":True,"pid":os.getpid(),"host":"127.0.0.1","port":args.port,"device":args.device,
                "observation_keys":["rgb","time_s","previous_action"],"oracle_used_for_control":False}
            if args.ready:
                args.ready.parent.mkdir(parents=True,exist_ok=True)
                args.ready.write_text(json.dumps(ready,indent=2)+"\n")
            print(json.dumps(ready),flush=True)
            while True:
                connection,_=server.accept()
                with connection: serve_connection(connection,policy)
    finally: planner.close()


if __name__=="__main__": main()
