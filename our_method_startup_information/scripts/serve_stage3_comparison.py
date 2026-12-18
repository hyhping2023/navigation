"""Original R16 approach, then causal in-memory stage-3 controller forks."""
import argparse
import copy
from concurrent.futures import Future
import json
from pathlib import Path
import pickle
import socket
import time
import traceback

import cv2
import numpy as np

from rgbnav.continuous_policy import ContinuousPolicy
from rgbnav.contracts import Action
from rgbnav.lidar_contracts import LidarObservation
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.protocol import receive_packet, send_packet
from rgbnav.stage3_control import Stage3Navigator


class TimedBaseline(PracticalNavigator):
    def finish_practical(self,target,t):
        began=time.perf_counter();result=super().finish_practical(target,t)
        result['stage3_control']=dict(mode='original',controller_and_gate_wall_s=time.perf_counter()-began)
        return result


class Service:
    def __init__(self,config,folder,device):
        import torch
        from rgbnav.geometry import create_geometry
        from rgbnav.perception import SAM31
        from rgbnav.target_depth import TargetDepthPerception
        from rgbnav.moge_depth import MoGe2Depth
        from rgbnav.semantic import SemanticRelevance
        self.folder=folder;self.mode='capture';self.checkpoint_state=None;self.template=None
        torch.set_num_threads(4);cv2.setNumThreads(1)
        perception=SAM31(config,device)
        if config.get('target_depth',{}).get('enabled'):
            perception=TargetDepthPerception(config,perception,MoGe2Depth(config,device))
        self.policy=ContinuousPolicy(config,create_geometry(config,device),perception,SemanticRelevance(config,device))

    def checkpoint(self):
        p=self.policy
        excluded={'config','perception','semantics','background','diagnostics'}
        state={k:v for k,v in p.__dict__.items() if k not in excluded}
        pending=None
        if p.background is not None and p.background.future is not None:
            pending=(p.background.context,p.background.future.result())
        payload=dict(policy=state,pending=pending,
            depth_calls=getattr(p.perception,'depth_calls',0),last_call=getattr(p.perception,'last_call',None))
        self.checkpoint_state=pickle.dumps(payload,protocol=5)
        (self.folder/'controller_stage3_checkpoint.pkl').write_bytes(self.checkpoint_state)
        return dict(checkpointed=True,bytes=len(self.checkpoint_state),
                    source_time_s=p.last_time,controller_owned_state_only=True,
                    pending_perception_preserved=pending is not None)

    def restore(self,mode):
        if mode not in ['original','servo','servo_mpc'] or self.checkpoint_state is None:
            raise ValueError('Missing common stage-3 checkpoint or unknown mode')
        p=self.policy
        if p.background is not None:p.background.reset()
        state=pickle.loads(self.checkpoint_state)
        p.__dict__.update(state['policy'])
        if state['pending'] is not None:
            p.background.context,state_result=state['pending']
            future=Future();future.set_result(state_result);p.background.future=future
        if hasattr(p.perception,'depth_calls'):
            p.perception.depth_calls=state['depth_calls'];p.perception.last_call=state['last_call']
        self.mode=mode
        if mode=='original':p.navigator.__class__=TimedBaseline
        else:
            p.navigator.__class__=Stage3Navigator;p.navigator.install_stage3(mode)
            p.navigator.stage3_template=copy.deepcopy(self.template)
        return dict(restored=True,epoch=p.navigator.command_epoch,source_time_s=p.last_time,
                    mode=mode,numeric_goal_pose_received=False,original_stage12_checkpoint=True)

    def handle(self,request,arrays):
        op=request.get('op')
        if request=={'op':'health'} and not arrays:return dict(ready=True,mode=self.mode)
        if set(request)=={'op','category'} and op=='reset' and not arrays:
            self.mode='capture';self.template=None
            return self.policy.reset(request['category'])
        if request=={'op':'checkpoint'} and not arrays:return self.checkpoint()
        if set(request)=={'op','mode'} and op=='restore' and not arrays:return self.restore(request['mode'])
        if set(request)!={'op','time_s'} or op!='step' or set(arrays)!={'rgb','lidar_points'}:
            raise ValueError('Policy accepts current RGB/C1 and time only')
        stamp=float(request['time_s'])
        obs=LidarObservation(arrays['rgb'],stamp,Action.PAUSE,arrays['lidar_points'],stamp)
        began=time.perf_counter();result=self.policy.step(obs)
        result['comparison_mode']=self.mode
        result['service_wall_s']=time.perf_counter()-began
        if self.mode=='servo' and self.template is None:
            nav=self.policy.navigator;tracker=getattr(nav,'stage3_tracker',None)
            if tracker is not None:
                self.template=copy.deepcopy(dict(tracker_stages=tracker.stages if tracker else None,
                    reference=nav.stage3_reference,goal=nav.practical_goal,distance=nav.docking_standoff))
        return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True);parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();args.folder.mkdir(exist_ok=True,parents=True)
    config=json.loads((args.folder.parent/'config.json').read_text())
    service=Service(config,args.folder,args.device)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        listener.bind(('127.0.0.1',args.port));listener.listen(2)
        (args.folder/'service_ready.json').write_text(json.dumps(dict(ready=True,port=args.port)))
        while True:
            connection,_=listener.accept()
            with connection:
                while True:
                    try:request,arrays=receive_packet(connection)
                    except (EOFError,OSError,ValueError):break
                    try:send_packet(connection,service.handle(request,arrays))
                    except Exception as error:
                        traceback.print_exc();send_packet(connection,dict(error=type(error).__name__+': '+str(error)))


if __name__=='__main__':main()
