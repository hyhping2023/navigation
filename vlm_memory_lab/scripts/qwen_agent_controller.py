"""Qwen identity + measured rim selection + model-owned bounded decisions.

The legacy sensor/geometry controller is reused, not its old model or decisions.
This initial integration remains inside its fixed-start diagnostic envelope.
"""
from dataclasses import asdict
import json
from pathlib import Path

from PIL import Image

from decision_probe_controller import DecisionProbeController
from check_target_surface import request,parse_json
from check_target_candidates import select_candidate
from vlm_memory_lab.control.qwen_agent_policy import GROUND_PROMPT,validate_ground,agent_prompt,validate_proposal


class QwenAgentController(DecisionProbeController):
    def __init__(self,report,out,queue,target_report=None):
        # This placeholder is explicitly not a semantic observation. All frames
        # are invalidated until actual current-image grounding succeeds.
        bootstrap=out/'unqualified_geometry_bootstrap.json'
        bootstrap.write_text(json.dumps({'all_checks_passed':True,'parsed':{'front_edge_roi_xyxy':[0,0,1,1]},
            'scope':'unqualified initialization only; cannot admit any action'})+'\n')
        self.identity=None
        super().__init__(report,out,queue,bootstrap)

    def sensor(self,row,capture=None):
        super().sensor(row,capture)
        if capture is not None and self.identity is None:
            self.frame['target']={'valid':False,'source_frame_id':self.frame['frame_id'],
                'observed_s':self.frame['observed_s'],'reason':'no_Qwen_target_identity_yet',
                'motion_authorized':False,'arrival_verified':False}
            self.events[-1]['target']=self.frame['target']

    def ground_current_view(self):
        raw=Path(self.frame['image_path'])
        identity_response=request(self.queue,self.out.name+'_identity',[raw],GROUND_PROMPT)
        value=parse_json(identity_response['raw_response'])
        identity={'source_frame_id':self.frame['frame_id'],'observed_s':self.frame['observed_s'],
                  'prompt':GROUND_PROMPT,'response':identity_response,'parsed':value}
        (self.out/'target_identity.json').write_text(json.dumps(identity,ensure_ascii=False,indent=2)+'\n')
        if not validate_ground(value):raise ValueError('Qwen_current_target_absent_or_unknown_no_motion')
        record=select_candidate(self.latest_data,self.ed,self.er,self.report['collision_bounds_from_current_usd'],
            self.frame['frame_id'],self.frame['observed_s'],self.queue,self.out.name+'_rim',self.out)
        self.roi=record['selected']['rgb_roi_normalized'];self.identity=identity
        return {'source_frame':dict(self.frame),'target_identity':identity,'candidate_selection':record,'model_calls':2,
            'parsed':{'visible':True,'front_edge_roi_xyxy':self.roi},'measurement':record['selected']['measurement'],
            'scope':'Qwen raw RGB board identity then Qwen rim choice; depth measures rim, not target identity; no GT coordinates'}

    def context(self,turn):
        key,ctx=super().context(turn)
        ctx['agent_model']='qwen3.8-27b-fp8'
        ctx['target_identity_evidence']={'source_frame_id':self.identity['source_frame_id'],
            'observed_s':self.identity['observed_s'],'parsed':self.identity['parsed'],
            'current_association':'fixed local diagnostic within 0.028m; rim remeasured every RGB-D frame; identity not re-queried every frame'}
        ctx['recent_local_trajectory']=[{'frame_id':x['frame_id'],'observed_s':x['observed_s'],'estimated_pose':x['pose']} for x in self.frames[-6:]]
        ctx['local_memory_lifetime']='Retain entry image, depth evidence and trajectory through future arrival and retreat; no arrival reset.'
        return key,ctx

    def proposal(self,key,ctx,turn):
        images=[Path(self.frames[0]['image_path']),Path(self.frame['image_path'])]
        prompt=agent_prompt(ctx,self.frames[0]['frame_id'],self.frame['frame_id'])
        response=request(self.queue,f'{self.out.name}_turn_{turn:02d}',images,prompt)
        value=parse_json(response['raw_response']);validate_proposal(value,ctx)
        return value,{'source_key':asdict(key),'context':ctx,'prompt':prompt,'response':response,'parsed':value}
