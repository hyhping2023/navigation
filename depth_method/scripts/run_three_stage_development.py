"""Independent nominal-simulation entry; not a Femto hardware driver."""
import argparse,base64,hashlib,json,shutil,sys
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from femto_dev.navigation import NativeFrame
from femto_dev.three_stage import ThreeStagePolicy as FemtoPolicy,load_three_stage as load_development
from rgbdnav.contracts import depth_from_mm
from femto_dev.semantics import StationSAM as SAM31Camera


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','stdin'],required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--category',choices=['fridge','board','sink'],default='fridge');p.add_argument('--detector',choices=['sam31','none'],default='none');p.add_argument('--device',default='cuda:0');p.add_argument('--nominal-simulation',action='store_true');p.add_argument('--goal-profile',choices=['standard','close_v1','close_aligned_v2'],default='standard');p.add_argument('--peek-side',type=int,choices=[-1,0,1],default=0);a=p.parse_args()
    if a.mode=='stdin' and not a.nominal_simulation:p.error('This entry accepts the declared nominal simulation proxy only; hardware calibration is not implemented')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);config=load_development();policy_class=FemtoPolicy
    if a.goal_profile in ['close_v1','close_aligned_v2']:
        from femto_dev.close_approach import CloseApproachPolicy,load_close
        config=load_close();policy_class=CloseApproachPolicy
        if a.goal_profile=='close_aligned_v2':
            from femto_dev.aligned_close import AlignedClosePolicy,load_aligned_close
            config=load_aligned_close();policy_class=AlignedClosePolicy
    hashes={}
    pinned=json.loads((ROOT.parent/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())['frozen_runtime_source_sha256']
    paths=(list((ROOT/'femto_dev').glob('*.py'))+list((ROOT/'rgbdnav').glob('*.py'))+list((ROOT/'assets').glob('femto_nominal_self_depth.*'))+
        [ROOT/'config/femto_three_stage_v1.json',ROOT/'config/method_v1.json',Path(__file__)]+[ROOT.parent/'our_method'/name for name in pinned])
    for path in paths:
        rel=path.relative_to(ROOT.parent);dst=out/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps({'development_revision':'rgbd-femto-dev-v1','experiment_revision':'aligned-close-v2' if a.goal_profile=='close_aligned_v2' else ('closer-board-v1' if a.goal_profile=='close_v1' else 'three-stage-cleared-start-v1'),'goal_profile':a.goal_profile,'peek_side':a.peek_side,'user_authorized_cleared_start_departure':True,'input_information_condition':config['development']['input_information_condition'],'source_sha256':hashes,'full_navigation_accepted':False},ensure_ascii=False,indent=2)+'\n')
    (out/'derived_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    if a.mode=='prepare':print(json.dumps({'output':str(out),'revision':'rgbd-femto-dev-v1','hardware_supported':False}));return
    detector=SAM31Camera(config,a.device) if a.detector=='sam31' else None
    policy=policy_class(config,a.category,detector,peek_side=a.peek_side) if a.goal_profile in ['close_v1','close_aligned_v2'] else policy_class(config,a.category,detector)
    keys={'rgb_png_b64','depth_png_b64','time_s','rgb_time_s','depth_time_s','sequence','applied_vw'}
    with (out/'decisions.jsonl').open('w') as log:
        for line in sys.stdin:
            packet=json.loads(line)
            if set(packet)=={'next_target'}:
                policy.set_goal(packet['next_target']);print(json.dumps({'new_epoch':policy.epoch,'stage':1,'requires_receiver_epoch_switch':True}),flush=True);continue
            if set(packet)!=keys:raise ValueError('Unexpected input; only native RGB-D fields and actuator feedback are allowed')
            def decode(key):
                data=cv2.imdecode(np.frombuffer(base64.b64decode(packet[key],validate=True),np.uint8),cv2.IMREAD_UNCHANGED)
                if data is None:raise ValueError('Invalid PNG')
                return data
            frame=NativeFrame(cv2.cvtColor(decode('rgb_png_b64'),cv2.COLOR_BGR2RGB),depth_from_mm(decode('depth_png_b64')),packet['time_s'],packet['rgb_time_s'],packet['depth_time_s'],packet['sequence'])
            result=policy.step_native(frame,packet['applied_vw'])
            log.write(json.dumps(result)+'\n');log.flush();print(json.dumps(result),flush=True)
            if detector is None and result['stage']==2:break


if __name__=='__main__':main()
