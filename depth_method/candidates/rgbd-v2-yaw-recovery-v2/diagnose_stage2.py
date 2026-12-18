"""Post-run inspection of unmodified SE2 registration; GT is evaluator only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

CANDIDATE=Path(__file__).resolve().parent
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.three_stage import NativeMotionOdometry,fit_depth_se2_clouds


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    a=p.parse_args();folder=a.folder.resolve()
    config=json.loads((folder/'derived_config.json').read_text());adapter=NativeAdapter(config);odo=NativeMotionOdometry(config,adapter)
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    first=next(i for i,r in enumerate(rows) if r['stage']==2 and not r['tracking']['tracked'])
    def samples(i):
        t=rows[i]['observation_time_s'];native=NativeFrame(np.array(Image.open(folder/'rgb'/f'{i:06d}.png')),
            np.load(folder/'depth_f32'/f'{i:06d}.npy'),t,t,t,i)
        return odo.surface_samples(adapter.aligned_depth_grid(native).depth_m)
    measured=[]
    for i in range(max(1,first-3),min(len(rows),first+6)):
        previous=max(j for j in range(i) if rows[j]['tracking']['tracked'])
        source,_=samples(previous);current,normals=samples(i);trace={}
        def capture(frame,event,arg):
            if frame.f_code is fit_depth_se2_clouds.__code__ and event=='return':
                values=frame.f_locals;good=values.get('good');h=values.get('h')
                if good is not None:trace.update(matches=int(good.sum()),fraction=float(good.mean()))
                if h is not None:trace['normalized_information_eigenvalues']=np.linalg.eigvalsh(h/max(int(good.sum()),1)).tolist()
                if 'translation' in values:trace['last_translation_m']=values['translation'].tolist()
            return capture
        sys.settrace(capture)
        try:fit=fit_depth_se2_clouds(source,current,normals)
        finally:sys.settrace(None)
        measured.append(dict(sequence=i,reference_sequence=previous,time_s=rows[i]['observation_time_s'],
            reference_time_s=rows[previous]['observation_time_s'],source_samples=len(source),target_samples=len(current),
            solver_fit=fit is not None,fit_translation_length_m=float(np.linalg.norm(fit[1])) if fit else None,
            recorded_tracking=rows[i]['tracking'],recorded_command=rows[i]['command_vw'],trace=trace))
    states=np.load(folder/'states_eval_only.npy')
    for row in measured:
        past=states[np.argmin(abs(states[:,0]-row['reference_time_s']))]
        now=states[np.argmin(abs(states[:,0]-row['time_s']))]
        row['true_translation_length_m_evaluation_only']=float(np.linalg.norm(now[1:3]-past[1:3]))
        d=now[4]-past[4];row['true_yaw_delta_rad_evaluation_only']=float(np.arctan2(np.sin(d),np.cos(d)))
    output=dict(scope='post_run_unchanged_SE2_solver_diagnostic',policy_input=False,new_navigation_runs=0,
        source_is_current_candidate=True,full_SE2_solver_unmodified_from_v18=True,
        GT_opened_after_all_registration_decisions=True,first_loss_s=rows[first]['observation_time_s'],pairs=measured)
    (folder/'stage2_registration_diagnostic_eval_only.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))


if __name__=='__main__':main()
