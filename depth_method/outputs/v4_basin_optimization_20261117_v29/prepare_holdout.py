"""Declare unseen viewpoint grid before inference; retain old failed views."""
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent;PRE=OUT.with_name('v4_basin_local_20261117_v28')
text=(PRE/'render_observation.py').read_text()
text=text.replace('from replay_local import OUT,ROOT,CASE,PARENT,LoggedGraph,read,write,NativeFrame,WorkareaViewTrack,poll_entry,sha',
    "sys.path.insert(0,str(Path(__file__).resolve().parent.with_name('v4_basin_local_20261117_v28')))\nfrom replay_local import ROOT,CASE,PARENT,LoggedGraph,read,write,NativeFrame,WorkareaViewTrack,poll_entry,sha\nOUT=Path(__file__).resolve().parent")
text=text.replace("OUT/'inference'/f'{seq:06d}.npz'","OUT/'prompt_inference'/f'old_{seq:06d}_1.npz'")
start=text.index("    desired=[('selected',point)]")
end=text.index("    for label,q in desired:",start)
text=text[:start]+'''    # Fixed geometric grid, selected solely by the original causal map.
    oldviews=read(OUT.with_name('v4_basin_local_20261117_v28')/'static_view_plan.json')['views']
    oldpoints=[np.asarray(v['point']) for v in oldviews]
    angle=math.atan2(pose[1]-center[1],pose[0]-center[0]);desired=[]
    for radius in (1.5,1.2,1.8,1.0):
        for offset in (0.,-.15,.15,-.3,.3,-.45,.45,-.6,.6):
            q=center[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
            if min(np.linalg.norm(q-old) for old in oldpoints)<.05:continue
            if routes.clear(q) and routes.plan(pose,q) is not None:
                desired.append((f'r{radius:.1f}_a{offset:+.2f}',q))
    desired=desired[:12]
    assert len(desired)>=3,'Insufficient unseen feasible viewpoints; do not fabricate success'
''' + text[end:]
text=text.replace("target_prompts={'sink':['sink basin']}","target_prompts={'sink':['black container']}")
text=text.replace("prompt='sink basin'","prompt='black container'")
text=text.replace("'static_rtx'","'holdout_rtx'")
text=text.replace("'static_renderer.log'","'holdout_renderer.log'")
text=text.replace("'static_view_plan.json'","'holdout_view_plan.json'")
# The prior two development view definitions still refer to their original name.
text=text.replace("OUT.with_name('v4_basin_local_20261117_v28')/'holdout_view_plan.json'",
    "OUT.with_name('v4_basin_local_20261117_v28')/'static_view_plan.json'")
(OUT/'render_holdout.py').write_text(text)
(OUT/'holdout_protocol.json').write_text(json.dumps(dict(prompt='black container',threshold=.45,
    grid_radii_m=[1.5,1.2,1.8,1.0],grid_angles_rad=[0,-.15,.15,-.3,.3,-.45,.45,-.6,.6],
    maximum_views=12,minimum_views=3,minimum_distance_from_development_view_m=.05,
    select_before_inference_by_causal_map_only=True,
    pass_criterion='Every selected feasible new viewpoint has a visually correct basin detection and >=20 registered valid depth points',
    navigation_success_not_claimed=True),indent=2)+'\n')
print(OUT/'render_holdout.py')
