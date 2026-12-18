"""Repeatable geometry preflight and benchmarks, explicitly separate from navigation."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import hashlib
import json
import math
import importlib.util
import os
import platform
import shutil
import numpy as np
from .body_model import BodyModel
from .contracts import Version
from .layered_map import LayeredMap,Snapshot
from .swept_checker import SweptChecker
from .planner import Planner


ROOT=Path(__file__).resolve().parents[2]


def protected_assets():
    before=json.loads((ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    release=json.loads((ROOT/'depth_method/assets/validation/rgbd_v1_source_manifest.json').read_text())
    depth=release['source_sha256']
    groups={'radar':{str(Path('our_method')/k):v for k,v in before['frozen_runtime_source_sha256'].items()},
            'history':before['protected_sha256'],
            'released_depth':{str(Path('depth_method')/release.get('relocated',{}).get(k,k)):v for k,v in depth.items()}}
    errors=[p for files in groups.values() for p,h in files.items()
            if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    return dict(passed=not errors,counts={k:len(v) for k,v in groups.items()},errors=errors)


def geometry_preflight(config):
    body=BodyModel.from_config(config);m=config['mapping'];settings=config['development']['stage2_navigation']
    count=len(np.arange(m['z_min_m']+m['z_resolution_m']/2,m['z_max_m']-1e-8,m['z_resolution_m']))
    audit=body.audit_height(m['z_min_m'],m['z_min_m']+count*m['z_resolution_m'])
    prior=settings['start_prior_z_bounds_m']
    geometry=settings.get('depth_v2',{}).get('nominal_base_geometry')
    bottom=min(body.z_bounds(b)[0] for b in body.boxes)
    floor_conflict=bool(geometry is not None and bottom<0.)
    action=('resolve_nominal_floor_intersection_without_silently_changing_margin_or_evidence'
            if floor_conflict else 'supply_measured_missing_volume_or_separately_register_new_condition'
            if not audit['full_padded_volume_covered'] else 'verify_measured_evidence_and_brakes')
    return dict(scope='depth_v2_geometry_preflight',passed=audit['full_padded_volume_covered'] and not floor_conflict,
                full_body=audit,start_prior_z_m=prior,
                nominal_base_geometry=geometry,nominal_floor_reference_z_m=0.,
                minimum_padded_body_z_m=bottom,nominal_floor_intersects_padded_body=floor_conflict,
                vertical_body_padding_m=body.vertical_padding,horizontal_body_margin_m=body.margin,
                height_slice_contract=settings.get('depth_v2',{}).get('height_slices'),
                ground_contact_exemption_implemented=False,
                baseline_prior_radius_m=config['development']['three_stage']['cleared_start_radius_m'],
                required_action=action,
                missing_volume_filled=False,native_navigation_accepted=False)


def stats(values):
    values=np.asarray(values,float)
    return dict(count=len(values),p50_ms=float(np.percentile(values,50)*1000),
                p95_ms=float(np.percentile(values,95)*1000),p99_ms=float(np.percentile(values,99)*1000),
                maximum_ms=float(values.max()*1000),sum_s=float(values.sum()))


def freeze_sources(output):
    import sys
    sys.path.insert(0,str(ROOT/'depth_method/scripts'))
    from run_nav3d_development import runtime_paths
    hashes={}
    for path in runtime_paths():
        name=path.relative_to(ROOT);target=output/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        hashes[str(name)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                     cpu_count=os.cpu_count(),threads={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']})
    (output/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    return hashes


def geometric_benchmark(config,repeats=5,query_count=160):
    """Synthetic same-query fixture, not a measured-world free-space claim."""
    from copy import deepcopy
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_body import LayeredBodyChecker,clip_rectangle
    frozen_root=ROOT/'depth_method/assets/validation/r49_reference_source'
    body_path=frozen_root/'depth_method/femto_dev/stage2_body.py'
    dependencies=['depth_method/femto_dev/three_stage.py','depth_method/femto_dev/stage2_required_volume.py',
                  'depth_method/rgbdnav/planning.py']
    for name in dependencies:
        if (ROOT/name).read_bytes()!=(frozen_root/name).read_bytes():
            raise ValueError('Frozen control dependency differs: '+name)
    spec=importlib.util.spec_from_file_location('femto_dev._depth_v2_frozen_r49_body',body_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    LayeredBodyChecker=module.LayeredBodyChecker
    c=deepcopy(config);c['mapping']['extent_m']=4.;c['mapping']['z_min_m']=0.
    grid=PersistentEvidenceMap(c);grid.time=0.;grid.free_at[:]=0.;grid.seen[:]=2
    grid.current_pose=np.array([-1.8,-1.8,0.]);grid.revision+=1
    for point in [[.2,0,.15],[.7,.6,.7],[-.6,.4,.5],[.25,-.6,.9]]:
        ij=grid.cells(point[:2]);k=int(np.argmin(abs(grid.z-point[2])));grid.occupied[*ij,k]=True
    body=BodyModel.from_config(c);rng=np.random.default_rng(20261101)
    poses=rng.uniform([-.9,-.9,-math.pi],[.9,.9,math.pi],(query_count,3))
    # Independent clipping oracle, rather than comparing two SAT implementations.
    hits=np.column_stack(np.nonzero(grid.occupied));xy=grid.xy(hits[:,:2]);zs=grid.z[hits[:,2]]
    expected=[]
    for q in poses:
        co,si=np.cos(q[2]),np.sin(q[2]);rot=np.array([[co,-si],[si,co]])
        collision=False
        for b in body.boxes:
            lo,hi=body.z_bounds(b);half=np.asarray(b.size[:2])/2+body.margin
            for p,z in zip(xy,zs):
                if z+grid.z_resolution/2<lo or z-grid.z_resolution/2>hi:continue
                square=p+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*grid.resolution/2
                polygon=clip_rectangle((square-q[:2])@rot,np.asarray(b.center[:2])-half,np.asarray(b.center[:2])+half)
                if len(polygon)>=3:
                    area=abs(np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)))/2
                    collision|=area>1e-14
        expected.append(not collision)
    old_times=[];new_times=[];build=[];differences=[];unsafe=[]
    for repeat in range(repeats):
        legacy=LayeredBodyChecker(grid)
        began=perf_counter();layers=LayeredMap(body)
        snapshot=Snapshot.create(grid.occupied,grid.free_voxels(),(*grid.origin,grid.p['z_min_m']),
            (grid.resolution,grid.resolution,grid.z_resolution),0,100,
            Version(grid.geometry_epoch,grid.revision,'synthetic_fixture',body.signature))
        layers.update(snapshot);build.append(perf_counter()-began)
        for i,q in enumerate(poses):
            began=perf_counter();old=legacy.assess(q)['valid'];old_times.append(perf_counter()-began)
            began=perf_counter();new=layers.check_body(q).valid;new_times.append(perf_counter()-began)
            if new and not expected[i]:unsafe.append(dict(repeat=repeat,query=i,pose=q.tolist()))
            if new!=old:differences.append(dict(repeat=repeat,query=i,legacy=old,v2=new,oracle=expected[i]))
    checker=SweptChecker(layers,c['execution'])
    # A separate free fixture measures long-route construction, with timing
    # reported independently of the pose-query equivalence experiment.
    free_snapshot=replace(snapshot,occupied=np.zeros_like(snapshot.occupied),free=np.ones_like(snapshot.free),
                          free_until=np.full_like(snapshot.free_until,snapshot.valid_until_s))
    layers.update(free_snapshot)
    route=Planner(checker).plan([-.6,-.6,0.],[.6,-.6,0.])
    old_stats,new_stats=stats(old_times),stats(new_times)
    return dict(scope='synthetic_same_geometry_query_benchmark_not_navigation_or_causal_sensor_evidence',
        repeats=repeats,queries_per_repeat=query_count,legacy=old_stats,layered=new_stats,
        layered_index_build=stats(build),layered_total_including_build_s=sum(new_times)+sum(build),
        p95_reduction_fraction=1-new_stats['p95_ms']/old_stats['p95_ms'],
        baseline_body_source=str(body_path),baseline_body_sha256=hashlib.sha256(body_path.read_bytes()).hexdigest(),
        baseline_dependencies_match_frozen=dependencies,
        collision_false_accepts=unsafe,conservative_or_refined_differences=differences,
        all_v2_accepts_match_independent_clipping=not unsafe,
        route_fixture=route,raw_fixture_is_measured_free_space=False,
        hardware_realtime_accepted=False,native_runs=0)
