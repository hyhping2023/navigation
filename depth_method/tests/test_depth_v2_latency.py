"""Exact observed geometry and unchanged deadline/ramp regression checks."""
import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbd_v2.depth_projection import project as compiled,prepare
from rgbd_v2.ray_cuboid import project as original
from rgbd_v2.full_height_map import FullHeightMap
from rgbd_v2.system import SystemControl,clock_domain
from rgbd_v2.control_process import ControlProcessClient,expire_delayed_publication
from rgbd_v2.timing_window import IntervalWindow
from test_depth_v2_ray_cuboid import config
from test_depth_v2_full_height import floor_and_wall,frame
from test_depth_v2_system import packet,PROFILE
from femto_dev.stage2_nav3d import load_nav3d


def compare(depth,camera,matrix,band=(.04,1.035),origin=(-2.,-2.),resolution=.1,size=48):
    assert prepare()['backend']=='compiled_all_pixel_projection'
    args=(depth,camera,matrix,band,4.,np.asarray(origin),resolution,size)
    a=original(*args);b=compiled(*args)
    hits=np.zeros(size*size,bool);hits[a[1]]=True
    z=np.full(size*size,np.nan,np.float32);z[a[1]]=a[2]
    assert np.array_equal(a[0],b.free_ids)
    assert np.array_equal(np.flatnonzero(hits),b.hit_ids)
    assert np.array_equal(z[b.hit_ids],b.hit_z,equal_nan=True)
    assert b.endpoint_pixels==len(a[1])
    return b


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('seed',range(5))
def test_compiled_projection_all_pixels_and_rotated_camera(dtype,seed):
    rng=np.random.default_rng(seed);depth=rng.uniform(.05,5.,(24,32)).astype(dtype)
    depth[0,:5]=[np.nan,np.inf,-np.inf,0.,10.]
    camera=dict(K=[[20.,0.,15.],[0.,21.,11.],[0.,0.,1.]],pixel_center_offset=.5,depth_min_m=.9,depth_max_m=4.)
    depth[1,0]=dtype(.9)
    angle=rng.uniform(-3,3);c,s=np.cos(angle),np.sin(angle)
    matrix=np.array([[0.,-s,c,.2],[0.,c,s,-.15],[-1.,0.,0.,.8],[0.,0.,0.,1.]])
    compare(depth,camera,matrix)


@pytest.mark.parametrize('height',[0.,.04,np.nextafter(.04,-np.inf),np.nextafter(.04,np.inf),1.035,np.nextafter(1.035,-np.inf),np.nextafter(1.035,np.inf),1.8])
@pytest.mark.parametrize('x',[0.,.3,2.,2.8])
def test_compiled_projection_closed_height_and_half_open_xy_boundaries(height,x):
    matrix=np.eye(4);matrix[:3,3]=[0.,0.,.8];matrix[:3,2]=[x,0.,height-.8]
    camera=dict(K=np.eye(3),pixel_center_offset=0.,depth_min_m=.1,depth_max_m=4.)
    compare(np.ones((1,1)),camera,matrix)


def test_compiled_projection_endpoint_duplicates_keep_original_last_height_and_pixel_count():
    camera=dict(K=[[1000.,0.,4.],[0.,1000.,4.],[0.,0.,1.]],pixel_center_offset=.5,depth_min_m=.1,depth_max_m=4.)
    matrix=np.eye(4);matrix[:3,3]=[.04,.04,0.]
    result=compare(np.linspace(.4,.8,64,dtype=np.float32).reshape(8,8),camera,matrix)
    assert len(result.hit_ids)<result.endpoint_pixels


def test_opt_in_map_and_corrected_history_equal_original_and_preserve_source_ages():
    c=config();fast=deepcopy(c);fast['development']['stage2_navigation']['depth_v2']['full_height_map']['compiled_depth_projection']=True
    slam=SimpleNamespace(correction_revision=0,anchor_id=0,delta=np.zeros(3))
    slam.source_pose=lambda anchor,pose:np.asarray(pose)+slam.delta
    a=FullHeightMap(c,slam);b=FullHeightMap(fast,slam)
    for q in range(4):
        if q==2:slam.correction_revision+=1;slam.delta=np.array([.1,-.05,0.])
        f=frame(floor_and_wall(c),float(q+1),q);pose=np.array([.03*q,0.,0.])+slam.delta
        old=a.integrate(f,pose);new=b.integrate(f,pose)
        for name in ['free_at','height_free_at','occupied','hit_at','hit_z']:
            assert np.array_equal(getattr(a,name),getattr(b,name),equal_nan=True),name
        assert a.geometry_epoch==b.geometry_epoch and a.pose_budget==b.pose_budget
        assert old['retained_in_band_endpoint_pixels']==new['retained_in_band_endpoint_pixels']
        assert [(s.time_s,s.sequence) for s in a.sources]==[(s.time_s,s.sequence) for s in b.sources]


@pytest.mark.parametrize('limit',[1,7,100])
def test_online_control_interval_percentile_equals_original_numpy_sliding_window(limit):
    window=IntervalWindow(limit);values=np.random.default_rng(4).choice([.033,.034,.12,.7],1000)
    for i,value in enumerate(values):
        window.append(value)
        if i%37==0:
            for p in [0,50,99,100]:assert window.percentile(p)==pytest.approx(np.percentile(values[max(0,i-limit+1):i+1],p),abs=1e-14)


def test_control_diagnostics_do_not_allocate_numpy_percentile_per_tick(monkeypatch):
    clock=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:clock[0])
    control.tick(0.,0.);clock[0]+=.034;control.tick(0.,0.)
    monkeypatch.setattr(np,'percentile',lambda *a,**kw:pytest.fail('Hot-path NumPy percentile invoked'))
    assert control.diagnostics()['control_interval_p99_ms']==pytest.approx(34.)


def test_clock_domain_cache_is_immutable_to_packet_mutation():
    a=clock_domain();saved=dict(a);a['host']='foreign'
    assert clock_domain()==saved


def test_control_only_receiver_retains_exact_original_class_definitions():
    import ast
    from rgbd_v2 import control_receiver
    root=Path(__file__).resolve().parents[2]
    isolated=ast.parse(Path(control_receiver.__file__).read_text())
    for path,name in [('our_method/rgbnav/motion_lease.py','CommandLease'),
                      ('depth_method/rgbdnav/receiver.py','CameraReceiver'),
                      ('depth_method/femto_dev/navigation.py','FemtoReceiver'),
                      ('depth_method/femto_dev/stage2_nav3d.py','Nav3DReceiver')]:
        original_tree=ast.parse((root/path).read_text())
        a=next(n for n in original_tree.body if isinstance(n,ast.ClassDef) and n.name==name)
        b=next(n for n in isolated.body if isinstance(n,ast.ClassDef) and n.name==name)
        # Only the package-relative mailbox import changes in the new module.
        if name=='Nav3DReceiver':
            for n in ast.walk(a):
                if isinstance(n,ast.ImportFrom) and n.module=='stage2_execution':
                    n.module='femto_dev.stage2_execution';n.level=0
        assert ast.dump(a)==ast.dump(b),name


def test_control_only_import_does_not_load_navigation_or_vision():
    import json,os,subprocess,sys
    root=Path(__file__).resolve().parents[2]
    check="from rgbd_v2.control_process import serve_control;import sys,json;print(json.dumps(sorted(sys.modules)))"
    result=subprocess.run([sys.executable,'-c',check],env=dict(os.environ,
        PYTHONPATH=os.pathsep.join([str(root/'depth_method'),str(root/'our_method')]),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=15.)
    assert result.returncode==0,result.stderr
    modules=json.loads(result.stdout)
    assert not any(name=='cv2' or name.startswith('scipy') or
        name in ('femto_dev.stage2_nav3d','rgbdnav.policy') for name in modules)


@pytest.mark.parametrize('sample_time,source_time',[(10.04,10.03),(10.055,10.03)])
def test_driver_does_not_reapply_a_current_age_sample_issued_before_stop(monkeypatch,tmp_path,sample_time,source_time):
    import rgbd_v2.control_process as module
    client=ControlProcessClient.__new__(ControlProcessClient)
    client.ipc=tmp_path;client.config=load_nav3d(PROFILE);client.applied=np.zeros(2)
    client.feedback_sequence=0;client.ticks=[];client.stop_time=10.05
    monkeypatch.setattr(module.time,'perf_counter',lambda:10.06)
    monkeypatch.setattr(module,'atomic_json',lambda *a:None)
    client.read=lambda:dict(wall_monotonic_s=sample_time,applied_vw=[.02,0.],
        lease_capture_wall_s=source_time,driver_applied_precondition_vw=[0.,0.])
    assert np.array_equal(client.tick(0.,0.),[0.,0.])


def test_control_cadence_records_actual_receiver_time_after_delayed_bridge():
    clock=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:clock[0])
    tick=control.bridge.tick
    def delayed(speed,yaw):
        clock[0]+=.05
        return tick(speed,yaw)
    control.bridge.tick=delayed
    control.tick(0.,0.)
    assert control.ticks[-1]==control.receiver.last_tick==10.05


def test_opt_in_runtime_profile_keeps_the_retained_navigation_contract():
    root=Path(__file__).resolve().parents[1]/'config'
    import json
    old=json.loads((root/'femto_depth_v2_staged_recovery_v18.json').read_text())
    fast=json.loads((root/'femto_depth_v2_runtime_latency_v1.json').read_text())
    assert fast.pop('runtime_optimization_revision')=='rgbd-v2-runtime-latency-dev-v1'
    assert fast['depth_v2']['full_height_map'].pop('compiled_depth_projection') is True
    assert fast==old
    assert (root.parent/'rgbd_v2/depth_projection.c').exists()


def test_delayed_publication_invalidates_live_lease_and_cutoff_never_moves_backwards():
    clock=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:clock[0])
    assert control.offer(packet(10.))
    assert control.tick(0.,0.)[0]>0
    assert expire_delayed_publication(control,10.,10.01,-np.inf)==-np.inf
    cutoff=expire_delayed_publication(control,10.,10.13,-np.inf)
    assert cutoff==10.13 and control.bridge.mailbox.packet is None
    assert control.last_reason=='control_publication_deadline_missed'
    assert expire_delayed_publication(control,10.,10.13,11.)==11.


@pytest.mark.parametrize('foreign',[True,False])
def test_invalid_offer_rejected_without_publishing_or_waiting_for_worker(tmp_path,foreign):
    client=ControlProcessClient.__new__(ControlProcessClient)
    client.ipc=tmp_path;client.stop_time=20.;client.local_rejections=[];stopped=[]
    client.stop=lambda:stopped.append(True)
    value=dict(packet(19.),source_clock_domain={'host':'foreign'} if foreign else clock_domain())
    result=asyncio.run(client.offer_async(value))
    assert not result['accepted'] and stopped
    assert result['reason']==('foreign_source_clock_domain' if foreign else 'source_precedes_emergency_stop')
    assert not (tmp_path/'latest_packet.json').exists() and len(client.local_rejections)==1
