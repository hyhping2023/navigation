"""The independent actuator service must start without the perception stack."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from femto_dev import stage2_receiver


def test_fresh_control_service_does_not_import_vision_mapping_or_registration():
    root=Path(stage2_receiver.__file__).resolve().parents[2]
    code="""
import json, sys
import rgbd_v2.control_process
print(json.dumps(sorted(name for name in sys.modules if
    name == 'cv2' or name.startswith('scipy') or name == 'femto_dev.stage2_nav3d' or
    name == 'femto_dev.stage2_slam' or name == 'rgbdnav.policy')))
"""
    environment=dict(os.environ,PYTHONPATH=os.pathsep.join([str(root/'depth_method'),str(root/'our_method')]),
        PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-c',code],env=environment,text=True,
        capture_output=True,timeout=15.,check=True)
    assert json.loads(result.stdout)==[]


def test_depth_side_lease_conforms_to_unchanged_shared_lease_for_adversarial_packets():
    from rgbdnav.control_lease import CommandLease
    from rgbnav.motion_lease import CommandLease as OriginalLease
    old=OriginalLease('session',.2);new=CommandLease('session',.2)
    rng=np.random.default_rng(20261109)
    for i in range(400):
        stamp=i*.02
        packet=dict(epoch='session',observation_time_s=stamp,valid_for_s=.2,command_vw=[.15,0.])
        kind=i%8
        if kind==1:packet['epoch']='other'
        elif kind==2:packet['observation_time_s']=stamp-.3
        elif kind==3:packet['observation_time_s']=stamp+.1
        elif kind==4:packet['valid_for_s']=.21
        elif kind==5:packet['command_vw']=[float('nan'),0.]
        elif kind==6:packet['command_vw']=[float(rng.uniform(-.15,.15)),float(rng.uniform(-.4,.4))]
        elif kind==7:packet.pop('observation_time_s')
        assert old.offer(packet,stamp)==new.offer(packet,stamp)
        np.testing.assert_array_equal(old.command(stamp+.001),new.command(stamp+.001))
        assert (old.last_source,old.expires)==(new.last_source,new.expires)
    np.testing.assert_array_equal(old.command(9.),new.command(9.))
