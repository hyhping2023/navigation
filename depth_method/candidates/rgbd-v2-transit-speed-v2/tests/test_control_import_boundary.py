"""The independent actuator service must start without the perception stack."""
import json
import os
from pathlib import Path
import subprocess
import sys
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
