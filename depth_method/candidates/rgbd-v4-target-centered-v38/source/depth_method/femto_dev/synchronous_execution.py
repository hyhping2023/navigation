"""The simulation owner also owns the only wheel-command control loop."""
import os
import sys

MODE='single_control_loop'
REMOVED_MODULES=('rgbd_v2.control_process','rgbd_v2.native_loop','rgbd_v2.runtime')


def validate(config):
    settings=config['development']['stage2_navigation']
    expected=dict(mode=MODE,independent_control_process=False,
        inference_pauses_physics=True,hardware_connected=False)
    if settings.get('synchronous_execution')!=expected:
        raise ValueError('Explicit synchronous single-control-loop configuration required')
    if settings['depth_v2'].get('system',{}).get('enabled',False) is not False:
        raise ValueError('Independent system execution is removed from this candidate')
    if config['execution']['control_hz']!=30 or config['execution']['command_lease_s']<=0:
        raise ValueError('Original synchronous control clock and leases required')
    imported=sorted(set(REMOVED_MODULES).intersection(sys.modules))
    if imported:
        raise RuntimeError('Removed independent-control module loaded: '+repr(imported))
    return dict(mode=MODE,control_loop_pid=os.getpid(),independent_control_process=False,
        inference_pauses_physics=True,clock='synchronous_simulation',
        hardware_connected=False,real_time_accepted=False,
        removed_control_modules_loaded=imported)
