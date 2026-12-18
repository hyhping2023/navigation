"""Source clocks, producer stalls and current support remain execution gates."""
from dataclasses import replace
import time
import numpy as np
import pytest
from rgbd_v2.runtime import Admission,CertifiedCommand,IndependentController
from rgbd_v2.view_guard import supported_heading_rate


def packet(now=10.):
    return CertifiedCommand('task',1,now,(0,1),(.06,0.),2,True)


def test_source_capture_time_controls_expiry_and_duplicate_cannot_renew():
    now=[10.];a=Admission('task',lambda:now[0]);a.update_version((0,1))
    p=packet(9.9)
    assert a.offer(p) and a.command()==(.06,0.)
    assert not a.offer(p)
    now[0]=10.101
    assert a.command()==(0.,0.)
    assert not a.offer(replace(p,source_sequence=2))


def test_current_world_version_invalidates_packet():
    a=Admission('task',lambda:10.);a.update_version((0,1));assert a.offer(packet())
    a.update_version((1,2));assert a.command()==(0.,0.)
    assert not a.offer(replace(packet(),source_sequence=2))


@pytest.mark.parametrize('change',[
    dict(epoch='other'),dict(capture_monotonic_s=10.1),dict(command_vw=(.13,0.)),
    dict(command_vw=(-.01,0.)),dict(stage=3,command_vw=(.04,0.)),
    dict(all_brakes_certified=False),dict(lease_s=.21),dict(command_vw=(1,)),
    dict(stage=1,command_vw=(.01,0.)),dict(command_vw=(float('nan'),0.)),
    dict(clock_id='sim_time'),dict(source_sequence=float('nan')),
])
def test_invalid_current_packets_are_rejected(change):
    a=Admission('task',lambda:10.);a.update_version((0,1))
    assert not a.offer(replace(packet(),**change))


def test_heading_rate_chooses_fastest_supported_command_without_lowering_threshold():
    calls=[]
    def support(p,c,t):return .02 if abs(c[1])>.12 else 1.
    def body(p,c,t):calls.append(('body',abs(c[1])));return True
    def brakes(p,c):calls.append(('brakes',abs(c[1])));return True
    command,records=supported_heading_rate([0,0,0],-.25,.4,support,body,brakes)
    assert np.allclose(command,[0,-.12])
    assert calls==[('body',.12),('brakes',.12)]
    assert records[0]['support']==.02


def test_no_supported_heading_stops_and_does_not_try_unsafe_geometry():
    command,_=supported_heading_rate([0,0,0],.25,.4,lambda *a:.59,
        lambda *a:pytest.fail('unsupported command reached body gate'),lambda *a:True)
    assert command is None


def test_brake_rejection_prevents_an_otherwise_supported_turn():
    command,records=supported_heading_rate([0,0,0],.25,.4,lambda *a:1.,lambda *a:True,lambda *a:False)
    assert command is None and not any(r['all_brakes'] for r in records)


def test_independent_control_process_expires_when_producer_stalls():
    controller=IndependentController('task');controller.start()
    try:
        controller.update_version((0,1))
        # Wait for the independently spawned control process to be ready.
        deadline=time.monotonic()+5.
        while time.monotonic()<deadline:
            if controller.read(.1) is not None:break
        else:pytest.fail('control process did not start')
        controller.submit(packet(time.monotonic()))
        moving=[];stopped=[];ticks=[];deadline=time.monotonic()+.7
        while time.monotonic()<deadline:
            row=controller.read(.05)
            if row:
                ticks.append(row[0])
                (moving if any(row[1]) else stopped).append(row)
        assert moving and stopped and len(ticks)>=10
        assert stopped[-1][0]>moving[-1][0] and stopped[-1][1]==(0.,0.)
    finally:controller.close()


def test_undrained_output_queue_cannot_block_control_shutdown():
    controller=IndependentController('task',hz=100);controller.start()
    # More than four outputs fill the bounded queue; shutdown still works.
    time.sleep(.3)
    controller.close()


def test_packet_without_a_current_world_version_is_rejected():
    a=Admission('task',lambda:10.)
    assert not a.offer(replace(packet(),world_version=None))


def test_clock_moving_backwards_cancels_motion():
    now=[10.];a=Admission('task',lambda:now[0]);a.update_version((0,1));assert a.offer(packet())
    now[0]=9.
    assert a.command()==(0.,0.) and a.packet is None


def test_world_version_cannot_roll_back():
    a=Admission('task',lambda:10.);a.update_version((1,4))
    with pytest.raises(ValueError):a.update_version((1,3))

