"""Expiry is driven by control ticks while a producer is idle or late."""
from types import SimpleNamespace
import numpy as np
from adapters.async_control import AsyncControlBridge


def test_producer_cannot_deliver_or_extend_the_actuator_lease():
    now=[10.];delivered=[];cancelled=[]
    receiver=SimpleNamespace(config={'execution':{'command_lease_s':.2},
        'development':{'startup':{'angular_speed_rad_s':.6}}},
        lease=SimpleNamespace(cancel=lambda:cancelled.append(now[0])),
        offer=lambda packet,stamp:delivered.append((packet,stamp)) or True,
        tick=lambda stamp,*feedback:np.array([stamp,0.]))
    bridge=AsyncControlBridge(receiver,'task',clock=lambda:now[0]);bridge.update_world_version(1,4)
    packet=dict(epoch='task',clock_id='local_monotonic',observation_sequence=1,geometry_epoch=1,map_revision=4,
        observation_wall_monotonic_s=9.95,decision_wall_monotonic_s=9.99,valid_for_s=.2,
        command_vw=[.06,0.],all_early_brakes_certified=True)
    assert bridge.submit(packet) and not delivered
    bridge.tick(0.,0.)
    assert len(delivered)==1 and delivered[0][0]['observation_time_s']==9.95
    now[0]=10.16;bridge.tick(.06,0.)
    assert cancelled and len(delivered)==1
    assert not bridge.submit(dict(packet,observation_sequence=2))
