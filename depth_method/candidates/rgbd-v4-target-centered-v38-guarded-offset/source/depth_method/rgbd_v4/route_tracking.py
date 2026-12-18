"""Follow the finite route before converging on its finite endpoint."""
import math
import numpy as np
from rgbdnav.planning import wrap
from rgbd_v3.transit_following import ClearanceConnector
from rgbd_v3.transit_clearance import margin


def transit_command(pose,path,speed=.15,endpoint_tolerance=.04,lookahead=.30):
    path=np.asarray(path,float);pose=np.asarray(pose,float)
    if len(path)<2:return np.zeros(2),True
    remaining=float(np.linalg.norm(path[-1]-pose[:2]))
    if remaining<=endpoint_tolerance:return np.zeros(2),True
    best=None
    for i,(a,b) in enumerate(zip(path[:-1],path[1:])):
        delta=b-a;u=np.clip((pose[:2]-a)@delta/max(delta@delta,1e-12),0.,1.)
        projection=a+u*delta
        candidate=(float(np.linalg.norm(pose[:2]-projection)),i,projection)
        if best is None or candidate[0]<best[0]:best=candidate
    deviation,index,projection=best
    if deviation>.06:return np.zeros(2),False
    endpoint=path[index+1]
    if index==len(path)-2 and (pose[:2]-endpoint)@(endpoint-path[index])>0:return np.zeros(2),False
    direction=endpoint-path[index];direction/=max(np.linalg.norm(direction),1e-9)
    if np.linalg.norm(endpoint-pose[:2])<.04 and index+2<len(path):
        direction=path[index+2]-endpoint;direction/=max(np.linalg.norm(direction),1e-9)
    target=projection+direction*lookahead
    # A small endpoint tolerance must not turn a metre-long segment into
    # endpoint pursuit. Use the existing lookahead to bound the final switch.
    if index==len(path)-2 and np.linalg.norm(endpoint-projection)<=lookahead:target=endpoint
    error=wrap(math.atan2(target[1]-pose[1],target[0]-pose[0])-pose[2])
    v=min(speed,max(.012,.7*remaining))*max(0.,math.cos(error))
    if abs(error)>.20:v=0.
    return np.array([v,float(np.clip(1.5*error,-.4,.4))]),False


class RouteTracking:
    def __init__(self,path,routes,settings):
        self.path=path;self.connector=None;self.connector_complete=False
        if len(path)>2 and not routes.buffered.clear(path[0]):
            self.connector=ClearanceConnector(path[1],settings)
        self.last=dict(connector_required=self.connector is not None,connector_complete=False)

    def command(self,pose,speed,routes,stopped,**kwargs):
        if self.connector is not None and not self.connector_complete:
            command,done=self.connector.command(pose,stopped,margin(routes.base,pose),routes.reserve)
            self.connector_complete=done
            self.last.update(connector_complete=done,connector_phase=self.connector.phase)
            return command,False
        path=self.path[1:] if self.connector is not None else self.path
        return transit_command(pose,path,speed,**kwargs)
