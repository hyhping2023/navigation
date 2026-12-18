"""Complete, source-anchored entry paths and feedback-controlled reverse exits."""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
from rgbdnav.planning import wrap
from femto_dev.stage2_slam import compose, inverse


def express(poses, source_pose, corrected_pose):
    delta = compose(corrected_pose, inverse(source_pose))
    c, s = math.cos(delta[2]), math.sin(delta[2])
    result = np.asarray(poses, float).copy()
    result[:,:2] = result[:,:2] @ np.array([[c,s],[-s,c]]) + delta[:2]
    result[:,2] = [wrap(a+delta[2]) for a in result[:,2]]
    return result


def entry_curve(start, goal):
    """Forward cubic with endpoint tangents; reject loops/cusps and tight bends."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    distance = np.linalg.norm(goal[:2]-start[:2])
    if distance < .02:
        return None
    heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
    if (goal[:2]-start[:2]) @ heading <= .01:
        return None
    length = distance/3
    a = start[:2]; b = a + length*np.array([math.cos(start[2]),math.sin(start[2])])
    d = goal[:2]; c = d-length*heading
    t = np.linspace(0.,1.,max(21,int(math.ceil(distance/.003))+1))[:,None]
    xy = (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d
    tangent = 3*(1-t)**2*(b-a)+6*(1-t)*t*(c-b)+3*t*t*(d-c)
    norms = np.linalg.norm(tangent,axis=1)
    if (norms < 1e-5).any() or ((tangent@heading) <= 0.).any():
        return None
    yaw = np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    steps = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if (abs(np.diff(yaw))/np.maximum(steps,1e-8) > 5.).any():
        return None
    return np.column_stack((xy,[wrap(a) for a in yaw]))


def validation_samples(poses, translation_step=.003, yaw_step=.005):
    """Preserve every path node while bounding each SE2 validation interval."""
    samples=[np.asarray(poses[0],float).copy()]
    for start,end in zip(poses,poses[1:]):
        delta=np.asarray(end,float)-np.asarray(start,float)
        delta[2]=wrap(delta[2])
        count=max(1,math.ceil(np.linalg.norm(delta[:2])/translation_step),
                  math.ceil(abs(delta[2])/yaw_step))
        for index in range(1,count):
            sample=np.asarray(start)+delta*(index/count)
            sample[2]=wrap(sample[2]);samples.append(sample)
        samples.append(np.asarray(end,float).copy())
    return np.asarray(samples)


def path_clear(checker, poses, tracking_margin=.015):
    """Certify an interpolated SE2 path with a covering margin between samples."""
    poses = np.asarray(poses,float)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        return False
    # An actual-pose connector can have a larger angle than the committed
    # samples. Subdivide that same SE2 segment before computing its continuous
    # covering envelope, so its coarse spacing does not inflate every endpoint.
    # This changes validation samples only, never the committed/followed path.
    poses=validation_samples(poses)
    translation = np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
    angle = np.abs([wrap(v) for v in np.diff(poses[:,2])])
    extra = tracking_margin + float(np.max(translation/2+checker.body.radius*angle/2,initial=0.))
    active = checker._with_extra(extra)
    # Every pose is required for acceptance, but one invalid pose suffices for
    # rejection. Native lease/braking batch checks remain unchanged.
    if hasattr(active, 'assess'):
        if not active.assess(poses[-1])['valid']:
            return False
        return all(active.assess(q)['valid'] for q in poses[:-1])
    return bool(active.batch_poses(poses).all())


def arrival_curve_screen(staging,goal,position_tolerance,yaw_tolerance=.02):
    """Reject proposals fragile to representative arrival errors.

    This is a kinematic screening heuristic, not a continuous uncertainty or
    collision proof. Actual stopped pose and fresh depth must still certify
    the complete entry immediately before committing it.
    """
    for angle in np.linspace(0.,2*math.pi,8,endpoint=False):
        for yaw in (-yaw_tolerance,0.,yaw_tolerance):
            perturbed=np.asarray(staging,float).copy()
            perturbed[:2]+=position_tolerance*np.array([math.cos(angle),math.sin(angle)])
            perturbed[2]=wrap(perturbed[2]+yaw)
            if entry_curve(perturbed,goal) is None:return False
    return True


@dataclass
class DockPlan:
    anchor_id: int
    source_pose: np.ndarray
    staging: np.ndarray
    poses: np.ndarray
    target_sequence: int
    target_time_s: float
    identifier: str

    @classmethod
    def make(cls, anchor_id, source_pose, staging, poses, sequence, stamp):
        poses = np.array(poses,float,copy=True)
        digest = hashlib.sha256(poses.tobytes()+str((anchor_id,sequence,stamp)).encode()).hexdigest()
        return cls(anchor_id,np.array(source_pose,float,copy=True),np.array(staging,float,copy=True),
                   poses,int(sequence),float(stamp),digest)

    def current(self, slam):
        corrected = slam.source_pose(self.anchor_id,self.source_pose)
        return express(self.poses,self.source_pose,corrected), express(self.staging[None,:],self.source_pose,corrected)[0]


class PathFollower:
    def __init__(self, poses, reverse=False, lookahead=.06, max_deviation=.025):
        self.poses = np.asarray(poses,float).copy()
        self.reverse = bool(reverse)
        self.lookahead = lookahead
        self.max_deviation = max_deviation
        self.progress = 0
        self.last = {}

    def update_path(self, poses):
        poses = np.asarray(poses,float)
        if poses.shape != self.poses.shape:
            raise ValueError('Reanchoring cannot change committed trajectory topology')
        self.poses = poses.copy()

    def command(self, pose, speed, angular_limit=.2, endpoint_tolerance=.012, yaw_tolerance=.025):
        pose = np.asarray(pose,float)
        distances = np.linalg.norm(self.poses[:,:2]-pose[:2],axis=1)
        # Progress never jumps to a distant crossing of a curved route.
        hi = min(len(self.poses),self.progress+100)
        index = self.progress+int(np.argmin(distances[self.progress:hi]))
        self.progress = index
        if distances[index] > self.max_deviation:
            self.last = dict(reason='trajectory_deviation',distance_m=float(distances[index]))
            return np.zeros(2),False
        end_error = float(distances[-1]); yaw_error = wrap(self.poses[-1,2]-pose[2])
        if end_error <= endpoint_tolerance:
            self.last = dict(reason='endpoint',distance_m=end_error,yaw_error_rad=yaw_error)
            if abs(yaw_error) <= yaw_tolerance:
                return np.zeros(2),True
            return np.array([0.,np.clip(1.5*yaw_error,-angular_limit,angular_limit)]),False
        target = index
        accumulated = 0.
        while target < len(self.poses)-1 and accumulated < self.lookahead:
            accumulated += np.linalg.norm(self.poses[target+1,:2]-self.poses[target,:2]); target += 1
        delta = self.poses[target,:2]-pose[:2]
        heading = math.atan2(delta[1],delta[0]) + (math.pi if self.reverse else 0.)
        error = wrap(heading-pose[2])
        # No unrestricted rotation near the dock: every command is subsequently
        # certified by the current rectangular swept checker and native lease.
        w = float(np.clip(1.6*error,-angular_limit,angular_limit))
        v = min(speed,max(.006,end_error*.6)) * max(0.,math.cos(error))
        if abs(error) > .35: v = 0.
        if self.reverse: v = -v
        self.last = dict(reason='tracking',index=index,heading_error_rad=error,remaining_m=end_error)
        return np.array([v,w]),False


def transit_command(pose, path, speed=.15, endpoint_tolerance=.04, lookahead=.30):
    """Polyline following without an obligatory stop at every grid waypoint."""
    path = np.asarray(path,float)
    if len(path) < 2:
        return np.zeros(2),True
    pose = np.asarray(pose,float)
    # Stage-two observation/staging poses are not the final precision dock.
    # Recheck the actual circle at handover; the entry is built from that pose.
    if np.linalg.norm(path[-1]-pose[:2]) <= endpoint_tolerance:
        return np.zeros(2),True
    best = None
    for i,(a,b) in enumerate(zip(path[:-1],path[1:])):
        delta = b-a
        u = np.clip((pose[:2]-a)@delta/max(delta@delta,1e-12),0.,1.)
        projection = a+u*delta
        candidate = (float(np.linalg.norm(pose[:2]-projection)),i,projection)
        if best is None or candidate[0] < best[0]: best=candidate
    deviation,index,projection = best
    if deviation > .06:
        return np.zeros(2),False
    endpoint = path[index+1]
    if index==len(path)-2 and (pose[:2]-endpoint)@(endpoint-path[index])>0:
        # A virtual lookahead must never authorize driving beyond the finite
        # route. The policy brakes and replans from the actual measured pose.
        return np.zeros(2),False
    # Fixed segment direction avoids sharp endpoint steering. Stopping before
    # a sharp corner is allowed; arbitrary new corners are not cut blindly.
    direction = endpoint-path[index]; direction /= max(np.linalg.norm(direction),1e-9)
    if np.linalg.norm(endpoint-pose[:2]) < .04 and index+2 < len(path):
        direction = path[index+2]-endpoint; direction /= max(np.linalg.norm(direction),1e-9)
    target = projection + direction*lookahead
    if endpoint_tolerance < .04 and index==len(path)-2:
        # A short staging correction must converge on the finite endpoint,
        # rather than retain the lateral error of a virtual direction target.
        target = path[-1]
    error = wrap(math.atan2(target[1]-pose[1],target[0]-pose[0])-pose[2])
    remaining = float(np.linalg.norm(path[-1]-pose[:2]))
    v = min(speed,max(.012,.7*remaining))*max(0.,math.cos(error))
    if abs(error) > .20: v=0.
    return np.array([v,float(np.clip(1.5*error,-.4,.4))]),False
