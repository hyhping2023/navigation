"""Source-anchored image/text relevance, separate from occupancy and targets."""
import math
import numpy as np
from rgbdnav.contracts import base_from_optical
from rgbdnav.planning import wrap


class SemanticAtlas:
    def __init__(self, camera, maximum_views=240):
        self.camera = camera
        self.extrinsic = base_from_optical(camera)
        self.maximum_views = maximum_views
        self.views = []
        self.visits = []
        self.last_source = -1

    def observe(self, source, scores):
        if source.frame.sequence <= self.last_source:
            return False
        normalized = {}
        for category, values in scores.items():
            a = np.asarray(values,float)
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError('Expected three genuine image/text relevance scores')
            normalized[category] = a.copy()
        if not normalized:
            return False
        self.last_source = source.frame.sequence
        self.views.append(dict(anchor=source.anchor,pose=np.asarray(source.odom_pose),
            time_s=source.frame.time_s,sequence=source.frame.sequence,scores=normalized))
        self.views = self.views[-self.maximum_views:]
        return True

    def directions(self, yaw):
        k = np.asarray(self.camera['K'])
        width = self.camera.get('width',self.camera.get('width_px',2*k[0,2]))
        # Optical +X is image-right; use the installed optical-to-base rotation,
        # never manually flip an image or assume a mirrored world convention.
        rays = np.array([[(width*u-k[0,2])/k[0,0],0.,1.] for u in (.25,.5,.75)])
        base = rays@self.extrinsic[:3,:3].T
        return np.array([wrap(yaw+math.atan2(p[1],p[0])) for p in base])

    def coverage(self, slam, category):
        bins = np.zeros(24,bool)
        for view in self.views:
            if category not in view['scores']: continue
            pose = slam.source_pose(view['anchor'],view['pose'])
            for angle in self.directions(pose[2]):
                # Each overlapping half-image sector contributes its actual
                # angular extent, not a fabricated omnidirectional observation.
                k = np.asarray(self.camera['K'])
                width = self.camera.get('width',self.camera.get('width_px',2*k[0,2]))
                half = math.atan(width*.25/k[0,0])
                centers = (np.arange(24)+.5)*2*math.pi/24-math.pi
                bins |= np.abs([wrap(v-angle) for v in centers]) <= half
        return bins

    def rank(self, candidates, pose, category, slam, now, circle):
        results = []
        for point in np.asarray(candidates).reshape(-1,2):
            relevance = []
            for view in self.views:
                if category not in view['scores'] or now-view['time_s'] > 120: continue
                source = slam.source_pose(view['anchor'],view['pose'])
                delta = point-source[:2]; distance = float(np.linalg.norm(delta))
                if not .15 < distance < 4.: continue
                angle = math.atan2(delta[1],delta[0])
                errors = np.array([abs(wrap(angle-a)) for a in self.directions(source[2])])
                sector = int(np.argmin(errors))
                if errors[sector] < .65:
                    relevance.append(float(view['scores'][category][sector])*math.exp(-errors[sector]**2/.2))
            cell = circle.cell(point)
            r = max(1,int(.8/circle.resolution))
            lo = np.maximum(0,cell-r); hi=np.minimum(circle.shape,cell+r+1)
            # This is an exploration benefit, never evidence that a blocked
            # or unknown cell can be entered.
            information = float(circle.blocked[lo[0]:hi[0],lo[1]:hi[1]].mean())
            visits = sum(np.linalg.norm(point-v)<.45 for v in self.visits)
            score = 3*max(relevance,default=0.) + .35*information - .12*np.linalg.norm(point-np.asarray(pose)[:2]) - .5*visits
            results.append((float(score),point.copy()))
        return sorted(results,key=lambda item:item[0],reverse=True)

    def visited(self, point):
        self.visits.append(np.asarray(point)[:2].copy())
        self.visits = self.visits[-100:]
