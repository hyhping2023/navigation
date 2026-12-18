"""One full-body 3D validity model shared by search, views and motion leases."""
import math
import numpy as np

from .three_stage import inside_boxes
from rgbdnav.planning import advance, wrap
from .stage2_required_volume import certify_measured_convex_volume


def clip_rectangle(polygon, low, high):
    """Clip a convex polygon against a closed axis-aligned rectangle."""
    polygon = np.asarray(polygon,float).reshape(-1,2)
    for axis in range(2):
        for boundary,sign in [(low[axis],-1.),(high[axis],1.)]:
            if not len(polygon):
                return polygon
            result = []
            for first,last in zip(polygon,np.roll(polygon,-1,axis=0)):
                a,b = sign*(first[axis]-boundary),sign*(last[axis]-boundary)
                if a <= 1e-12:
                    result.append(first)
                if (a<0<b) or (b<0<a):
                    result.append(first+(last-first)*a/(a-b))
            polygon = np.asarray(result,float).reshape(-1,2)
    return polygon


def positive_body_voxel_intersections(points,boxes,pose,margin,xy_half,z_half):
    """Positive-volume AABB/OBB overlap, including all separating axes.

    The closed voxels with positive overlap cover the closed padded body.
    A voxel touching only an outside face is redundant: the adjacent inside
    voxel already certifies that face. This does not shrink the body/margin.
    """
    points=np.asarray(points);pose=np.asarray(pose)
    c,s=math.cos(pose[2]),math.sin(pose[2]);rotation=np.array([[c,-s],[s,c]])
    local=(points[:,:2]-pose[:2])@rotation
    cell_radius=xy_half*(abs(c)+abs(s));result=np.zeros(len(points),bool)
    for box in boxes:
        center=np.asarray(box['center']);half=np.asarray(box['size'])/2+margin
        lower=np.maximum(points[:,2]-z_half,center[2]-half[2])
        upper=np.minimum(points[:,2]+z_half,center[2]+half[2])
        own_axes=(abs(local-center[:2])<half[:2]+cell_radius).all(axis=1)
        world_center=center[:2]@rotation.T+pose[:2]
        world_half=abs(rotation)@half[:2]
        world_axes=(abs(points[:,:2]-world_center)<world_half+xy_half).all(axis=1)
        result|=(upper>lower)&own_axes&world_axes
    return result


class LayeredBodyChecker:
    def __init__(self, grid):
        self.grid = grid
        self.boxes = grid.config['robot']['collision_boxes_base']
        self.anchor = None
        self.last_reason = 'not_checked'
        self.last_report = None
        self.cache = {}
        self.revision = -1
        self.prior_queries = 0
        self.clipped_prior_queries = 0
        self.layout_cache = {}
        self.clipped_measured_queries = 0
        self.clipped_measured_certificates = 0

    def _measured_required_parts(self, points, pose, evaluation_time_s, evaluation_budget_m):
        """Prove only actual padded-body pieces; do not certify whole cells."""
        g = self.grid
        result = np.zeros(len(points), bool)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rotation = np.array([[c, -s], [s, c]])
        xy_half, z_half = g.resolution/8, g.z_resolution/4
        margin = g.config['robot']['obstacle_margin_m']
        local = (points[:, :2]-pose[:2]) @ rotation
        radius = xy_half*(abs(c)+abs(s))
        whole = np.zeros(len(points), bool)
        for box in self.boxes:
            center = np.asarray(box['center']); half = np.asarray(box['size'])/2+margin
            whole |= ((abs(local-center[:2])+radius <= half[:2]).all(axis=1) &
                      (abs(points[:, 2]-center[2])+z_half <= half[2]))
        candidates = np.flatnonzero(~whole)
        maximum = g.config['development']['stage2_navigation']['search'].get('maximum_clipped_measured_cells',64)
        for index in candidates[:maximum]:
            point = points[index]
            square = point[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*xy_half
            pieces = []
            for box in self.boxes:
                center = np.asarray(box['center']); half = np.asarray(box['size'])/2+margin
                lo = max(point[2]-z_half, center[2]-half[2])
                hi = min(point[2]+z_half, center[2]+half[2])
                if hi <= lo:
                    continue
                polygon = clip_rectangle((square-pose[:2])@rotation, center[:2]-half[:2], center[:2]+half[:2])
                if len(polygon) < 3:
                    continue
                following = np.roll(polygon,-1,axis=0)
                area = abs((polygon[:,0]*following[:,1]-polygon[:,1]*following[:,0]).sum())/2
                if area == 0:
                    continue
                polygon = polygon@rotation.T+pose[:2]
                pieces.append(np.array([[*v,z] for v in polygon for z in [lo,hi]]))
            if not pieces:
                continue
            self.clipped_measured_queries += 1
            valid = True
            for vertices in pieces:
                # Every intersecting proxy is included, with the original
                # margin. One proved piece cannot exempt another unknown one.
                report = certify_measured_convex_volume(g,vertices,evaluation_time_s,evaluation_budget_m)
                if not report['valid']:
                    valid = False
                    break
            result[index] = valid
            self.clipped_measured_certificates += int(valid)
        return result

    def _prepare(self):
        if self.revision != self.grid.revision:
            self.cache.clear()
            self.layout_cache.clear()
            self.revision = self.grid.revision
            self.free = self.grid.free_voxels()

    def _indices(self, pose):
        g = self.grid
        key=tuple(map(float,pose))
        if self.revision==g.revision and key in self.layout_cache:return self.layout_cache[key]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rotation = np.array([[c, -s], [s, c]])
        margin = g.config['robot']['obstacle_margin_m']
        indices = []
        for box in self.boxes:
            center = np.asarray(box['center'])
            half = np.asarray(box['size'])/2+margin
            corners = (center[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*half[:2])@rotation.T+pose[:2]
            lo, hi = g.cells(corners.min(0)), g.cells(corners.max(0))
            if not g.inside(np.array([lo, hi])).all():
                return None, rotation
            x, y = np.meshgrid(np.arange(lo[0],hi[0]+1), np.arange(lo[1],hi[1]+1), indexing='ij')
            cells = np.column_stack((x.ravel(), y.ravel()))
            local = (g.xy(cells)-pose[:2])@rotation
            intersects = (abs(local-center[:2]) <= half[:2]+g.resolution/2*(abs(c)+abs(s))).all(1)
            cells = cells[intersects]
            z = np.flatnonzero(abs(g.z-center[2]) <= half[2]+g.z_resolution/2)
            # A part extending outside the configured vertical map is rejected.
            if center[2]-half[2] < g.p['z_min_m']-g.z_resolution or center[2]+half[2] > g.p['z_max_m']+1e-8:
                return None, rotation
            indices.append(np.column_stack((np.repeat(cells,len(z),axis=0),np.tile(z,len(cells)))))
        all_indices=np.concatenate(indices)
        flat=np.ravel_multi_index(tuple(all_indices.T),g.occupied.shape)
        unique=np.column_stack(np.unravel_index(np.unique(flat),g.occupied.shape))
        result=unique,rotation
        if self.revision==g.revision and len(self.layout_cache)<1024:self.layout_cache[key]=result
        return result

    def _prior(self, points, half, pose=None):
        if self.anchor is None:
            return np.zeros(len(points), bool)
        g = self.grid
        prior = (np.linalg.norm(points[:,:2]-self.anchor[:2],axis=1)+math.sqrt(2)*half[0]
                 <= g.dev['cleared_start_radius_m']+1e-9)
        if pose is not None:
            c, s = math.cos(pose[2]), math.sin(pose[2])
            rotation = np.array([[c,-s],[s,c]])
            whole = True
            for box in self.boxes:
                h = np.asarray(box['size'])[:2]/2+g.config['robot']['obstacle_margin_m']
                corners = (np.asarray(box['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*h)@rotation.T+pose[:2]
                whole &= (np.linalg.norm(corners-self.anchor[:2],axis=1) <= g.dev['cleared_start_radius_m']+1e-9).all()
            if whole:
                prior[:] = True
        return prior

    def _clipped_prior(self, points, half, pose):
        """Prove the required cell/body intersection inside the FIXED prior.

        A voxel extending beyond the disk must not demand free evidence for
        the portion outside the queried padded robot. Every vertex of every
        intersecting body piece must remain inside the original disk. This is
        a pose-specific volume certificate, never a free-voxel map label.
        """
        result = np.zeros(len(points),bool)
        if self.anchor is None or not len(points):
            return result
        g = self.grid
        radius = g.dev['cleared_start_radius_m']
        possible = np.linalg.norm(points[:,:2]-self.anchor[:2],axis=1) <= radius+np.linalg.norm(half[:2])+1e-10
        c,s = math.cos(pose[2]),math.sin(pose[2])
        rotation = np.array([[c,-s],[s,c]])
        margin = g.config['robot']['obstacle_margin_m']
        vertical = g.config['development']['stage2_navigation'].get('start_prior_z_bounds_m',[.05,1.15])
        polygons = {}
        for index in np.flatnonzero(possible):
            point = points[index]
            proved = True
            for box_index,box in enumerate(self.boxes):
                center = np.asarray(box['center'])
                size = np.asarray(box['size'])/2+margin
                lo = max(point[2]-half[2],center[2]-size[2])
                hi = min(point[2]+half[2],center[2]+size[2])
                if lo > hi+1e-12:
                    continue
                key = (float(point[0]),float(point[1]),box_index)
                if key not in polygons:
                    square = point[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half[:2]
                    clipped = clip_rectangle((square-pose[:2])@rotation,
                                             center[:2]-size[:2],center[:2]+size[:2])
                    if len(clipped):
                        vertices = clipped@rotation.T+pose[:2]
                        inside = (np.linalg.norm(vertices-self.anchor[:2],axis=1) <= radius+1e-10).all()
                        polygons[key] = bool(inside)
                    else:
                        polygons[key] = None  # No actual body volume in this cell.
                if polygons[key] is not None and (not polygons[key] or
                        lo < vertical[0]-1e-10 or hi > vertical[1]+1e-10):
                    proved = False
                    break
            result[index] = proved
        self.clipped_prior_queries += int(result.sum())
        return result

    def assess(self, pose, refine=True,evaluation_time_s=None,evaluation_budget_m=None):
        self._prepare()
        pose = np.asarray(pose, float)
        exact=self.grid.config['development']['stage2_navigation']['search'].get('exact_pose_cache',False)
        key = (*(pose if exact else np.round(pose,6)), bool(refine),evaluation_time_s,evaluation_budget_m)
        if key in self.cache:
            report = self.cache[key]
            self.last_reason = report['reason']
            self.last_report = report
            return report
        g = self.grid
        indices, rotation = self._indices(pose)
        if indices is None:
            report = dict(valid=False, reason='map_boundary', missing_xyz=np.empty((0,3)),
                          occupied_xyz=np.empty((0,3)), map_revision=g.revision)
        else:
            xyz = np.column_stack((g.xy(indices[:,:2]),g.z[indices[:,2]]))
            current = g.current_pose
            c, s = math.cos(current[2]), math.sin(current[2])
            current_rotation = np.array([[c,-s],[s,c]])
            half = [g.resolution/2, g.resolution/2, g.z_resolution/2]
            local = xyz.copy()
            local[:,:2] = (xyz[:,:2]-current[:2])@current_rotation
            own = inside_boxes(local,getattr(self,'physical_boxes',self.boxes),
                whole_half=[half[0]*(abs(c)+abs(s))]*2+[half[2]])
            prior = self._prior(xyz,half,pose)
            idx = tuple(indices.T)
            if getattr(g,'lazy_history_active',False):g.refresh_occupancy(indices)
            occupied = g.occupied[idx]
            free=self.free[idx]
            if evaluation_time_s is not None or evaluation_budget_m is not None:
                query_time=g.time if evaluation_time_s is None else evaluation_time_s
                query_budget=g.pose_budget if evaluation_budget_m is None else evaluation_budget_m
                free=((query_time-g.free_at[idx]<=g.p['free_age_s'])|(
                    (g.seen[idx]>=g.dev['static_min_observations'])&
                    (query_time-g.free_at[idx]<=g.dev['static_memory_max_s'])&
                    (query_budget-g.source_budget[idx]<=g.dev['static_pose_budget_m'])))&~occupied
            if getattr(g,'lazy_history_active',False):
                free=np.zeros(len(indices),bool)
                needs_depth=~(own|prior|occupied)
                if needs_depth.any():
                    free[needs_depth]=g.qualify_coarse(indices[needs_depth],evaluation_time_s,evaluation_budget_m)
            missing = ~(free | own | prior)
            missing_xyz = xyz[missing]
            # Fine queries use original measured float depth, including every
            # invalid pixel. No own-body margin or bounding-box gap is exempt.
            if refine and missing.any() and not occupied.any() and missing.sum() <= 400:
                fine,fine_keys,pending = self._fine_boxes(pose,indices[missing],rotation)
                proved = np.zeros(len(fine),bool)
                proved[~pending] = True
                if pending.any():
                    if evaluation_time_s is None and evaluation_budget_m is None:
                        proved[pending] = g.fine_certified(fine_keys[pending],fine[pending])
                    else:
                        proved[pending] = g.fine_certified(fine_keys[pending],fine[pending],
                            evaluation_time_s=evaluation_time_s,evaluation_budget_m=evaluation_budget_m)
                if (not proved.all() and g.config['development']['stage2_navigation']['search'].get(
                        'clipped_measured_body_intersections',False)):
                    remaining = np.flatnonzero(~proved)
                    proved[remaining] = self._measured_required_parts(fine[remaining],pose,
                        evaluation_time_s,evaluation_budget_m)
                missing_xyz = fine[~proved]
                if proved.all():
                    missing[:] = False
            reason = ('measured_obstacle_in_3d_body_sweep' if occupied.any() else
                      'unobserved_new_3d_body_volume' if len(missing_xyz) else '3d_body_sweep_certified')
            valid = not occupied.any() and not len(missing_xyz)
            if valid and prior.any():
                self.prior_queries += 1
            report = dict(valid=bool(valid),reason=reason,missing_xyz=missing_xyz,
                          occupied_xyz=xyz[occupied],map_revision=g.revision)
            if evaluation_time_s is not None or evaluation_budget_m is not None:
                report.update(evidence_evaluated_at_s=evaluation_time_s,evidence_evaluated_budget_m=evaluation_budget_m)
        if len(self.cache) < 8192:
            self.cache[key] = report
        self.last_report = report
        self.last_reason = report['reason']
        return report

    def _fine_boxes(self,pose,indices,rotation):
        """Exact same fine intersection used by scalar and batch queries."""
        g=self.grid
        offsets=np.array([[i,j,k] for i in range(4) for j in range(4) for k in range(2)])
        keys=(indices[:,None,:]*[4,4,2]+offsets).reshape(-1,3)
        fxy,fz=g.resolution/4,g.z_resolution/2
        fine=np.column_stack((g.origin+(keys[:,:2]+.5)*fxy,g.p['z_min_m']+(keys[:,2]+.5)*fz))
        local=fine.copy();local[:,:2]=(fine[:,:2]-pose[:2])@rotation
        size=abs(rotation[0,0])+abs(rotation[0,1])
        if g.config['development']['stage2_navigation']['search'].get('positive_volume_fine_intersections',False):
            intersects=positive_body_voxel_intersections(fine,self.boxes,pose,
                g.config['robot']['obstacle_margin_m'],fxy/2,fz/2)
        else:
            intersects=inside_boxes(local,self.boxes,padding=g.config['robot']['obstacle_margin_m'],
                whole_half=[-fxy/2*size]*2+[-fz/2])
        fine,keys=fine[intersects],keys[intersects]
        current=g.current_pose;c,s=math.cos(current[2]),math.sin(current[2])
        local=fine.copy();local[:,:2]=(fine[:,:2]-current[:2])@np.array([[c,-s],[s,c]])
        own=inside_boxes(local,getattr(self,'physical_boxes',self.boxes),whole_half=[fxy/2*(abs(c)+abs(s))]*2+[fz/2])
        prior=self._prior(fine,[fxy/2,fxy/2,fz/2])
        if g.config['development']['stage2_navigation'].get('exact_start_prior_intersections',False):
            pending=~prior
            prior[pending]=self._clipped_prior(fine[pending],[fxy/2,fxy/2,fz/2],pose)
        return fine,keys,~(own|prior)

    def prefetch_motions(self,pose,commands,duration):
        """Batch exact measured box queries across alternative primitives.

        Only source-backed fine proofs are cached. No motion, own-body or
        prior exemption is cached as free map evidence.
        """
        self._prepare();g=self.grid;settings=g.config['development']['stage2_navigation']['search']
        pending_keys=[]
        c,s=math.cos(g.current_pose[2]),math.sin(g.current_pose[2])
        current_rotation=np.array([[c,-s],[s,c]])
        half=[g.resolution/2,g.resolution/2,g.z_resolution/2]
        for command in commands:
            count=max(2,int(math.ceil(abs(command[0])*duration/settings['sweep_translation_step_m']))+1,
                int(math.ceil(abs(command[1])*duration/settings['sweep_yaw_step_rad']))+1)
            for t in np.linspace(0,duration,count):
                q=advance(pose,command,t);indices,rotation=self._indices(q)
                if indices is None:break
                idx=tuple(indices.T)
                if getattr(g,'lazy_history_active',False):g.refresh_occupancy(indices)
                if g.occupied[idx].any():break
                xyz=np.column_stack((g.xy(indices[:,:2]),g.z[indices[:,2]]))
                local=xyz.copy();local[:,:2]=(xyz[:,:2]-g.current_pose[:2])@current_rotation
                own=inside_boxes(local,getattr(self,'physical_boxes',self.boxes),whole_half=[half[0]*(abs(c)+abs(s))]*2+[half[2]])
                prior=self._prior(xyz,half,q)
                if getattr(g,'lazy_history_active',False):
                    free=np.zeros(len(indices),bool);needs_depth=~(own|prior)
                    if needs_depth.any():free[needs_depth]=g.qualify_coarse(indices[needs_depth])
                else:free=self.free[idx]
                missing=~(free|own|prior)
                if not missing.any():continue
                if missing.sum()>400:break
                fine,keys,pending=self._fine_boxes(q,indices[missing],rotation)
                if pending.any():pending_keys.append(keys[pending])
        if pending_keys:
            all_keys=np.concatenate(pending_keys);shape=np.asarray(g.occupied.shape)*[4,4,2]
            flat=np.ravel_multi_index(tuple(all_keys.T),shape)
            keys=np.column_stack(np.unravel_index(np.unique(flat),shape))
            points=np.column_stack((g.origin+(keys[:,:2]+.5)*g.resolution/4,
                g.p['z_min_m']+(keys[:,2]+.5)*g.z_resolution/2))
            g.fine_certified(keys,points)

    def batch_poses(self, poses, **kwargs):
        reports = [self.assess(q) for q in np.asarray(poses).reshape(-1,3)]
        # A later valid sample must not erase the blocking volume from an
        # earlier braking branch. The boolean result itself is unchanged.
        rejected = next((report for report in reports if not report['valid']),None)
        if rejected is not None:
            self.last_report = rejected
            self.last_reason = rejected['reason']
        return np.array([report['valid'] for report in reports],bool)

    def motion(self, pose, command, duration, details=False):
        settings = self.grid.config['development']['stage2_navigation']['search']
        count = max(2,int(math.ceil(abs(command[0])*duration/settings['sweep_translation_step_m']))+1,
                    int(math.ceil(abs(command[1])*duration/settings['sweep_yaw_step_rad']))+1)
        for t in np.linspace(0,duration,count):
            q = advance(pose,command,t)
            future=self.grid.config['development']['stage2_navigation']['evidence'].get('qualify_motion_horizon',False)
            report = (self.assess(q,evaluation_time_s=self.grid.time+t,
                evaluation_budget_m=self.grid.pose_budget+t*(abs(command[0])*.01+abs(command[1])*.001))
                if future else self.assess(q))
            if not report['valid']:
                return (False,dict(report,pose=q,time_into_motion_s=float(t))) if details else False
        return (True,None) if details else True

    def diagnostic(self, report=None, limit=96):
        report = self.last_report if report is None else report
        if report is None:
            return dict(reason='not_checked',missing_xyz=[],occupied_xyz=[])
        result = {k:v for k,v in report.items() if k not in ['missing_xyz','occupied_xyz']}
        if isinstance(result.get('pose'),np.ndarray):
            result['pose'] = result['pose'].tolist()
        for name in ['missing_xyz','occupied_xyz']:
            points = report[name]
            result[name+'_count'] = len(points)
            result[name] = points[np.linspace(0,len(points)-1,min(limit,len(points)),dtype=int)].tolist() if len(points) else []
        return result
