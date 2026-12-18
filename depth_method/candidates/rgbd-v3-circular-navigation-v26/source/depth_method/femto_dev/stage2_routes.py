"""Measured-map route proposals. Only the existing 3D checker authorizes motion."""
import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt


def planning_layers(grid, anchor):
    """A temporary projection; the start prior is never integrated into the map."""
    config = grid.config
    required = np.zeros(len(grid.z), bool)
    margin = config['robot']['obstacle_margin_m']
    for box in config['robot']['collision_boxes_base']:
        required |= abs(grid.z-box['center'][2]) <= box['size'][2]/2+margin+grid.z_resolution/2
    occupied = grid.occupied[:, :, required].any(axis=2)
    known = grid.free_voxels()[:, :, required].all(axis=2)
    if anchor is not None:
        indices = np.indices(known.shape).reshape(2, -1).T
        prior = (np.linalg.norm(grid.xy(indices)-np.asarray(anchor)[:2], axis=1)
                 + grid.resolution/math.sqrt(2) <= grid.dev['cleared_start_radius_m'])
        known = known | prior.reshape(known.shape)
    return known & ~occupied, occupied


def grid_route(grid, anchor, start, goal, max_expansions=8000):
    """A* on known columns, with a reachable partial endpoint if the goal is unknown.

    Cells represent centre proposals, not certified whole-body configurations.
    Diagonal corner cutting and entering unknown columns are forbidden.
    """
    known, occupied = planning_layers(grid, anchor)
    source = tuple(grid.cells(np.asarray(start)[:2]).astype(int))
    target = tuple(grid.cells(np.asarray(goal)[:2]).astype(int))
    if not grid.inside(np.array([source])).all():
        return dict(path=[], complete=False, expansions=0)
    clearance = distance_transform_edt(~occupied)*grid.resolution
    queue = [(0., source)]; costs = {source: 0.}; parents = {}; best = source
    best_distance = np.linalg.norm(grid.xy(np.array([source]))[0]-np.asarray(goal)[:2])
    closed = set(); complete = False
    offsets = [(a,b) for a in [-1,0,1] for b in [-1,0,1] if a or b]
    while queue and len(closed) < max_expansions:
        _, cell = heapq.heappop(queue)
        if cell in closed:
            continue
        closed.add(cell)
        distance = np.linalg.norm(grid.xy(np.array([cell]))[0]-np.asarray(goal)[:2])
        if distance < best_distance-1e-9:
            best = cell; best_distance = distance
        if cell == target and known[cell]:
            best = cell; complete = True; break
        for dx,dy in offsets:
            nxt = (cell[0]+dx, cell[1]+dy)
            if not (0 <= nxt[0] < known.shape[0] and 0 <= nxt[1] < known.shape[1]) or not known[nxt]:
                continue
            if dx and dy and not (known[cell[0]+dx,cell[1]] and known[cell[0],cell[1]+dy]):
                continue
            step = math.hypot(dx,dy)*grid.resolution
            cost = costs[cell]+step*(1.+.12/max(clearance[nxt],grid.resolution))
            if cost >= costs.get(nxt, math.inf)-1e-9:
                continue
            costs[nxt]=cost; parents[nxt]=cell
            heuristic = np.linalg.norm(grid.xy(np.array([nxt]))[0]-np.asarray(goal)[:2])
            heapq.heappush(queue,(cost+heuristic,nxt))
    cells=[best]
    while cells[-1] != source:
        cells.append(parents[cells[-1]])
    path=grid.xy(np.array(cells[::-1]));path[0]=np.asarray(start)[:2]
    return dict(path=path.tolist(), complete=complete, expansions=len(closed))


def waypoint_on_path(path, pose, lookahead=.30):
    path=np.asarray(path)
    if len(path)<2:
        return None
    nearest=int(np.argmin(np.linalg.norm(path-np.asarray(pose)[:2],axis=1)))
    index=nearest;length=0.
    while index<len(path)-1 and length<lookahead:
        length+=np.linalg.norm(path[index+1]-path[index]);index+=1
    xy=path[index]
    return np.array([*xy, math.atan2(xy[1]-pose[1],xy[0]-pose[0])])


def body_occupancy(grid, pose):
    """Conservative occupied-voxel intersection, without current-body exemptions."""
    pose=np.asarray(pose);angle=pose[2];c,s=math.cos(angle),math.sin(angle)
    rot=np.array([[c,-s],[s,c]]);r=grid.resolution;hz=grid.z_resolution/2
    hits=[];outside=False
    for box in grid.config['robot']['collision_boxes_base']:
        center=np.asarray(box['center']);half=np.asarray(box['size'])/2+grid.config['robot']['obstacle_margin_m']
        corners=(center[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*half[:2])@rot.T+pose[:2]
        lo,hi=grid.cells(corners.min(0)),grid.cells(corners.max(0))
        if not grid.inside(np.array([lo,hi])).all():
            outside=True;continue
        x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
        cells=np.column_stack((x.ravel(),y.ravel()));local=(grid.xy(cells)-pose[:2])@rot
        cells=cells[(abs(local-center[:2])<=half[:2]+r/2*(abs(c)+abs(s))).all(1)]
        zi=np.flatnonzero(abs(grid.z-center[2])<=half[2]+hz)
        ijk=np.column_stack((np.repeat(cells,len(zi),axis=0),np.tile(zi,len(cells))))
        hits.extend(map(tuple,ijk[grid.occupied[tuple(ijk.T)]]))
    return len(set(hits)), outside
