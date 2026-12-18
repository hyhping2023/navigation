"""Independent classroom revision and frozen, geometry-certified reference tasks."""
from pathlib import Path
import heapq, json, math, os
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

class FreeSpace:
    def __init__(self,rects,margin=.43,res=.04):
        self.rects=np.asarray([r['xyxy'] for r in rects]); self.margin=margin; self.res=res
        self.nx,self.ny=201,151
        points=np.array([(x*res,y*res) for y in range(self.ny) for x in range(self.nx)])
        self.free=self.safe(points).reshape(self.ny,self.nx)
    def safe(self,points):
        p=np.atleast_2d(points); r=self.rects; m=self.margin
        blocked=((p[:,None,0]>=r[None,:,0]-m)&(p[:,None,0]<=r[None,:,2]+m)&(p[:,None,1]>=r[None,:,1]-m)&(p[:,None,1]<=r[None,:,3]+m)).any(axis=1)
        return (~blocked)&(p[:,0]>=m)&(p[:,0]<=8-m)&(p[:,1]>=.18)&(p[:,1]<=6-m)
    def line(self,a,b):
        return bool(self.safe(np.linspace(a,b,max(2,int(np.linalg.norm(np.array(b)-a)/.012)+2))).all())
    def route(self,a,b):
        a,b=np.asarray(a),np.asarray(b)
        if not self.safe([a,b]).all(): raise ValueError('Blocked endpoint')
        if self.line(a,b): return [a.tolist(),b.tolist()]
        def cell(p): return (int(round(p[0]/self.res)),int(round(p[1]/self.res)))
        start,end=cell(a),cell(b); todo=[(0,0,start)]; cost={start:0}; prev={}
        while todo:
            _,g,u=heapq.heappop(todo)
            if g!=cost[u]:continue
            if u==end:break
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
                v=(u[0]+dx,u[1]+dy)
                if not(0<=v[0]<self.nx and 0<=v[1]<self.ny) or not self.free[v[1],v[0]]:continue
                if dx and dy and not(self.free[u[1],v[0]] and self.free[v[1],u[0]]):continue
                ng=g+math.hypot(dx,dy)
                if ng<cost.get(v,1e10):
                    cost[v]=ng; prev[v]=u; heapq.heappush(todo,(ng+math.dist(v,end),ng,v))
        if end not in cost: raise ValueError('No connected route')
        nodes=[end]
        while nodes[-1]!=start:nodes.append(prev[nodes[-1]])
        raw=[a.tolist()]+[[x*self.res,y*self.res] for x,y in reversed(nodes)]+[b.tolist()]
        result=[raw[0]]; i=0
        while i<len(raw)-1:
            j=len(raw)-1
            while j>i+1 and not self.line(raw[i],raw[j]):j-=1
            if not self.line(raw[i],raw[j]):raise ValueError('Grid rounding connector blocked')
            result.append(raw[j]); i=j
        return result

def main():
    dst=ROOT/'scenes/classroom_v2_rgbd.usda'
    if dst.exists():raise RuntimeError('Refuse to overwrite revision')
    s=Usd.Stage.CreateNew(str(dst)); s.GetRootLayer().subLayerPaths=['classroom_v1.usda']
    UsdGeom.SetStageMetersPerUnit(s,1.); UsdGeom.SetStageUpAxis(s,'Z')
    changes=[]
    for i in range(6):
        old=4.65 if i%2==0 else 6.6; new=4.2 if i%2==0 else 6.1
        p=s.OverridePrim(f'/World/Students/Desk{i+1:02d}')
        p.SetTypeName('Xform'); UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(new-old,0,0))
        changes.append({'desk':str(p.GetPath()),'old_x_m':old,'new_x_m':new,'y_m':[1.65,2.85,4.05][i//2]})
    s.GetPrimAtPath('/World/Workstations/Sink').GetAttribute('xformOp:rotateZ').Set(-90.)
    source=WORKSPACE/'legacy_navigation/scenes/kitchen_l1_recording_demo.usda'
    root=UsdGeom.Xform.Define(s,'/World/L1Air');root.AddTranslateOp().Set(Gf.Vec3d(1,1,0));root.AddRotateZOp().Set(90.)
    s.DefinePrim('/World/L1Air/DemoPhysics').GetReferences().AddReference(os.path.relpath(source,dst.parent),'/World/L1Air/DemoPhysics')
    s.DefinePrim('/World/DemoMaterials').GetReferences().AddReference(os.path.relpath(source,dst.parent),'/World/DemoMaterials')
    for name,mat in [('Base/FrontSupport','Support'),('Base/RearSupport','Support'),('LeftWheel','Tire'),('RightWheel','Tire')]:
        UsdShade.MaterialBindingAPI.Apply(s.GetPrimAtPath('/World/L1Air/DemoPhysics/'+name)).Bind(UsdShade.Material(s.GetPrimAtPath('/World/DemoMaterials/'+mat)),materialPurpose='physics')
    cp='/World/L1Air/DemoPhysics/Base/NavigationRGBD'
    c=UsdGeom.Camera.Define(s,cp)
    eye=Gf.Vec3d(.13,0,.98); target=eye+Gf.Vec3d(math.cos(math.pi/12),0,-math.sin(math.pi/12))
    c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())
    aperture=36.; focal=aperture/(2*math.tan(math.radians(87/2)))
    c.CreateFocalLengthAttr(focal);c.CreateHorizontalApertureAttr(aperture);c.CreateVerticalApertureAttr(aperture*.75);c.CreateClippingRangeAttr(Gf.Vec2f(.02,20))
    s.SetDefaultPrim(s.GetPrimAtPath('/World')); s.GetRootLayer().Save()
    cache=UsdGeom.BBoxCache(0,['default','render','proxy'],useExtentsHint=True)
    rects=[]
    for p in Usd.PrimRange(s.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if str(p.GetPath()).startswith('/World/L1Air') or not p.HasAPI(UsdPhysics.CollisionAPI):continue
        if not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():continue
        b=cache.ComputeWorldBound(p).ComputeAlignedBox();lo,hi=b.GetMin(),b.GetMax()
        if lo[2]<1.09 and hi[2]>.045:
            rects.append({'path':str(p.GetPath()),'xyxy':[lo[0],lo[1],hi[0],hi[1]],'z':[lo[2],hi[2]]})
    space=FreeSpace(rects); rng=np.random.default_rng(20261029)
    stations={
        'fridge':{'label':'冰箱','goal_xy':[1.25,4.55],'goal_yaw':math.pi/2,'asset':'/World/Workstations/MiniFridge','look_at':[1.25,5.4,1.1]},
        'board':{'label':'案板','goal_xy':[1.35,4.08],'goal_yaw':0.,'asset':'/World/Workstations/CuttingBoard','look_at':[2.3,4.1,.87]},
        'sink':{'label':'洗手槽','goal_xy':[1.36,2.7],'goal_yaw':0.,'asset':'/World/Workstations/Sink','look_at':[2.3,2.7,.85]}}
    cases=[];rejected=[]
    def add(group,xy,yaw,target,source_station=None):
        try: route=space.route(xy,stations[target]['goal_xy'])
        except ValueError as e:rejected.append({'group':group,'xy':list(xy),'reason':str(e)});return False
        # All headings fit inside this conservative .43 m square reservation.
        case={'id':f'{group}_{sum(c["group"]==group for c in cases)+1:02d}','group':group,'start_xy':list(map(float,xy)),'start_yaw':float(yaw),'target':target,'source_station':source_station,'goal_xy':stations[target]['goal_xy'],'goal_yaw':stations[target]['goal_yaw'],'oracle_path_xy':route,'path_length_m':sum(math.dist(a,b) for a,b in zip(route,route[1:])),'spawn_reservation_half_size_m':.43}
        cases.append(case);return True
    for target in list(stations)*2:
        for _ in range(1000):
            if add('door',[rng.uniform(.94,1.06),rng.uniform(.46,.64)],math.pi/2+rng.uniform(-.08,.08),target):break
        else:raise RuntimeError('door sampling failed')
    regions=[(6.99,7.47,1.0,4.65),(5.09,5.21,1.2,4.7),(3.10,3.28,1.65,4.7)]*2
    for target,region in zip(list(stations)*2,regions):
        for _ in range(2000):
            x0,x1,y0,y1=region
            if add('desks',[rng.uniform(x0,x1),rng.uniform(y0,y1)],rng.uniform(-math.pi,math.pi),target):break
        else:raise RuntimeError('desk sampling failed')
    for source_station in stations:
        for target in stations:
            if target==source_station:continue
            for _ in range(1000):
                base=np.asarray(stations[source_station]['goal_xy']);xy=base+rng.uniform(-.09,.09,2)
                if add('workarea',xy,rng.uniform(-math.pi,math.pi),target,source_station):break
            else:raise RuntimeError('workarea sampling failed')
    manifest={'schema':1,'revision':'classroom-rgbd-v2','seed':20261029,'scene':str(dst),'camera_path':cp,'robot_root':'/World/L1Air/DemoPhysics','base_path':'/World/L1Air/DemoPhysics/Base','scope':'Privileged map reference demonstrations, not depth navigation policy evaluation','desk_changes':changes,'clearances_m':{'east_wall_old':.95,'east_wall_new':1.45,'between_desk_columns':1.0,'table_to_desks':1.1},'stations':stations,'protocol':{'physics_hz':120,'control_hz':30,'observation_hz':10,'max_seconds':180,'v_max':.22,'w_max':.55,'acceleration_v':.25,'acceleration_w':1.2,'goal_position_tolerance_m':.075,'goal_yaw_tolerance_deg':8,'stable_seconds':.6,'wheel_radius':.06493695735931398,'wheel_track':.3260039520263672,'depth':'distance_to_image_plane, uint16 millimetres, invalid 0, valid [0.2,8] m','resolution_hw':[480,640],'hfov_deg':87,'rgb_antialiasing':'none','rt_subframes':2,'timing':'Synchronous rendering pauses physics; no real-time claim'},'cases':cases,'geometry':{'method':'Conservative world AABBs for all enabled instance-proxy colliders between z .045 and 1.09 m; expanded by .43 m per XY axis','rectangles':rects,'sampling_rejections':rejected},'limitations':['Ideal registered pinhole RGB-D; no stereo noise or hardware calibration','Frozen arms, estimated mobile-base mass/friction and low-friction support spheres','Oracle full-scene geometry and native pose used only by reference controller and QA','Navigation ends at approach poses; no manipulation or fridge opening in these episodes']}
    write(ROOT/'config/rgbd_cases_v1.json',manifest)
    print(json.dumps({'scene':str(dst),'cases':len(cases),'colliders':len(rects),'rejected':len(rejected),'paths':[(c['id'],round(c['path_length_m'],2)) for c in cases]},ensure_ascii=False))

if __name__=='__main__':main()
