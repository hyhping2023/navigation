"""Cutting and cooking observations for a single fixed-kitchen simulation episode.

Create FoodPhysics on a fresh stage before attaching PhysX, call bind(sim_view)
once, then step(dt) after each physics fetch. No policy action triggers fracture.
"""
import math

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .cooking import CookingScene, FOODS, ITEMS

DICER = ITEMS + "/Dicer"
BOARD = "/World/KitchenFrame/RetainedFixtures/Workstations/CuttingBoard"
IDX = np.array([0], dtype=np.uint32)


def split_names(parent):
    return [f"{parent}W{i}" for i in range(1, 7)]


def _clip(points, normal):
    """Keep the positive half-space and the convex-hull edge intersections."""
    hull = ConvexHull(points)
    d = points @ normal
    edges = {tuple(sorted((a,b))) for face in hull.simplices for a,b in zip(face,np.roll(face,-1))}
    cross = [points[a] + d[a]/(d[a]-d[b])*(points[b]-points[a])
             for a,b in edges if d[a]*d[b] < -1e-18]
    return np.unique(np.round(np.vstack([points[d>=-1e-10],cross]),10),axis=0)


def partition(points):
    """Split a convex food collider through its vertical axis into six closed solids."""
    pieces = []
    for i in range(6):
        a,b = i*math.pi/3,(i+1)*math.pi/3
        pts = _clip(_clip(points,np.array([-math.sin(a),math.cos(a),0.])),
                    np.array([math.sin(b),-math.cos(b),0.]))
        hull = ConvexHull(pts)
        triangles = hull.simplices.copy()
        v = pts[triangles]
        reverse = (np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])*hull.equations[:,:3]).sum(axis=1)<0
        triangles[reverse] = triangles[reverse,::-1]
        # Tetrahedra from an interior reference point give a volume-weighted centroid.
        center0 = pts.mean(axis=0)
        rel = pts[triangles]-center0
        weights = abs(np.einsum('ij,ij->i',rel[:,0],np.cross(rel[:,1],rel[:,2])))/6
        center = center0 + np.average(rel.sum(axis=1)/4,axis=0,weights=weights)
        keep,inverse = np.unique(triangles,return_inverse=True)
        pieces.append(dict(points=pts[keep]-center, faces=inverse.reshape(-1,3),
                           center=center, volume=float(hull.volume)))
    if not np.isclose(sum(w["volume"] for w in pieces),ConvexHull(points).volume,rtol=.001):
        raise ValueError("Cut geometry volume does not match source hull")
    return pieces


def _author_pool(stage, source, species, geometry, mass):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Vt
    total = sum(w["volume"] for w in geometry)
    skin, flesh = {
        "apple": ((.44,.025,.013), (.80,.67,.40)),
        "tomato": ((.56,.026,.012), (.65,.080,.033)),
        "pear": ((.34,.44,.065), (.78,.69,.39)),
    }[species]
    for i, (name, w) in enumerate(zip(split_names(source),geometry)):
        path = ITEMS + "/" + name
        body = UsdGeom.Xform.Define(stage,path)
        # Reserve invisible, gravity-free solver bodies off stage. They enter the
        # interaction space only after the completed physical stroke.
        body.AddTranslateOp().Set(Gf.Vec3d(i,0,-40-list(FOODS).index(source)))
        body.MakeInvisible()
        prim = body.GetPrim()
        prim.CreateAttribute("kitchen:sourceFruit",Sdf.ValueTypeNames.Token).Set(source)
        prim.CreateAttribute("kitchen:pieceIndex",Sdf.ValueTypeNames.Int).Set(i+1)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        m = UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(mass*w["volume"]/total)
        m.CreateCenterOfMassAttr(Gf.Vec3f(0))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        mesh = UsdGeom.Mesh.Define(stage,path+"/Flesh")
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(w["points"].astype("f")))
        mesh.CreateFaceVertexCountsAttr([3]*len(w["faces"]))
        mesh.CreateFaceVertexIndicesAttr(w["faces"].ravel().tolist())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        pc = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        pc.CreateContactOffsetAttr(.0006)
        pc.CreateRestOffsetAttr(0.)
        material = UsdShade.Material.Define(stage,path+"/Looks/Skin")
        surface = UsdShade.Shader.Define(stage,path+"/Looks/Skin/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        diffuse = surface.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f)
        diffuse.Set(Gf.Vec3f(*flesh))
        surface.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.48)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),"surface")
        reader = UsdShade.Shader.Define(stage,path+"/Looks/Skin/Color")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname",Sdf.ValueTypeNames.String).Set("displayColor")
        reader.CreateOutput("result",Sdf.ValueTypeNames.Float3)
        diffuse.ConnectToSource(reader.ConnectableAPI(),"result")
        coords = w["points"] + w["center"]
        # A face on either vertical radial cutting plane exposes the interior.
        planes = [np.array([-math.sin(j*math.pi/3),math.cos(j*math.pi/3),0.]) for j in (i,i+1)]
        face_color = [flesh if any(np.max(abs(coords[face]@p))<1e-7 for p in planes) else skin
                      for face in w["faces"]]
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor",Sdf.ValueTypeNames.Color3fArray,"uniform")
        pv.Set(Vt.Vec3fArray.FromNumpy(np.asarray(face_color,dtype="f")))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        pm = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        pm.CreateStaticFrictionAttr(.57)
        pm.CreateDynamicFrictionAttr(.46)
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material,materialPurpose="physics")


class FoodPhysics:
    def __init__(self, stage, cutting=True, cooking=True, sources=None, *, water_required=False):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, PhysicsSchemaTools, Usd, UsdPhysics, UsdUtils
        self.stage = stage
        self.cutting = cutting
        self.sources = dict(FOODS if sources is None else sources)
        self.geometry, self.hulls, self.cuts, self.attempts = {}, {}, {}, {}
        self.active = list(self.sources)
        self.contacts = {}
        self.errors = []
        self.time = 0.
        self.subscription = None
        self._decode = PhysicsSchemaTools.intToSdfPath
        self._stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        profiles = {n:(s,"whole") for n,s in self.sources.items()}
        if cutting:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.filter = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(DICER)).CreateFilteredPairsRel()
                self.filter_base = list(self.filter.GetTargets())
                cache = {}
                for name,species in self.sources.items():
                    prim = stage.GetPrimAtPath(ITEMS+"/"+name)
                    hull = stage.GetPrimAtPath(ITEMS+"/"+name+"/BodyCollision")
                    pts = np.asarray(hull.GetAttribute("points").Get(),dtype=float)
                    self.hulls[name] = pts
                    if species not in cache:
                        cache[species] = partition(pts)
                    self.geometry[name] = cache[species]
                    _author_pool(stage,name,species,cache[species],prim.GetAttribute("physics:mass").Get())
                    profiles.update({n:(species,"wedge") for n in split_names(name)})
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(DICER)).CreateThresholdAttr(0.)
            self._ids = {PhysicsSchemaTools.sdfPathToInt(ITEMS+"/"+n):n for n in self.sources}
            self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)
        self.profiles = profiles
        self.cooking = CookingScene(stage,profiles,water_required=water_required) if cooking else None

    def bind(self, sim_view):
        if self.cooking:
            self.cooking.bind(sim_view)
        self.views = {n:sim_view.create_rigid_body_view(ITEMS+"/"+n) for n in
                      [*self.profiles, *(["Dicer"] if self.cutting else [])]}
        if any(v.count!=1 for v in self.views.values()):
            raise RuntimeError("Missing live food or dicer body in scene")
        if self.cutting:
            for n in set(self.profiles)-set(self.sources):
                self.views[n].set_disable_gravities(np.ones(1,dtype="uint8"), IDX)
                self.views[n].set_velocities(np.zeros((1,6),dtype="f"), IDX)

    def _contacts(self, headers, points):
        try:
            for h in headers:
                if int(h.stage_id)!=self._stage_id:
                    continue
                a,b = self._ids.get(h.actor0),self._ids.get(h.actor1)
                if not (a or b):
                    continue
                key = tuple(sorted((h.collider0,h.collider1)))
                if h.type.name=="CONTACT_LOST":
                    self.contacts.pop(key,None)
                    continue
                other = str(self._decode(h.collider1 if a else h.collider0))
                board = other == BOARD or other.startswith(BOARD+"/")
                blade = other.startswith(DICER+"/Blade")
                if not (board or blade):
                    continue
                impulse = sum(np.linalg.norm(p.impulse) for p in
                    points[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                    if (a is not None and p.normal[2]>.4 or b is not None and p.normal[2]<-.4) or blade)
                if impulse > 1e-9:
                    self.contacts[key] = (a or b,"Board" if board else other.split("/")[-1],float(impulse))
                else:
                    self.contacts.pop(key,None)
        except Exception as e:
            self.errors.append(str(e))

    def _set_filter(self):
        from pxr import Usd
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            self.filter.SetTargets([*self.filter_base, *(ITEMS+"/"+n for n in self.attempts)])

    def _split(self, name, pose, tool_rotation):
        from pxr import Usd, UsdGeom
        source = self.views[name]
        velocity = source.get_velocities()[0].copy()
        # Parking isolated bodies avoids invalidating tensor views on removal.
        # PhysX runtime collision filtering also requires simulated actor handles.
        source.set_disable_gravities(np.ones(1,dtype="uint8"),IDX)
        parked = np.array([[0, 0, -60-list(FOODS).index(name), 0, 0, 0, 1]],dtype="f")
        source.set_transforms(parked,IDX)
        source.set_velocities(np.zeros((1,6),dtype="f"),IDX)
        children = split_names(name)
        rotation = Rotation.from_quat(pose[3:])
        # Orient wedge boundaries along the nearest sector of the measured blade
        # pattern about the fruit's long axis, preserving the fruit's inclination.
        blade_axis = rotation.inv().apply(tool_rotation.apply([1,0,0]))
        yaw = math.atan2(blade_axis[1],blade_axis[0])
        yaw = (yaw+math.pi/6)%(math.pi/3)-math.pi/6
        rotation = rotation*Rotation.from_rotvec([0,0,yaw])
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            UsdGeom.Imageable(self.stage.GetPrimAtPath(ITEMS+"/"+name)).MakeInvisible()
            for child,w in zip(children,self.geometry[name]):
                v = self.views[child]
                v.set_disable_gravities(np.zeros(1,dtype="uint8"),IDX)
                # Clearance for the three stainless strips present at separation.
                radial = w["center"].copy()
                radial[2] = 0
                shift = w["center"] + radial/max(np.linalg.norm(radial),1e-7)*.0025
                new = np.r_[pose[:3]+rotation.apply(shift),rotation.as_quat()]
                v.set_transforms(np.asarray([new],dtype="f"),IDX)
                vel = velocity.copy()
                vel[:3] += np.cross(velocity[3:],rotation.apply(shift))
                v.set_velocities(np.asarray([vel],dtype="f"),IDX)
                v.wake_up(IDX)
                UsdGeom.Imageable(self.stage.GetPrimAtPath(ITEMS+"/"+child)).MakeVisible()
        self.active.remove(name)
        self.active.extend(children)
        self.cuts[name] = children
        if self.cooking:
            self.cooking.clock.inherit(name,children)

    def _stroke(self, dt):
        tool = self.views["Dicer"].get_transforms()[0]
        tr = Rotation.from_quat(tool[3:])
        axis = tr.apply([0,0,1.])
        edge = tool[:3]+.001*axis
        events = []
        loads = list(self.contacts.values())
        for name in self.sources:
            if name in self.cuts:
                continue
            attempt = self.attempts.get(name)
            contacts = [(s,w) for n,s,w in loads if n==name]
            board = any(s=="Board" for s,_ in contacts)
            blades = [(s,w) for s,w in contacts if s.startswith("Blade")]
            if attempt is None and not (board and blades):
                continue
            pose = self.views[name].get_transforms()[0].copy()
            mesh = Rotation.from_quat(pose[3:]).apply(self.hulls[name]) + pose[:3]
            lo,hi = mesh.min(axis=0),mesh.max(axis=0)
            h = hi[2]-lo[2]
            err = float(np.linalg.norm(edge[:2]-(hi+lo)[:2]/2))
            aligned = err<=.014 and axis[2]>=math.cos(math.radians(13))
            if attempt is None:
                if aligned and edge[2]>hi[2]-.17*h:
                    self.attempts[name] = dict(start=float(edge[2]),start_t=self.time,height=float(h),
                                               peak_alignment_m=err,blades=sorted(s for s,_ in blades),
                                               first_impulse_Ns=float(sum(w for _,w in blades)),valid=True)
                    self._set_filter()
                continue
            if not board or not aligned:
                attempt["valid"] = False
            attempt["peak_alignment_m"] = max(err,attempt["peak_alignment_m"])
            if edge[2]>hi[2]+.004 or err>float(np.linalg.norm(hi[:2]-lo[:2]))+.074:
                del self.attempts[name]
                self._set_filter()
                continue
            travel = attempt["start"]-edge[2]
            if attempt["valid"] and travel>=.72*attempt["height"] and edge[2]<=lo[2]+.22*h:
                self._split(name,pose,tr)
                events.append(dict(parent=name,pieces=self.cuts[name],t=self.time,
                                   travel_m=float(travel), **attempt))
                del self.attempts[name]
                self._set_filter()
        return events

    def step(self, dt, *, wet_dt_s=None):
        if not math.isfinite(dt) or dt<=0:
            raise ValueError("Invalid physics timestep")
        if self.errors:
            raise RuntimeError("Cut contact stream: "+self.errors[0])
        self.time += dt
        events = self._stroke(dt) if self.cutting else []
        thermal = self.cooking.step(dt,self.active,wet_dt_s=wet_dt_s) if self.cooking else None
        return dict(cuts=dict(self.cuts),events=events,thermal=thermal,active_foods=list(self.active))

    def close(self):
        self.subscription = None
        if self.cooking:
            self.cooking.close()
