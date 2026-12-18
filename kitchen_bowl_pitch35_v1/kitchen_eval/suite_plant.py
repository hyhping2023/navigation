"""Mobile L1 and contact observations for the full-kitchen evaluator."""
import json
import math
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from kitchen_eval.runner import CAMERA_TEMPLATE, DOCK, FRAME, ITEMS, ROOT
from kitchen_eval.seasoning import STATION_BODIES

L1 = DOCK + "/L1"
TORSO = L1 + "/SDKModel/Geometry/xarm_body_link0"
MOUNT = .25238759219331547


def _gfquat(rotation):
    from pxr import Gf
    x, y, z, w = rotation.as_quat().tolist()
    return Gf.Quatf(w, x, y, z)


class MobileBase:
    """A physical floating articulation restrained to SE(2) by a world D6 joint.

    Three force-limited velocity drives act on the chassis. Contacts oppose the
    applied forces. Wheel slip and wheel-motor dynamics are not represented.
    """
    def __init__(self, stage):
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema
        self.stage = stage
        cache = UsdGeom.XformCache()
        torso = stage.GetPrimAtPath(TORSO)
        world = cache.GetLocalToWorldTransform(torso)
        world_rotation = world.ExtractRotationQuat()
        quat = list(world_rotation.GetImaginary()) + [world_rotation.GetReal()]
        initial_rotation = Rotation.from_quat(quat)
        owner = stage.GetPrimAtPath(L1)
        relative = cache.GetLocalToWorldTransform(owner) * world.GetInverse()
        mount = UsdGeom.Xform.Define(stage, TORSO + "/MobilePlatform")
        mount.MakeMatrixXform().Set(relative)
        combined = str(ROOT.parent / "generated/l1_air/combined/l1_air_combined.usda")
        for name in ("Chassis", "AssemblyAdapter", "Materials"):
            old = stage.GetPrimAtPath(L1 + "/" + name)
            if not old:
                raise RuntimeError("Missing L1 assembly component " + name)
            prim = stage.OverridePrim(str(mount.GetPath()) + "/" + name)
            prim.GetReferences().AddReference(combined, "/L1AirCombined/" + name)
            old.SetActive(False)
        stage.GetPrimAtPath(L1 + "/SDKModel/Physics/parked_base").SetActive(False)
        chassis = stage.GetPrimAtPath(str(mount.GetPath()) + "/Chassis/CollisionEnvelope")
        if not chassis or not chassis.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError("Missing SDK chassis collision envelope")
        # Added mobile mass is a nominal chassis mass. Retain the original arm
        # masses and inertias. Avoid duplicate nested rigid bodies in the base.
        for p in stage.Traverse():
            if p.GetPath().HasPrefix(mount.GetPath()) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if p.GetPath().HasPrefix(mount.GetPath()) and p.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(p).CreateApproximationAttr("convexHull")
        mass = UsdPhysics.MassAPI.Apply(torso)
        original_mass = mass.GetMassAttr().Get() or 0.
        mass.CreateMassAttr(original_mass + 30.)
        original_i = mass.GetDiagonalInertiaAttr().Get() or Gf.Vec3f(0.)
        mass.CreateDiagonalInertiaAttr(original_i + Gf.Vec3f(.75,.75,1.30))
        joint = UsdPhysics.Joint.Define(stage, L1 + "/SDKModel/Physics/planar_chassis")
        joint.CreateBody1Rel().SetTargets([torso.GetPath()])
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateLocalPos0Attr(Gf.Vec3f(world.ExtractTranslation()))
        self.frame = Rotation.from_euler("y", -90., degrees=True)
        joint.CreateLocalRot0Attr(_gfquat(self.frame))
        joint.CreateLocalRot1Attr(_gfquat(initial_rotation.inv() * self.frame))
        for axis in ("transX", "rotY", "rotZ"):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(1.)
            limit.CreateHighAttr(-1.)
        self.drives = []
        for axis, damping, force in (("transY",450.,180.),("transZ",450.,180.),("rotX",2.,40.)):
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.)
            drive.CreateDampingAttr(damping)
            drive.CreateMaxForceAttr(force)
            self.drives.append(drive.CreateTargetVelocityAttr(0.))
        layout_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
        self.layout_world = layout_world
        self.inv = np.array(layout_world.GetInverse())
        q = layout_world.ExtractRotationQuat()
        self.layout_rotation = Rotation.from_quat(list(q.GetImaginary()) + [q.GetReal()])
        self.camera_parent = str(mount.GetPath())

    def pose(self, art):
        p = art.get_root_transforms()[0]
        xy = p[:3] @ self.inv[:3, :3] + self.inv[3, :3]
        rot = self.layout_rotation.inv() * Rotation.from_quat(p[3:])
        direction = rot.apply([1.,0.,0.])
        return [float(xy[0]), float(xy[1]), math.atan2(direction[1], direction[0])]

    def command(self, velocity, yaw):
        v = np.asarray(velocity, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v[:2]) > .35001 or abs(v[2]) > .80001:
            raise ValueError("Chassis velocity exceeds the public body-frame action limits")
        world = self.layout_rotation.apply(Rotation.from_euler("z", yaw).apply([*v[:2],0.]))
        local = self.frame.inv().apply(world)
        # PhysX D6 linear velocity uses frame 0 relative to frame 1;
        # twist velocity is positive about frame 0's upward X axis.
        for drive, value in zip(self.drives, [-local[1], -local[2], np.rad2deg(v[2])]):
            drive.Set(float(value))

    def camera(self):
        from pxr import Gf, UsdGeom
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab.utils import instantiate
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        spec = json.loads(CAMERA_TEMPLATE.read_text())
        desc = spec["cameras"]["RGB"]
        cam = UsdGeom.Camera.Define(self.stage, self.camera_parent + "/Femto/RGB")
        base = Gf.Matrix4d(spec["bodies"]["/World/L1Air/DemoPhysics/Base"])
        cam.MakeMatrixXform().Set(Gf.Matrix4d(desc["matrix"]) * base.GetInverse())
        cam.CreateFocalLengthAttr(desc["focal_length"])
        cam.CreateHorizontalApertureAttr(desc["horizontal_aperture"])
        cam.CreateVerticalApertureAttr(desc["vertical_aperture"])
        cam.CreateClippingRangeAttr((.03, 20))
        return instantiate(CameraCfg(prim_path=str(cam.GetPath()), width=640,height=364,
                           data_types=["rgb"],renderer_cfg=IsaacRtxRendererCfg(),spawn=None))

    def operator_camera(self):
        """Third-person camera used only for the human operator view."""
        from pxr import Gf, UsdGeom
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab.utils import instantiate
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        path = FRAME + "/OperatorCamera"
        cam = UsdGeom.Camera.Define(self.stage, path)
        eye = Gf.Vec3d(1.56, 2.55, 1.95)
        target = Gf.Vec3d(1.56, 0.92, 0.78)
        mat = Gf.Matrix4d()
        mat.SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0))
        cam.MakeMatrixXform().Set(mat.GetInverse())
        cam.CreateFocalLengthAttr(18.0)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * 364.0 / 640.0)
        cam.CreateClippingRangeAttr((.03, 20))
        return instantiate(CameraCfg(prim_path=str(cam.GetPath()), width=640,height=364,
                           data_types=["rgb"],renderer_cfg=IsaacRtxRendererCfg(),spawn=None))


def part(path):
    if path.startswith(L1+"/"):
        return "Robot"
    if "/Case/Shelf" in path:
        return "Shelf"
    if "/Stove/Trivet" in path:
        return "Trivet"
    if "/Workstations/CuttingBoard/" in path:
        return "Board"
    if "/Workstations/Sink/" in path:
        return "Sink"
    if "/Tables/" in path and "/RoundedWhiteTop" in path:
        return path.split("/Tables/")[1].split("/")[0]
    if path.startswith(ITEMS+"/"):
        return path[len(ITEMS)+1:].split("/")[0]
    return path


def finger(path):
    for side in ("left","right"):
        for pad in ("left","right"):
            if f"/xarm_{side}_{pad}_finger/" in path:
                return side, pad
    return None


class ContactSampler:
    count = 0

    def __init__(self, stage, stage_id):
        import omni.physx
        from pxr import UsdPhysics, PhysxSchema, PhysicsSchemaTools
        self.stage_id = stage_id
        self.decode = PhysicsSchemaTools.intToSdfPath
        self.cache = {}
        self.active = {}
        self.errors = []
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._collect)

    def _collect(self, headers, data, *unused):
        try:
            for h in headers:
                if int(h.stage_id) != self.stage_id:
                    continue
                key = tuple(sorted((h.collider0, h.collider1)))
                if "LOST" in str(h.type):
                    self.active.pop(key, None)
                    continue
                for k in (h.collider0,h.collider1):
                    if k not in self.cache:
                        path=str(self.decode(k))
                        self.cache[k]=(path,part(path),finger(path))
                a,b=self.cache[h.collider0],self.cache[h.collider1]
                if a[1]==b[1]:
                    continue
                self.count += 1
                loads, contacts = set(), set()
                for p in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                    if sum(v*v for v in p.impulse)<1e-18:
                        continue
                    if p.normal[2]>.35:
                        loads.add((a[1],b[1]))
                    elif p.normal[2]<-.35:
                        loads.add((b[1],a[1]))
                    if "Robot" in (a[1],b[1]):
                        r,o=(a,b) if a[1]=="Robot" else (b,a)
                        normal = None
                        if r[2] and (o[1] in STATION_BODIES or o[1] == "WaterBowl"):
                            # Point every normal from the same member of the pair
                            # regardless of PhysX collider ordering.
                            sign = 1 if a[1] == "Robot" else -1
                            normal = tuple(sign * float(v) for v in p.normal)
                        contacts.add((r[0],o[0],o[1],r[2],normal))
                self.active[key]=(loads,contacts)
        except Exception as exc:
            self.errors.append(str(exc))

    def read(self):
        if self.errors:
            raise RuntimeError(self.errors[0])
        support,touched,door,robot_hits=set(),set(),set(),set()
        fingers={}
        normals={}
        for loads,contacts in self.active.values():
            support.update(loads)
            for robot_path,path,obj,pad,normal in contacts:
                touched.add(obj)
                robot_hits.add((robot_path,path))
                if not pad:
                    continue
                side,which=pad
                if normal is not None:
                    normals.setdefault((side,obj,which),set()).add(normal)
                label = ("ear1" if "/LeftHandleColliders/" in path else "ear2" if "/RightHandleColliders/" in path else
                         "handle" if "/Door/HandleGrip" in path else "")
                fingers.setdefault((side,obj,label),set()).add(which)
        hands={s:set() for s in ("left","right")}
        ears={s:None for s in hands}
        all_pads={}
        for (side,obj,label), pads in fingers.items():
            all_pads.setdefault((side,obj),set()).update(pads)
            if len(pads)==2 and label.startswith("ear"):
                ears[side]=label
            if len(pads)==2 and label=="handle":
                door.add(side)
        for (side,obj),pads in all_pads.items():
            if len(pads) != 2:
                continue
            if (obj in STATION_BODIES or obj == "WaterBowl") and not any(
                sum(x*y for x,y in zip(a,b)) < -.25
                for a in normals.get((side,obj,"left"), ())
                for b in normals.get((side,obj,"right"), ())
            ):
                continue
            hands[side].add(obj)
        return dict(support=sorted(support), touched=sorted(touched),
                    hands={s:sorted(v) for s,v in hands.items()}, door_hands=sorted(door), pot_ears=ears,
                    robot_contacts=sorted(robot_hits))



def salt_raycast(layout_to_world):
    from omni.physx import get_physx_scene_query_interface
    scene_query = get_physx_scene_query_interface()
    def closest(point, distance):
        origin = point @ layout_to_world[:3,:3] + layout_to_world[3,:3]
        hit = scene_query.raycast_closest(tuple(origin.tolist()), (0.,0.,-1.), distance)
        if hit["hit"]:
            return str(hit["collision"]), float(hit["distance"])
        return None
    return closest


class SinkInterior:
    """Check loaded objects against the bowl opening of the actual static sink mesh."""
    def __init__(self, stage):
        from pxr import UsdGeom
        path = FRAME+"/RetainedFixtures/Workstations/Sink/Asset/Sink054_Body001"
        mesh = UsdGeom.Mesh.Get(stage, path)
        xf = UsdGeom.XformCache()
        frame = xf.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME))
        transform = np.array(xf.GetLocalToWorldTransform(mesh.GetPrim()) * frame.GetInverse())
        points = np.asarray(mesh.GetPointsAttr().Get())
        xyz = points @ transform[:3,:3] + transform[3,:3]
        faces = np.split(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()),
                         np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1])
        triangles = xyz[[[f[0],f[i],f[i+1]] for f in faces for i in range(1,len(f)-1)]]
        self.a = triangles[:,0]
        self.ab = triangles[:,1]-self.a
        self.ac = triangles[:,2]-self.a
        self.det = self.ab[:,0]*self.ac[:,1] - self.ab[:,1]*self.ac[:,0]
        lo,hi=xyz[:,:2].min(axis=0),xyz[:,:2].max(axis=0)
        # The sink back panel is taller than its lip. Measure the top face
        # around the aperture perimeter, avoiding that panel and the drain.
        edge_sites=[(x,y) for x in (.12,.30,.5,.70,.88) for y in (.014,.986)]
        heights=[self.surface(*(lo+uv*(hi-lo))) for uv in map(np.asarray,edge_sites)]
        heights=[h for h in heights if h is not None]
        if len(heights)<5:
            raise RuntimeError("Could not measure the authored sink lip")
        self.rim=float(np.median(heights))

    def surface(self,x,y):
        dx,dy = x-self.a[:,0], y-self.a[:,1]
        valid = abs(self.det)>1e-12
        u = np.divide(dx*self.ac[:,1]-dy*self.ac[:,0], self.det,
                      out=np.zeros_like(dx), where=valid)
        v = np.divide(self.ab[:,0]*dy-self.ab[:,1]*dx, self.det,
                      out=np.zeros_like(dy), where=valid)
        hit = valid & (u>=0) & (v>=0) & (u+v<=1)
        if not hit.any():
            return None
        return float(np.max((self.a[:,2]+u*self.ab[:,2]+v*self.ac[:,2])[hit]))

    @lru_cache(maxsize=256)
    def below_lip(self,x,y):
        height=self.surface(x,y)
        return height is not None and height < self.rim-.022

    def contains(self, name, pose):
        # Eight rim samples prevent a vessel bridging the sink lip from counting
        # as seated. For sensed objects besides vessels, test the loaded centre.
        radii = {"WashBasin":.098, "BowlLarge":.079, "BowlSmall":.0675, "Plate":.115, "Pot":.098}
        x,y,z = pose[:3]
        if z > self.rim-.015:
            return False
        r = radii.get(name,0.)
        angles = np.arange(8)*math.pi/4 if r else [0.]
        return all(self.below_lip(round(x+r*math.cos(a),3),round(y+r*math.sin(a),3)) for a in angles)
