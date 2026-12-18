"""Compose a private episode or an asset diagnostic without changing source USDs."""
from pathlib import Path
import json
import math

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
KITCHEN = ROOT / "kitchen_design_v1/scene/kitchen.usda"
FRAME = "/World/KitchenFrame"
PROPS = FRAME + "/Props"
RIG = FRAME + "/BenchmarkDock"
FRIDGE = FRAME + "/KitchenCorner/Workstations/MiniFridge/Asset"
CAMERA_TEMPLATE = ROOT / ("classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1/"
                          "preflight/lab3_camera/camera_template.json")


def pose(prim, xyz, quat_xyzw):
    from pxr import Gf, UsdGeom
    matrix = Gf.Matrix4d(1)
    x, y, z, w = quat_xyzw
    matrix.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    matrix.SetTranslateOnly(Gf.Vec3d(*xyz))
    xf = UsdGeom.Xformable(prim)
    xf.MakeMatrixXform().Set(matrix)


def yaw_quat(deg):
    half = math.radians(deg) / 2
    return (0, 0, math.sin(half), math.cos(half))


def cameras(stage):
    from pxr import Gf, UsdGeom
    template = json.loads(CAMERA_TEMPLATE.read_text())
    base = Gf.Matrix4d(template["bodies"]["/World/L1Air/DemoPhysics/Base"])
    result = {}
    for name, desc in template["cameras"].items():
        cam = UsdGeom.Camera.Define(stage, RIG + "/Femto/" + name)
        local = Gf.Matrix4d(desc["matrix"]) * base.GetInverse()
        cam.MakeMatrixXform().Set(local)
        cam.CreateFocalLengthAttr(desc["focal_length"])
        cam.CreateHorizontalApertureAttr(desc["horizontal_aperture"])
        cam.CreateVerticalApertureAttr(desc["vertical_aperture"])
        cam.CreateClippingRangeAttr((.03, 20))
        result[name] = cam
    return result


def compose(stage, dock, *, robot=None, objects=None):
    from pxr import UsdGeom, UsdPhysics
    stage.SetEditTarget(stage.GetSessionLayer())
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Scene):
            stage.OverridePrim(prim.GetPath()).SetActive(False)
    mount = UsdGeom.Xform.Define(stage, RIG)
    pose(mount.GetPrim(), dock["position_m"], yaw_quat(dock["yaw_deg"]))
    if robot:
        robot_path = Path(robot).resolve(strict=True)
        robot_prim = UsdGeom.Xform.Define(stage, RIG + "/L1").GetPrim()
        if not robot_prim.GetReferences().AddReference(str(robot_path)):
            raise ValueError("Cannot reference robot: " + str(robot_path))
        from pxr import Gf
        fixed=UsdPhysics.FixedJoint(stage.GetPrimAtPath(RIG+"/L1/SDKModel/Physics/parked_base"))
        torso=stage.GetPrimAtPath(fixed.GetBody1Rel().GetTargets()[0])
        if fixed.GetBody0Rel().GetTargets():
            raise ValueError("Expected the SDK parked world anchor")
        mount_world=UsdGeom.XformCache().GetLocalToWorldTransform(torso)
        fixed.CreateLocalPos0Attr(Gf.Vec3f(mount_world.ExtractTranslation())).Set(Gf.Vec3f(mount_world.ExtractTranslation()))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(mount_world.ExtractRotationQuat()))
    for name, obj in (objects or {}).items():
        prim = stage.GetPrimAtPath(PROPS + "/" + name)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Invalid dynamic prop: " + name)
        pose(prim, obj["position_m"], obj["orientation_xyzw"])
    return cameras(stage)


def convex_round_colliders(stage):
    """Cook explicit convex hulls for dynamic analytic round solids in the private layer."""
    from pxr import Gf, UsdGeom, UsdPhysics
    converted = []
    for shape in list(stage.Traverse()):
        if not str(shape.GetPath()).startswith(PROPS+"/") or not shape.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not (shape.IsA(UsdGeom.Cylinder) or shape.IsA(UsdGeom.Cone)):
            continue
        axis = str(shape.GetAttribute("axis").Get())
        axis_id = ("X","Y","Z").index(axis)
        h = float(shape.GetAttribute("height").Get())
        r = float(shape.GetAttribute("radius").Get())
        points = []
        for top in (False,True):
            rr = 0 if top and shape.IsA(UsdGeom.Cone) else r
            count = 32 if rr else 1
            for i in range(count):
                a = 2*math.pi*i/count
                p = [0.,0.,0.]
                p[axis_id] = h/2 if top else -h/2
                p[(axis_id+1)%3],p[(axis_id+2)%3] = rr*math.cos(a),rr*math.sin(a)
                points.append(Gf.Vec3f(*p))
        faces = [list(reversed(range(32)))]
        if len(points)==64:
            faces.append(list(range(32,64)))
        for i in range(32):
            j = (i+1)%32
            faces.append([i,j,j+32,i+32] if len(points)==64 else [i,j,32])
        mesh = UsdGeom.Mesh.Define(stage,shape.GetParent().GetPath().AppendChild(shape.GetName()+"Hull"))
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.MakeMatrixXform().Set(UsdGeom.Xformable(shape).GetLocalTransformation())
        mesh.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdPhysics.CollisionAPI(shape).CreateCollisionEnabledAttr(False).Set(False)
        converted.append(str(shape.GetPath()))
    return converted


def visual_marks(stage, manifest):
    """Visible noncolliding geometry. Coordinates and colors come from the private reset."""
    from pxr import Gf, UsdGeom
    for name, region in manifest["regions"].items():
        base = FRAME+"/BenchmarkMarks/"+name
        xf = UsdGeom.Xform.Define(stage,base)
        x,y,z = region["center_m"]
        pose(xf.GetPrim(), (x,y,z+.001), yaw_quat(region["yaw_deg"]))
        w,h = region["size_m"]
        shape = region["shape"]
        if shape == "circle":
            points = [(w/2*math.cos(i*math.pi/32),h/2*math.sin(i*math.pi/32)) for i in range(65)]
        elif shape == "line":
            points = [(-w/2,0),(w/2,0)]
        elif shape == "arrow":
            points = [(-w/2,0),(w/2,0),(w/6,h/2),(w/2,0),(w/6,-h/2)]
        else:
            points = [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2),(-w/2,-h/2)]
        # A thin top-facing mesh holds its width in RTX; no collision API is attached.
        verts,counts,indices=[],[],[]
        for a,b in zip(points,points[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1]
            length=math.hypot(dx,dy)
            nx,ny=-dy/length*.0025,dx/length*.0025
            i=len(verts)
            verts.extend([(a[0]-nx,a[1]-ny,0),(b[0]-nx,b[1]-ny,0),
                          (b[0]+nx,b[1]+ny,0),(a[0]+nx,a[1]+ny,0)])
            counts.append(4)
            indices.extend(range(i,i+4))
        mesh=UsdGeom.Mesh.Define(stage,base+"/Outline")
        mesh.CreatePointsAttr(verts)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*region["color"][:3])])
    if "bottle_positive_z_collar" in manifest["reset"]["visual_overlays"]:
        band=UsdGeom.Cylinder.Define(stage,PROPS+"/WaterBottle_A/TopColorBand")
        band.CreateRadiusAttr(.0315)
        band.CreateHeightAttr(.012)
        band.AddTranslateOp().Set((0,0,.13))
        band.CreateDisplayColorAttr([(.9,.55,.02)])
