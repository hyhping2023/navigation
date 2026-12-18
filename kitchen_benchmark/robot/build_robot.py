"""Compose the SDK bimanual physics model onto its registered, parked CAD chassis."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import usdex.core  # Loads USD from the pinned Isaac environment without launching Kit.
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
NAV = HERE.parents[1]
DERIVED = NAV / "generated/l1_air"
COMBINED = DERIVED / "combined/l1_air_combined.usda"
SRC = NAV / "legacy_navigation/assets/l1_air/l1_air_sdk_v1.2.0/publish/modules/src"
OUT = HERE / "l1_bimanual.usda"
L1 = "/L1"
SDK = L1 + "/SDKModel"
TORSO = SDK + "/Geometry/xarm_body_link0"


def main(out=OUT):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, L1).GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # Use absolute source reference while composing, then make relocatable on export.
    root.GetReferences().AddReference(str(COMBINED))
    sdk = stage.GetPrimAtPath(SDK)
    sdk.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    torso = stage.GetPrimAtPath(TORSO)
    assert torso.HasAPI(UsdPhysics.ArticulationRootAPI)
    torso.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
    torso.AddAppliedSchema("PhysxArticulationAPI")
    torso.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    torso.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)
    # The adapter and chassis intentionally overlap the bolted torso baseplate.
    base_filter = UsdPhysics.FilteredPairsAPI.Apply(torso).CreateFilteredPairsRel()
    for path in [L1 + "/AssemblyAdapter", L1 + "/Chassis/CollisionEnvelope"]:
        base_filter.AddTarget(Sdf.Path(path))
    # This body is bolted to the parked chassis for the manipulation benchmark.
    weld = UsdPhysics.FixedJoint.Define(stage, SDK + "/Physics/parked_base")
    weld.CreateBody1Rel().SetTargets([TORSO])
    weld.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.25238759219331547))
    urdf_path = DERIVED / "l1_air.urdf"
    urdf = ET.parse(urdf_path).getroot()
    for mesh in urdf.findall(".//mesh"):
        path = mesh.get("filename")
        rel = path.split("xarm_description/")[1]
        actual = SRC / "xarm_description" / rel
        assert actual.is_file(), actual
        mesh.set("filename", str(actual))
    ET.ElementTree(urdf).write(HERE / "l1_sdk_resolved.urdf", encoding="utf-8", xml_declaration=True)
    joints = {}
    for joint in urdf.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        name = joint.get("name")
        prismatic = joint.get("type") == "prismatic"
        prim = stage.GetPrimAtPath(f"{SDK}/Physics/{name}")
        limit = joint.find("limit").attrib
        factor = 1 if prismatic else 180 / math.pi
        for bound in ["lower", "upper"]:
            a = prim.GetAttribute(f"physics:{bound}Limit").Get()
            assert abs(a - factor * float(limit[bound])) < 0.0001, (name, a, limit)
        drive = UsdPhysics.DriveAPI(prim, "linear" if prismatic else "angular")
        assert abs(drive.GetMaxForceAttr().Get() - float(limit["effort"])) < 1e-4
        mimic = joint.find("mimic")
        if mimic is not None:
            source = mimic.get("joint")
            assert prim.GetRelationship("newton:mimicJoint").GetTargets() == [Sdf.Path(f"{SDK}/Physics/{source}")]
            drive.GetStiffnessAttr().Set(0)
            drive.GetDampingAttr().Set(0)
        else:
            # USD angular control is Nm/degree. URDF efforts remain unchanged.
            if prismatic:
                drive.GetStiffnessAttr().Set(3000)
                drive.GetDampingAttr().Set(30)
            else:
                axis_index = int(name[-1]) - 1
                # Reflected motor inertia is a simulator parameter. SDK link masses,
                # inertial tensors, effort bounds and joint limits stay authoritative.
                armature = [.08,.08,.05,.035,.025,.02,.02][axis_index]
                prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(armature)
                prim.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(armature)
                drive.GetStiffnessAttr().Set(math.radians([1300,1300,900,650,220,150,150][axis_index]))
                drive.GetDampingAttr().Set(math.radians([35,35,24,16,6,4,4][axis_index]))
        joints[name] = dict(unit="m" if prismatic else "rad", limits=limit,
                            axis=joint.find("axis").get("xyz"),
                            driven=mimic is None, mimic=mimic.get("joint") if mimic is not None else None)
    rigid = {p.GetName():p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert len(rigid) == 19 and len(joints) == 18
    # PhysX convex mesh instances do not consistently honor the inherited negative
    # Y scale. Bake both SDK pads into finger coordinates for identical USD and
    # cooked geometry. All four retain the source mesh and authored body paths.
    import struct
    for body in rigid.values():
        name = body.GetName()
        if not name.endswith("_finger"):
            continue
        collision = urdf.find(f"link[@name='{name}']/collision")
        mesh = collision.find("geometry/mesh")
        raw = Path(mesh.get("filename")).read_bytes()
        triangle_count = struct.unpack_from("<I",raw,80)[0]
        assert len(raw) == 84 + triangle_count*50
        scales = [float(x) for x in mesh.get("scale").split()]
        offset = [float(x) for x in collision.find("origin").get("xyz").split()]
        assert all(float(x)==0 for x in collision.find("origin").get("rpy").split())
        vertices = {}
        indices = []
        for it in range(triangle_count):
            coords = struct.unpack_from("<9f", raw, 84 + it*50 + 12)
            order = [0,2,1] if math.prod(scales)<0 else [0,1,2]
            for corner in order:
                xyz = tuple(offset[d]+scales[d]*coords[3*corner+d] for d in range(3))
                indices.append(vertices.setdefault(xyz,len(vertices)))
        parent = stage.GetPrimAtPath(body.GetPath().AppendChild(name+"_collision"))
        parent.SetInstanceable(False)
        inherited = list(parent.GetChildren())
        assert len(inherited) == 1 and inherited[0].IsA(UsdGeom.Mesh)
        for original in inherited:
            stage.OverridePrim(original.GetPath()).SetActive(False)
        UsdGeom.Xformable(parent).SetXformOpOrder([])
        baked = UsdGeom.Mesh.Define(stage,parent.GetPath().AppendChild("Pad"))
        baked.CreatePointsAttr(list(vertices))
        baked.CreateFaceVertexIndicesAttr(indices)
        baked.CreateFaceVertexCountsAttr([3]*triangle_count)
        baked.CreateSubdivisionSchemeAttr("none")
        baked.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(baked.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(baked.GetPrim()).CreateApproximationAttr("convexHull")
    tcps = {}
    for side in ["left", "right"]:
        prefix = f"xarm_{side}_"
        wrist = rigid[prefix + "link7"]
        hand = UsdGeom.Xform.Define(stage, wrist.GetPath().AppendChild(prefix + "hand"))
        hand.AddTranslateOp().Set((0, 0, 0.1001))
        tcp = UsdGeom.Xform.Define(stage, hand.GetPath().AppendChild(prefix + "hand_tcp"))
        tcp.AddTranslateOp().Set((0, 0, 0.08))
        tcps[side] = str(tcp.GetPath())
    # The importer merges the wrist with the hand and torso with shoulder links.
    def fused(name):
        if name.endswith("_hand"):
            name = name.removesuffix("hand") + "link7"
        if name.endswith("_link0"):
            name = "xarm_body_link0"
        return rigid[name]
    srdf = SRC / "xarm_ros2/xarm_bimanual_moveit_config/config/xarm_bimanual.srdf"
    for pair in ET.parse(srdf).findall("disable_collisions"):
        # The convexified SDK link5/hand shells overlap through the wrist assembly.
        # SDK declares their same-arm pair "Never"; unrestricted cross-arm pairs
        # and other non-adjacent links still report physical contact.
        names = {pair.get("link1"), pair.get("link2")}
        fused_wrist = any(names in ({f"xarm_{side}_link5",f"xarm_{side}_link7"},
                                    {f"xarm_{side}_link5",f"xarm_{side}_hand"})
                          for side in ("left","right"))
        if pair.get("reason") != "Adjacent" and not (fused_wrist and pair.get("reason") == "Never"):
            continue
        a, b = (fused(pair.get(key)) for key in ["link1", "link2"])
        if a != b:
            UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())
    prims = Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
    colliders = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    for body in rigid.values():
        assert any(p.startswith(str(body.GetPath()) + "/" + body.GetName() + "_collision/") for p in colliders), body.GetPath()
    txt = stage.GetRootLayer().ExportToString().replace(str(COMBINED), os.path.relpath(COMBINED, HERE))
    temporary = out.with_suffix(".usda.tmp")
    temporary.write_text(txt)
    os.replace(temporary,out)
    verify = Usd.Stage.Open(str(out))
    assert verify.GetPrimAtPath(TORSO).HasAPI(UsdPhysics.RigidBodyAPI)
    record = dict(asset=str(out), articulation=TORSO, tcps=tcps, joints=joints,
                  collision_paths=colliders, rigid_links={k:str(v.GetPath()) for k,v in rigid.items()},
                  urdf_sha256=hashlib.sha256(urdf_path.read_bytes()).hexdigest())
    (HERE / ("asset.json" if out==OUT else out.stem+".json")).write_text(json.dumps(record, indent=2))
    print(len(rigid), "rigid bodies,", len(joints), "joints,", len(colliders), "colliders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    main(args.out.resolve())
