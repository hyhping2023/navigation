"""Build an independent 8 x 6 m classroom with a physically hinged mini fridge."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent


def material(stage, name, color, roughness=.55, metallic=0):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def cube(stage, path, center, size, mat, collide=True):
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1.)
    obj.AddTranslateOp().Set(Gf.Vec3d(*center))
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(obj.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
    return obj.GetPrim()


def camera(stage, name, eye, target, focal=20, up=(0, 0, 1)):
    obj = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    obj.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
    obj.CreateFocalLengthAttr(focal)
    obj.CreateHorizontalApertureAttr(36.)
    obj.CreateVerticalApertureAttr(22.5)
    obj.CreateClippingRangeAttr(Gf.Vec2f(.03, 100))
    return obj


def poster_texture(path, title, subtitle, lines, color=(29, 77, 66)):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1400, 700), color)
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = lambda size: ImageFont.truetype(font_path, size)
    draw.rounded_rectangle((18, 18, 1382, 682), radius=6, outline=(176, 199, 175), width=3)
    draw.text((65, 55), title, font=font(78), fill=(244, 241, 210))
    draw.text((70, 175), subtitle, font=font(32), fill=(189, 211, 193))
    draw.line((70, 240, 1330, 240), fill=(137, 177, 153), width=3)
    for index, text in enumerate(lines):
        draw.text((78, 280 + index * 105), text, font=font(48), fill=(237, 237, 216))
    image.save(path)


def poster(stage, name, center, width, height, texture):
    x, y, z = center
    mesh = UsdGeom.Mesh.Define(stage, f"/World/Room/{name}")
    mesh.CreatePointsAttr([(x-width/2, y, z-height/2), (x+width/2, y, z-height/2),
                           (x+width/2, y, z+height/2), (x-width/2, y, z+height/2)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    mat = material(stage, name, (1, 1, 1), .8)
    shader = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + "/Surface"))
    tex = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.relpath(texture, ROOT / "scenes")))
    reader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    bind(mesh.GetPrim(), mat)


def static_subtree(prim):
    for child in list(Usd.PrimRange(prim)):
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
        if child.HasAPI(UsdPhysics.ArticulationRootAPI):
            child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if child.IsA(UsdPhysics.Joint):
            child.SetActive(False)


def reference(stage, path, source, center_xy, bottom=0, yaw=0, static=False):
    src = Usd.Stage.Open(str(source))
    if UsdGeom.GetStageUpAxis(src) != "Z":
        raise RuntimeError(f"Unexpected up-axis: {source}")
    scale = UsdGeom.GetStageMetersPerUnit(src)
    bounds = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(src.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = bounds.GetMin()*scale, bounds.GetMax()*scale
    mount = UsdGeom.Xform.Define(stage, path)
    mount.AddTranslateOp().Set(Gf.Vec3d(center_xy[0], center_xy[1], bottom))
    mount.AddRotateZOp().Set(yaw)
    model = UsdGeom.Xform.Define(stage, path + "/Asset")
    model.GetPrim().GetReferences().AddReference(os.path.relpath(source, ROOT / "scenes"))
    # Strong transform at the referenced root preserves joint-local frames while
    # converting source stage units and centering the complete asset geometry.
    xform = UsdGeom.Xformable(model)
    xform.ClearXformOpOrder()
    intrinsic = UsdGeom.Xformable(src.GetDefaultPrim()).GetLocalTransformation()
    transform = intrinsic * Gf.Matrix4d().SetScale(scale) * Gf.Matrix4d().SetTranslate(
        Gf.Vec3d(-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]))
    xform.AddTransformOp().Set(transform)
    if static:
        static_subtree(model.GetPrim())
    return model.GetPrim(), {"source": str(source), "source_units_m": scale,
                             "source_bounds_m": [list(lo), list(hi)], "world_path": path,
                             "center_xy_m": center_xy, "bottom_z_m": bottom, "yaw_deg": yaw}


def repaired_sink():
    source = WORKSPACE / "legacy_navigation/assets/lightwheel/Collected_KichenRoom/Sink054/Sink054.usd"
    output = ROOT / "assets/derived/Sink054.usda"
    output.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
    def remap(path):
        candidate = (source.parent / path).resolve()
        return os.path.relpath(candidate, output.parent) if candidate.is_file() else path
    UsdUtils.ModifyAssetPaths(layer, remap)
    invalid = layer.GetPrimAtPath("/root/Looks/particles_01")
    if invalid:
        invalid.referenceList.ClearEditsAndMakeExplicit()
        invalid.active = False
    layer.Export(str(output))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="scenes/classroom_v1.usda")
    args = parser.parse_args()
    for subdir in ["scenes", "config", "assets/generated"]:
        (ROOT / subdir).mkdir(parents=True, exist_ok=True)
    layout = json.loads((WORKSPACE / "reports/classroom_scene_plan_20261028/layout.json").read_text())
    layout["optional_student_desks"]["default_visible"] = True
    layout["status"] = "Independent classroom scene v1, six student desks; inspect run evidence for simulation status"
    (ROOT / "config/layout_v1.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2)+"\n")
    output = ROOT / args.output
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(600)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    mats = {
        "wall": material(stage, "WarmWhite", (.79, .80, .76), .85),
        "trim": material(stage, "SageTrim", (.28, .43, .40), .65),
        "floor": material(stage, "Floor", (.55, .59, .58), .45),
        "grout": material(stage, "FloorSeams", (.42, .46, .45), .8),
        "steel": material(stage, "Steel", (.43, .48, .49), .34, .8),
        "wood": material(stage, "DeskWood", (.62, .40, .20), .5),
        "blue": material(stage, "ChairBlue", (.12, .28, .38), .45),
        "dark": material(stage, "Dark", (.065, .085, .09), .6),
        "white": material(stage, "White", (.85, .87, .84), .4),
        "sky": material(stage, "WindowSky", (.48, .68, .77), .25),
    }
    cube(stage, "/World/Room/Floor", (4, 3, -.06), (8.24, 6.24, .12), mats["floor"])
    # Complete south wall with an actual 1.2 m doorway at x=0.4..1.6.
    for name, center, size in [
        ("North", (4, 6.06, 1.5), (8.24, .12, 3)),
        ("East", (8.06, 3, 1.5), (.12, 6, 3)),
        ("SouthLeft", (.2, -.06, 1.5), (.4, .12, 3)),
        ("SouthRight", (4.8, -.06, 1.5), (6.4, .12, 3)),
        ("DoorLintel", (1, -.06, 2.6), (1.2, .12, .8)),
        ("WestLower", (-.06, 3, .45), (.12, 6, .9)),
        ("WestUpper", (-.06, 3, 2.6), (.12, 6, .8)),
        ("WestFront", (-.06, 1.3, 1.55), (.12, 2.6, 1.3)),
        ("WestBack", (-.06, 5.4, 1.55), (.12, 1.2, 1.3)),
    ]:
        cube(stage, f"/World/Room/{name}", center, size, mats["wall"])
    for name, center, size in [
        ("NorthSkirting", (4, 5.985, .1), (8, .025, .2)),
        ("EastSkirting", (7.985, 3, .1), (.025, 6, .2)),
        ("WestSkirting", (.015, 3, .1), (.025, 6, .2)),
    ]:
        cube(stage, f"/World/Room/{name}", center, size, mats["trim"])
    for i in range(1, 14):
        cube(stage, f"/World/Room/FloorLines/X{i}", (i*.6, 3, .0003), (.004, 6, .0005), mats["grout"], False)
    for i in range(1, 10):
        cube(stage, f"/World/Room/FloorLines/Y{i}", (4, i*.6, .0003), (8, .004, .0005), mats["grout"], False)
    # Opaque blue outer panes are a lightweight daylight backdrop. Inside frames
    # make the west wall read as a classroom window without external dependencies.
    cube(stage, "/World/Room/WindowBackdrop", (-.08, 3.7, 1.55), (.01, 2.2, 1.3), mats["sky"], False)
    for i, y in enumerate([2.6, 3.15, 3.7, 4.25, 4.8]):
        cube(stage, f"/World/Room/WindowMullion{i}", (.015, y, 1.55), (.055, .035, 1.34), mats["white"])
    for i, z in enumerate([.9, 2.2]):
        cube(stage, f"/World/Room/WindowRail{i}", (.015, 3.7, z), (.055, 2.25, .04), mats["white"])
    cube(stage, "/World/Room/WindowSill", (.06, 3.7, .875), (.24, 2.3, .055), mats["white"])
    # Static classroom entry door, opened outward. Fridge interaction is separate.
    door_root = UsdGeom.Xform.Define(stage, "/World/Room/EntryDoor")
    door_root.AddTranslateOp().Set(Gf.Vec3d(.4, 0, 0))
    door_root.AddRotateZOp().Set(-100.)
    cube(stage, "/World/Room/EntryDoor/Panel", (.575, 0, 1.08), (1.15, .045, 2.16), mats["wood"])
    cube(stage, "/World/Room/EntryDoor/Handle", (1.02, .045, 1.02), (.14, .04, .025), mats["steel"])
    for i, x in enumerate([.375, 1.625]):
        cube(stage, f"/World/Room/DoorFrame{i}", (x, 0, 1.12), (.05, .16, 2.24), mats["white"])
    cube(stage, "/World/Room/BlackboardFrame", (5.7, 5.955, 1.73), (3.5, .07, 1.8), mats["wood"])
    board_texture = ROOT / "assets/generated/chalkboard.png"
    poster_texture(board_texture, "实践教室", "PRACTICAL CLASSROOM  /  LIFE SKILLS", ["01   清洗与整理", "02   案板操作", "03   冷藏与收纳"])
    poster(stage, "Blackboard", (5.7, 5.913, 1.73), 3.4, 1.7, board_texture)
    cube(stage, "/World/Room/ChalkTray", (5.7, 5.88, .84), (3.4, .14, .04), mats["white"])
    # Six student desks, all facing the blackboard (+Y).
    for i, (x, y) in enumerate(layout["optional_student_desks"]["centers_xy_m"]):
        prefix = f"/World/Students/Desk{i+1:02d}"
        cube(stage, prefix+"/Top", (x, y, .725), (.9, .5, .05), mats["wood"])
        for j, (dx, dy) in enumerate([(-.37, -.18), (.37, -.18), (-.37, .18), (.37, .18)]):
            cube(stage, prefix+f"/Leg{j}", (x+dx, y+dy, .35), (.032, .032, .7), mats["steel"])
        cy = y-.62
        cube(stage, prefix+"/Chair/Seat", (x, cy, .455), (.43, .43, .045), mats["blue"])
        cube(stage, prefix+"/Chair/Back", (x, cy-.20, .72), (.43, .045, .45), mats["blue"])
        for j, (dx, dy) in enumerate([(-.17, -.16), (.17, -.16), (-.17, .16), (.17, .16)]):
            cube(stage, prefix+f"/Chair/Leg{j}", (x+dx, cy+dy, .22), (.025, .025, .44), mats["steel"])
    table_source = ROOT / "assets/nvidia/table_metal_stainless_a03/simready_usd/sm_table_metal_stainless_a03_01.usd"
    fridge_source = ROOT / "assets/palatial/D00201/simready_usd/D00201.usd"
    board_source = WORKSPACE / "legacy_navigation/assets/lightwheel/Collected_KichenRoom/InteractiveAsset/SM_P_Choppingboard_01/Collected_SM_P_Choppingboard_01/SM_P_Choppingboard_01.usd"
    receipts = []
    for name, center, yaw in [("TableA", [1.75, 5.5], 0), ("TableB", [2.3, 4.25], 90)]:
        prim, receipt = reference(stage, f"/World/Workstations/{name}", table_source, center, yaw=yaw, static=True)
        # Preserve individual triangle colliders, including the lower shelf.
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("none")
        receipts.append(receipt)
    board_prim, receipt = reference(stage, "/World/Workstations/CuttingBoard", board_source, [2.3, 4.1], .852, 90, static=True)
    for child in Usd.PrimRange(board_prim):
        if child.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(child)
            UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("none")
    receipts.append(receipt)
    # Sink height is aligned by the basin rim, not by its lowest drain geometry.
    sink_source = repaired_sink()
    src = Usd.Stage.Open(str(sink_source))
    rim_z = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(src.GetPrimAtPath("/root/Sink054_Body001")).ComputeAlignedRange().GetMax()[2]
    full_lo = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(src.GetPseudoRoot()).ComputeAlignedRange().GetMin()[2]
    _, receipt = reference(stage, "/World/Workstations/Sink", sink_source, [2.3, 2.7], .85-rim_z+full_lo, 90, static=True)
    receipts.append(receipt)
    for i, (x, y) in enumerate([(2.025, 2.30), (2.575, 2.30), (2.025, 3.10), (2.575, 3.10)]):
        cube(stage, f"/World/Workstations/SinkFrame/Leg{i}", (x, y, .415), (.035, .035, .83), mats["steel"])
        cube(stage, f"/World/Workstations/SinkFrame/Foot{i}", (x, y, .015), (.065, .065, .03), mats["dark"])
    for i, (center, size) in enumerate([
        ((2.3, 2.28, .825), (.65, .04, .05)), ((2.3, 3.12, .825), (.65, .04, .05)),
        ((2., 2.7, .825), (.04, .9, .05)), ((2.60, 2.7, .825), (.04, .9, .05)),
        ((2.3, 2.30, .18), (.55, .025, .025)), ((2.3, 3.10, .18), (.55, .025, .025)),
    ]):
        cube(stage, f"/World/Workstations/SinkFrame/Beam{i}", center, size, mats["steel"])
    fridge, receipt = reference(stage, "/World/Workstations/MiniFridge", fridge_source, [1.25, 5.5], .851)
    receipts.append(receipt)
    for p in Usd.PrimRange(fridge):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(fridge)
    base = stage.GetPrimAtPath(str(fridge.GetPath())+"/body")
    transform = UsdGeom.XformCache(0).GetLocalToWorldTransform(base)
    fixed = UsdPhysics.FixedJoint.Define(stage, str(fridge.GetPath())+"/Joints/base_fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*transform.ExtractTranslation()))
    q = transform.ExtractRotationQuat()
    fixed.CreateLocalRot0Attr(Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary())))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1))
    shelf = UsdPhysics.FixedJoint.Define(stage, str(fridge.GetPath())+"/Joints/shelf_fixed")
    shelf.CreateBody0Rel().SetTargets([base.GetPath()])
    shelf.CreateBody1Rel().SetTargets([Sdf.Path(str(fridge.GetPath())+"/interior_shelf")])
    for attr in [shelf.CreateLocalPos0Attr(), shelf.CreateLocalPos1Attr()]:
        attr.Set(Gf.Vec3f(0))
    for attr in [shelf.CreateLocalRot0Attr(), shelf.CreateLocalRot1Attr()]:
        attr.Set(Gf.Quatf(1))
    hinge_path = str(fridge.GetPath())+"/Joints/door_hinge"
    drive = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(hinge_path), "angular")
    drive.CreateStiffnessAttr(8.)
    drive.CreateDampingAttr(2.)
    drive.CreateMaxForceAttr(8.)
    drive.CreateTargetPositionAttr(0.)
    dial = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(str(fridge.GetPath())+"/Joints/temp_dial_spindle"), "angular")
    dial.CreateStiffnessAttr(.1)
    dial.CreateDampingAttr(.02)
    dial.CreateMaxForceAttr(.2)
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(120)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Daylight")
    dome.CreateIntensityAttr(300)
    dome.CreateColorAttr(Gf.Vec3f(.90, .95, 1.))
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(1000)
    sun.CreateAngleAttr(1.2)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, -35, -20))
    for i, (x, y) in enumerate([(2., 1.5), (2., 4.5), (5.7, 1.5), (5.7, 4.5)]):
        light = UsdLux.RectLight.Define(stage, f"/World/Lights/Panel{i}")
        light.CreateWidthAttr(1.2)
        light.CreateHeightAttr(.45)
        light.CreateIntensityAttr(500)
        light.CreateNormalizeAttr(True)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, 2.92))
        cube(stage, f"/World/Room/LightHousing{i}", (x, y, 2.96), (1.3, .55, .06), mats["white"], False)
    camera(stage, "Classroom", (7.2, .55, 2.35), (2.6, 4.25, 1.05), 18)
    camera(stage, "Workstations", (.55, 2.7, 1.95), (1.8, 4.8, 1.0), 18)
    camera(stage, "Fridge", (.65, 4.15, 1.58), (1.28, 5.43, 1.10), 26)
    camera(stage, "Sink", (.75, 1.9, 1.65), (2.3, 2.7, .76), 25)
    camera(stage, "Overview", (4, 3, 10.2), (4, 3, 0), 27, up=(0, 1, 0))
    stage.GetRootLayer().customLayerData = {"classroom": {
        "version": "classroom-v1", "room_size_m": "8x6x3", "student_desks": 6,
        "fridge_hinge": hinge_path, "purpose": "Scene preview and fridge actuation; not a navigation evaluation"}}
    stage.GetRootLayer().Save()
    errors = [str(e) for e in stage.GetCompositionErrors()]
    receipt = {"scene": str(output), "composition_errors": errors, "assets": receipts,
               "fridge_hinge": hinge_path, "student_desks": 6,
               "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    (ROOT / "config/build_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n")
    if errors:
        raise RuntimeError(errors)
    print(json.dumps({"scene": str(output), "student_desks": 6, "composition_errors": errors}, indent=2))


if __name__ == "__main__":
    main()
