"""Independent connected kitchen/bathroom/restroom USD environment."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,os
from pxr import Gf,Sdf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,UsdUtils

ROOT=Path(__file__).resolve().parents[1];WORKSPACE=ROOT.parent


def material(stage,name,color,roughness=.5,metallic=0,opacity=1):
    mat=UsdShade.Material.Define(stage,'/World/Looks/'+name)
    shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    for key,value,kind in [('diffuseColor',Gf.Vec3f(*color),Sdf.ValueTypeNames.Color3f),('roughness',roughness,Sdf.ValueTypeNames.Float),('metallic',metallic,Sdf.ValueTypeNames.Float),('opacity',opacity,Sdf.ValueTypeNames.Float),('ior',1.45,Sdf.ValueTypeNames.Float)]:shader.CreateInput(key,kind).Set(value)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');return mat


def finish(prim,mat,collision=True):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    if collision:UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def cube(stage,path,center,size,mat,collision=True):
    obj=UsdGeom.Cube.Define(stage,path);obj.CreateSizeAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*center));obj.AddScaleOp().Set(Gf.Vec3f(*size))
    return finish(obj.GetPrim(),mat,collision)


def cylinder(stage,path,center,radius,height,mat,axis='Z',collision=True):
    obj=UsdGeom.Cylinder.Define(stage,path);obj.CreateRadiusAttr(radius);obj.CreateHeightAttr(height);obj.CreateAxisAttr(axis)
    obj.AddTranslateOp().Set(Gf.Vec3d(*center));return finish(obj.GetPrim(),mat,collision)


def lathe(stage,path,center,profile,mat,ellipse=(1,1),segments=64):
    points=[]
    for radius,z in profile:
        for i in range(segments):
            a=i*2*math.pi/segments;points.append((center[0]+ellipse[0]*radius*math.cos(a),center[1]+ellipse[1]*radius*math.sin(a),center[2]+z))
    indices=[]
    for j in range(len(profile)-1):
        for i in range(segments):
            k=(i+1)%segments;indices.extend([j*segments+i,j*segments+k,(j+1)*segments+k,(j+1)*segments+i])
    mesh=UsdGeom.Mesh.Define(stage,path);mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([4]*(len(indices)//4));mesh.CreateFaceVertexIndicesAttr(indices);mesh.CreateSubdivisionSchemeAttr('catmullClark');mesh.CreateDoubleSidedAttr(True)
    prim=finish(mesh.GetPrim(),mat);UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none');return prim


def camera(stage,name,eye,target,focal=18,up=(0,0,1),orthographic=None):
    cam=UsdGeom.Camera.Define(stage,'/World/Cameras/'+name)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(*up)).GetInverse())
    cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(22.5);cam.CreateFocalLengthAttr(focal);cam.CreateClippingRangeAttr(Gf.Vec2f(.03,100))
    if orthographic:
        cam.CreateProjectionAttr('orthographic');cam.CreateHorizontalApertureAttr(orthographic*10);cam.CreateVerticalApertureAttr(orthographic*10/1.6)


def clone_kitchen():
    source=WORKSPACE/'generated/kitchen/KitchenRoom.usdc';output=ROOT/'assets/derived/KitchenFurnishings.usda'
    stage=Usd.Stage.Open(str(source));layer=Sdf.Layer.CreateAnonymous();layer.TransferContent(stage.GetRootLayer())
    def remap(path):
        candidate=(source.parent/path).resolve();return os.path.relpath(candidate,output.parent) if candidate.is_file() else path
    UsdUtils.ModifyAssetPaths(layer,remap)
    removed=[]
    for prim in stage.GetDefaultPrim().GetChildren():
        n=prim.GetName()
        if n.startswith(('Kitchen_Wall','Kitchen_Floor','Kitchen_Ground','Kitchen_Windows','Kitchen_Light','CylinderLight','RectLight','DomeLight')) or n in ['Plane','WallCollider']:
            spec=Sdf.CreatePrimInLayer(layer,prim.GetPath());spec.active=False;removed.append(n)
    layer.Export(str(output));return source,output,removed


def main():
    layout=json.loads((ROOT/'config/layout_v1.json').read_text());output=ROOT/'scenes/three_room_v1.usda'
    if output.exists():raise FileExistsError(output)
    source,kitchen,removed=clone_kitchen()
    stage=Usd.Stage.CreateNew(str(output));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1)
    stage.SetTimeCodesPerSecond(60);stage.SetStartTimeCode(0);stage.SetEndTimeCode(600)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
    mats={k:material(stage,k,*v) for k,v in {
        'wall':((.80,.82,.79),.8), 'trim':((.31,.43,.39),.6),
        'kitchen_floor':((.57,.49,.37),.55),'hall_floor':((.45,.50,.49),.65),
        'bath_floor':((.50,.63,.65),.45),'wc_floor':((.72,.67,.56),.5),
        'grout':((.30,.35,.35),.8),'porcelain':((.88,.89,.85),.2),
        'steel':((.56,.62,.64),.19,.9),'wood':((.37,.26,.16),.5),
        'dark':((.045,.065,.07),.55),'glass':((.66,.84,.88),.08,.05,.12),
        'mirror':((.78,.83,.85),.015,1),'towel':((.73,.57,.38),.95),
        'water':((.10,.23,.25),.12),'tile':((.74,.80,.78),.36)
    }.items()}
    cube(stage,'/World/Structure/Foundation',(6,4,-.08),(12.24,8.24,.16),mats['hall_floor'])
    floorparts=[('Kitchen',(3,4),(6,8),'kitchen_floor'),('Hall',(7,4),(2,8),'hall_floor'),('Bath',(10,5.75),(4,4.5),'bath_floor'),('Restroom',(10,1.75),(4,3.5),'wc_floor')]
    for name,xy,size,mat in floorparts:
        cube(stage,'/World/Floors/'+name,(*xy,.0003),(*size,.0006),mats[mat],False)
    # Real gaps in physical wall geometry; no hidden wall spans a doorway.
    walls=[]
    def wall(name,x0,y0,x1,y1,z=1.4,height=2.8):
        center=((x0+x1)/2,(y0+y1)/2,z);size=(abs(x1-x0) or .12,abs(y1-y0) or .12,height)
        cube(stage,'/World/Structure/'+name,center,size,mats['wall']);walls.append(dict(path='/World/Structure/'+name,center=center,size=size))
        if z-height/2<.01:
            cube(stage,'/World/Trim/'+name,(center[0],center[1],.075),(size[0]+(.018 if size[0]==.12 else 0),size[1]+(.018 if size[1]==.12 else 0),.15),mats['trim'])
    wall('West',-.06,0,-.06,8);wall('East',12.06,0,12.06,8);wall('North',0,8.06,12,8.06)
    wall('SouthLeft',0,-.06,6.4,-.06);wall('SouthRight',7.6,-.06,12,-.06)
    wall('EntryLintel',6.4,-.06,7.6,-.06,2.5,.6)
    wall('KitchenWallSouth',6,0,6,1.6);wall('KitchenWallNorth',6,2.8,6,8)
    wall('KitchenDoorLintel',6,1.6,6,2.8,2.5,.6)
    wall('EastWallSouth',8,0,8,1.3);wall('EastWallMid',8,2.5,8,5.2);wall('EastWallNorth',8,6.4,8,8)
    wall('RestroomDoorLintel',8,1.3,8,2.5,2.5,.6);wall('BathDoorLintel',8,5.2,8,6.4,2.5,.6)
    wall('BathRestroomPartition',8,3.5,12,3.5)
    for i,x in enumerate([j*.5 for j in range(1,24)]):cube(stage,f'/World/FloorSeams/X{i}',(x,4,.001),( .006,8,.001),mats['grout'],False)
    for i,y in enumerate([j*.5 for j in range(1,16)]):cube(stage,f'/World/FloorSeams/Y{i}',(6,y,.001),(12,.006,.001),mats['grout'],False)
    # Each wet room has visible tile joints, authored geometry without labels.
    for room,lo,hi in [('Bath',3.5,8),('Restroom',0,3.5)]:
        cube(stage,f'/World/Rooms/{room}/TileBack',(10,7.989 if room=='Bath' else 3.43,1.1),(3.85,.018,2.2),mats['tile'])
        for i in range(1,13):cube(stage,f'/World/Rooms/{room}/TileSeamV{i}',(8+i*.3,7.975 if room=='Bath' else 3.416,1.1),(.004,.003,2.2),mats['grout'],False)
        for i in range(1,8):cube(stage,f'/World/Rooms/{room}/TileSeamH{i}',(10,7.975 if room=='Bath' else 3.416,i*.3),(3.85,.003,.004),mats['grout'],False)
    mount=UsdGeom.Xform.Define(stage,'/World/Rooms/Kitchen/Furnishings');mount.GetPrim().GetReferences().AddReference(os.path.relpath(kitchen,output.parent));mount.AddTranslateOp().Set(Gf.Vec3d(3,5.5,.02))
    frozen=0
    for prim in list(Usd.PrimRange(mount.GetPrim())):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False);frozen+=1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr('none')
    # Additional dining furniture in the expanded front half of the kitchen.
    cube(stage,'/World/Rooms/Kitchen/Dining/Top',(2.0,2,.76),(1.5,.85,.06),mats['wood'])
    for i,(dx,dy) in enumerate([(-.62,-.3),(.62,-.3),(-.62,.3),(.62,.3)]):cube(stage,f'/World/Rooms/Kitchen/Dining/Leg{i}',(2+dx,2+dy,.36),(.055,.055,.72),mats['steel'])
    for i,y in enumerate([1.15,2.85]):
        cube(stage,f'/World/Rooms/Kitchen/Chair{i}/Seat',(2,y,.44),(.45,.42,.05),mats['wood'])
        cube(stage,f'/World/Rooms/Kitchen/Chair{i}/Back',(2,y+(-.2 if i==0 else .2),.69),(.45,.045,.5),mats['wood'])
        for j,(dx,dy) in enumerate([(-.17,-.16),(.17,-.16),(-.17,.16),(.17,.16)]):cube(stage,f'/World/Rooms/Kitchen/Chair{i}/Leg{j}',(2+dx,y+dy,.21),(.03,.03,.42),mats['steel'])
    # Shower enclosure, tray, drain, plumbing and handle.
    p='/World/Rooms/Bath/Shower'
    cube(stage,p+'/Tray',(11.02,6.95,.035),(1.55,1.55,.07),mats['porcelain'])
    cylinder(stage,p+'/Drain',(11.1,7.1,.074),.055,.008,mats['steel'])
    cube(stage,p+'/GlassSide',(10.24,6.95,1.07),(.014,1.55,2),mats['glass'])
    cube(stage,p+'/GlassFront',(11.02,6.18,1.07),(1.55,.014,2),mats['glass'])
    for i,x in enumerate([10.24,11.80]):cube(stage,p+f'/Frame{i}',(x,6.18,1.08),(.025,.025,2.04),mats['steel'])
    cube(stage,p+'/TopRail',(11.02,6.18,2.09),(1.58,.03,.025),mats['steel'])
    cube(stage,p+'/Handle',(10.68,6.155,1.12),(.025,.04,.24),mats['steel'])
    cylinder(stage,p+'/Riser',(11.82,7.22,1.64),.016,1.0,mats['steel'])
    cube(stage,p+'/Arm',(11.67,7.22,2.17),(.32,.032,.032),mats['steel'])
    cylinder(stage,p+'/Head',(11.48,7.22,2.12),.14,.035,mats['steel'])
    cube(stage,p+'/Mixer',(11.84,7.22,1.1),(.08,.22,.08),mats['steel'])
    # Vanities have an actual hollow basin surface; the opening is not a cube.
    def vanity(path,xy,width=.95):
        x,y=xy;cube(stage,path+'/Cabinet',(x,y,.4),(width,.55,.8),mats['wood'])
        cube(stage,path+'/Counter',(x,y,.82),(width+.04,.59,.04),mats['porcelain'])
        lathe(stage,path+'/Basin',(x,y-.015,.83),[(.22,0),(.27,.035),(.27,.09),(.23,.095),(.21,.04),(.12,.015),(0,.015)],mats['porcelain'],ellipse=(1,.73))
        cylinder(stage,path+'/TapStem',(x,y+.20,1.0),.018,.24,mats['steel'])
        cube(stage,path+'/TapSpout',(x,y+.12,1.12),(.035,.20,.035),mats['steel'])
        for dx in [-width*.24,width*.24]:cube(stage,path+('/HandleL' if dx<0 else '/HandleR'),(x+dx,y-.286,.48),(.16,.025,.025),mats['steel'])
    vanity('/World/Rooms/Bath/Vanity',(9.15,7.57),1.4)
    cube(stage,'/World/Rooms/Bath/MirrorFrame',(9.15,7.94,1.49),(1.45,.045,.96),mats['wood'])
    cube(stage,'/World/Rooms/Bath/Mirror',(9.15,7.91,1.49),(1.36,.012,.87),mats['mirror'])
    cylinder(stage,'/World/Rooms/Bath/TowelRail',(8.18,7,1.35),.017,.7,mats['steel'],'Y')
    cube(stage,'/World/Rooms/Bath/Towel',(8.2,7,1.1),(.035,.58,.5),mats['towel'])
    # Independent WC: tank, smooth hollow bowl, seat ring, flush and paper.
    p='/World/Rooms/Restroom/Toilet';xy=(10.9,2.57)
    lathe(stage,p+'/Bowl',(*xy,0),[(.12,.02),(.14,.10),(.15,.22),(.24,.35),(.25,.41),(.215,.42),(.195,.34),(.11,.23),(.065,.18),(0,.18),(0,.02)],mats['porcelain'],ellipse=(.86,1.16))
    lathe(stage,p+'/Seat',(*xy,.425),[(.255,0),(.26,.02),(.25,.035),(.205,.035),(.20,.02),(.205,0),(.255,0)],mats['porcelain'],ellipse=(.86,1.16))
    cube(stage,p+'/Tank',(10.9,2.96,.63),(.46,.22,.46),mats['porcelain'])
    cube(stage,p+'/TankLid',(10.9,2.96,.87),(.49,.25,.035),mats['porcelain'])
    cylinder(stage,p+'/Flush',(10.9,2.96,.893),.035,.012,mats['steel'])
    cube(stage,p+'/Base',(10.9,2.72,.04),(.3,.35,.08),mats['porcelain'])
    UsdGeom.Xform.Define(stage,p).AddTranslateOp().Set(Gf.Vec3d(0,.35,0))
    vanity('/World/Rooms/Restroom/Vanity',(9.4,3.08),.85)
    cube(stage,'/World/Rooms/Restroom/Mirror',(9.4,3.40,1.4),(.8,.015,.83),mats['mirror'])
    cylinder(stage,'/World/Rooms/Restroom/Paper',(11.72,2.55,.65),.075,.14,mats['porcelain'],'X')
    cube(stage,'/World/Rooms/Restroom/PaperHolder',(11.88,2.55,.65),(.15,.12,.025),mats['steel'])
    physics=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
    dome=UsdLux.DomeLight.Define(stage,'/World/Lights/Dome');dome.CreateIntensityAttr(250)
    sun=UsdLux.DistantLight.Define(stage,'/World/Lights/Sun');sun.CreateIntensityAttr(750);sun.AddRotateXYZOp().Set(Gf.Vec3f(25,-25,-35))
    for i,xy in enumerate([(3,3),(3,6),(7,4),(10,5.7),(10,1.8)]):
        light=UsdLux.RectLight.Define(stage,f'/World/Lights/Panel{i}');light.AddTranslateOp().Set(Gf.Vec3d(*xy,2.65));light.CreateWidthAttr(1.2);light.CreateHeightAttr(.8);light.CreateIntensityAttr(500)
    camera(stage,'Overview',(-5,-8,14),(6,4,0),36)
    camera(stage,'Plan',(6,4,18),(6,4,0),20,up=(0,1,0),orthographic=14)
    camera(stage,'Kitchen',(4.8,1.5,1.55),(2.8,6.5,1.0),17)
    camera(stage,'Bathroom',(8.85,4.15,1.55),(10.45,7.05,1.05),16)
    camera(stage,'Restroom',(8.75,.75,1.45),(10.5,2.85,.65),17)
    camera(stage,'Corridor',(7,.5,1.45),(7,7.5,1.3),16)
    # Static RGB viewpoints approximate the selected chest camera height only;
    # they are not a calibrated Femto dual-stream sensor model.
    camera(stage,'KitchenRobot',(4.7,3.6,.98),(3.4,7.2,.55),18)
    camera(stage,'BathroomRobot',(9.2,5.6,.98),(10.8,7.0,.57),18)
    camera(stage,'RestroomRobot',(9.3,1.4,.98),(10.9,2.6,.53),18)
    stage.GetRootLayer().customLayerData=dict(scene_id=layout['scene_id'],scope='Independent static environment; setup metadata is not policy input',navigation_episodes=0)
    stage.GetRootLayer().Save()
    errors=[str(x) for x in stage.GetCompositionErrors()]
    assert not errors,errors
    collision=[];cache=UsdGeom.BBoxCache(0,['default','render','proxy'])
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()!=False:
            b=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not b.IsEmpty():collision.append(dict(path=str(prim.GetPath()),minimum=list(b.GetMin()),maximum=list(b.GetMax())))
    receipt=dict(scene_id=layout['scene_id'],built_at_utc=datetime.now(timezone.utc).isoformat(),scene=str(output.relative_to(WORKSPACE)),scene_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_kitchen=str(source.relative_to(WORKSPACE)),source_kitchen_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),removed_original_shell_prims=removed,frozen_asset_bodies=frozen,composition_errors=errors,room_count=3,corridor_width_m=2,door_clear_width_m=1.2,collision_prims=len(collision),robot_spawned=False,new_navigation_episodes=0)
    (ROOT/'config/build_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'config/collision_bounds.json').write_text(json.dumps(collision,indent=2)+'\n')
    (ROOT/'logs/wall_inventory.json').write_text(json.dumps(walls,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
