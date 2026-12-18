"""Generate the one-hinge compact refrigerator. All lengths are SI."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAT = "/Models/Fridge/Looks/"
out=[]


def fmt(x):
    return f"{float(x):.7g}" if abs(x)>1e-9 else "0"


def tup(v):
    return "(" + ", ".join(map(fmt,v)) + ")"


def emit(s):
    out.append(s)


def transform(pos):
    return f'double3 xformOp:translate = {tup(pos)}\nuniform token[] xformOpOrder = ["xformOp:translate"]'


def surface(material):
    return f'rel material:binding = <{MAT}{material}>'


def rounded_box(name,pos,whd,r,material):
    # Rounded cuboids with analytic vertex normals. Flat central faces preserve
    # the clean enamel highlights. Corners use the surface of the fillet sphere.
    h=np.asarray(whd)*.5
    r=min(r,min(h)-1e-5)
    inner=h-r
    coords=[np.unique(np.r_[-v,np.linspace(-v,-v+r,5),np.linspace(v-r,v,5),v]) for v in h]
    pts=[];normals=[];ids=[]
    for axis in range(3):
        u,v=(axis+1)%3,(axis+2)%3
        for sign in (-1,1):
            start=len(pts)
            for a in coords[u]:
                for b in coords[v]:
                    p=np.zeros(3);p[axis]=sign*h[axis];p[u]=a;p[v]=b
                    q=np.clip(p,-inner,inner);n=p-q;n/=np.linalg.norm(n)
                    pts.append(q+r*n);normals.append(n)
            nv=len(coords[v])
            for i in range(len(coords[u])-1):
                for j in range(nv-1):
                    off=start+i*nv+j
                    face=[off,off+nv,off+nv+1,off+1]
                    ids.extend(face if sign==1 else face[::-1])
    emit(f'def Mesh "{name}" (prepend apiSchemas=["MaterialBindingAPI"]) {{\n{surface(material)}\n{transform(pos)}\n'
         + 'point3f[] points = [' + ','.join(map(tup,pts))+']\n'
         + 'normal3f[] normals = [' + ','.join(map(tup,normals))+'] (interpolation = "vertex")\n'
         + 'int[] faceVertexCounts = ['+','.join(['4']*(len(ids)//4))+']\n'
         + 'int[] faceVertexIndices = ['+','.join(map(str,ids))+']\n'
         + 'uniform token subdivisionScheme = "none"\n}')


def box_collider(name,pos,whd):
    emit(f'''def Cube "{name}" (prepend apiSchemas=["PhysicsCollisionAPI"]) {{
        double size = 1
        token purpose = "guide"
        double3 xformOp:translate = {tup(pos)}
        double3 xformOp:scale = {tup(whd)}
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:scale"]
    }}''')


def panel(name,pos,whd,rounding,material):
    rounded_box(name,pos,whd,rounding,material)
    box_collider(name+"Collision",pos,whd)


def cylinder(name,pos,diameter,length,axis,material,collide=False):
    schemas='"MaterialBindingAPI"' + (',"PhysicsCollisionAPI"' if collide else '')
    emit(f'''def Cylinder "{name}" (prepend apiSchemas=[{schemas}]) {{
        {surface(material)}
        uniform token axis = "{axis}"
        double height = {fmt(length)}
        double radius = {fmt(diameter/2)}
        float3[] extent = {cyl_extent(diameter,length,axis)}
        {transform(pos)}
    }}''')


def cyl_extent(d,l,axis):
    half=np.full(3,d/2);half["XYZ".index(axis)]=l/2
    return f"[{tup(-half)},{tup(half)}]"


def main():
    out.clear()
    emit('''#usda 1.0
(
    defaultPrim = "Models"
    upAxis = "Z"
    metersPerUnit = 1
    kilogramsPerUnit = 1
)
def Xform "Models" {
def Xform "Fridge" {
def Scope "Looks" {''')
    for name,color,rough,metal in [
        ("PearlEnamel",(.79,.81,.80),.31,.15),("DoorEnamel",(.84,.86,.84),.29,.12),
        ("Liner",(.83,.86,.83),.41,.02),("Graphite",(.031,.036,.038),.53,.02),
        ("BrushedNickel",(.55,.60,.61),.28,.76),("ShelfEdge",(.59,.68,.67),.27,.18),
        ("Shelf",(.65,.73,.72),.32,.10)]:
        phys=' (prepend apiSchemas=["PhysicsMaterialAPI"])' if name=='BrushedNickel' else ''
        emit(f'def Material "{name}"{phys} {{\ntoken outputs:surface.connect = <{MAT}{name}/Surface.outputs:surface>')
        if name=='BrushedNickel':emit('float physics:staticFriction = 0.9\nfloat physics:dynamicFriction = 0.75\nfloat physics:restitution = 0')
        emit(f'def Shader "Surface" {{\nuniform token info:id = "UsdPreviewSurface"\ncolor3f inputs:diffuseColor = {tup(color)}\nfloat inputs:roughness = {rough}\nfloat inputs:metallic = {metal}\ntoken outputs:surface\n}}\n}}')
    emit('}\ndef Xform "Case" (prepend apiSchemas=["PhysicsRigidBodyAPI","PhysicsMassAPI"]) {\nbool physics:kinematicEnabled = 1\nfloat physics:mass = 10')
    panel("LeftShell",(-.162,0,.210),(.016,.360,.407),.004,"PearlEnamel")
    panel("RightShell",(.162,0,.210),(.016,.360,.407),.004,"PearlEnamel")
    panel("TopCap",(0,0,.411),(.340,.36,.018),.007,"PearlEnamel")
    panel("Plinth",(0,0,.016),(.333,.350,.022),.005,"Graphite")
    panel("LowerLiner",(0,-.001,.039),(.310,.350,.027),.004,"Liner")
    panel("BackLiner",(0,-.170,.226),(.307,.018,.353),.005,"Liner")
    panel("Shelf",(0,-.003,.142),(.302,.309,.006),.002,"Shelf")
    rounded_box("ShelfNose",(0,.151,.139),(.302,.007,.009),.003,"ShelfEdge")
    for sign,label in [(-1,"L"),(1,"R")]:
        for j,y in enumerate([-.131,.124]):
            cylinder(f"Foot{label}{j}",(sign*.135,y,.005),.027,.010,"Z","Graphite",True)
        rounded_box("ShelfRail"+label,(sign*.147,-.004,.135),(.013,.293,.011),.003,"Liner")
    for i in range(6):
        rounded_box(f"RearCoolingRib{i}",(0,-.157,.190+i*.024),(.224,.006,.006),.002,"Liner")
    cylinder("HingeCap",(-.166,.184,.404),.015,.019,"Z","BrushedNickel")
    emit('}')
    hinge=np.array([-.166,.184,.210])
    def local(x,y,z):return np.array([x,y,z])-hinge
    emit('def Xform "Door" (prepend apiSchemas=["PhysicsRigidBodyAPI","PhysicsMassAPI"]) {\n'+transform(hinge)+'''
        float physics:mass = 1.3
        point3f physics:centerOfMass = (0.17,0.015,0)
        float3 physics:diagonalInertia = (0.018,0.030,0.013)
        quatf physics:principalAxes = (1,0,0,0)''')
    panel("DoorPanel",local(.001,.198,.211),(.330,.029,.402),.011,"DoorEnamel")
    rounded_box("Gasket",local(.001,.1835,.211),(.314,.003,.383),.0013,"Graphite")
    rounded_box("InnerLiner",local(.001,.1815,.211),(.291,.0030,.356),.0013,"Liner")
    # Face-to-rear-of-rail clearance is 35.5 mm. Posts are 123 mm apart.
    for z,label in [(.1535,"Lower"),(.2765,"Upper")]:
        cylinder("HandlePlate"+label,local(.117,.214,z),.027,.005,"Y","BrushedNickel")
        cylinder("HandlePost"+label,local(.117,.237,z),.018,.047,"Y","BrushedNickel",True)
    cylinder("HandleGrip",local(.117,.260,.215),.024,.141,"Z","BrushedNickel",True)
    emit('''}
def PhysicsRevoluteJoint "Hinge" {
    rel physics:body0 = </Models/Fridge/Case>
    rel physics:body1 = </Models/Fridge/Door>
    point3f physics:localPos0 = (-0.166, 0.184, 0.210)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot0 = (1,0,0,0)
    quatf physics:localRot1 = (1,0,0,0)
    uniform token physics:axis = "Z"
    float physics:lowerLimit = 0
    float physics:upperLimit = 102
    bool physics:collisionEnabled = 0
}
}
}''')
    (ROOT/"assets/fridge.usda").write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    main()
