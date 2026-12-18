"""Author the stove table's polypropylene mixing bowl and its water surface."""
from math import cos, pi, sin

from build_cookware_dicer import BODY, Layer, body, box, geometry, lathe, material_set, num, rings_mesh, vec


INNER = ((.040, .005), (.073, .055), (.073, .067))
OUTER_RIM = .081
GRIP_Y, GRIP_Z = .077, .061


def segment_ml(r0, r1, dz):
    return 1e6*pi*dz*(r0*r0+r0*r1+r1*r1)/3


def water_level(ml):
    for (r0, z0), (r1, z1) in zip(INNER, INNER[1:]):
        size = segment_ml(r0, r1, z1-z0)
        if ml <= size:
            if r1 == r0:
                return r0, z0+ml*1e-6/(pi*r0*r0)
            slope = (r1-r0)/(z1-z0)
            radius = (r0**3 + 3*slope*ml*1e-6/pi)**(1/3)
            return radius, z0+(radius-r0)/slope
        ml -= size
    return INNER[-1]


def vessel(w):
    # Foot, opaque walls and reinforced rim are one moulded polypropylene body.
    lathe(w, "Foot",0,0,[(.032,0),(.039,.001),(.041,.003),(.041,.005)],"TealPP",True,n=80)
    exterior = [(.033,.001),(.0415,.003),(.045,.0065),(.051,.014),
                (.061,.028),(.0705,.043),(.077,.054),(.0788,.058)]
    lathe(w,"MouldedExterior",0,0,exterior,"TealPP",n=96,caps=False)
    # Construct this inward-facing surface from the lip down to the floor.
    lathe(w,"MouldedInterior",0,0,list(reversed(INNER)),"PalePP",n=96,caps=False)
    lathe(w,"BowlFloor",0,0,[(.040,.0048),(.040,.005)],"PalePP",n=80,smooth=False)
    rim = [(.076,.053),(.079,.054),(.0807,.056),(.081,.058),(.081,.065),
           (.0805,.0664),(.079,.067),(.0745,.067),(.0734,.0668),(.073,.066)]
    lathe(w,"RolledRim",0,0,rim,"PalePP",n=96,caps=False)
    lathe(w,"RimStripe",0,0,[(.08105,.0595),(.08105,.0611)],
          "TealPP",n=96,caps=False)
    for ml in (120,200):
        profile=[]
        for v in (ml-3, ml+3):
            r,z=water_level(v)
            profile.append((r-.00018,z))
        lathe(w,f"Inner{ml}mL",0,0,list(reversed(profile)),"Waterline",caps=False,n=96)

    # Each convex hull covers a small sector and leaves the cavity open.
    for i in range(32):
        a,b=[2*pi*j/32 for j in (i,i+1)]
        for part,profile in (
                ("Side",[(.040,.041,.004),(.040,.044,.005),(.073,.077,.055)]),
                ("Rim",[(.073,.077,.055),(.073,.081,.057),(.073,.081,.066),(.073,.079,.067)])):
            rings=[[(r*cos(t),r*sin(t),z) for r,t in ((ri,a),(ro,a),(ro,b),(ri,b))]
                   for ri,ro,z in profile]
            rings_mesh(w,f"{part}Wall{i:02}",rings,collision=True,invisible=True)
    for name,sign in (("North",1),("South",-1)):
        center=(0,sign*GRIP_Y,GRIP_Z)
        # A pair of small planar lands is moulded flush into the thick bead.
        box(w,"RimGrip"+name,center,(.034,.009,.012),"PalePP",True,.002,.0006)
        with w.prim("Xform","GripCenter"+name):
            w.line(f"double3 xformOp:translate = {vec(center)}")
            w.line('uniform token[] xformOpOrder = ["xformOp:translate"]')


def surface(w):
    radius,z=water_level(200)
    with w.prim("Xform","WaterFill"):
        w.line(f"double3 xformOp:translate = {vec((0,0,z))}")
        w.line(f"double3 xformOp:scale = {vec((radius,radius,1))}")
        w.line('uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')
        angles=[2*pi*i/96 for i in range(96)]
        points=[(.997*cos(a),.997*sin(a),0.) for a in angles]
        geometry(w,"VolumeMesh",points,[tuple(range(len(points)))],"Water",normals=[(0,0,1)]*len(points))
        rings=[[(r*cos(a),r*sin(a),h) for a in angles]
               for r,h in ((.994,0.),(.999,.00015),(1.,.00028))]
        rings_mesh(w,"MeniscusEdge",rings,"Meniscus",caps=False)


def build(w):
    w.model="WaterBowl"
    with w.prim("Xform",w.model,BODY):
        # Fixed effective rigid mass includes 115 g of PP and the 200 g reset fill.
        body(w,.315,(0,0,.026),(.00031,.00031,.00052))
        w.line('custom token kitchen:material = "foodGradePolypropylene"')
        w.line("custom float kitchen:dryMassKg = 0.115")
        material_set(w,{"TealPP":((.075,.47,.39),0.,.54,1.),
                        "PalePP":((.83,.88,.79),0.,.53,1.),
                        "Waterline":((.32,.48,.42),.01,.40,1.),
                        "Water":((.25,.66,.82),.025,.22,.88),
                        "Meniscus":((.48,.83,.89),.02,.30,.94)},.64)
        vessel(w)
        surface(w)
        capacity=sum(segment_ml(r0,r1,z1-z0) for (r0,z0),(r1,z1) in zip(INNER,INNER[1:]))
        w.line("custom float2[] kitchen:insideProfile = ["+", ".join(vec(rz) for rz in INNER)+"]")
        for name,value in (("insideFloorZ",INNER[0][1]),("mouthRadius",INNER[-1][0]),
                           ("rimZ",INNER[-1][1]),("outsideRimRadius",OUTER_RIM),
                           ("initialWaterMl",200),("portionMl",80),("capacityMl",capacity)):
            w.line(f"custom float kitchen:{name} = {num(value)}")


if __name__ == "__main__":
    layer=Layer()
    with layer.prim("Xform","Models"):
        build(layer)
    layer.write("water_bowl.usda")
