"""Build the graduated 250 mL measuring cup used by the shared stove station."""
from math import cos, pi, sin

from build_cookware_dicer import BODY, Layer, body, box, geometry, lathe, material_set, num, rings_mesh, vec


RADIUS = .030
FLOOR = .004
RIM = .094
GRIP = (.075, 0, .053)
OUTLET = (-.045, 0, RIM)
INITIAL_ML = 200
PORTION_ML = 80


def height(ml):
    return ml * 1e-6 / (pi * RADIUS**2)


def wall_point(angle, radius, z):
    # The upper wall narrows into a short triangular lip toward -X.
    offset = abs((angle % (2*pi)) - pi)
    flare = max(0., 1 - offset/.48) * max(0., (z-.076)/(RIM-.076))
    return (radius*cos(angle) - .012*flare, radius*sin(angle), z)


def shell(w):
    n = 96
    profile = [(.031, .002), (.033, .005), (.033, .076), (.033, RIM),
               (RADIUS, RIM), (RADIUS, .076), (RADIUS, FLOOR)]
    rings = [[wall_point(2*pi*i/n, r, z) for i in range(n)] for r, z in profile]
    rings_mesh(w, "GlassWall", rings, "Glass", caps=False)
    rim = [[wall_point(2*pi*i/n, r, z) for i in range(n)]
           for r, z in ((.0331, RIM-.0013), (.0331, RIM), (RADIUS, RIM))]
    rings_mesh(w, "PolishedRim", rim, "GlassEdge", caps=False)
    lathe(w, "Base", 0, 0, [(.0285, 0), (.032, .001), (.033, FLOOR)],
          "GlassEdge", collision=True)
    # The independent convex segments leave the mouth physically open.
    for i in range(24):
        a, b = (2*pi*j/24 for j in (i, i+1))
        for name, z0, z1 in (("Lower", FLOOR, .076), ("Lip", .076, RIM)):
            rings = [[wall_point(theta, r, z) for r, theta in
                      ((RADIUS, a), (.033, a), (.033, b), (RADIUS, b))]
                     for z in (z0, z1)]
            rings_mesh(w, f"{name}Wall{i:02}", rings, collision=True, invisible=True)


def anchor(w, name, xyz):
    with w.prim("Xform", name):
        w.line(f"double3 xformOp:translate = {vec(xyz)}")
        w.line('uniform token[] xformOpOrder = ["xformOp:translate"]')


def fill(w):
    with w.prim("Xform", "WaterFill"):
        w.line(f"double3 xformOp:translate = (0, 0, {num(FLOOR)})")
        w.line(f"double3 xformOp:scale = (1, 1, {num(height(INITIAL_ML))})")
        w.line('uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')
        lathe(w, "VolumeMesh", 0, 0, [(.0298, 0), (.0298, 1)], "Water", n=96)
        # Author separate flat normals for the liquid-air interface. Radial
        # cylinder normals on the top cap make its surface appear almost black.
        angles = [2*pi*i/96 for i in range(96)]
        rings = [[(r*cos(a),r*sin(a),z) for a in angles]
                 for r,z in ((.0298,.985), (.0298,1.004), (.0290,1.000))]
        rings_mesh(w, "MeniscusEdge", rings, "WaterEdge", caps=False)
        surface = [(x,y,1.001) for x,y,_ in rings[-1]]
        geometry(w, "Meniscus", surface, [tuple(range(96))], "WaterSurface",
                 normals=[(0,0,1)]*96)


def graduations(w):
    # Ink sits just above the outer wall. Draw the numerals in the same mesh
    # as their tick so the USDZ remains self-contained without font textures.
    segments = [((0, 2), (1, 2)), ((1, 2), (1, 1)), ((1, 1), (1, 0)),
                ((0, 0), (1, 0)), ((0, 1), (0, 0)), ((0, 2), (0, 1)),
                ((0, 1), (1, 1))]
    digits = {"0":"abcdef", "1":"bc", "2":"abdeg", "3":"abcdg", "4":"bcfg",
              "5":"acdfg", "6":"acdefg", "7":"abc", "8":"abcdefg", "9":"abcdfg"}
    # The marks are readable from both sides of the spout/handle plane.
    for side, angle in (("Front", pi/2), ("Back", -pi/2)):
        for ml in [*range(20, 241, 20), 250]:
            z = FLOOR + height(ml)
            labelled = ml in (40, 80, 120, 160, 200, 250)
            ink = "PortionInk" if ml in (80, 120) else "Ink"
            points, faces = [], []

            def stroke(x0, z0, x1, z1, width):
                length = ((x1-x0)**2 + (z1-z0)**2)**.5
                dx, dz = width/2*(z1-z0)/length, -width/2*(x1-x0)/length
                index = len(points)
                for x, zz in ((x0+dx,z0+dz), (x1+dx,z1+dz),
                              (x1-dx,z1-dz), (x0-dx,z0-dz)):
                    a = angle + x/.0333
                    points.append((.0333*cos(a), .0333*sin(a), z+zz))
                faces.append(tuple(index+j for j in range(4)))

            # Subdivide long arcs so the print stays outside the cylinder.
            start, end = (-.017, -.003) if labelled else (-.011, -.003)
            for j in range(6):
                stroke(start+(end-start)*j/6, 0, start+(end-start)*(j+1)/6, 0,
                       .0013 if labelled else .00065)
            if labelled:
                for pos, digit in enumerate(str(ml)):
                    for seg in digits[digit]:
                        (x0, y0), (x1, y1) = segments[ord(seg)-ord("a")]
                        stroke(.0005+pos*.0044+x0*.00265, (y0-1)*.00245,
                               .0005+pos*.0044+x1*.00265, (y1-1)*.00245, .00085)
            geometry(w, f"{side}{ml}mL", points, faces, ink)


def build(w):
    w.model = "MeasuringCup"
    with w.prim("Xform", w.model, BODY):
        # Fixed effective mass includes the reset water charge. The evaluator
        # separately accounts for dispensed volume.
        body(w, .315, (.005, 0, .042), (.00027, .00033, .00022))
        material_set(w, {"Glass": ((.92,.97,.98), .00,.12,.045),
                         "GlassEdge": ((.37,.67,.71), .04,.21,.59),
                         "Handle": ((.060,.23,.26), .07,.34,1),
                         "Water": ((.19,.66,.86), .00,.23,.41),
                         "WaterSurface": ((.32,.80,.92), .00,.34,.91),
                         "WaterEdge": ((.50,.91,.97), .01,.29,.92),
                         "Ink": ((.020,.047,.061), .01,.45,1),
                         "PortionInk": ((.73,.139,.027), .01,.40,1)}, .92)
        shell(w)
        for name, z in (("UpperHandleJoin", .083), ("LowerHandleJoin", .023)):
            box(w, name, (.053,0,z), (.054,.012,.010), "Handle", True, .004, .002)
        box(w, "HandleGrip", GRIP, (.013,.014,.068), "Handle", True, .004, .002)
        anchor(w, "GripCenter", GRIP)
        anchor(w, "SpoutOutlet", OUTLET)
        fill(w)
        graduations(w)
        for name, value in (("insideRadius", RADIUS), ("insideFloorZ", FLOOR), ("rimZ", RIM),
                            ("capacityMl", 250), ("initialWaterMl", INITIAL_ML), ("portionMl", PORTION_ML)):
            w.line(f"custom float kitchen:{name} = {num(value)}")
        w.line(f"custom point3f kitchen:outletCenter = {vec(OUTLET)}")
        w.line('custom vector3f kitchen:outletAxis = (-1, 0, 0)')
        w.line(f"custom point3f kitchen:gripCenter = {vec(GRIP)}")


if __name__ == "__main__":
    layer = Layer()
    with layer.prim("Xform", "Models"):
        build(layer)
    layer.write("measuring_cup.usda")
