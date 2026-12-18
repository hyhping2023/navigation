"""Rebuild the cookware and handheld ring cutter layers using metres and Z-up coordinates."""

from contextlib import contextmanager
from math import cos, hypot, pi, radians, sin, sqrt
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def num(x):
    return "0" if abs(x) < 5e-9 else f"{x:.7f}".rstrip("0").rstrip(".")


def vec(v):
    return "(" + ", ".join(num(x) for x in v) + ")"


class Layer:
    def __init__(self):
        self.lines = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "Models"',
            "    metersPerUnit = 1",
            '    upAxis = "Z"',
            ")",
            "",
        ]
        self.depth = 0
        self.model = ""
        self.palette = {}

    def line(self, s):
        self.lines.append("    " * self.depth + s)

    @contextmanager
    def prim(self, kind, name, schemas=()):
        self.line(f'def {kind} "{name}"')
        if schemas:
            self.line("(")
            self.line("    prepend apiSchemas = [" + ", ".join(f'"{s}"' for s in schemas) + "]")
            self.line(")")
        self.line("{")
        self.depth += 1
        yield
        self.depth -= 1
        self.line("}")

    def write(self, filename):
        (ASSETS / filename).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def material_set(w, palette, mu):
    w.palette = palette
    with w.prim("Scope", "Looks"):
        for name, (rgb, metal, rough, opacity) in palette.items():
            path = f"/Models/{w.model}/Looks/{name}"
            with w.prim("Material", name):
                w.line(f"token outputs:surface.connect = <{path}/Shader.outputs:surface>")
                with w.prim("Shader", "Shader"):
                    w.line('uniform token info:id = "UsdPreviewSurface"')
                    w.line(f"color3f inputs:diffuseColor = {vec(rgb)}")
                    w.line(f"float inputs:metallic = {num(metal)}")
                    w.line(f"float inputs:roughness = {num(rough)}")
                    if opacity < 1:
                        w.line(f"float inputs:opacity = {num(opacity)}")
                    w.line("token outputs:surface")
        with w.prim("Material", "Contact", ["PhysicsMaterialAPI"]):
            w.line(f"float physics:staticFriction = {num(mu)}")
            w.line(f"float physics:dynamicFriction = {num(mu * .82)}")
            w.line("float physics:restitution = 0")


def body(w, mass, com=None, inertia=None, fixed=False):
    w.line("bool physics:rigidBodyEnabled = true")
    if fixed:
        w.line("bool physics:kinematicEnabled = true")
    w.line(f"float physics:mass = {num(mass)}")
    if com is not None:
        w.line(f"point3f physics:centerOfMass = {vec(com)}")
        w.line(f"float3 physics:diagonalInertia = {vec(inertia)}")
        w.line("quatf physics:principalAxes = (1, 0, 0, 0)")


def geometry(w, name, points, faces, mat=None, collision=False, invisible=False, normals=None):
    schemas = ["MaterialBindingAPI"]
    if collision:
        schemas.extend(["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"])
    with w.prim("Mesh", name, schemas):
        w.line('uniform token subdivisionScheme = "none"')
        w.line("point3f[] points = [" + ", ".join(vec(p) for p in points) + "]")
        w.line("int[] faceVertexCounts = [" + ", ".join(str(len(f)) for f in faces) + "]")
        w.line("int[] faceVertexIndices = [" + ", ".join(str(i) for f in faces for i in f) + "]")
        w.line(
            "float3[] extent = ["
            + ", ".join(vec(op(coords) for coords in zip(*points)) for op in (min, max))
            + "]"
        )
        if normals:
            w.line("normal3f[] normals = [" + ", ".join(vec(n) for n in normals) + "] (")
            w.line('    interpolation = "vertex"')
            w.line(")")
        if mat:
            w.line(f"rel material:binding = </Models/{w.model}/Looks/{mat}>")
            w.line(f"color3f[] primvars:displayColor = [{vec(w.palette[mat][0])}]")
            if w.palette[mat][3] < 1:
                w.line(f"float[] primvars:displayOpacity = [{num(w.palette[mat][3])}]")
        if invisible:
            w.line('token visibility = "invisible"')
        if collision:
            w.line("bool physics:collisionEnabled = true")
            w.line('uniform token physics:approximation = "convexHull"')
            w.line("float physxCollision:contactOffset = 0.001")
            w.line("float physxCollision:restOffset = 0")
            w.line(f"rel material:binding:physics = </Models/{w.model}/Looks/Contact>")


def rings_mesh(w, name, rings, mat=None, collision=False, invisible=False, normals=None, caps=True):
    n = len(rings[0])
    faces = [tuple(reversed(range(n)))] if caps else []
    for i in range(len(rings) - 1):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    if caps:
        faces.append(tuple(range((len(rings) - 1) * n, len(rings) * n)))
    geometry(w, name, [p for r in rings for p in r], faces, mat, collision, invisible, normals)


def rounded_rect(x, y, z, width, depth, radius):
    r = max(0.0001, min(radius, width / 2 - 0.0001, depth / 2 - 0.0001))
    points = []
    for corner, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        cx = x + sx * (width / 2 - r)
        cy = y + sy * (depth / 2 - r)
        for i in range(5):
            a = pi * (corner / 2 + i / 8)
            points.append((cx + r * cos(a), cy + r * sin(a), z))
    return points


def box(w, name, center, size, mat, collision=False, radius=0.003, bevel=0.0007):
    x, y, z = center
    width, depth, height = size
    b = min(bevel, width / 5, depth / 5, height / 4)
    bottom, top = z - height / 2, z + height / 2
    rings = [
        rounded_rect(x, y, zz, width - 2 * inset, depth - 2 * inset, max(0.0001, radius - inset))
        for zz, inset in [(bottom, b), (bottom + b, 0), (top - b, 0), (top, b)]
    ]
    rings_mesh(w, name, rings, mat, collision)


def lathe(w, name, x, y, profile, mat, collision=False, hidden=False, n=48, smooth=True, caps=True):
    rings = []
    normals = []
    for i, (r, z) in enumerate(profile):
        row = []
        prev = profile[max(0, i - 1)]
        nxt = profile[min(len(profile) - 1, i + 1)]
        dr, dz = nxt[0] - prev[0], nxt[1] - prev[1]
        length = hypot(dr, dz) or 1
        for j in range(n):
            a = 2 * pi * j / n
            row.append((x + r * cos(a), y + r * sin(a), z))
            normals.append((cos(a) * dz / length, sin(a) * dz / length, -dr / length))
        rings.append(row)
    rings_mesh(w, name, rings, mat, collision, hidden, normals if smooth else None, caps)


def norm(v):
    m = sqrt(sum(x * x for x in v))
    return tuple(x / m for x in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def swept(w, name, points, radius, mat, collision=False, hidden=False, n=12):
    rings = []
    normals = []
    for i, p in enumerate(points):
        first, last = points[max(0, i - 1)], points[min(i + 1, len(points) - 1)]
        t = norm(tuple(b - a for a, b in zip(first, last)))
        up = (0, 0, 1) if abs(t[2]) < 0.9 else (1, 0, 0)
        u = norm(cross(t, up))
        v = cross(t, u)
        ring = []
        for j in range(n):
            a = 2 * pi * j / n
            normal = tuple(cos(a) * b + sin(a) * c for b, c in zip(u, v))
            ring.append(tuple(b + radius * c for b, c in zip(p, normal)))
            normals.append(normal)
        rings.append(ring)
    rings_mesh(w, name, rings, mat, collision, hidden, normals)


def panel(w, name, cx, cy, profile, width, mat, angle=0, collision=True):
    # CCW polygon in radial-distance/height. Extrude across tangential width.
    rings = []
    for side in (-width / 2, width / 2):
        rings.append(
            [
                (cx + u * cos(angle) - side * sin(angle), cy + u * sin(angle) + side * cos(angle), z)
                for u, z in profile
            ]
        )
    # A radial/height CCW face points toward -tangent.
    rings_mesh(w, name, [list(reversed(r)) for r in rings], mat, collision)


BODY = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
COMMON = {
    "Iron": ((0.056, 0.065, 0.067), 0.45, 0.42, 1),
    "Graphite": ((0.030, 0.035, 0.038), 0.23, 0.47, 1),
    "Steel": ((0.48, 0.51, 0.50), 0.82, 0.25, 1),
    "Nickel": ((0.34, 0.35, 0.33), 0.72, 0.34, 1),
    "Rubber": ((0.026, 0.030, 0.030), 0, 0.8, 1),
    "Marker": ((0.94, 0.52, 0.12), 0.03, 0.37, 1),
}


def cassette_housing(w):
    """Stamped, vented arched door over a transverse butane cartridge."""
    cx = 0.114
    angles = [radians(a) for a in range(-90,91,10)]
    vents = [(-0.090+i*0.023,-0.080+i*0.023) for i in range(8)]
    ys = sorted([-0.129,0.129]+[y for ends in vents for y in ends])
    points = [(cx+0.054*sin(a), y, 0.052+0.043*cos(a)) for y in ys for a in angles]
    faces = []
    for row,(y0,y1) in enumerate(zip(ys,ys[1:])):
        for column,(lo,hi) in enumerate(zip(angles,angles[1:])):
            if (y0,y1) in vents and radians(-40)<(lo+hi)/2<radians(40):
                continue
            k = row*len(angles)+column
            faces.append((k,k+1,k+1+len(angles),k+len(angles)))
    geometry(w,"VentedCartridgeDoor",points,faces,"CassetteRed")
    # The cover is closed in the scene. Its collider follows the curved roof.
    ends = [[(cx+0.054*sin(a),y,0.052+0.043*cos(a)) for a in angles]
            for y in (-.129,.129)]
    rings_mesh(w,"CartridgeDoorCollider",ends,collision=True,invisible=True)
    for index,y in enumerate((-.130,.130)):
        geometry(w,f"CartridgeEndPanel{index+1}",ends[index],
                 [tuple(range(len(angles))) if index==0 else tuple(reversed(range(len(angles))))],
                 "CassetteRed")
    swept(w,"ButaneCartridge",[(cx,-.097,.054),(cx,.100,.054)],.031,"CanMetal",n=48)
    for index,y in enumerate((-.090,.084)):
        swept(w,f"CartridgeRolledRim{index+1}",[(cx,y,.054),(cx,y+.004,.054)],.032,"Nickel",n=40)
    swept(w,"CartridgeValveNeck",[(cx,-.108,.054),(cx,-.097,.054)],.011,"Brass",n=24)
    box(w,"CartridgeLockSlot",(.054,-.139,.051),(.013,.004,.034),"Graphite",False)
    box(w,"CartridgeLockStem",(.054,-.145,.040),(.007,.013,.009),"Steel",False)
    box(w,"CartridgeLockLever",(.054,-.154,.040),(.023,.012,.009),"Graphite",True)


def stove(w):
    w.model = "Stove"
    palette = dict(
        COMMON,
        CassetteRed=((0.60, 0.065, 0.038), 0.24, 0.32, 1),
        CanMetal=((0.76,0.78,0.80), 0.56, 0.30, 1),
        CookDeck=((0.53, 0.54, 0.51), 0.63, 0.31, 1),
        Recess=((0.088, 0.097, 0.09), 0.42, 0.44, 1),
        Brass=((0.49, 0.31, 0.12), 0.70, 0.30, 1),
    )
    with w.prim("Xform", "Stove", BODY):
        body(w, 2.25, (0.010, 0, 0.046), (0.014, 0.021, 0.034))
        material_set(w, palette, 0.72)
        for i, x in enumerate((-0.138, 0.138)):
            for j, y in enumerate((-0.103, 0.103)):
                lathe(
                    w,
                    f"IsolatingFoot{i}{j}",
                    x,
                    y,
                    [(0.012, 0), (0.014, 0.0025), (0.014, 0.010)],
                    "Rubber",
                    True,
                    n=20,
                )
        box(w, "BottomPan", (0, 0, 0.017), (0.331, 0.266, 0.018), "Graphite", True, 0.012, 0.002)
        box(w, "EnamelLowerCase", (0, 0, 0.034), (0.340, 0.275, 0.034), "CassetteRed", True, 0.012, 0.003)
        box(w, "BurnerSideWall", (-.055, 0, 0.057), (0.230, 0.272, 0.020), "CassetteRed", True, 0.009, 0.002)
        box(w, "StainlessCookDeck", (-.055, 0, 0.0675), (0.229, 0.273, 0.007), "CookDeck", True, 0.009, 0.001)
        box(w, "FrontControlPanel", (0.096,-.133,0.047), (.142,.010,.045), "CassetteRed", True, .005,.001)
        # Drawn metal burner well and cold crown sit below the cast supports.
        bx, by = -0.046, 0.004
        lathe(
            w,
            "PressedBurnerBowl",
            bx,
            by,
            [
                (0.096, 0.0704),
                (0.098, 0.0712),
                (0.096, 0.0737),
                (0.091, 0.0738),
                (0.086, 0.0713),
                (0.046, 0.0713),
            ],
            "Nickel",
            n=80,
        )
        lathe(
            w,
            "ColdBurnerCollar",
            bx,
            by,
            [(0.040, 0.071), (0.042, 0.073), (0.039, 0.075), (0.034, 0.079), (0.032, 0.079)],
            "Graphite",
            True,
        )
        lathe(
            w,
            "BurnerCrown",
            bx,
            by,
            [(0.031, 0.077), (0.033, 0.078), (0.034, 0.0805), (0.034, 0.083), (0.031, 0.084)],
            "Brass",
            True,
        )
        for i in range(26):
            a = i * 2 * pi / 26
            p0 = (bx + 0.0314 * cos(a), by + 0.0314 * sin(a), 0.0814)
            p1 = (bx + 0.0342 * cos(a), by + 0.0342 * sin(a), 0.0814)
            swept(w, f"CrownSlot{i:02d}", [p0, p1], 0.00092, "Recess", n=8)
        lathe(
            w,
            "BurnerCap",
            bx,
            by,
            [(0.028, 0.0825), (0.0300, 0.0837), (0.030, 0.085), (0.025, 0.0862), (0.016, 0.0866)],
            "Iron",
        )
        for i in range(4):
            a = pi / 4 + i * pi / 2
            # Flat upper shelf lies under the pot base from r=48 to 83 mm.
            panel(
                w,
                f"Trivet{i+1}",
                bx,
                by,
                [
                    (0.048, 0.093),
                    (0.075, 0.074),
                    (0.091, 0.0715),
                    (0.093, 0.078),
                    (0.085, 0.099),
                    (0.082, 0.101),
                    (0.048, 0.101),
                ],
                0.013,
                "Iron",
                a,
            )
        cassette_housing(w)
        swept(w, "DialBezel", [(0.103, -0.136, 0.044), (0.103, -0.139, 0.044)], 0.020, "Nickel", n=36)
        swept(
            w,
            "ControlKnob",
            [(0.103, -0.138, 0.044), (0.103, -0.149, 0.044)],
            0.0168,
            "Graphite",
            True,
            n=32,
        )
        box(
            w,
            "KnobPointer",
            (0.103, -0.149, 0.050),
            (0.0023, 0.0009, 0.010),
            "Marker",
            False,
            0.0007,
            0.00014,
        )
        for i in range(7):
            a = radians(15 + i * 25)
            x, z = 0.103 + 0.023 * cos(a), 0.044 + 0.023 * sin(a)
            swept(w, f"DialIndex{i+1}", [(x, -0.1375, z), (x, -0.1381, z)], 0.00085, "Steel", n=8)
        w.line('custom token kitchen:fuelSystem = "sideLoadingButaneCassette"')
        w.line("custom point3f kitchen:potBaseCenter = (-0.046, 0.004, 0.101)")


def pot(w):
    w.model = "Pot"
    with w.prim("Xform", "Pot", BODY):
        body(w, 1.15, (0, 0, 0.032), (0.00375, 0.00486, 0.00690))
        material_set(w, dict(COMMON, PorcelainIron=((0.069, 0.084, 0.081), 0.40, 0.35, 1)), 0.66)
        profile = [
            (0.072, 0),
            (0.075, 0.00046),
            (0.077, 0.00161),
            (0.082, 0.00461),
            (0.086, 0.0098),
            (0.090, 0.02075),
            (0.0935, 0.04149),
            (0.0952, 0.05763),
            (0.096, 0.06339),
            (0.098, 0.06397),
            (0.099, 0.06541),
            (0.0986, 0.06685),
            (0.096, 0.068),
            (0.094, 0.06771),
            (0.0925, 0.06627),
            (0.092, 0.06224),
            (0.091, 0.05302),
            (0.0895, 0.03976),
            (0.086, 0.01959),
            (0.082, 0.01037),
            (0.078, 0.00634),
            (0.072, 0.00461),
        ]
        lathe(w, "IronVessel", 0, 0, profile, "PorcelainIron", n=80)
        lathe(
            w,
            "RolledRim",
            0,
            0,
            [(0.0980, 0.06472), (0.0991, 0.06541), (0.0990, 0.06662), (0.0981, 0.06719)],
            "Nickel",
            n=80,
            caps=False,
        )
        with w.prim("Scope", "Colliders"):
            lathe(w, "Floor", 0, 0, [(0.074, 0), (0.076, 0.00173), (0.0755, 0.00461)], None, True, True, n=48)
            # Trapezoidal solids tile the annular wall, leaving the full central cavity open.
            wall_profile = [
                (0.073, 0.077, 0.00115),
                (0.075, 0.085, 0.00519),
                (0.083, 0.089, 0.01383),
                (0.090, 0.095, 0.04264),
                (0.092, 0.096, 0.06339),
                (0.092, 0.098, 0.06742),
            ]
            for s in range(24):
                a, b = 2 * pi * s / 24, 2 * pi * (s + 1) / 24
                for j, (lower, upper) in enumerate(zip(wall_profile, wall_profile[1:])):
                    rings = []
                    for inner, outer, z in (lower, upper):
                        rings.append(
                            [
                                (r * cos(t), r * sin(t), z)
                                for r, t in [(inner, a), (outer, a), (outer, b), (inner, b)]
                            ]
                        )
                    rings_mesh(w, f"Wall{s:02d}_{j}", rings, collision=True, invisible=True)
        for label, side in (("Left", -1), ("Right", 1)):
            pts = [
                (0.080, -0.042, 0.04553),
                (0.101, -0.043, 0.04956),
                (0.129, -0.043, 0.05244),
                (0.143, -0.041, 0.05331),
                (0.149, -0.036, 0.05359),
                (0.152, -0.026, 0.05417),
                (0.152, 0.026, 0.05417),
                (0.149, 0.036, 0.05359),
                (0.143, 0.041, 0.05331),
                (0.129, 0.043, 0.05244),
                (0.101, 0.043, 0.04956),
                (0.080, 0.042, 0.04553),
            ]
            pts = [(side * x, y, z) for x, y, z in pts]
            swept(w, label + "CastEar", pts, 0.0074, "Iron", n=16)
            with w.prim("Scope", label + "HandleColliders"):
                for i, (a, b) in enumerate(zip(pts, pts[1:])):
                    swept(w, f"Bar{i:02d}", [a, b], 0.0074, None, True, True, n=10)
            for suffix, y in (("Front", -0.042), ("Rear", 0.042)):
                swept(
                    w,
                    label + suffix + "Lug",
                    [(side * 0.080, y, 0.045), (side * 0.087, y, 0.047)],
                    0.011,
                    "Iron",
                    n=20,
                )
        w.line("custom float kitchen:mouthRadius = 0.092")
        w.line("custom float kitchen:insideFloorZ = 0.00461")


def dicer(w):
    """A handheld PP ring spanning three intersecting stainless strips."""
    w.model = "Dicer"
    outer, inner = 0.074, 0.057
    contour = [
        (outer - 0.002, 0), (outer, 0.002), (outer, 0.015),
        (outer - 0.003, 0.018), (inner + 0.003, 0.018),
        (inner, 0.015), (inner, 0.002), (inner + 0.002, 0),
    ]
    with w.prim("Xform", "Dicer", BODY):
        body(w, 0.082, (0, 0, 0.009), (0.00017, 0.00017, 0.00033))
        material_set(w, {"MintPP": ((0.13, 0.48, 0.39), 0, 0.36, 1),
                         "Stainless": ((0.77, 0.80, 0.79), 0.76, 0.25, 1)}, 0.52)
        # This profile closes on itself. Capping either end would fill the aperture.
        lathe(w, "GripRing", 0, 0, contour + [contour[0]], "MintPP", n=96, caps=False)
        with w.prim("Scope", "RimColliders"):
            for i in range(32):
                a, b = 2 * pi * i / 32, 2 * pi * (i + 1) / 32
                rings = [[(r*cos(t), r*sin(t), z) for r,t in
                          [(inner,a),(outer,a),(outer,b),(inner,b)]] for z in (0,0.018)]
                rings_mesh(w, f"Arc{i:02d}", rings, collision=True, invisible=True)
        # Three diameter strips form six open sectors and anchor in the rim.
        for i in range(3):
            angle = i*pi/3
            section = [(-0.00018,0.001), (0.00018,0.001), (0.00095,0.004),
                       (0.00095,0.013), (-0.00095,0.013), (-0.00095,0.004)]
            rings = [[(u*cos(angle)-v*sin(angle),u*sin(angle)+v*cos(angle),z)
                      for v,z in section] for u in (-inner-0.003,inner+0.003)]
            rings_mesh(w, f"Blade{i+1}", rings, "Stainless", collision=True)
        w.line("custom int kitchen:bladeCount = 3")
        w.line("custom float kitchen:openingDiameter = 0.114")


def main():
    cookware = Layer()
    with cookware.prim("Xform", "Models"):
        stove(cookware)
        pot(cookware)
    cookware.write("cookware.usda")
    cutter = Layer()
    with cutter.prim("Xform", "Models"):
        dicer(cutter)
    cutter.write("dicer.usda")


if __name__ == "__main__":
    main()
