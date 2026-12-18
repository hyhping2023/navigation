"""Author editable tabletop assets in metres. Each reusable model root is a rigid body with an explicit mass.

Vessel profiles use millimetres (radius, height). An outer wall and its inner
surface are revolved and joined over the lip and across the base. Collision
pieces partition this section; an entire open vessel is never convexified.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin, pi, sqrt
from pathlib import Path
from random import Random


OUT = Path(__file__).resolve().parents[1] / "assets"
TAU = 2 * pi


def number(x):
    return f"{x:.7f}".rstrip("0").rstrip(".") if abs(x) > 5e-8 else "0"


def tup(p):
    return "(" + ", ".join(number(x) for x in p) + ")"


def color(hexcode):
    channels = [int(hexcode[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in channels)


def unit(v):
    length = sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / length for x in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def smooth_normals(points, faces):
    values = [[0.0, 0.0, 0.0] for _ in points]
    for f in faces:
        area = cross(minus(points[f[1]], points[f[0]]), minus(points[f[2]], points[f[0]]))
        for i in f:
            for axis in range(3):
                values[i][axis] += area[axis]
    return [unit(v) for v in values]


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
            'def Xform "Models"',
            "{",
        ]

    def start(self, name, mass):
        self.name = name
        self.lines += [
            "",
            f'    def Xform "{name}" (',
            '        kind = "component"',
            '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
            "    )",
            "    {",
            f"        float physics:mass = {number(mass)}",
            "        bool physics:rigidBodyEnabled = true",
        ]

    def materials(self, specs, friction):
        self.lines += ['        def Scope "Looks"', "        {"]
        for name, pigment, roughness, vertex in specs:
            base = f"/Models/{self.name}/Looks/{name}"
            shade = base + "/Surface"
            self.lines += [
                f'            def Material "{name}" (',
                '                prepend apiSchemas = ["PhysicsMaterialAPI"]',
                "            )",
                "            {",
                f"                token outputs:surface.connect = <{shade}.outputs:surface>",
                f"                float physics:staticFriction = {number(friction)}",
                f"                float physics:dynamicFriction = {number(friction*.8)}",
                "                float physics:restitution = 0.035",
                '                def Shader "Surface"',
                "                {",
                '                    uniform token info:id = "UsdPreviewSurface"',
                f"                    color3f inputs:diffuseColor = {tup(color(pigment))}",
                f"                    float inputs:roughness = {number(roughness)}",
                "                    float inputs:ior = 1.46",
                "                    int inputs:useSpecularWorkflow = 0",
                "                    token outputs:surface",
            ]
            if vertex:
                self.lines.append(
                    f"                    color3f inputs:diffuseColor.connect = <{base}/Color.outputs:result>"
                )
            self.lines.append("                }")
            if vertex:
                self.lines += [
                    '                def Shader "Color"',
                    "                {",
                    '                    uniform token info:id = "UsdPrimvarReader_float3"',
                    '                    string inputs:varname = "displayColor"',
                    f"                    float3 inputs:fallback = {tup(color(pigment))}",
                    "                    float3 outputs:result",
                    "                }",
                ]
            self.lines.append("            }")
        self.lines.append("        }")

    def mesh(self, name, points, faces, mat, *, collision=False, shades=None):
        api = ["MaterialBindingAPI"]
        if collision:
            api += ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        apis = ", ".join('"' + x + '"' for x in api)
        fmt = lambda arr: ", ".join(tup(p) for p in arr)
        self.lines += [
            f'        def Mesh "{name}" (',
            f"            prepend apiSchemas = [{apis}]",
            "        )",
            "        {",
            f"            point3f[] points = [{fmt([[x*.001 for x in p] for p in points])}]",
            "            int[] faceVertexCounts = [" + ", ".join(str(len(f)) for f in faces) + "]",
            "            int[] faceVertexIndices = ["
            + ", ".join(str(i) for f in faces for i in f)
            + "]",
            '            uniform token subdivisionScheme = "none"',
        ]
        base = f"/Models/{self.name}/Looks/{mat}"
        if collision:
            self.lines += [
                '            token visibility = "invisible"',
                '            uniform token physics:approximation = "convexHull"',
                f"            rel material:binding:physics = <{base}>",
            ]
        else:
            self.lines += [
                f"            rel material:binding = <{base}>",
                "            normal3f[] normals = [" + fmt(smooth_normals(points, faces)) + "] (",
                '                interpolation = "vertex"',
                "            )",
            ]
            if shades:
                self.lines += [
                    "            color3f[] primvars:displayColor = [" + fmt(shades) + "] (",
                    '                interpolation = "vertex"',
                    "            )",
                ]
        self.lines.append("        }")

    def finish(self):
        self.lines.append("    }")

    def save(self, path):
        path.write_text("\n".join(self.lines + ["}", ""]), encoding="utf-8")


def lathe(rings, n=72, scale=1.0, *, sample=None):
    points = []
    faces = []
    rows = []
    for i, (r, z) in enumerate(rings):
        row = []
        for k in range(n if r else 1):
            a = TAU * k / n
            point = sample(i, r, z, a) if sample else (r * cos(a), scale * r * sin(a), z)
            row.append(len(points))
            points.append(point)
        rows.append(row)
    for low, high in zip(rows, rows[1:]):
        for j in range(n):
            k = (j + 1) % n
            if len(low) == 1:
                faces.append([low[0], high[k], high[j]])
            elif len(high) == 1:
                faces.append([low[j], low[k], high[0]])
            else:
                faces.append([low[j], low[k], high[k], high[j]])
    return points, faces


def ring_tube(line, radial_normals, rx, rz, sides=10):
    points = []
    faces = []
    for (x, y, z), (nx, ny) in zip(line, radial_normals):
        for i in range(sides):
            a = TAU * i / sides
            points.append((x + rx * cos(a) * nx, y + rx * cos(a) * ny, z + rz * sin(a)))
    for j in range(len(line) - 1):
        for k in range(sides):
            a = j * sides + k
            b = j * sides + (k + 1) % sides
            faces.append([a, a + sides, b + sides, b])
    faces.extend(
        [list(range(sides)), list(reversed(range((len(line) - 1) * sides, len(line) * sides)))]
    )
    return points, faces


def annular_sector(profile, a, b, scale):
    # Profile follows exterior upward and interior downward. Caps are radial planes.
    points = [(r * cos(t), scale * r * sin(t), z) for t in (a, b) for r, z in profile]
    n = len(profile)
    faces = [list(range(n)), list(reversed(range(n, 2 * n)))]
    for k in range(n):
        j = (k + 1) % n
        faces.append([k, n + k, n + j, j])
    return points, faces


@dataclass(frozen=True)
class Vessel:
    name: str
    mass: float
    outer: list
    inner: list
    lip: list
    color: str
    trim: str
    scale: float = 1.0


VESSELS = [
    Vessel(
        "Plate",
        0.095,
        [(68, 0), (73, 0.3), (77, 1.8), (83, 3), (91, 5), (102, 10.2), (111, 15.7), (114, 17.0)],
        [(68, 3), (73, 3.2), (77, 3.6), (83, 5.2), (91, 7.2), (102, 12.4), (111, 17.8), (112.2, 19.5)],
        [(115, 18.4), (115, 20.4), (114.5, 21.5), (113.7, 22), (112.7, 21.6)],
        "E7E5D8",
        "2D737D",
    ),
    Vessel(
        "WashBasin",
        0.165,
        [(58, 0), (61, 0.6), (63, 2.6), (65, 5.2), (76, 10.7),
         (83, 16), (86, 26), (89, 47), (91, 59)],
        [(57, 4), (59, 4.5), (61, 6.5), (63.5, 8.5), (74, 14.5),
         (80, 20), (83, 29), (86, 48), (88, 59.8)],
        [(94, 59), (97, 60), (98, 62), (97.8, 64), (96.5, 65),
         (92, 65), (89, 63.5), (88, 61)],
        "74AABA",
        "427887",
    ),
    Vessel(
        "BowlLarge",
        0.085,
        [(30, 0), (33, 3), (36, 8), (44, 18), (54, 28), (62, 38), (70, 52), (77, 68), (77.6, 72.2)],
        [(27, 4), (30.4, 6), (33, 10), (41, 20), (51, 30), (59, 40), (67, 54), (74, 70), (74.6, 73.5)],
        [(78.6, 72.5), (79, 73.4), (78.8, 74.8), (78, 75.7), (77, 76), (75.9, 75.7), (75.1, 75)],
        "CAD7CC",
        "638F89",
    ),
    Vessel(
        "BowlSmall",
        0.062,
        [(33, 0), (37, 3), (44, 6), (52, 10), (54.5, 14), (58, 27), (63, 43), (65.5, 57), (66, 60.7)],
        [
            (31, 3),
            (35, 5.8),
            (42, 8.8),
            (49.5, 12.5),
            (51.9, 15.7),
            (55.4, 28),
            (60.4, 44),
            (62.9, 57.5),
            (63.4, 61.2),
        ],
        [(67.1, 60.9), (67.5, 61.7), (67.3, 62.8), (66.7, 63.6), (65.8, 64), (64.8, 63.8), (64, 63.2)],
        "F0C487",
        "C08850",
    ),
]


def basin_thumb_ridges(layer):
    # Two opposed textured areas on the broad rolled lip.
    for side in (0, 1):
        for i in range(-3, 4):
            angle = side * pi + i * 0.045
            dx, dy = cos(angle), sin(angle)
            line = [(radius * dx, radius * dy, 64.95) for radius in (92.6, 96.2)]
            layer.mesh(f"ThumbRidge{side}_{i+3}", *ring_tube(line, [(-dy, dx)] * 2, 0.65, 0.45), "Plastic")


def tableware():
    layer = Layer()
    for v in VESSELS:
        layer.start(v.name, v.mass)
        layer.materials([("Plastic", v.color, 0.36, False), ("Edge", v.trim, 0.35, False)], 0.47)
        wall = [(0, v.outer[0][1])] + v.outer + v.lip + v.inner[::-1] + [(0, v.inner[0][1])]
        layer.mesh("Shell", *lathe(wall, 96, v.scale), "Plastic")
        # Slightly proud molded band on the outside of the lip, with no free edge.
        r = max(p[0] for p in v.lip)
        z = next(h for radius, h in v.lip if radius == r)
        ribbon = [
            (r + 0.035, z - 0.45),
            (r + 0.10, z - 0.16),
            (r + 0.10, z + 0.16),
            (r + 0.035, z + 0.45),
        ]
        layer.mesh("EdgeStripe", *lathe(ribbon, 96, v.scale), "Edge")
        n = 24
        layer.mesh(
            "FloorCollision",
            *lathe([(0, 0), v.outer[0], v.inner[0], (0, v.inner[0][1])], n, v.scale),
            "Plastic",
            collision=True,
        )
        # A separate convex piece per angular sector and short vertical band retains
        # the curved usable cavity. Coplanar cut faces meet on the same angular ray.
        groups = list(range(0, len(v.outer), 2))
        if groups[-1] != len(v.outer) - 1:
            groups.append(len(v.outer) - 1)
        profiles = [v.outer[a : b + 1] + v.inner[a : b + 1][::-1] for a, b in zip(groups, groups[1:])]
        profiles.append([v.outer[-1]] + v.lip + [v.inner[-1]])
        for i in range(n):
            for j, profile in enumerate(profiles):
                layer.mesh(
                    f"WallCollision{i:02}_{j}",
                    *annular_sector(profile, TAU * i / n, TAU * (i + 1) / n, v.scale),
                    "Plastic",
                    collision=True,
                )
        if v.name == "WashBasin":
            basin_thumb_ridges(layer)
        layer.finish()
    layer.save(OUT / "tableware.usda")


def cubic_profile(profile, steps=3):
    result = []
    for i in range(len(profile) - 1):
        a, b = profile[i : i + 2]
        p = profile[max(0, i - 1)]
        q = profile[min(len(profile) - 1, i + 2)]
        for k in range(steps):
            t = k / steps
            pt = [
                0.5
                * (
                    2 * x
                    + (-w + y) * t
                    + (2 * w - 5 * x + 4 * y - z) * t * t
                    + (-w + 3 * x - 3 * y + z) * t * t * t
                )
                for w, x, y, z in zip(p, a, b, q)
            ]
            result.append((max(0, pt[0]), max(0, pt[1])))
    result.append(profile[-1])
    return result


FRUIT = {
    "Tomato": (
        0.115,
        "BF3023",
        "3B6133",
        [
            (0, 0.9),
            (8, 0),
            (16, 1.8),
            (25, 7),
            (30.6, 16),
            (32.2, 27),
            (31.5, 36),
            (27.5, 44),
            (21, 48.7),
            (13, 49.6),
            (7, 47.3),
            (3, 45.9),
            (0, 45.6),
        ],
    ),
    "Apple": (
        0.165,
        "AC2922",
        "59402A",
        [
            (0, 3),
            (7, 0.9),
            (14, 0.5),
            (21, 3.8),
            (28, 10),
            (33.7, 21),
            (37.2, 35),
            (37.6, 47),
            (34.2, 57),
            (28, 63),
            (20.5, 65),
            (13.5, 63.8),
            (8.4, 60.8),
            (4.6, 56.5),
            (0, 55.7),
        ],
    ),
    "Pear": (
        0.145,
        "A5B34F",
        "665032",
        [
            (0, 1.4),
            (8, 0.15),
            (16, 1.3),
            (24, 5.7),
            (30, 14),
            (33.3, 24),
            (33, 32),
            (30.4, 42),
            (25, 53),
            (19, 63.8),
            (14, 73.8),
            (11.6, 83.5),
            (10, 89),
            (6, 91.7),
            (0, 90.3),
        ],
    ),
}


def fruit_point(name, r, z, a):
    if name == "Tomato":
        lobe = cos(6 * a + 0.24) + 0.28 * cos(3 * a - 0.7)
        radius = r * (1 + (0.007 + 0.026 * (abs(z - 25) / 25) ** 1.5) * lobe)
        return (
            radius * cos(a),
            0.97 * radius * sin(a),
            max(0, z + (0.75 if z > 38 else 0.32) * lobe * min(1, r / 12)),
        )
    if name == "Apple":
        amount = cos(5 * a + 0.25)
        radius = r * (1 + (0.008 + 0.015 * (abs(z - 31) / 31) ** 2) * amount + 0.007 * cos(2 * a - 0.7))
        return (
            0.8 * sin(z / 40) + radius * cos(a),
            0.98 * radius * sin(a),
            max(0, z + amount * min(1, r / 13) * (0.8 if z < 12 or z > 50 else 0.22)),
        )
    bend = 3 * (z / 92) ** 2
    radius = r * (1 + 0.012 * cos(3 * a + 0.12) + 0.007 * sin(5 * a - 0.6))
    return (
        bend + radius * cos(a),
        0.97 * radius * sin(a),
        max(0, z + 0.32 * cos(4 * a) * min(1, r / 15)),
    )


def skin(name, p):
    x, y, z = p
    a = atan2(y, x)
    if name == "Tomato":
        var = 0.5 + 0.25 * sin(5 * a + 0.7) + 0.15 * cos(9 * a + 0.3 * z / 15) + 0.1 * sin(z * 0.072)
        c0, c1 = "AE251D", "D94529"
    elif name == "Apple":
        # Broad red blush, with narrow longitudinal yellow-red streaks.
        var = (
            0.33
            + 0.27 * cos(a - 0.85)
            + 0.12 * (0.5 + 0.5 * cos(15 * a + 1.2 * sin(7 * a) + 0.035 * z)) ** 4
            + 0.08 * sin(4 * a - 0.032 * z)
        )
        c0, c1 = "942526", "D98446"
    else:
        var = 0.49 + 0.22 * sin(a - 0.8) + 0.19 * cos(z * 0.07 - 0.5) + 0.08 * cos(8 * a + 0.04 * z)
        c0, c1 = "8C9B45", "C9CC75"
    t = max(0, min(1, var))
    return tuple(v * (1 - t) + w * t for v, w in zip(color(c0), color(c1)))


def stem_mesh(path, radii, sides=9):
    points = []
    faces = []
    for (x, y, z), r in zip(path, radii):
        for j in range(sides):
            a = j * TAU / sides
            points.append((x + r * cos(a), y + r * sin(a), z))
    for i in range(len(radii) - 1):
        for j in range(sides):
            k = (j + 1) % sides
            faces.append([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j])
    faces += [list(reversed(range(sides))), list(range(len(points) - sides, len(points)))]
    return points, faces


def calyx(layer):
    # Five tapering, slightly curled sepals and a raised central rib.
    for index in range(5):
        angle = TAU * index / 5 + 0.19
        points = []
        faces = []
        for row, (r, w, z) in enumerate(
            [
                (1.8, 1.4, 46.7),
                (4.5, 2.4, 47.5),
                (8, 2.25, 49.7),
                (12, 1.6, 51.1),
                (16, 0.85, 51.4),
                (19.5, 0.18, 50.7),
            ]
        ):
            a = angle + 0.13 * row / 5
            for offset, raise_z in [(-w, 0), (0, 0.7 * min(1, w)), (w, 0)]:
                points.append((r * cos(a) - offset * sin(a), r * sin(a) + offset * cos(a), z + raise_z))
            if row:
                i = 3 * (row - 1)
                faces.extend([[i, i + 3, i + 4, i + 1], [i + 1, i + 4, i + 5, i + 2]])
        layer.mesh(f"Sepal{index+1}", points, faces, "Stem")


def lenticels(layer, name, profile):
    """Small epidermal pores on the pear and apple, following the actual curved skin."""
    rng = Random(278 if name == "Pear" else 892)
    surface = cubic_profile(profile, 4)
    spans = [
        (p, q) for p, q in zip(surface, surface[1:]) if min(p[0], q[0]) > 9 and min(p[1], q[1]) > 3
    ]
    weights = [0.5 * (p[0] + q[0]) * sqrt((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2) for p, q in spans]
    pts = []
    faces = []
    shades = []
    for (r0, z0), (r1, z1) in rng.choices(spans, weights=weights, k=400 if name == "Pear" else 170):
        a = rng.uniform(0, TAU)
        t = rng.random()
        r = r0 * (1 - t) + r1 * t
        z = z0 * (1 - t) + z1 * t
        p = fruit_point(name, r, z, a)
        u = unit(minus(fruit_point(name, r, z, a + 0.0002), fruit_point(name, r, z, a - 0.0002)))
        n = unit(cross(u, minus(fruit_point(name, r1, z1, a), fruit_point(name, r0, z0, a))))
        v = cross(n, u)
        rx = rng.uniform(0.12, 0.32)
        ry = rx * rng.uniform(0.65, 1.5)
        c = skin(name, p)
        accent = color("70502A" if name == "Pear" else "F5CD80")
        weight = rng.uniform(0.32, 0.63)
        pigment = tuple(x * (1 - weight) + y * weight for x, y in zip(c, accent))
        start = len(pts)
        for j in range(6):
            phase = j * TAU / 6
            pts.append(
                tuple(
                    p[i] + 0.055 * n[i] + rx * cos(phase) * u[i] + ry * sin(phase) * v[i]
                    for i in range(3)
                )
            )
            shades.append(pigment)
        faces.append(list(range(start, start + 6)))
    layer.mesh("SkinPores", pts, faces, "Skin", shades=shades)


def fruit_assets():
    layer = Layer()
    for name, (mass, pigment, stemcolor, profile) in FRUIT.items():
        layer.start(name, mass)
        layer.materials(
            [
                ("Skin", pigment, 0.32 if name != "Pear" else 0.48, True),
                ("Stem", stemcolor, 0.72, False),
            ],
            0.57,
        )
        surface = cubic_profile(profile, 4)
        pts, faces = lathe(surface, 96, sample=lambda _, r, z, a: fruit_point(name, r, z, a))
        layer.mesh("SkinSurface", pts, faces, "Skin", shades=[skin(name, p) for p in pts])
        if name in ("Apple", "Pear"):
            lenticels(layer, name, profile)
        # One smooth convex contact shell per fruit. Small stem cavities, sepals
        # and stems are cosmetic, so opposite gripper pads land on its body.
        pts, faces = lathe(profile, 24, sample=lambda _, r, z, a: fruit_point(name, r, z, a))
        layer.mesh("BodyCollision", pts, faces, "Skin", collision=True)
        if name == "Tomato":
            calyx(layer)
            path = [
                (0, 0, 45.6),
                (0.4, 0.2, 48.9),
                (1.1, 0.7, 51.9),
                (3.4, 1.4, 55.4),
                (4.2, 1.9, 57.1),
            ]
            radii = [2.8, 2.2, 1.65, 1.35, 1.1]
        elif name == "Apple":
            path = [(0.8, 0, 55.6), (1.8, 0.4, 62.3), (3.4, 1.3, 68.4), (5.4, 1.8, 74.2)]
            radii = [2.25, 1.85, 1.45, 1.12]
        else:
            path = [(2.8, 0, 89.2), (2.9, 0.5, 92.9), (3.8, 1.1, 97.1), (5.9, 1.8, 102.0)]
            radii = [2.4, 1.9, 1.5, 1.0]
        layer.mesh("Stalk", *stem_mesh(path, radii), "Stem")
        # A compact dark blossom scar closes the base dimple.
        r = 2.15 if name == "Pear" else 1.7
        z = profile[0][1] + 0.22
        layer.mesh(
            "BlossomScar",
            *lathe([(0, z + 0.16), (r, z), (r * 0.6, z - 0.09), (0, z - 0.12)], 16),
            "Stem",
        )
        layer.finish()
    layer.save(OUT / "produce.usda")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tableware()
    fruit_assets()
