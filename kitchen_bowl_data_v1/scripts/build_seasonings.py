"""Build the loose seasoning props in metres. Object roots match layout.json."""
from math import cos, hypot, pi, sin

from build_cookware_dicer import (
    BODY, Layer, body, box, geometry, lathe, material_set, rings_mesh, swept,
)


def tray(w):
    w.model = "SeasoningTray"
    with w.prim("Xform", w.model, BODY):
        body(w, .24, (0, 0, .0075), (.0022, .00088, .0030))
        material_set(w, {"Enamel": ((.16, .34, .31), .10, .30, 1),
                         "Edge": ((.077, .19, .17), .08, .31, 1)}, .68)
        box(w, "Base", (0, 0, .003), (.190, .306, .006), "Enamel", True, .008)
        for name, sign in (("West", -1), ("East", 1)):
            box(w, name + "Wall", (sign*.0925, 0, .015), (.005, .305, .022),
                "Enamel", True, .0018)
        for name, sign in (("South", -1), ("North", 1)):
            box(w, name + "Wall", (0, sign*.1505, .015), (.183, .005, .022),
                "Enamel", True, .0018)
        for sign, end in ((-1, "South"), (1, "North")):
            box(w, end + "RolledEdge", (0, sign*.1505, .025), (.185, .005, .002),
                "Edge", False, .0015)
        w.line("custom float2 kitchen:insideHalfSize = (0.090, 0.148)")
        w.line("custom float kitchen:insideFloorZ = 0.006")
        w.line("custom float kitchen:rimZ = 0.026")


def shaker_top(w):
    """A stamped metal disk with seven open perforations and a dark recess."""
    lathe(w, "CapSkirt", 0, 0, [(.020, .084), (.023, .086), (.023, .099),
                                 (.021, .105)], "Steel", caps=False)
    lathe(w, "Recess", 0, 0, [(.020, .101), (.020, .102)], "Shadow")
    # Each sector joins the outer edge to the central hole and has one more
    # hole of its own. The aperture walls descend to the recessed interior.
    points, faces = [], []
    for i in range(6):
        theta = i*pi/3
        angles = [theta + (j/12 - .5)*pi/3 for j in range(13)]
        outline = [(r*cos(a), r*sin(a)) for r, arc in
                   [(.021, angles), (.0021, reversed(angles))] for a in arc]
        cx, cy = .012*cos(theta), .012*sin(theta)
        port = [(cx + .0022*(x-cx)/hypot(x-cx, y-cy),
                 cy + .0022*(y-cy)/hypot(x-cx, y-cy)) for x, y in outline]
        index, n = len(points), len(outline)
        for contour, z in ((outline, .105), (port, .105), (port, .102)):
            points.extend((x, y, z) for x, y in contour)
        for j in range(n):
            a, b = index+j, index+(j+1)%n
            faces.extend([(a, b, b+n, a+n), (a+n, b+n, b+2*n, a+2*n)])
    geometry(w, "PerforatedCrown", points, faces, "Steel")
    with w.prim("Xform", "Outlet"):
        w.line("double3 xformOp:translate = (0, 0, 0.105)")
        w.line('uniform token[] xformOpOrder = ["xformOp:translate"]')


def shaker(w):
    w.model = "SaltShaker"
    with w.prim("Xform", w.model, BODY):
        body(w, .12, (0, 0, .043), (.000105, .000105, .000033))
        material_set(w, {"Porcelain": ((.90, .86, .72), .01, .25, 1),
                         "Glaze": ((.045, .15, .17), .02, .31, 1),
                         "Steel": ((.56, .61, .60), .80, .27, 1),
                         "Shadow": ((.065, .06, .046), 0, .76, 1)}, .68)
        lathe(w, "Body", 0, 0, [(.020, 0), (.023, .0018), (.024, .004),
                                 (.024, .061), (.023, .067), (.0185, .077),
                                 (.0185, .085)], "Porcelain", True)
        for i, z in enumerate((.011, .014)):
            lathe(w, f"GlazeBand{i+1}", 0, 0, [(.0241, z), (.0241, z+.0009)],
                  "Glaze", caps=False)
        # A glazed S faces the accessible table edge (+X).
        yz = [(.005, .050), (.003, .052), (-.002, .052), (-.005, .050),
              (-.005, .047), (-.002, .045), (.003, .044), (.005, .042),
              (.005, .039), (.002, .037), (-.003, .037), (-.005, .039)]
        swept(w, "SaltMark", [((.024**2-y*y)**.5, y, z) for y, z in yz],
              .0008, "Glaze", n=8)
        # A convex cap collider supports the shaker upside down. The small
        # perforations in its render mesh mark the seasoning discharge point.
        lathe(w, "CapCollider", 0, 0, [(.020, .084), (.023, .086),
                                         (.023, .099), (.021, .105)], None, True, True)
        shaker_top(w)
        w.line("custom point3f kitchen:outletCenter = (0, 0, 0.105)")
        w.line("custom vector3f kitchen:outletAxis = (0, 0, 1)")


def jar(w):
    w.model = "SugarJar"
    with w.prim("Xform", w.model, BODY):
        body(w, .22, (0, 0, .018), (.00037, .00037, .00060))
        material_set(w, {"Glass": ((.63, .81, .78), .0, .12, .24),
                         "GlassEdge": ((.35, .60, .55), .02, .20, .62)}, .62)
        lathe(w, "Floor", 0, 0, [(.065, 0), (.069, .0015), (.069, .004)],
              "GlassEdge", True)
        contour = [(.069, .002), (.070, .005), (.070, .047), (.0698, .049),
                   (.069, .050), (.066, .050), (.065, .049), (.065, .004)]
        lathe(w, "GlassWall", 0, 0, contour, "Glass", caps=False, n=72)
        lathe(w, "FirePolishedRim", 0, 0, [(.0701, .047), (.0701, .049),
                                            (.069, .050), (.066, .050), (.065, .049)],
              "GlassEdge", caps=False, n=72)
        # Each convex wedge occupies only its section of glass. A single hull
        # around the cylinder would close the opening to the fingers and cubes.
        for i in range(32):
            a, b = (2*pi*j/32 for j in (i, i+1))
            rings = [[(r*cos(t), r*sin(t), z) for r, t in
                      ((.065, a), (.070, a), (.070, b), (.065, b))]
                     for z in (.003, .050)]
            rings_mesh(w, f"Wall{i:02d}", rings, collision=True, invisible=True)
        w.line("custom float kitchen:insideFloorZ = 0.004")
        w.line("custom float kitchen:mouthZ = 0.050")
        w.line("custom float kitchen:mouthRadius = 0.065")


def lid(w):
    w.model = "SugarLid"
    with w.prim("Xform", w.model, BODY):
        body(w, .100, (0, 0, .006), (.00013, .00014, .00024))
        material_set(w, {"Bamboo": ((.49, .258, .098), .0, .44, 1),
                         "Bronze": ((.27, .14, .062), .52, .30, 1),
                         "Grip": ((.17, .077, .031), .03, .42, 1)}, .70)
        lathe(w, "Seat", 0, 0, [(.070, 0), (.072, .0016),
                                 (.072, .0052), (.070, .007)], "Bamboo", True)
        # A shallow locating lip allows the lid to seat with several mm of
        # play. Its exterior is bevelled to guide the lid during replacement.
        lathe(w, "LocatingLip", 0, 0, [(.058, -.004), (.060, -.002),
                                        (.060, 0)], "Bamboo", True)
        for name, sign in (("Left", -1), ("Right", 1)):
            box(w, name + "Post", (.024*sign, 0, .016), (.008, .014, .020),
                "Bronze", True, .002)
        box(w, "Handle", (0, 0, .030), (.059, .016, .016), "Grip", True, .003, .0014)
        w.line("custom float kitchen:seatZ = 0")
        w.line("custom point3f kitchen:gripCenter = (0, 0, 0.030)")


def cube(w):
    w.model = "SugarCube"
    with w.prim("Xform", w.model, BODY):
        body(w, .017, (0, 0, 0), (.0000016, .0000016, .0000016))
        material_set(w, {"Crystal": ((.86, .56, .23), .01, .36, .90)}, .72)
        # Flat opposite faces leave a stable opposed grasp. Irregular corner
        # cuts and asymmetric bevels give the rock sugar its chipped facets.
        outline = [(.012, -.008), (.012, .006), (.008, .0115), (-.0077, .0115),
                   (-.012, .0079), (-.012, -.007), (-.0067, -.0115), (.0075, -.0115)]
        rings = []
        for sx, sy, dx, z in ((.75, .76, -.0005, -.0125), (1, 1, 0, -.0084),
                               (1, 1, 0, .0072), (.72, .76, .0005, .0125)):
            rings.append([(sx*x+dx, sy*y, z) for x, y in outline])
        rings_mesh(w, "Crystal", rings, "Crystal", collision=True)


if __name__ == "__main__":
    layer = Layer()
    with layer.prim("Xform", "Models"):
        for build in (tray, shaker, jar, lid, cube):
            build(layer)
    layer.write("seasonings.usda")
