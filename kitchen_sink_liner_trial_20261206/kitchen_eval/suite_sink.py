"""Fit a static, collision-only liner to the visible recessed sink surface."""
import numpy as np

from kitchen_eval.runner import FRAME
from kitchen_eval.suite_plant import SinkInterior


def install_sink_liner(stage):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema, Vt
    sink = SinkInterior(stage)
    path = FRAME + "/RetainedFixtures/Workstations/Sink"
    xf = UsdGeom.XformCache()
    world_to_layout = xf.GetLocalToWorldTransform(stage.GetPrimAtPath(FRAME)).GetInverse()
    layout_to_sink = (world_to_layout.GetInverse() *
                      xf.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).GetInverse())
    funnel = stage.GetPrimAtPath(path + "/Asset/Sink054_Funnel001")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_,
                            UsdGeom.Tokens.render,UsdGeom.Tokens.proxy]).ComputeUntransformedBound(funnel)
    bounds = box.ComputeAlignedRange()
    funnel_to_layout = xf.GetLocalToWorldTransform(funnel)*world_to_layout
    corners = np.array([funnel_to_layout.Transform(bounds.GetCorner(i)) for i in range(8)])
    drain_lo, drain_hi = corners[:,:2].min(axis=0), corners[:,:2].max(axis=0)
    # Use the actual drain opening as a cutout so its original collider retains
    # the central load. The floor follows the upper surface of Sink054_Body001.
    drain_center = (drain_lo+drain_hi)*.5
    drain_radius = (drain_hi-drain_lo)*.5
    step = .009
    lo,hi = sink.a[:,:2].min(axis=0), sink.a[:,:2].max(axis=0)
    xs = np.arange(lo[0],hi[0]+step*.5,step)
    ys = np.arange(lo[1],hi[1]+step*.5,step)
    vertices=[]
    grid={}
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            dist = (np.array([x,y])-drain_center)/np.maximum(drain_radius,1e-6)
            if np.dot(dist,dist)<.95**2:
                continue
            z = sink.surface(x,y)
            if z is None or z>=sink.rim-.020:
                continue
            grid[i,j]=len(vertices)
            vertices.append((x,y,z))
    faces=[]
    for i,j in grid:
        a=(i,j); b=(i+1,j); c=(i+1,j+1); d=(i,j+1)
        for tri in ((a,b,c),(a,c,d)):
            if all(k in grid for k in tri):
                faces.extend(grid[k] for k in tri)
    if len(faces)<300:
        raise RuntimeError("Sink collision liner has insufficient measured surface")
    prim = UsdGeom.Mesh.Define(stage,path+"/InteriorCollisionLiner")
    layout_points=np.asarray(vertices)
    transform=np.array(layout_to_sink)
    local=layout_points@transform[:3,:3]+transform[3,:3]
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
    prim.CreateFaceVertexCountsAttr([3]*(len(faces)//3))
    prim.CreateFaceVertexIndicesAttr(faces)
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    prim.CreatePurposeAttr(UsdGeom.Tokens.guide)
    prim.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("none")
    shape = PhysxSchema.PhysxCollisionAPI.Apply(prim.GetPrim())
    shape.CreateContactOffsetAttr(.001)
    shape.CreateRestOffsetAttr(0.)
    return sink
