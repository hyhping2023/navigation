"""Private finite-volume water transfer sampled from the live bowl and pot poses.

A gravity stream leaves the downhill rim of the flared water bowl. A downward PhysX
ray and the receiver's mouth plane determine whether the discharged volume
enters the pot. The model omits slosh, evaporation and droplet dynamics.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .cooking import ITEMS, POT
from .seasoning import CUBES, POT_MOUTH_RADIUS, POT_RIM_Z

BOWL = ITEMS + "/WaterBowl"
INSIDE_PROFILE = ((.040,.005), (.073,.055), (.073,.067))
FILL_ML = 200.
PORTION_ML = 80.
FLOW_ML_S = 90.
MIN_ATTEMPT_ML = 1.
PAUSE_S = .20
# Equal-area disk slices for integrating a horizontal free surface in a tilted cylinder.
_SLICE = (np.arange(64) + .5) / 32. - 1.
_WEIGHT = np.sqrt(1. - _SLICE**2)
_WEIGHT /= _WEIGHT.sum()
_ANGLES = np.arange(16)*(2.*math.pi/16.)
_HORIZONTAL_RIM = np.c_[np.cos(_ANGLES),np.sin(_ANGLES),np.zeros(16)]


def _retained_ml(radius, height, up, lip_height):
    """Volume below a horizontal spill plane, in a cylinder with base at zero."""
    if up <= 1e-7:
        return 0.
    lateral = math.sqrt(max(0., 1. - up*up))
    if lip_height - radius*lateral >= height*up:
        return math.pi * radius**2 * height * 1e6
    depths = np.clip((lip_height - radius*lateral*_SLICE)/up, 0., height)
    return float(_WEIGHT @ depths) * math.pi * radius**2 * 1e6


class BowlProfile:
    """Axisymmetric cavity with a piecewise-linear radius in local height."""
    def __init__(self, heights, radii):
        self.z = np.asarray(heights, dtype=float)
        self.r = np.asarray(radii, dtype=float)
        if (self.z.ndim != 1 or self.z.shape != self.r.shape or len(self.z) < 2
                or not np.isfinite(self.z).all() or not np.isfinite(self.r).all()
                or np.any(np.diff(self.z) <= 0) or np.any(self.r <= 0)):
            raise ValueError("Expected ascending bowl heights and positive radii")
        self.rim_z, self.rim_radius = self.z[-1], self.r[-1]
        dz = np.diff(self.z)
        a, b = self.r[:-1], self.r[1:]
        shell_ml = np.pi*dz*(a*a + a*b + b*b)/3 * 1e6
        self.cumulative = np.r_[0.,np.cumsum(shell_ml)]
        # Integrate circular segments over height to evaluate tilted free surfaces.
        nodes, weights = np.polynomial.legendre.leggauss(24)
        self.slice_z = (self.z[:-1,None] + dz[:,None]*(nodes+1)/2).ravel()
        self.slice_r = np.interp(self.slice_z,self.z,self.r)
        self.slice_weights = (dz[:,None]*weights/2).ravel() * self.slice_r**2 * 1e6
        # Circumferential and vertical edges of the same cavity for RGB free-surface clipping.
        angle = np.arange(64)*(2*math.pi/64)
        rings = np.stack([np.c_[r*np.cos(angle),r*np.sin(angle),np.full(64,z)]
                          for z,r in zip(self.z,self.r)])
        self.edge_a = np.concatenate((rings.reshape(-1,3),rings[:-1].reshape(-1,3)))
        self.edge_b = np.concatenate((np.roll(rings,-1,axis=1).reshape(-1,3),rings[1:].reshape(-1,3)))

    def volume_ml(self, height):
        z = float(np.clip(height,self.z[0],self.z[-1]))
        i = min(len(self.z)-2, np.searchsorted(self.z,z,side="right")-1)
        a, b = self.r[i], np.interp(z,self.z,self.r)
        return float(self.cumulative[i] + np.pi*(z-self.z[i])*(a*a+a*b+b*b)/3*1e6)

    def level_m(self, volume):
        ml = float(np.clip(volume,0.,self.cumulative[-1]))
        i = min(len(self.z)-2, np.searchsorted(self.cumulative,ml,side="right")-1)
        delta = (ml-self.cumulative[i])*1e-6/math.pi
        a = self.r[i]
        gradient = (self.r[i+1]-a)/(self.z[i+1]-self.z[i])
        if abs(gradient) < 1e-9:
            return float(self.z[i]+delta/(a*a))
        b = np.cbrt(a**3+3.*gradient*delta)
        return float(self.z[i]+3.*delta/(a*a+a*b+b*b))

    def _below_ml(self, height, up, slope):
        cut = np.clip((height-up*self.slice_z)/(slope*self.slice_r),-1.,1.)
        area = np.arccos(-cut) + cut*np.sqrt(np.maximum(0.,1.-cut**2))
        return float(self.slice_weights @ area)

    def retained_ml(self, up):
        if up <= 0.:
            return 0.
        slope = math.sqrt(max(0.,1.-up*up))
        if slope < 1e-7:
            return float(self.cumulative[-1])
        return self._below_ml(up*self.rim_z-slope*self.rim_radius, up, slope)

    def surface_polygon(self, vertical, ml):
        """Intersect the bowl with a horizontal plane enclosing the measured water."""
        up = float(vertical[2])
        slope = float(np.linalg.norm(vertical[:2]))
        if slope < 1e-7:
            height = self.level_m(ml) if up >= 0. else -self.level_m(self.cumulative[-1]-ml)
        else:
            lo = np.min(self.z*up-self.r*slope)
            hi = np.max(self.z*up+self.r*slope)
            for _ in range(23):
                mid = (lo+hi)/2
                if self._below_ml(mid,up,slope) < ml:
                    lo=mid
                else:
                    hi=mid
            height=(lo+hi)/2
        a, b = self.edge_a @ vertical, self.edge_b @ vertical
        mask = ((a <= height) & (height < b)) | ((b <= height) & (height < a))
        fraction = (height-a[mask])/(b[mask]-a[mask])
        points = self.edge_a[mask] + fraction[:,None]*(self.edge_b[mask]-self.edge_a[mask])
        if len(points) < 3:
            return np.empty((0,3))
        u = np.cross([1.,0.,0.] if abs(vertical[0]) < .9 else [0.,1.,0.],vertical)
        v = np.cross(vertical,u)
        radial = points-points.mean(axis=0)
        return points[np.argsort(np.arctan2(radial@v,radial@u))]


class WaterTransfer:
    def __init__(self, initial_ml=FILL_ML, threshold_ml=PORTION_ML,
                 inside_profile=INSIDE_PROFILE, outside_rim=.081,
                 pot_radius=POT_MOUTH_RADIUS, pot_floor=.00461):
        radii, heights = zip(*inside_profile)
        self.profile = BowlProfile(heights,radii)
        if not 0 <= initial_ml <= self.profile.cumulative[-1] or outside_rim < self.profile.rim_radius:
            raise ValueError("Bowl geometry cannot contain its initial water or lip")
        self.bowl_ml = float(initial_ml)
        self.pot_ml = self.spilled_ml = 0.
        self.threshold_ml = float(threshold_ml)
        self.outside_rim = outside_rim
        self.pot_radius, self.pot_floor = pot_radius, pot_floor
        self.attempt_ml = self.pause = 0.
        self.attempts = 0
        self.attempt_counted = False
        self.first = None
        self.recovered = self.unknown = False

    def _attempt(self, dose, dt, crossed):
        if dose > 0:
            self.pause = 0.
            self.attempt_ml += dose
            if not self.attempt_counted and (self.attempt_ml >= MIN_ATTEMPT_ML or crossed):
                self.attempt_counted = True
                self.attempts += 1
            if crossed:
                if self.attempts == 1:
                    self.first = True
                elif self.first is False:
                    self.recovered = True
        else:
            self.pause += dt
        if self.bowl_ml == 0 or self.pause >= PAUSE_S - 1e-9:
            if self.attempt_counted and self.attempts == 1 and self.first is None:
                self.first = False
            self.attempt_ml = 0.
            self.attempt_counted = False

    def _sample_stream(self, outlet, ray, pot_position, pot_rotation, pot_up, seated):
        result = ray(outlet,3.)
        hit, distance = result if result else (None,3.)
        into = False
        if hit and pot_up >= .95:
            origin = pot_rotation.inv().apply(outlet-pot_position)
            fall = (origin[2]-POT_RIM_Z)/pot_up
            crossing = origin - pot_rotation.inv().apply([0.,0.,fall])
            interior = (hit == POT+"/Colliders/Floor" or hit.startswith(POT+"/Colliders/Wall")
                        or hit.removeprefix(ITEMS+"/").split("/")[0] in seated)
            into = bool(0. <= fall <= distance+.001 and
                        np.linalg.norm(crossing[:2]) < self.pot_radius-.002 and interior)
        return into, dict(outlet_xyz=outlet.tolist(), first_hit=hit, stream_length_m=float(distance))

    def step(self, dt, bowl, pot, ray, seated=()):
        """Poses and ray use world metres. Missing measurements invalidate subsequent balance."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive water physics substep")
        keys = ("bowl_ml", "pot_ml", "spilled_ml", "water_ready", "attempts",
                "first_attempt_success", "recovered", "pouring", "pot_step_ml",
                "wet_dt_s", "outlet_xyz", "first_hit", "stream_length_m")
        c, p = np.asarray(bowl, dtype=float), np.asarray(pot, dtype=float)
        if self.unknown or any(pose.shape != (7,) or not np.isfinite(pose).all()
                               or np.linalg.norm(pose[3:]) < 1e-8 for pose in (c, p)):
            self.unknown = True
            return dict.fromkeys(keys) | {"threshold_ml": self.threshold_ml, "source_body": "WaterBowl"}
        crot, prot = Rotation.from_quat(c[3:]), Rotation.from_quat(p[3:])
        vertical = crot.as_matrix()[2]
        up = float(vertical[2])
        slope = float(np.linalg.norm(vertical[:2]))
        downhill = -vertical[:2]/slope if slope > 1e-7 else np.array([1.,0.])
        lip = np.r_[self.outside_rim*downhill,self.profile.rim_z]
        retained = self.profile.retained_ml(up)
        rate = FLOW_ML_S * min(1., max(slope, -up))
        dose = min(max(0., self.bowl_ml-retained), rate*dt)
        outlet = c[:3] + crot.apply(lip)
        pot_up = float(prot.as_matrix()[2, 2])
        pot_slope = math.sqrt(max(0., 1. - pot_up**2))
        pot_height = POT_RIM_Z - self.pot_floor
        # The bottom of the authored pot is narrower than its flared mouth.
        capacity = _retained_ml(.075, pot_height, pot_up,
                                pot_height*pot_up - self.pot_radius*pot_slope)
        if abs(capacity - self.threshold_ml) < 1e-9:
            capacity = self.threshold_ml
        expelled = max(0., self.pot_ml-capacity)
        self.pot_ml -= expelled
        self.spilled_ml += expelled
        before = self.pot_ml
        into = 0.
        segments = []
        if dose > 0:
            if ray is None:
                self.unknown = True
                return dict.fromkeys(keys) | {"threshold_ml": self.threshold_ml, "source_body": "WaterBowl"}
            outlets = (outlet,)
            if up < 0. and slope < 1e-7:
                # A perfectly inverted bowl has no unique low point. Sample the rim
                # uniformly in world azimuth, independent of the source's yaw.
                center = c[:3]+crot.apply([0.,0.,self.profile.rim_z])
                outlets = center + self.outside_rim*_HORIZONTAL_RIM
            hits = 0
            for point in outlets:
                reached, segment = self._sample_stream(point,ray,p[:3],prot,pot_up,seated)
                hits += int(reached)
                segments.append(segment)
            into = dose*hits/len(outlets)
            self.bowl_ml -= dose
            self.pot_ml += into
            self.spilled_ml += dose-into
        # Correct only ulp-scale error at a physical boundary.
        if abs(self.pot_ml - self.threshold_ml) < 1e-9:
            self.pot_ml = self.threshold_ml
        ready = self.pot_ml >= self.threshold_ml
        wet_dt = dt if before >= self.threshold_ml else 0.
        crossed = ready and before < self.threshold_ml and into > 0.
        if crossed:
            wet_dt = max(0., dt - (self.threshold_ml-before)/(rate*into/dose))
        self._attempt(dose, dt, crossed)
        first = segments[0] if segments else dict(outlet_xyz=outlet.tolist(), first_hit=None, stream_length_m=0.)
        return dict(source_body="WaterBowl", bowl_ml=self.bowl_ml, pot_ml=self.pot_ml, spilled_ml=self.spilled_ml,
                    threshold_ml=self.threshold_ml, water_ready=ready, attempts=self.attempts,
                    first_attempt_success=self.first, recovered=self.recovered, pouring=dose > 0.,
                    pot_step_ml=into, wet_dt_s=wet_dt,
                    rim_streams=segments if len(segments)>1 else None, **first)


class LiveWater:
    """Bind authored geometry, world-space PhysX queries and render-only liquid levels."""
    def __init__(self, stage):
        from pxr import UsdGeom, UsdShade
        bowl = stage.GetPrimAtPath(BOWL)
        pot = stage.GetPrimAtPath(POT)
        def measure(prim, name):
            value = prim.GetAttribute("kitchen:" + name).Get()
            if value is None:
                raise ValueError(f"Missing water geometry {prim.GetPath()}.{name}")
            return value
        self.balance = WaterTransfer(measure(bowl,"initialWaterMl"), measure(bowl,"portionMl"),
                                     measure(bowl,"insideProfile"), measure(bowl,"outsideRimRadius"),
                                     measure(pot,"mouthRadius"), measure(pot,"insideFloorZ"))
        self.bowl_fill = UsdGeom.Xform.Get(stage, BOWL + "/WaterFill")
        self.bowl_level = self.bowl_fill.GetPrim().GetAttribute("xformOp:translate")
        self.bowl_scale = self.bowl_fill.GetPrim().GetAttribute("xformOp:scale")
        self.tilted = UsdGeom.Mesh.Define(stage, BOWL + "/TiltedWaterSurface")
        self.tilted.CreateSubdivisionSchemeAttr("none")
        self.tilted.CreateDoubleSidedAttr(True)
        self.tilted.CreatePointsAttr([(-.001,0.,.005),(.001,0.,.005),(0.,.001,.005)])
        self.tilted.CreateFaceVertexCountsAttr([3])
        self.tilted.CreateFaceVertexIndicesAttr([0,1,2])
        self.tilted.CreateExtentAttr([(-.001,0.,.005),(.001,.001,.005)])
        self.tilted.MakeInvisible()
        surface = stage.GetPrimAtPath(BOWL + "/WaterFill/VolumeMesh")
        material, _ = UsdShade.MaterialBindingAPI(surface).ComputeBoundMaterial()
        if material:
            UsdShade.MaterialBindingAPI.Apply(self.tilted.GetPrim()).Bind(material)
        self.pot_fill = UsdGeom.Cylinder.Define(stage, POT + "/ReceivedWater")
        self.pot_fill.CreateRadiusAttr(.0745)
        self.pot_fill.CreateHeightAttr(.001)
        self.level = self.pot_fill.AddTranslateOp()
        self.pot_fill.CreateDisplayColorAttr([(.10, .52, .78)])
        self.pot_fill.CreateDisplayOpacityAttr([.72])
        self.pot_fill.MakeInvisible()
        self.stream = UsdGeom.BasisCurves.Define(stage, "/World/PouredWater")
        self.stream.CreateTypeAttr("linear")
        self.stream.CreateCurveVertexCountsAttr([2])
        self.stream.CreatePointsAttr([(0.,0.,0.), (0.,0.,0.)])
        self.stream.CreateExtentAttr([(-.003,-.003,-.003), (.003,.003,.003)])
        self.stream.CreateWidthsAttr([.004])
        self.stream.SetWidthsInterpolation("constant")
        self.stream.CreateDisplayColorAttr([(.22, .68, .91)])
        self.stream.CreateDisplayOpacityAttr([.78])
        self.stream.MakeInvisible()
        self.last_levels = (self.balance.bowl_ml, 0.)
        self.streaming = False
        self.last_vertical = np.array([0.,0.,1.])

    def bind(self, sv):
        from omni.physx import get_physx_scene_query_interface
        self.query = get_physx_scene_query_interface()
        self.bowl = sv.create_rigid_body_view(BOWL)
        self.pot = sv.create_rigid_body_view(POT)
        if self.bowl.count != 1 or self.pot.count != 1:
            raise ValueError("Water transfer needs one live water bowl and pot")

    def ray(self, origin, distance):
        # The downhill outlet lies on the exterior lip boundary. Ignore a numerical
        # zero-distance hit from that rim while retaining all external obstructions.
        for skipped in (0., .001, .002, .003, .004):
            start = (float(origin[0]), float(origin[1]), float(origin[2])-skipped)
            hit = self.query.raycast_closest(start, (0.,0.,-1.), distance-skipped)
            if not hit["hit"]:
                return None
            collider = str(hit["collision"])
            at_edge = collider.startswith((BOWL + "/RimWall", BOWL + "/RimGrip")) and hit["distance"] <= .0001
            if not at_edge or skipped >= .004:
                return collider, float(hit["distance"])+skipped

    def _bowl_appearance(self, ml, vertical):
        from pxr import Gf, Vt
        if ml <= 0.:
            self.bowl_fill.MakeInvisible()
            self.tilted.MakeInvisible()
            return
        profile = self.balance.profile
        if ml != self.last_levels[0]:
            height = profile.level_m(ml)
            radius = float(np.interp(height,profile.z,profile.r))
            self.bowl_level.Set(Gf.Vec3d(0.,0.,height))
            self.bowl_scale.Set(Gf.Vec3d(radius,radius,1.))
        if vertical[2] > .9998:
            self.bowl_fill.MakeVisible()
            self.tilted.MakeInvisible()
        else:
            # The clipping plane stays level with gravity even when the rim is nearly vertical.
            self.bowl_fill.MakeInvisible()
            polygon = profile.surface_polygon(vertical,ml)
            if len(polygon) < 3:
                self.tilted.MakeInvisible()
                return
            self.tilted.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(polygon.astype(np.float32)))
            self.tilted.CreateFaceVertexCountsAttr().Set([len(polygon)])
            self.tilted.CreateFaceVertexIndicesAttr().Set(list(range(len(polygon))))
            self.tilted.CreateExtentAttr().Set([polygon.min(axis=0).tolist(),polygon.max(axis=0).tolist()])
            self.tilted.MakeVisible()

    def read(self, dt, support, foods):
        from pxr import Gf
        seated = set()
        if self.balance.bowl_ml > 0.:
            candidates = set(foods) | set(CUBES)
            parents = {"Pot"}
            while parents:
                parents = {n for n, p in support if p in parents and n in candidates and n not in seated}
                seated.update(parents)
        pose = self.bowl.get_transforms()[0]
        r = self.balance.step(dt, pose, self.pot.get_transforms()[0], self.ray, seated)
        bowl, pot = r["bowl_ml"], r["pot_ml"]
        if bowl is None or pot is None:
            self.stream.MakeInvisible()
            self.streaming = False
            return r
        vertical = Rotation.from_quat(pose[3:]).as_matrix()[2]
        if bowl != self.last_levels[0] or np.linalg.norm(vertical-self.last_vertical) > .002:
            self._bowl_appearance(bowl,vertical)
            self.last_vertical = vertical
        if pot != self.last_levels[1]:
            if pot <= 0.:
                self.pot_fill.MakeInvisible()
            else:
                self.pot_fill.MakeVisible()
                level = pot*1e-6 / (math.pi*.075**2)
                self.level.Set(Gf.Vec3d(0., 0., self.balance.pot_floor+level))
        if r["pouring"]:
            self.stream.MakeVisible()
            segments = r["rim_streams"] or [r]
            points = []
            for segment in segments:
                x,y,z = segment["outlet_xyz"]
                points.extend([(x,y,z),(x,y,z-segment["stream_length_m"])])
            self.stream.CreateCurveVertexCountsAttr().Set([2]*len(segments))
            self.stream.CreatePointsAttr().Set(points)
            self.stream.CreateExtentAttr().Set([(np.min(points,axis=0)-.003).tolist(),
                                               (np.max(points,axis=0)+.003).tolist()])
        elif self.streaming:
            self.stream.MakeInvisible()
        self.streaming = r["pouring"]
        self.last_levels = bowl, pot
        return r
