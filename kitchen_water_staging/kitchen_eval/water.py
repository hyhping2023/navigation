"""Private finite-volume water transfer sampled from the live cup and pot poses.

A gravity stream leaves the lower of the spout and open rim. A downward PhysX
ray and the receiver's mouth plane determine whether the discharged volume
enters the pot. The model omits slosh, evaporation and droplet dynamics.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .cooking import ITEMS, POT
from .seasoning import CUBES, POT_MOUTH_RADIUS, POT_RIM_Z

CUP = ITEMS + "/MeasuringCup"
FILL_ML = 200.
PORTION_ML = 80.
FLOW_ML_S = 90.
MIN_ATTEMPT_ML = 1.
PAUSE_S = .20
# Equal-area disk slices for integrating a horizontal free surface in a tilted cylinder.
_SLICE = (np.arange(64) + .5) / 32. - 1.
_WEIGHT = np.sqrt(1. - _SLICE**2)
_WEIGHT /= _WEIGHT.sum()


def _retained_ml(radius, height, up, lip_height):
    """Volume below a horizontal spill plane, in a cylinder with base at zero."""
    if up <= 1e-7:
        return 0.
    lateral = math.sqrt(max(0., 1. - up*up))
    if lip_height - radius*lateral >= height*up:
        return math.pi * radius**2 * height * 1e6
    depths = np.clip((lip_height - radius*lateral*_SLICE)/up, 0., height)
    return float(_WEIGHT @ depths) * math.pi * radius**2 * 1e6


class WaterTransfer:
    def __init__(self, initial_ml=FILL_ML, threshold_ml=PORTION_ML, radius=.030,
                 floor=.004, rim=.094, outlet=(-.045, 0., .094),
                 pot_radius=POT_MOUTH_RADIUS, pot_floor=.00461):
        self.cup_ml = float(initial_ml)
        self.pot_ml = self.spilled_ml = 0.
        self.threshold_ml = float(threshold_ml)
        self.radius, self.floor, self.rim = radius, floor, rim
        self.outlet = np.asarray(outlet, dtype=float)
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
        if self.cup_ml == 0 or self.pause >= PAUSE_S - 1e-9:
            if self.attempt_counted and self.attempts == 1 and self.first is None:
                self.first = False
            self.attempt_ml = 0.
            self.attempt_counted = False

    def step(self, dt, cup, pot, ray, seated=()):
        """Poses and ray use world metres. Missing measurements invalidate subsequent balance."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive water physics substep")
        keys = ("cup_ml", "pot_ml", "spilled_ml", "water_ready", "attempts",
                "first_attempt_success", "recovered", "pouring", "pot_step_ml",
                "wet_dt_s", "outlet_xyz", "first_hit", "stream_length_m")
        c, p = np.asarray(cup, dtype=float), np.asarray(pot, dtype=float)
        if self.unknown or any(pose.shape != (7,) or not np.isfinite(pose).all()
                               or np.linalg.norm(pose[3:]) < 1e-8 for pose in (c, p)):
            self.unknown = True
            return dict.fromkeys(keys) | {"threshold_ml": self.threshold_ml}
        crot, prot = Rotation.from_quat(c[3:]), Rotation.from_quat(p[3:])
        vertical = crot.as_matrix()[2]
        up = float(vertical[2])
        slope = float(np.linalg.norm(vertical[:2]))
        lip = self.outlet
        if slope > 1e-7:
            # A cup tilted away from the spout can also spill over its open rim.
            low_rim = np.r_[-self.radius * vertical[:2] / slope, self.rim]
            if vertical @ low_rim < vertical @ lip - 1e-8:
                lip = low_rim
        retained = _retained_ml(self.radius, self.rim-self.floor, up,
                                float(vertical @ lip) - self.floor*up)
        rate = FLOW_ML_S * min(1., max(slope, -up))
        dose = min(max(0., self.cup_ml-retained), rate*dt)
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
        hit, distance = None, 0.
        if dose > 0:
            if ray is None:
                self.unknown = True
                return dict.fromkeys(keys) | {"threshold_ml": self.threshold_ml}
            hit_row = ray(outlet, 3.)
            if hit_row:
                hit, distance = hit_row
            else:
                distance = 3.
            if hit and pot_up >= .95:
                origin = prot.inv().apply(outlet-p[:3])
                fall = (origin[2]-POT_RIM_Z)/pot_up
                crossing = origin - prot.inv().apply([0., 0., fall])
                interior = (hit == POT + "/Colliders/Floor" or hit.startswith(POT + "/Colliders/Wall")
                            or hit.removeprefix(ITEMS + "/").split("/")[0] in seated)
                if (0. <= fall <= distance + .001 and
                        np.linalg.norm(crossing[:2]) < self.pot_radius-.002 and interior):
                    into = dose
            self.cup_ml -= dose
            self.pot_ml += into
            self.spilled_ml += dose-into
        # Correct only ulp-scale error at a physical boundary.
        if abs(self.pot_ml - self.threshold_ml) < 1e-9:
            self.pot_ml = self.threshold_ml
        ready = self.pot_ml >= self.threshold_ml
        wet_dt = dt if before >= self.threshold_ml else 0.
        crossed = ready and before < self.threshold_ml and into > 0.
        if crossed:
            wet_dt = max(0., dt - (self.threshold_ml-before)/rate)
        self._attempt(dose, dt, crossed)
        return dict(cup_ml=self.cup_ml, pot_ml=self.pot_ml, spilled_ml=self.spilled_ml,
                    threshold_ml=self.threshold_ml, water_ready=ready, attempts=self.attempts,
                    first_attempt_success=self.first, recovered=self.recovered, pouring=dose > 0.,
                    pot_step_ml=into, wet_dt_s=wet_dt, outlet_xyz=outlet.tolist(),
                    first_hit=hit, stream_length_m=float(distance))


class LiveWater:
    """Bind authored geometry, world-space PhysX queries and render-only liquid levels."""
    def __init__(self, stage):
        from pxr import UsdGeom
        cup = stage.GetPrimAtPath(CUP)
        pot = stage.GetPrimAtPath(POT)
        def measure(prim, name):
            value = prim.GetAttribute("kitchen:" + name).Get()
            if value is None:
                raise ValueError(f"Missing water geometry {prim.GetPath()}.{name}")
            return float(value)
        outlet = stage.GetPrimAtPath(CUP + "/SpoutOutlet").GetAttribute("xformOp:translate").Get()
        self.balance = WaterTransfer(measure(cup,"initialWaterMl"), measure(cup,"portionMl"),
                                     measure(cup,"insideRadius"), measure(cup,"insideFloorZ"),
                                     measure(cup,"rimZ"), outlet, measure(pot,"mouthRadius"),
                                     measure(pot,"insideFloorZ"))
        self.cup_fill = UsdGeom.Xform.Get(stage, CUP + "/WaterFill")
        self.cup_scale = self.cup_fill.GetPrim().GetAttribute("xformOp:scale")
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
        self.last_levels = (self.balance.cup_ml, 0.)
        self.streaming = False

    def bind(self, sv):
        from omni.physx import get_physx_scene_query_interface
        self.query = get_physx_scene_query_interface()
        self.cup = sv.create_rigid_body_view(CUP)
        self.pot = sv.create_rigid_body_view(POT)
        if self.cup.count != 1 or self.pot.count != 1:
            raise ValueError("Water transfer needs one live measuring cup and pot")

    def ray(self, origin, distance):
        # The outlet lies on the authored lip edge. PhysX can return a zero-distance
        # self-hit for that boundary. Step through only its immediate 3 mm wall.
        for skipped in (0., .001, .002, .003, .004):
            start = (float(origin[0]), float(origin[1]), float(origin[2])-skipped)
            hit = self.query.raycast_closest(start, (0.,0.,-1.), distance-skipped)
            if not hit["hit"]:
                return None
            collider = str(hit["collision"])
            at_edge = collider.startswith(CUP + "/LipWall") and hit["distance"] <= .0001
            if not at_edge or skipped >= .004:
                return collider, float(hit["distance"])+skipped

    def read(self, dt, support, foods):
        from pxr import Gf
        seated = set()
        if self.balance.cup_ml > 0.:
            candidates = set(foods) | set(CUBES)
            parents = {"Pot"}
            while parents:
                parents = {n for n, p in support if p in parents and n in candidates and n not in seated}
                seated.update(parents)
        r = self.balance.step(dt, self.cup.get_transforms()[0], self.pot.get_transforms()[0], self.ray, seated)
        cup, pot = r["cup_ml"], r["pot_ml"]
        if cup is None or pot is None:
            self.stream.MakeInvisible()
            self.streaming = False
            return r
        if cup != self.last_levels[0]:
            if cup <= 0.:
                self.cup_fill.MakeInvisible()
            else:
                level = cup*1e-6 / (math.pi*self.balance.radius**2)
                self.cup_scale.Set(Gf.Vec3d(1., 1., level))
        if pot != self.last_levels[1]:
            if pot <= 0.:
                self.pot_fill.MakeInvisible()
            else:
                self.pot_fill.MakeVisible()
                level = pot*1e-6 / (math.pi*.075**2)
                self.level.Set(Gf.Vec3d(0., 0., self.balance.pot_floor+level))
        if r["pouring"]:
            self.stream.MakeVisible()
            x,y,z = r["outlet_xyz"]
            end = z - r["stream_length_m"]
            self.stream.CreatePointsAttr().Set([(x,y,z), (x,y,end)])
            self.stream.CreateExtentAttr().Set([(x-.003,y-.003,end-.003), (x+.003,y+.003,z+.003)])
        elif self.streaming:
            self.stream.MakeInvisible()
        self.streaming = r["pouring"]
        self.last_levels = cup, pot
        return r
