"""Private stove and per-item doneness observations for the composed kitchen scene.

Install on a freshly opened stage before attaching physics. Bind the live simulation
tensor view after reset, then call step(dt) once per completed physics substep.
The renderer sees the moving dial pointer, burner cue and per-fruit material changes.
"""

import math

ITEMS = "/World/KitchenFrame/Items"
STOVE = ITEMS + "/Stove"
POT = ITEMS + "/Pot"
KNOB = ITEMS + "/StoveKnob"
PIVOT = (.103, -.1435, .044)
FOODS = {"TomatoLeft": "tomato", "TomatoRight": "tomato", "Apple": "apple", "Pear": "pear"}
# Seconds of effective exposure (warming, soft, overdone). Provisional development values.
THRESHOLDS = {
    ("tomato", "whole"): (0.25, 8., 32.), ("tomato", "wedge"): (0.15, 4., 24.),
    ("apple", "whole"): (0.35, 12., 42.), ("apple", "wedge"): (0.20, 6., 30.),
    ("pear", "whole"): (0.30, 10., 38.), ("pear", "wedge"): (0.18, 5., 26.),
}
STATES = ("raw", "warming", "soft", "overdone")


class ThermalClock:
    def __init__(self, profiles, water_required=False):
        self.water_required = water_required
        self.history_known = True
        self.profiles = dict(profiles)
        self.doses = {name: 0. for name in profiles}
        self.equivalent = self.doses.copy()
        self.ever_soft = set()
        self.on = self.off_after_heat = self.heated = False

    def inherit(self, parent, children):
        """Carry elapsed exposure and doneness continuously through a change of size."""
        x = self.equivalent[parent]
        old = (0., *THRESHOLDS[self.profiles[parent]])
        for child in children:
            new = (0., *THRESHOLDS[self.profiles[child]])
            self.doses[child] = self.doses[parent]
            if x >= old[-1]:
                self.equivalent[child] = new[-1] + x - old[-1]
            else:
                i = next(i for i in range(3) if x < old[i+1])
                fraction = (x-old[i])/(old[i+1]-old[i])
                self.equivalent[child] = new[i] + fraction*(new[i+1]-new[i])
            if parent in self.ever_soft:
                self.ever_soft.add(child)

    def advance(self, dt, angle, supported, in_pot, active_foods=None, *, wet_dt_s=None):
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(angle):
            raise ValueError("Invalid physics time interval or knob observation")
        if angle >= 45 and not self.on:
            self.on, self.off_after_heat = True, False
        elif angle <= 10 and self.on:
            self.on, self.off_after_heat = False, self.heated
        exposure = dt
        if self.water_required:
            if wet_dt_s is None:
                self.history_known = False
            exposure = 0. if wet_dt_s is None else wet_dt_s
            if not math.isfinite(exposure) or not 0. <= exposure <= dt:
                raise ValueError("Invalid elapsed wet heating interval")
        items = {}
        for name in (self.profiles if active_foods is None else active_foods):
            profile = self.profiles[name]
            heating = bool(self.on and supported and name in in_pot and exposure > 0.)
            if heating:
                self.heated = True
                self.doses[name] += exposure
                self.equivalent[name] += exposure
            dose = self.doses[name]
            # Floating point accumulation at 60 and 120 Hz can differ by a few ulps.
            state = STATES[sum(self.equivalent[name] + 1e-9 >= t for t in THRESHOLDS[profile])]
            if state == "soft":
                self.ever_soft.add(name)
            items[name] = dict(in_pot=name in in_pot, dose_s=dose, heating=heating,
                               state=state, ever_soft=name in self.ever_soft)
        return dict(angle_deg=angle, stove_on=self.on, pot_supported=supported,
                    off_after_heat=self.off_after_heat, water_required=self.water_required, items=items)


def _install_knob(stage):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stove = stage.GetPrimAtPath(STOVE)
    xf = UsdGeom.XformCache()
    stove_to_items = xf.GetLocalToWorldTransform(stove) * xf.GetLocalToWorldTransform(stove.GetParent()).GetInverse()
    pivot = Gf.Vec3d(*PIVOT)
    body = UsdGeom.Xform.Define(stage, KNOB)
    body.AddTranslateOp().Set(stove_to_items.Transform(pivot))
    body.AddOrientOp().Set(Gf.Quatf(stove_to_items.ExtractRotationQuat()))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(.035)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.000003, .000005, .000003))
    PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateAngularDampingAttr(8.)

    # Geometry is baked in stove-local coordinates. Move the authored mesh to the
    # independent body, preserving render materials, normals and collision surface.
    for name in ("ControlKnob", "KnobPointer"):
        src = stage.GetPrimAtPath(STOVE + "/" + name)
        dst = UsdGeom.Mesh.Define(stage, KNOB + "/" + name).GetPrim()
        dst.SetMetadata("apiSchemas", src.GetMetadata("apiSchemas"))
        for a in src.GetAuthoredAttributes():
            attr = dst.CreateAttribute(a.GetName(), a.GetTypeName(), a.IsCustom(), a.GetVariability())
            attr.Set(a.Get())
            if a.HasAuthoredMetadata("interpolation"):
                attr.SetMetadata("interpolation", a.GetMetadata("interpolation"))
        for rel in src.GetAuthoredRelationships():
            dst.CreateRelationship(rel.GetName(), rel.IsCustom()).SetTargets(rel.GetTargets())
        UsdGeom.Xformable(dst).AddTranslateOp().Set(-pivot)
        src.SetActive(False)

    joint = UsdPhysics.RevoluteJoint.Define(stage, KNOB + "/Hinge")
    joint.CreateBody0Rel().SetTargets([STOVE])
    joint.CreateBody1Rel().SetTargets([KNOB])
    joint.CreateAxisAttr("Y")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*PIVOT))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(80.)
    # The two adjacent rigid bodies meet at the shaft.
    joint.CreateCollisionEnabledAttr(False)


class CookingScene:
    def __init__(self, stage, foods=None, *, water_required=False):
        """foods maps prim basename under Items to (species, whole|wedge).

        Existing whole fruits are the default. For a piece fixture, each entry must
        name a real rigid body and its own material under Looks/Skin/Surface.
        """
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, PhysicsSchemaTools, Usd, UsdPhysics, UsdUtils
        self.stage = stage
        self.profiles = dict(foods) if foods is not None else {n: (s, "whole") for n, s in FOODS.items()}
        for profile in self.profiles.values():
            if profile not in THRESHOLDS:
                raise ValueError(f"Unknown food profile {profile}")
        self.clock = ThermalClock(self.profiles, water_required=water_required)
        self.pairs = {}
        self._errors = []
        self._states = {}
        self._flame = False
        self._stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            _install_knob(stage)
            for path in [POT, *(ITEMS + "/" + n for n in self.profiles)]:
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f"Missing cooking rigid body {path}")
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            self._skin = {}
            for n in self.profiles:
                shader = stage.GetPrimAtPath(f"{ITEMS}/{n}/Looks/Skin/Surface")
                if not shader or not shader.GetAttribute("inputs:diffuseColor"):
                    raise ValueError(f"Missing per-item skin material for {n}")
                self._skin[n] = shader
            self._crown = stage.GetPrimAtPath(STOVE + "/Looks/Brass/Shader")
            self._crown_color = self._crown.GetAttribute("inputs:diffuseColor").Get()
        self._decode = PhysicsSchemaTools.intToSdfPath
        self._path_ids = {PhysicsSchemaTools.sdfPathToInt(ITEMS + "/" + n): n
                          for n in ("Pot", "Stove", *self.profiles)}
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)

    def _contacts(self, headers, data):
        try:
            for h in headers:
                if int(h.stage_id) != self._stage_id:
                    continue
                first, second = self._path_ids.get(h.actor0), self._path_ids.get(h.actor1)
                if first is None or second is None:
                    continue
                key = tuple(sorted((h.collider0, h.collider1)))
                if h.type.name == "CONTACT_LOST":
                    self.pairs.pop(key, None)
                    continue
                rows = data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                # PhysX's normal points from actor1 toward actor0. Retain only
                # load-bearing contacts; found/persist/lost also handles sleeping pairs.
                supported = set()
                for p in rows:
                    if sum(v*v for v in p.impulse) <= 1e-18:
                        continue
                    nz = p.normal[2]
                    if abs(nz) < .35:
                        continue
                    if nz > 0:
                        supported.add((first, second, str(self._decode(h.collider1))))
                    else:
                        supported.add((second, first, str(self._decode(h.collider0))))
                self.pairs[key] = supported
        except Exception as exc:
            self._errors.append(str(exc))

    def bind(self, sim):
        self.views = {name: sim.create_rigid_body_view(ITEMS + "/" + name)
                      for name in ("Stove", "Pot", "StoveKnob", *self.profiles)}
        if any(v.count != 1 for v in self.views.values()):
            raise RuntimeError("Cooking requires one live body per food, pot, stove and knob")
        self._centers = {n: self.views[n].get_coms()[0, :3].copy() for n in self.profiles}

    def _appearance(self, sample):
        from pxr import Gf, Sdf, Usd
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if sample["stove_on"] != self._flame:
                self._flame = sample["stove_on"]
                color = Gf.Vec3f(.05, .38, 1.) if self._flame else self._crown_color
                self._crown.GetAttribute("inputs:diffuseColor").Set(color)
                self._crown.CreateAttribute("inputs:emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(.04, .35, 1.) if self._flame else Gf.Vec3f(0.))
            for n, row in sample["items"].items():
                state = row["state"]
                if state == self._states.get(n, "raw"):
                    continue
                self._states[n] = state
                shader = self._skin[n]
                color = shader.GetAttribute("inputs:diffuseColor")
                color.SetConnections([])
                base = {"tomato": (.43, .045, .017), "apple": (.51, .24, .08),
                        "pear": (.46, .38, .09)}[self.profiles[n][0]]
                tint = {"warming": tuple(c * .90 for c in base),
                        "soft": tuple(c * .52 for c in base), "overdone": (.032, .017, .008)}[state]
                color.Set(Gf.Vec3f(*tint))
                shader.GetAttribute("inputs:roughness").Set({"warming": .42, "soft": .62, "overdone": .87}[state])

    def step(self, dt, active_foods=None, *, wet_dt_s=None):
        import numpy as np
        from scipy.spatial.transform import Rotation
        if self._errors:
            raise RuntimeError("Cooking contact stream: " + self._errors[0])
        names = tuple(self.profiles if active_foods is None else active_foods)
        poses = {n: self.views[n].get_transforms()[0] for n in ("Stove", "Pot", "StoveKnob", *names)}
        rotations = {n: Rotation.from_quat(p[3:]) for n, p in poses.items()}
        relative = (rotations["Stove"].inv() * rotations["StoveKnob"]).as_quat()
        angle = (math.degrees(2 * math.atan2(relative[1], relative[3])) + 180) % 360 - 180
        loads = set().union(*self.pairs.values()) if self.pairs else set()
        trivets = {shape for n, base, shape in loads
                   if n == "Pot" and base == "Stove" and shape.startswith(STOVE + "/Trivet")}
        offset = rotations["Stove"].inv().apply(poses["Pot"][:3] - poses["Stove"][:3])
        upright = rotations["Pot"].apply([0, 0, 1])[2] >= .95
        aimed = np.linalg.norm(offset[:2] - [-.046, .004]) <= .04 and abs(offset[2] - .101) <= .012
        supported = bool(upright and aimed and len(trivets) >= 2)
        inside = set()
        for n in names:
            com = poses[n][:3] + rotations[n].apply(self._centers[n])
            center = rotations["Pot"].inv().apply(com - poses["Pot"][:3])
            if .002 < center[2] < .068 and np.linalg.norm(center[:2]) < .090:
                inside.add(n)
        # Stack contacts count when they lead to another contained, supported item.
        seated = {n for n, base, shape in loads if n in inside and base == "Pot" and
                  (shape == POT + "/Colliders/Floor" or shape.startswith(POT + "/Colliders/Wall"))}
        while True:
            extra = {n for n, base, _ in loads if n in inside and base in seated} - seated
            if not extra:
                break
            seated |= extra
        sample = self.clock.advance(dt, angle, supported, seated, names, wet_dt_s=wet_dt_s)
        if not self.clock.history_known:
            return None
        self._appearance(sample)
        return sample

    def close(self):
        self.subscription = None
