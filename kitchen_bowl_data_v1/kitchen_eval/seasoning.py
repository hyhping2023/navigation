"""Private salt mass balance and rock-sugar provenance from physical substeps."""
import math

CUBES = tuple(f"SugarCube{i}" for i in range(1, 4))
STATION_BODIES = ("SeasoningTray", "SaltShaker", "SugarJar", "SugarLid", *CUBES)
SALT_FILL_G = 5.0
SALT_RATE_G_S = .6
SALT_DOSE_G = .12
POT_RIM_Z = .06742
POT_MOUTH_RADIUS = .092
ITEMS = "/World/KitchenFrame/Items"


class SeasoningStation:
    def __init__(self):
        # Local frames (metres). Runtime binds the authored mouth and outlet.
        self.outlet = (0., 0., .105)
        self.jar_radius, self.jar_rim, self.jar_floor = .065, .050, .004
        self.tray_half = (.090, .148)
        self.tray_floor, self.tray_rim = .006, .026
        self.pot_radius = POT_MOUTH_RADIUS
        self.remaining = SALT_FILL_G
        self.pot_g = self.spilled = self.unattributed_g = 0.
        self.sugar_stocked = False
        self.shaker_in_tray = self.shaker_gripped_at_tray = False
        self.lid_gripped = self.opened = self.returning_lid = False
        self.approach = {}
        self.picked = set()
        self.carrying = set()
        self.dropping = set()
        self.release_food = {}
        self.deposit_food = {}
        self.was_reclosed = False
        self.stream = None
        self.flowing = False
        self.clock = 0.

    @classmethod
    def from_stage(cls, stage):
        from pxr import UsdGeom
        station = cls()
        def measured(name, attr):
            value = stage.GetPrimAtPath(ITEMS + "/" + name).GetAttribute("kitchen:" + attr).Get()
            if value is None:
                raise ValueError(f"Missing seasoning geometry {name}.{attr}")
            return value
        station.outlet = tuple(measured("SaltShaker", "outletCenter"))
        station.tray_half = tuple(measured("SeasoningTray", "insideHalfSize"))
        station.tray_floor = measured("SeasoningTray", "insideFloorZ")
        station.tray_rim = measured("SeasoningTray", "rimZ")
        station.jar_radius = measured("SugarJar", "mouthRadius")
        station.jar_rim = measured("SugarJar", "mouthZ")
        station.jar_floor = measured("SugarJar", "insideFloorZ")
        station.pot_radius = measured("Pot", "mouthRadius")
        # A sparse, render-only grain stream. The receiver is determined by the
        # physical ray, and stream length ends at that same first collision.
        station.stream = UsdGeom.Points.Define(stage, "/World/KitchenFrame/DispensedSalt")
        station.stream.CreateDisplayColorAttr([(1., .97, .89)])
        station.stream.CreateWidthsAttr([.0025])
        station.stream.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        station.stream.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        return station

    def appearance(self, outlet, distance, flow):
        if self.stream is None:
            return
        from pxr import UsdGeom
        if flow != self.flowing:
            self.stream.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if flow else UsdGeom.Tokens.invisible)
            self.flowing = flow
        if flow:
            length = min(max(0., distance), 3.)
            count = max(1, min(100, round(length / .009)))
            points = []
            for i in range(count):
                phase = ((i / count) + self.clock * 2.2) % 1.
                points.append((outlet[0] + .002 * math.cos(i * 2.4),
                               outlet[1] + .002 * math.sin(i * 2.4), outlet[2] - length * phase))
            self.stream.GetPointsAttr().Set(points)
            self.stream.CreateExtentAttr().Set([
                (outlet[0]-.004, outlet[1]-.004, outlet[2]-length-.002),
                (outlet[0]+.004, outlet[1]+.004, outlet[2]+.002)])

    def step(self, dt, poses, contacts, ray):
        """ray(layout_xyz, distance_m) gives first (collider_path, distance_m) or None."""
        import numpy as np
        from scipy.spatial.transform import Rotation
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive seasoning physics substep")
        contacts = contacts or {}
        poses = poses or {}
        self.clock += dt
        hands = contacts.get("hands")
        support = contacts.get("support")
        contents = (contacts.get("contents") or {}).get("Pot")
        loads = set(map(tuple, support or ()))
        # The geometric load tree can contain a second dish inside the pot.
        # Follow only food-on-food loads from the inner cavity for seasoning.
        active_food = set(contacts.get("active_foods") or ())
        candidates = set(contents or ()) & (active_food | set(CUBES))
        cargo = set()
        parents = {"Pot"}
        while parents:
            parents = {child for child, base in loads
                       if base in parents and child in candidates and child not in cargo}
            cargo.update(parents)
        xyz = {n: np.asarray(poses[n][:3]) for n in (*STATION_BODIES, "Pot") if poses.get(n) is not None}
        rot = {n: Rotation.from_quat(poses[n][3:]) for n in ("SeasoningTray", "SaltShaker", "SugarJar", "SugarLid", "Pot")
               if n in xyz}
        def local(frame, point):
            return rot[frame].inv().apply(point - xyz[frame])
        def up(name):
            return rot[name].apply([0,0,1])

        # Gripper reports establish authorship. Physical salt keeps flowing
        # through a known inverted outlet even when those reports drop out.
        dose = into = 0.
        hit, distance = None, 3.
        inversion, outlet = None, None
        if "SaltShaker" in xyz:
            outlet = xyz["SaltShaker"] + rot["SaltShaker"].apply(self.outlet)
            inversion = -float(up("SaltShaker")[2])
        if inversion is not None and inversion >= .5 and self.remaining > 0:
            dose = min(self.remaining, dt * SALT_RATE_G_S * inversion)
            self.remaining -= dose
            contact = ray(outlet - [0,0,.002], 3.) if ray is not None else None
            unknown_receiver = ray is None
            if contact:
                hit, distance = contact
                distance += .002
                collider = hit.removeprefix(ITEMS + "/")
                receiver = collider.partition("/")[0]
                bare_interior = collider == "Pot/Colliders/Floor" or collider.startswith("Pot/Colliders/Wall")
                if "Pot" not in xyz:
                    unknown_receiver = True
                elif up("Pot")[2] > .7:
                    offset = local("Pot", outlet)
                    fall = (offset[2] - POT_RIM_Z) / up("Pot")[2]
                    landing = local("Pot", outlet - [0,0,fall])
                    inside_opening = fall >= 0 and np.linalg.norm(landing[:2]) < self.pot_radius-.002
                    if inside_opening and (bare_interior or receiver in cargo):
                        into = dose
                    elif inside_opening and (receiver in active_food or receiver in CUBES):
                        unknown_receiver = support is None or contents is None
            self.pot_g += into
            if unknown_receiver:
                self.unattributed_g += dose
            else:
                self.spilled += dose-into
        self.appearance(outlet, distance, dose > 0)

        if (len(xyz) != len(STATION_BODIES)+1 or support is None or contents is None
                or contacts.get("touched") is None or hands is None
                or any(hands.get(side) is None for side in ("left","right")) or ray is None):
            self.approach.clear()
            self.carrying.clear()
            # Keep completed acts. An in-flight transfer or closure cannot be
            # reconstructed from the first frame after a gap.
            self.dropping = set(self.deposit_food)
            self.release_food.clear()
            self.lid_gripped = False
            self.returning_lid = self.was_reclosed
            self.shaker_in_tray = self.shaker_gripped_at_tray = False
            return None
        held = set(hands["left"]) | set(hands["right"])
        touched = set(contacts["touched"])
        shaker = local("SeasoningTray", xyz["SaltShaker"])
        aligned = up("SaltShaker")[2] > .965 and up("SeasoningTray")[2] > .965
        over_tray = (abs(shaker[0]) < self.tray_half[0]-.024 and abs(shaker[1]) < self.tray_half[1]-.024)
        in_tray = bool(aligned and over_tray and abs(shaker[2]-self.tray_floor) < .005
                       and ("SaltShaker", "SeasoningTray") in loads and ("SeasoningTray", "TableB") in loads)
        if "SaltShaker" not in held:
            self.shaker_gripped_at_tray = False
        elif in_tray or (self.shaker_in_tray and over_tray and shaker[2] < self.tray_rim):
            self.shaker_gripped_at_tray = True
        self.shaker_in_tray = in_tray
        lifted = bool(self.shaker_gripped_at_tray and shaker[2] > self.tray_rim+.009
                      and not any(n == "SaltShaker" and base != "Robot" for n,base in loads))
        lid = local("SugarJar", xyz["SugarLid"])
        lid_height = lid[2] - self.jar_rim
        lid_radial = np.linalg.norm(lid[:2])
        parallel = np.dot(up("SugarJar"), up("SugarLid")) > .985
        jar_up = up("SugarJar")[2] > .85
        seated = bool(jar_up and parallel and lid_radial <= .005 and abs(lid_height) <= .004
                      and ("SugarLid", "SugarJar") in loads)
        clear = bool(jar_up and (lid_radial > self.jar_radius+.072
                                or (lid_height > .10 and parallel)))
        positions = {n: local("SugarJar", xyz[n]) for n in CUBES}
        # Cube centres have a 12.5 mm half-height. The radial margin keeps
        # each candidate off the jar's annular wall.
        inside = {n for n,p in positions.items() if np.linalg.norm(p[:2]) <= self.jar_radius-.013
                  and self.jar_floor+.007 <= p[2] <= self.jar_rim-.008}
        jar_ids = {n for n in inside if (n,"SugarJar") in loads}
        for _ in CUBES:
            jar_ids.update(n for n in inside if any((n,parent) in loads for parent in jar_ids))
        if seated and len(jar_ids) == len(CUBES) and not ({"SugarLid", *CUBES} & touched):
            self.sugar_stocked = True
        if seated:
            self.lid_gripped = "SugarLid" in held and self.sugar_stocked
            self.opened = False
        elif "SugarLid" not in held:
            self.lid_gripped = False
        elif clear and self.lid_gripped:
            self.opened = True
        open_now = clear and self.opened
        for n,p in positions.items():
            same_hand = {side for side in ("left", "right") if n in hands[side]
                         and len(set(hands[side]) & set(CUBES)) == 1}
            if n in jar_ids and n not in held:
                self.picked.discard(n)
            if not open_now or not same_hand or np.linalg.norm(p[:2]) > self.jar_radius-.011:
                self.approach.pop(n, None)
            elif n in inside:
                self.approach[n] = same_hand
            elif self.approach.get(n, set()).intersection(same_hand):
                if p[2] >= self.jar_rim+.013:
                    self.picked.add(n)
                    self.approach.pop(n, None)
            else:
                self.approach.pop(n, None)
        if self.was_reclosed and not seated:
            self.returning_lid = False
        if self.picked and "SugarLid" in held and lid_radial <= .02 and -.005 <= lid_height <= .055:
            self.returning_lid = True
        if clear:
            self.returning_lid = False
        reclosed = seated and self.returning_lid and "SugarLid" not in touched
        self.was_reclosed = reclosed
        food_ids = cargo & active_food
        for n in CUBES:
            in_pot = local("Pot", xyz[n])
            over_pot = (up("Pot")[2] > .7 and np.linalg.norm(in_pot[:2]) < self.pot_radius-.01
                        and in_pot[2] >= .004)
            if (n not in self.picked or n in held or not over_pot
                    or (n not in cargo and any(c == n and parent not in {"Pot","Robot"} | cargo for c,parent in loads))):
                self.dropping.discard(n)
                self.release_food.pop(n, None)
                self.deposit_food.pop(n, None)
            elif n in self.carrying:
                self.dropping.add(n)
                self.release_food[n] = food_ids
            if n in cargo and n in self.release_food:
                # Authenticate the recipe at release and first physical support,
                # once per transfer. Contact flicker cannot redate the delivery.
                self.deposit_food[n] = self.release_food.pop(n) & food_ids
            if n not in held:
                self.carrying.discard(n)
            elif n in self.picked and n not in cargo:
                self.carrying.add(n)
        deposited = self.dropping & cargo - touched
        return dict(salt_lifted=lifted, salt_held="SaltShaker" in held,
                    salt_in_tray=in_tray and "SaltShaker" not in touched, flowing=dose > 0,
                    outlet_xyz=outlet.tolist(), outlet_down=inversion, first_hit=hit,
                    remaining_g=self.remaining, pot_step_g=into, pot_g=self.pot_g, spilled_g=self.spilled,
                    unattributed_g=self.unattributed_g, food_ids=sorted(food_ids),
                    deposit_food_ids={n:sorted(ids) for n,ids in self.deposit_food.items()}, lid_seated=seated, jar_open=open_now, lid_reclosed=reclosed, jar_ids=sorted(jar_ids),
                    picked_ids=sorted(self.picked), pot_ids=sorted(cargo.intersection(CUBES)),
                    deposited_ids=sorted(deposited), held_ids=sorted(held.intersection(STATION_BODIES)))
