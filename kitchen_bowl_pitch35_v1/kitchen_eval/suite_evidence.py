"""Private 120-Hz observer for the fixed kitchen. No policy commands are inputs.

sample(t, facts) consumes bottom-origin layout bodies [x,y,z,|v|,|w|],
upward load pairs (child, parent), robot-touched body IDs and fridge angle_deg.
contents maps each container to IDs inside its geometry with a load path to it.
hands maps left/right to gripped IDs, door_hands identifies effective door contact,
pot_ears maps each hand to the loaded physical ear ID or None. target_tomato is
bound from the initial handle position. cuts lists new cutter/board stroke
transitions {parent,pieces}; active_foods optionally lists live food bodies.
thermal is the measured CookingScene/FoodPhysics sample. For wet recipes the
water channel binds source_body to WaterBowl and reports pot_ml and water_ready
(the pot contains at least 80 mL). Omit unavailable
optional channels or pass None. An empty list is a working sensor with no event.
"""

import math

from .pilot_evidence import TOMATOES, WINDOW
from .seasoning import CUBES, SALT_DOSE_G

TOM = frozenset(TOMATOES)
FRUITS = TOM | {"Apple", "Pear"}
TABLES = {"TableA", "TableB"}
TASKS = {f"{group}{i}" for group in "ABCDE" for i in range(1, 5)}
# Development thresholds for the fixed 1.60 x .78 m tables in layout.json.
TABLE_REGION = {"TableA": (1.42, 0.75, 0.80, 0.39), "TableB": (0.87, 2.0, 0.39, 0.80)}
NEAR_POT = 0.36  # horizontal distance between large-bowl and pot origins (m)


def both(*values):
    return False if False in values else None if None in values else True


def either(values):
    values = list(values)
    return True if True in values else None if None in values else False


def over_table(pos, table):
    x, y, dx, dy = TABLE_REGION[table]
    return abs(pos[0] - x) <= dx and abs(pos[1] - y) <= dy and pos[2] >= 0.72


def crossing(p, q):
    """Signed passage through the front aperture, measured in kitchen coordinates."""
    a, b = p[1] - 1.085, q[1] - 1.085
    if not (a <= 0 < b or a > 0 >= b):
        return 0
    f = -a / (b - a)
    x = p[0] + f * (q[0] - p[0])
    z = p[2] + f * (q[2] - p[2])
    return (1 if b > a else -1) if abs(x - 1.96) < 0.15 and 0.79 < z < 1.15 else 0


class SuiteObserver:
    def __init__(self, task):
        if task not in TASKS:
            raise ValueError(task)
        self.task = task
        self.index = -1
        self.t = None
        self.bodies = {}
        self.support = set()
        self.angle = None
        self.windows = {}
        self.initial_stock = set()
        self.exits = {}
        self.missing_angle = False
        self.pear_inserted = False
        self.pear_placed = self.closed = -1.0
        self.target = None
        self.held_exits = set()
        self.cuts = {}
        self.cut_times = {}
        self.heated = set()
        self.soft = set()
        self.unknown_heat = set()
        self.unknown_soft = set()
        self.last_states = {}
        self.nonraw = set()
        self.burnt = set()
        self.last_on = None
        self.last_off = -1.0
        self.transport = None
        self.arrival = None
        self.unloading = set()
        self.unloaded = set()
        self.pot_on_grate = None
        self.lift_started = False
        self.soft_base_time = None
        self.possible_base_time = None
        self.first_apple_entry = None
        self.whole_pot_tomato = None
        self.salt_doses = {}
        self.salt_lift_seen = False

    def stable(self, key, condition):
        if condition is not True:
            self.windows.pop(key, None)
            return condition
        last, start = self.windows.get(key, (-2, self.t))
        if last < self.index - 1:
            start = self.t
        self.windows[key] = self.index, start
        return self.t - start >= WINDOW - 1.0e-8

    def quiet(self, name):
        b = self.bodies.get(name)
        return b is not None and name not in self.touched and b[3] < 0.025 and b[4] < 0.35

    def rest(self, name, parent):
        return self.stable(("on", name, parent), self.quiet(name) and (name, parent) in self.support)

    def independent_rest(self, vessel, surface):
        # A load pair is (supported child, supporting parent). Food carried by
        # the vessel is the child in its own pair and contributes no lower support.
        parents = {parent for child, parent in self.support if child == vessel}
        return self.stable(("independent", vessel, surface), self.quiet(vessel) and parents == {surface})

    def load(self, parent):
        items = self.contents.get(parent)
        return None if items is None else set(items)

    def support_path(self, vessel, destinations):
        seen = {vessel}
        frontier = {vessel}
        while frontier:
            parents = {p for child, p in self.support if child in frontier} - seen
            if parents & destinations:
                return True
            frontier = parents
            seen |= parents
        return False

    def plate_or_bowl(self, name, parent):
        items = self.load(parent)
        if items is None:
            return None
        return self.stable(
            ("in", name, parent),
            name in items and self.quiet(name) and (parent == "Sink" or self.quiet(parent)),
        )

    def portion(self, pieces, parent, number, exact=False, state=None):
        if pieces is None or self.load(parent) is None or (state and self.thermal is None):
            return None
        if not pieces:
            return False
        items = self.load(parent)
        portion = pieces & items
        if len(portion) != number or (exact and portion != items):
            return False
        return both(
            *(self.plate_or_bowl(n, parent) for n in portion),
            *(self.food_state(n, state) for n in portion if state),
        )

    def food_state(self, name, desired):
        r = self.items.get(name)
        if r is None:
            return None
        if desired == "raw":
            return r["state"] == "raw" and name not in self.nonraw
        if r["state"] != "soft" or name in self.burnt:
            return False
        if name in self.soft:
            return True
        return None if name in self.unknown_soft else False

    def whole(self, name):
        return name in self.active and name not in self.cuts

    def update_cuts(self, facts, previous_support):
        events = facts.get("cuts")
        self.has_cuts = events is not None
        for event in events or []:
            parent, ids = event["parent"], event["pieces"]
            pieces = set(ids)
            known = set().union(*self.cuts.values())
            # FoodPhysics emits these measurements on the first completed stroke.
            stroke = (
                event.get("valid") is True
                and bool(set(event.get("blades", ())) & {"Blade1", "Blade2", "Blade3"})
                and event.get("first_impulse_Ns", 0) > 0
                and event.get("height", 0) > 0
                and event.get("travel_m", 0) >= 0.72 * event.get("height", 0)
                and 0 <= event.get("peak_alignment_m", math.inf) <= 0.014
            )
            if (
                not stroke
                or parent not in FRUITS
                or parent in self.cuts
                or len(pieces) != 6
                or len(ids) != 6
                or pieces & (known | FRUITS)
                or not pieces <= self.active
                or not pieces <= self.bodies.keys()
                or pieces != {f"{parent}W{i}" for i in range(1, 7)}
                or parent in self.active
                or (parent, "Board") not in self.support | previous_support
            ):
                continue
            self.cuts[parent] = pieces
            self.cut_times[parent] = self.t

    def pieces(self, source):
        return self.cuts.get(source, set() if self.has_cuts else None)

    def cut(self, source):
        if source in self.cuts:
            return self.cut_times[source] == self.t
        return False if self.has_cuts else None

    def update_fridge(self, facts, previous, angle_before):
        if self.index == 0 or self.t <= 0:
            self.initial_stock = {n for n in TOM if (n, "Shelf") in self.support}
            self.target = facts.get("target_tomato")
        elif facts.get("target_tomato") not in (None, self.target):
            raise ValueError("C3 handle-side binding changed after reset")
        hands, doors = facts.get("hands"), facts.get("door_hands")
        prior_grips = getattr(self, "door_grips", None)
        self.door_grips = (
            None
            if hands is None or doors is None
            else {
                (name, h)
                for h, other in (("left", "right"), ("right", "left"))
                if other in doors
                for name in hands.get(h, ())
            }
        )
        self.new_exits = set()
        self.held_unknown = False
        if self.angle is None:
            self.missing_angle = True
            self.closed = -1.0
            return
        if self.angle > 3:
            self.closed = -1.0
        elif angle_before is not None and angle_before > 3 and abs(self.angle) <= 3:
            self.closed = self.t
        if self.angle > 5:
            for name in self.initial_stock | {"Pear"}:
                if name not in previous or name not in self.bodies or not self.whole(name):
                    continue
                p, q = previous[name], self.bodies[name]
                if math.dist(p[:3], q[:3]) > 0.025 + self.dt * (0.55 + max(p[3], q[3])):
                    continue
                direction = crossing(previous[name], self.bodies[name])
                if name == "Pear":
                    if direction:
                        self.pear_inserted = direction < 0
                        self.pear_placed = -1.0
                elif direction > 0:
                    self.exits[name] = self.t
                    self.new_exits.add(name)
                    if self.door_grips is None or prior_grips is None:
                        self.held_unknown = True
                    elif any(n == name for n, _ in self.door_grips & prior_grips):
                        self.held_exits.add(name)
            if self.pear_inserted and ("Pear", "Shelf") in self.support and self.pear_placed < 0:
                self.pear_placed = self.t

    def closed_after(self, names):
        if self.angle is None:
            return None
        if not names or not all(n in self.exits for n in names):
            return False
        return self.stable(
            ("closed-after", tuple(sorted(names))),
            abs(self.angle) <= 3 and self.closed > max(self.exits[n] for n in names),
        )

    def shelf(self, n):
        return self.whole(n) and self.rest(n, "Shelf")

    def stock_for(self, n):
        (other,) = TOM - {n}
        return other not in self.exits and self.shelf(other)

    def fridge_stock(self):
        if not self.exits and self.missing_angle:
            return None
        return either(both(self.closed_after([n]), self.stock_for(n)) for n in self.exits)

    def update_heat(self):
        self.items = {} if self.thermal is None else self.thermal["items"]
        if self.thermal is None:
            self.last_on = None
            self.last_states = {}
            return
        wet = self.water_ready if self.task in {"D1", "D3"} else True
        on = self.thermal["stove_on"]
        if not on and self.last_on is True and self.thermal["off_after_heat"]:
            self.last_off = self.t
        if on:
            self.last_off = -1.0
        self.last_on = on
        for name, row in self.items.items():
            if name not in self.active:
                continue
            if row["state"] != "raw":
                self.nonraw.add(name)
            if row["state"] == "overdone":
                self.burnt.add(name)
            if (
                on
                and self.thermal["pot_supported"]
                and row["in_pot"]
                and row["heating"]
                and row["dose_s"] > 0.0
            ):
                transition = row["state"] == "soft" and self.last_states.get(name) in ("raw", "warming")
                if wet is True:
                    self.heated.add(name)
                    if transition:
                        self.soft.add(name)
                elif wet is None:
                    self.unknown_heat.add(name)
                    if transition:
                        self.unknown_soft.add(name)
        self.last_states = {name: row["state"] for name, row in self.items.items()}

    def heat(self, pieces, count):
        if self.thermal is None or pieces is None:
            return None
        if len(pieces & self.heated) >= count:
            return True
        return None if len(pieces & (self.heated | self.unknown_heat)) >= count else False

    def off(self):
        if self.thermal is None:
            return None
        return self.last_off >= 0 and not self.thermal["stove_on"] and self.thermal["off_after_heat"]

    def ears(self):
        mapping = self.facts.get("pot_ears")
        if mapping is None:
            return None
        a, b = mapping.get("left"), mapping.get("right")
        return bool(a and b and a != b)

    def carried(self, vessel, payload, source, destination, require_ears=False):
        """Track a continuously loaded vessel from the source across the intervening space."""
        contents = self.load(vessel)
        pos = self.bodies.get(vessel)
        if payload is None or contents is None or pos is None or (require_ears and self.ears() is None):
            self.transport = None
            return None
        if not payload or not payload <= contents:
            self.transport = None
            return False
        if require_ears and self.off() is not True:
            self.transport = None
            return None if self.thermal is None else False
        sources = (source,) if isinstance(source, str) else source
        here = any(over_table(pos, table) for table in sources)
        source_load = self.support_path(vessel, set(sources))
        if vessel == "Pot" and "TableB" in sources:
            source_load |= (vessel, "Trivet") in self.support
        if destination == "Sink" and self.load("Sink") is None:
            self.transport = None
            return None
        arrived = (
            over_table(pos, "TableB") if destination == "TableB" else (vessel, destination) in self.support
        )
        if destination == "Sink":
            arrived = arrived and vessel in self.load("Sink")
        if self.transport is None:
            gripped = any(vessel in ids for ids in (self.facts.get("hands") or {}).values())
            if here and not arrived and (source_load or (vessel == "BowlLarge" and gripped)):
                self.transport = (tuple(pos), tuple(pos), False)
            return False
        start, previous, moved = self.transport
        distance = math.dist(previous[:3], pos[:3])
        # Physical motion of the same rigid body across adjacent physics frames.
        if distance > 0.02 + self.dt * (max(previous[3], pos[3]) + 0.5):
            self.transport = None
            return False
        if require_ears and not self.ears() and not ((source_load and not moved) or arrived):
            self.transport = None
            return False
        moved = moved or (math.dist(start[:2], pos[:2]) > 0.08 and (not require_ears or self.ears() is True))
        self.transport = (start, tuple(pos), moved)
        return moved and arrived and math.dist(start[:2], pos[:2]) >= 0.15

    def sample(self, t, facts):
        if not math.isfinite(t) or (self.t is not None and t <= self.t) or (self.t is None and t > 0):
            raise ValueError("Expected strictly increasing simulation time, including reset at zero")
        previous, previous_support, angle_before = self.bodies, self.support, self.angle
        self.dt = 0.0 if self.t is None else t - self.t
        self.t, self.index = t, self.index + 1
        self.facts = facts
        self.bodies = {n: tuple(v) for n, v in facts["bodies"].items()}
        self.support = set(map(tuple, facts["support"]))
        self.touched = set(facts["touched"])
        self.contents = facts.get("contents") or {}
        self.angle = facts.get("angle_deg")
        self.thermal = facts.get("thermal")
        self.water = facts.get("water") or {}
        self.water_ready = (self.water.get("water_ready")
                            if self.water.get("source_body") == "WaterBowl" else None)
        active = facts.get("active_foods")
        self.active = set(self.bodies if active is None else active)
        self.update_cuts(facts, previous_support)
        self.update_fridge(facts, previous, angle_before)
        self.update_heat()
        return getattr(self, "_" + self.task.lower())()

    def _a1(self):
        return dict(
            pear_a=self.whole("Pear") and self.rest("Pear", "TableA"),
            apple_b=self.whole("Apple") and self.rest("Apple", "TableB"),
        )

    def _a2(self):
        pcs = self.pieces("Apple")
        on = None if pcs is None else bool(pcs) and both(*(self.rest(n, "Board") for n in pcs))
        return dict(cut_apple=self.cut("Apple"), on_board=on)

    def _a3(self):
        p = self.pieces("Apple")
        large, small = self.load("BowlLarge"), self.load("BowlSmall")
        disjoint = None if p is None or large is None or small is None else not (p & large & small)
        return dict(
            cut_apple=self.cut("Apple"),
            large_three=self.portion(p, "BowlLarge", 3, True),
            small_three=both(self.portion(p, "BowlSmall", 3, True), disjoint),
            bowls_ready=both(
                self.independent_rest("BowlLarge", "TableA"), self.independent_rest("BowlSmall", "TableA")
            ),
        )

    def _a4(self):
        p = self.pieces("Pear")
        return dict(
            cut_pear=self.cut("Pear"),
            carry_batch=self.carried("WashBasin", p, TABLES, "Sink"),
            sink=both(self.independent_rest("WashBasin", "Sink"), self.plate_or_bowl("WashBasin", "Sink")),
            contents=self.portion(p, "WashBasin", 6, True),
        )

    def _b1(self):
        return dict(
            small_a=self.independent_rest("BowlSmall", "TableA"),
            large_basin=self.plate_or_bowl("BowlLarge", "WashBasin"),
        )

    def _b2(self):
        plate = self.load("Plate")
        empty = (
            None if plate is None else not plate and not any(parent == "Plate" for _, parent in self.support)
        )
        separate = not ({("WashBasin", "Plate"), ("Plate", "WashBasin")} & self.support)
        return dict(
            plate_a=both(self.independent_rest("Plate", "TableA"), empty),
            basin_a=both(self.independent_rest("WashBasin", "TableA"), separate),
            nested=both(
                self.plate_or_bowl("BowlLarge", "WashBasin"), self.plate_or_bowl("BowlSmall", "BowlLarge")
            ),
        )

    def _b3(self):
        return dict(
            cut_apple=self.cut("Apple"),
            apple_plate=self.portion(self.pieces("Apple"), "Plate", 6),
            pear_whole=both(
                self.whole("Pear"), self.food_state("Pear", "raw"), self.plate_or_bowl("Pear", "Plate")
            ),
            plate_b=self.independent_rest("Plate", "TableB"),
        )

    def _b4(self):
        hot = self.heated & self.exits.keys() & TOM
        return dict(
            heat_one=None if self.thermal is None else bool(hot),
            soft_one=(
                None
                if self.thermal is None
                else either(
                    both(self.whole(n), self.food_state(n, "soft"), self.plate_or_bowl(n, "Plate"))
                    for n in hot
                )
            ),
            raw_other=(
                None
                if self.thermal is None
                else either(
                    both(self.whole(n), self.food_state(n, "raw"), self.plate_or_bowl(n, "Plate"))
                    for n in self.exits
                    if (TOM - {n}) & (hot or TOM)
                )
            ),
            off=self.off(),
            fridge=self.closed_after(TOM),
        )

    def _c1(self):
        served = either(both(self.whole(n), self.rest(n, "TableA")) for n in self.exits)
        other = (
            either(self.stock_for(n) for n in self.exits)
            if self.exits
            else either(self.shelf(n) for n in TOM)
        )
        return dict(
            take=None if self.angle is None else bool(self.new_exits),
            serve=served,
            other_shelf=other,
            close=self.closed_after(self.exits),
        )

    def _c2(self):
        return dict(
            pear_shelf=self.shelf("Pear"),
            pair_shelf=both(*(self.shelf(n) for n in TOM)),
            close=(
                None
                if self.angle is None
                else self.stable(
                    "pear-close",
                    self.pear_placed >= 0 and self.closed > self.pear_placed and abs(self.angle) <= 3,
                )
            ),
        )

    def _c3(self):
        n = self.target
        if n not in TOM:
            return dict.fromkeys(("take_target", "cut_target", "cold_bowl", "stock", "fridge"))
        pcs = self.pieces(n)
        return dict(
            take_target=None if self.angle is None else n in self.new_exits,
            cut_target=both(n in self.exits, self.cut(n)),
            cold_bowl=self.portion(pcs, "BowlSmall", 6, True, "raw"),
            stock=self.stock_for(n),
            fridge=self.closed_after([n]),
        )

    def _c4(self):
        supported = TOM <= self.held_exits
        if not supported and (
            self.held_unknown
            or self.angle is None
            or self.facts.get("hands") is None
            or self.facts.get("door_hands") is None
        ):
            supported = None
        # A cutter held just above the board still obstructs its working surface.
        clear = None
        board, tool = self.facts.get("board_bounds_xy"), self.facts.get("dicer_bounds_xy")
        if board is not None and tool is not None:
            clear = (
                tool[2] < board[0] or tool[0] > board[2] or tool[3] < board[1] or tool[1] > board[3]
            ) and ("Dicer", "Board") not in self.support
        return dict(
            supported=supported,
            board_clear=self.stable("clear", clear),
            board_tomatoes=both(*(both(self.whole(n), self.rest(n, "Board")) for n in TOM)),
            close=self.closed_after(TOM),
        )

    def salt(self, portions):
        station = self.facts.get("seasoning")
        pot = self.load("Pot")
        if station is None or any(station.get(k) is None for k in
                                  ("salt_lifted", "salt_held", "pot_step_g", "salt_in_tray", "food_ids")):
            self.stable("salt-return", None)
            return dict.fromkeys(("salt_lift", "salt_pour", "salt_return"))
        if pot is not None:
            pot &= set(station["food_ids"])
        lifted = self.t > 0 and station["salt_lifted"]
        if pot is not None and station["salt_held"] and self.salt_lift_seen:
            for parent, pieces in portions.items():
                if pieces and pieces <= pot:
                    self.salt_doses[parent] = self.salt_doses.get(parent, 0.) + station["pot_step_g"]
        self.salt_lift_seen |= lifted
        seasoned = any(self.salt_doses.get(n, 0.) + 1e-9 >= SALT_DOSE_G for n in portions)
        returned = self.stable("salt-return", seasoned and station["salt_in_tray"]
                               and self.quiet("SaltShaker") and self.quiet("SeasoningTray"))
        return dict(salt_lift=lifted, salt_pour=seasoned if pot is not None else None,
                    salt_return=returned)

    def sugar(self, tomatoes, apples):
        station = self.facts.get("seasoning")
        pot = self.load("Pot")
        if station is None or any(station.get(k) is None for k in
                                  ("jar_open", "lid_reclosed", "picked_ids", "pot_ids", "jar_ids", "deposited_ids", "food_ids")):
            self.stable("sugar-in-pot", None)
            self.stable("sugar-lid", None)
            return dict.fromkeys(("jar_open", "sugar_pick", "sugar_pot", "jar_closed"))
        if pot is not None:
            pot &= set(station["food_ids"])
        deposited = set(station["deposited_ids"])
        pot_ids, jar_ids = set(station["pot_ids"]), set(station["jar_ids"])
        recipes = station.get("deposit_food_ids")
        # Earlier private traces have no release-time meal identity. An empty
        # inventory still proves that the cube criterion is unmet at reset.
        exact = False if not pot_ids or not deposited else None
        if pot is not None and tomatoes is not None and apples is not None and recipes is not None:
            required = tomatoes | apples
            exact = (bool(tomatoes and apples) and required <= pot and len(pot_ids) == 1
                     and pot_ids <= deposited and jar_ids == set(CUBES) - pot_ids
                     and all(self.quiet(n) and required <= set(recipes.get(n, ())) for n in pot_ids))
        return dict(jar_open=self.t > 0 and station["jar_open"],
                    sugar_pick=self.t > 0 and bool(station["picked_ids"]),
                    sugar_pot=self.stable("sugar-in-pot", exact),
                    jar_closed=self.stable("sugar-lid", station["lid_reclosed"]
                                           and self.quiet("SugarLid") and self.quiet("SugarJar")))

    def _d1(self):
        pot = self.load("Pot")
        if self.whole_pot_tomato is None and pot is not None:
            candidates = {n for n in self.exits if self.whole(n) and n in pot}
            if len(candidates) == 1:
                self.whole_pot_tomato, = candidates
        target = self.whole_pot_tomato
        portions = {target: {target}} if target and self.whole(target) else {}
        heat = self.heat(set(portions), 1)
        served = (None if self.thermal is None else
                  either(both(self.food_state(n, "soft"), self.plate_or_bowl(n, "Pot")) for n in portions))
        return dict(
            water=self.water_ready,
            **self.salt(portions),
            heat=heat,
            soft_pot=both(self.water_ready, served),
            off=self.off(),
            stock=self.fridge_stock(),
        )

    def _d2(self):
        pot, foods, ears = self.bodies["Pot"], self.load("Pot"), self.ears()
        pot_ml = self.water.get("pot_ml")
        empty = both(None if pot_ml is None else pot_ml == 0., None if foods is None else not foods)
        grate = ("Pot", "Trivet") in self.support
        if grate:
            self.pot_on_grate = pot[2]
            self.lift_started = both(ears, empty)
        else:
            self.lift_started = both(self.lift_started, ears, empty)
        raised = not grate and self.pot_on_grate is not None and pot[2] > self.pot_on_grate + 0.015
        return dict(
            lift=None if ears is None or foods is None else both(self.lift_started, raised),
            pot_b=both(self.independent_rest("Pot", "TableB"), empty),
        )

    def tomato_batch(self):
        sources = [n for n in self.exits if n in self.cuts and self.cut_times[n] > self.exits[n]]
        # For paired cooking tasks one tomato is used; a whole second fruit must remain in stock.
        if not sources:
            return None, set() if self.has_cuts else None
        n = min(sources, key=self.cut_times.get)
        return n, self.cuts[n]

    def batch_cut(self, n):
        return self.cut(n) if n else (False if self.has_cuts else None)

    def soft_in_pot(self, p):
        if self.thermal is None or p is None or self.load("Pot") is None:
            return None
        return bool(p) and p <= self.load("Pot") and both(*(self.food_state(n, "soft") for n in p))

    def _d3(self):
        n, tomatoes = self.tomato_batch()
        apples = self.pieces("Apple")
        base = both(self.water_ready, self.soft_in_pot(tomatoes))
        if base is True and self.soft_base_time is None:
            self.soft_base_time = self.t
        if base is None and self.possible_base_time is None:
            self.possible_base_time = self.t
        pot = self.load("Pot")
        if apples and pot is not None and apples & pot and self.first_apple_entry is None:
            self.first_apple_entry = self.t
        before_apple = False
        if self.first_apple_entry is not None:
            if self.soft_base_time is not None and self.soft_base_time < self.first_apple_entry:
                before_apple = True
            elif self.possible_base_time is not None and self.possible_base_time < self.first_apple_entry:
                before_apple = None
        add = (None if pot is None or apples is None or self.thermal is None
               else both(before_apple, bool(apples) and apples <= pot))
        return dict(
            water=self.water_ready,
            cut_t=self.batch_cut(n),
            cut_a=self.cut("Apple"),
            **self.sugar(tomatoes, apples),
            base=base,
            add=add,
            dish=both(
                self.water_ready, self.portion(tomatoes, "Pot", 6, state="soft"),
                self.portion(apples, "Pot", 6, state="soft")
            ),
            off=self.off(),
            fridge=self.fridge_stock(),
        )

    def _d4(self):
        n, p = self.tomato_batch()
        soft = self.soft_in_pot(p)
        salt = self.salt({n: p} if n else {})
        carry = self.carried("Pot", p if soft and salt["salt_pour"] else set(), "TableB", "TableA", True)
        return dict(
            cut_t=self.batch_cut(n),
            soft=soft,
            **salt,
            carry=carry,
            served=both(self.independent_rest("Pot", "TableA"), self.portion(p, "Pot", 6, state="soft")),
            off=self.off(),
            fridge=self.fridge_stock(),
        )

    def _e1(self):
        return dict(
            bowl=self.independent_rest("BowlSmall", "TableA"),
            take=None if self.angle is None else bool(self.new_exits),
            serve=either(both(self.whole(n), self.plate_or_bowl(n, "BowlSmall")) for n in self.exits),
            close=self.fridge_stock(),
        )

    def _e2(self):
        n, p = self.tomato_batch()
        return dict(
            cut_t=self.batch_cut(n),
            heat_half=self.heat(p, 3),
            raw_plate=self.portion(p, "Plate", 3, state="raw"),
            soft_bowl=self.portion(p, "BowlSmall", 3, True, "soft"),
            off=self.off(),
            stock=self.fridge_stock(),
        )

    def _e3(self):
        arrived = self.carried("BowlLarge", TOM if TOM <= self.exits.keys() else set(), "TableA", "TableB")
        if arrived and self.arrival is None:
            self.arrival = self.t
        bowl, pot = self.load("BowlLarge"), self.load("Pot")
        if self.arrival is not None and bowl is not None and pot is not None:
            for n in TOM:
                if n in bowl:
                    self.unloading.add(n)
                elif n in self.unloading:
                    if n in pot and self.t > self.arrival:
                        self.unloaded.add(n)
                        self.unloading.discard(n)
                    elif any(
                        child == n and parent not in ("BowlLarge", "Pot", "Robot")
                        for child, parent in self.support
                    ):
                        self.unloading.discard(n)
        b, p = self.bodies["BowlLarge"], self.bodies["Pot"]
        return dict(
            carry=arrived,
            unload=None if bowl is None or pot is None else TOM <= self.unloaded,
            pot=both(
                self.rest("Pot", "Trivet"), *(both(self.whole(n), self.plate_or_bowl(n, "Pot")) for n in TOM)
            ),
            park=both(
                self.independent_rest("BowlLarge", "TableB"),
                None if bowl is None else not bowl,
                math.dist(b[:2], p[:2]) <= NEAR_POT,
            ),
            close=self.closed_after(TOM),
        )

    def _e4(self):
        n, p = self.tomato_batch()
        a, b = self.pieces("Apple"), self.pieces("Pear")
        plate = self.load("Plate")
        cold = both(
            self.portion(a, "Plate", 6, state="raw"),
            self.portion(b, "Plate", 6, state="raw"),
            None if plate is None or a is None or b is None else plate == a | b,
            either(self.independent_rest("Plate", surface) for surface in TABLES | {"Board", "Shelf"}),
        )
        hot = both(
            self.portion(p, "BowlLarge", 6, True, "soft"),
            either(self.independent_rest("BowlLarge", surface) for surface in TABLES | {"Board", "Shelf"}),
        )
        return dict(
            cut_a=self.cut("Apple"),
            cut_p=self.cut("Pear"),
            cut_t=self.batch_cut(n),
            heat_t=self.heat(p, 6),
            cold_plate=cold,
            hot_bowl=hot,
            off=self.off(),
            stock=self.fridge_stock(),
        )


Observer = SuiteObserver
