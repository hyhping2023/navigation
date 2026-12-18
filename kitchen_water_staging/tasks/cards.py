"""Task definitions for the development protocol in DESIGN.md."""


def card(station, instruction, goals, counterexamples, gates=()):
    return dict(
        station=station,
        instruction=instruction,
        goals=goals,
        counterexamples=counterexamples,
        additional_release_gates=list(gates),
    )


CARDS = {
    "P1": card(
        "table_a",
        "用{hand_zh}手拿起水瓶，把它直立放进蓝框。",
        [
            "Only the assigned hand grasps, lifts the bottle base ≥0.03 m and releases it.",
            "The entire upright bottle footprint rests inside the frame for 1 s.",
        ],
        ["Pushed without lift", "Wrong hand touched the bottle", "Bottle tips on release"],
    ),
    "U1": card(
        "table_a",
        "把倒下的水瓶就地扶正，让带色环的一端朝上。",
        [
            "Start with bottle axis ≥75° from vertical.",
            "Release on the original table within 0.15 m of the initial midpoint, base down and axis ≤15° from up for 1 s.",
        ],
        ["Supported by storage box", "Bottle inverted"],
        ["Visible positive-axis bottle collar"],
    ),
    "U2": card(
        "table_a",
        "让空盘贴着台面滑进上菜圆环。",
        [
            "Start at least 0.15 m from the ring center. Maintain table support throughout motion.",
            "Release stably with plate center ≤0.02 m from ring center.",
        ],
        ["Picked up then placed in ring", "Plate center outside tolerance"],
    ),
    "P2": card(
        "table_a",
        "用{giver_zh}手拿起水瓶，空中交给{receiver_zh}手，直立放进蓝框。",
        [
            "Giver independently holds and lifts the bottle ≥0.03 m.",
            "Both hands contact it, then the receiver independently holds it ≥0.25 s. No external support during transfer.",
            "Receiver releases upright in the blue frame under P1 final tolerances.",
        ],
        ["Table-supported transfer", "Both grippers touch without independent receiver hold"],
    ),
    "U3": card(
        "fridge",
        "{door_instruction}",
        [
            "Open variant grips the handle, opens passively to clearance angle and holds contact ≥1 s.",
            "Close variant clears the opening, pushes the door closed and releases at ≤5° for ≥1 s.",
        ],
        ["Door swings past the threshold", "Rebounds after release"],
        ["Validated handle clearance and usable open angle"],
    ),
    "U4": card(
        "board",
        "把黄瓜沿砧板上的定位线摆正。",
        [
            "Initial length axis differs by ≥35° from the line.",
            "Release on board with center ≤0.02 m from line and long axis within 12° modulo 180°.",
        ],
        ["Centered but crosswise", "Aligned on the bare table"],
    ),
    "U5": card(
        "board",
        "夹住刀柄，把刀放回工具轮廓，刀柄朝向箭头。",
        [
            "Only grasp the handle. Place full tool footprint inside outline, handle facing marker within 15°.",
            "Release and stabilize for 1 s.",
        ],
        ["Blade touched by fingers", "Handle faces wrong end"],
        ["Shape-resolved finger contact"],
    ),
    "T1": card(
        "table_a",
        "按桌边的用餐朝向，把杯子放在餐盘右边，把水瓶摆在杯子后面。",
        [
            "Cup right of plate, edge gap 0.02–0.08 m. Bottle behind cup, edge gap 0.02–0.10 m.",
            "Orthogonal center misalignment ≤0.04 m for each relation. Cup and bottle upright and released. Plate displacement ≤0.02 m.",
        ],
        ["Only cup placed", "Plate moved too far"],
    ),
    "T2": card(
        "board",
        "腾空标出的板面，把番茄和胡萝卜放到旁边的停放区，黄瓜留在原地。",
        [
            "No footprint intersects marked board region at end.",
            "Tomato and carrot both supported in parking region. Cucumber displacement ≤0.02 m at every tick.",
        ],
        ["Pushed off table", "Cucumber moved and returned"],
    ),
    "T3": card(
        "board",
        "黄瓜和胡萝卜放进绿色区，番茄单独放进黄色区。",
        [
            "Cucumber and carrot each released fully inside green region on table.",
            "Tomato released fully inside yellow region. Either grouping order is valid.",
        ],
        ["All three in same zone", "Only object counts match"],
    ),
    "T4": card(
        "table_a",
        "把这盘杯子送到上菜圆环，杯子全程留在盘上。",
        [
            "Start with upright cup supported by plate ≥0.15 m from serving ring.",
            "Keep cup supported by plate throughout transport with tilt ≤15°. Release stably with plate centered within 0.02 m.",
        ],
        ["Cup and plate moved separately", "Cup tips in transit"],
        ["Persistent cup/plate contact and calibrated friction"],
    ),
    "F": card(
        "fridge",
        "一手扶门，另一手取出从冰箱正面看靠{target_side_zh}的饮料，直立放进绿框。",
        [
            "Grip handle and physically pull door from ≤5° to calibrated clearance angle.",
            "Other hand retrieves specified bottle. Opening angle and handle contact cover bottle and hand exit.",
            "Bottle fully supported inside green frame, upright and released.",
        ],
        ["Wrong bottle", "Door released before withdrawal"],
        ["Swept door, two-sided visibility and continuous bimanual reach"],
    ),
    "T5": card(
        "fridge",
        "扶住冰箱门，把台上这瓶补到层架原有饮料旁边。",
        [
            "Hold door through insertion and withdrawal of other hand.",
            "New bottle fully in cavity, supported upright by shelf, edge gap 0.01–0.05 m. Old bottle displacement ≤0.02 m.",
        ],
        ["Bottle on threshold", "Old bottle moved aside"],
        ["Cavity and passive handle reach"],
    ),
    "C": card(
        "board",
        "用{prep_hand_zh}手在标线处摆好黄瓜并撤手，用{tool_hand_zh}手夹住刀柄，让刀片在标线处接触黄瓜，最后归刀。",
        [
            "Prepare and release cucumber across board line. Prep hand clears contact site by ≥0.05 m.",
            "Other hand grasps handle. Blade descends ≥0.005 m and contacts cucumber within 0.015 m of line.",
            "Return and release tool within outline, stable ≥1 s. Contact between held blade and robot terminates.",
        ],
        ["Handle contacts vegetable", "Blade touches board only", "Blade contacts off-line"],
        ["Shape-level blade, handle and target contact positions"],
    ),
    "L1": card(
        "fridge",
        "取出冰箱右侧的饮料配台上这只杯子，摆到蓝色服务位，然后关好冰箱。",
        [
            "Hold door while withdrawing selected bottle and retrieving hand. Cup may be moved first.",
            "Cup and bottle upright inside service region, edge gap 0.02–0.08 m.",
            "After set assembled, physically close and release door ≤5° for 1 s. Both hands released.",
        ],
        ["Correct bottle but door open", "Set assembled after closing"],
        ["Cavity and passive handle reach"],
    ),
    "L2": card(
        "fridge",
        "取出冰箱原有饮料放在取用位，把待补位的饮料放回腾出的层架位，关门。",
        [
            "Track identities from reset. Retrieve original before filling same shelf slot with new bottle.",
            "Old bottle in pickup region, new bottle upright and shelf-supported in vacated slot. Food box displacement ≤0.02 m.",
            "Hands clear opening and door closed.",
        ],
        ["Same bottle removed and returned", "Correct inventory count but reversed identities"],
        ["Continuous retrieval and insertion into one vacated shelf slot"],
    ),
    "L3": card(
        "board",
        "用{prep_hand_zh}手摆黄瓜，撤手后用{tool_hand_zh}手持柄在标线处接触黄瓜。把黄瓜放到备好区，再沿线摆好胡萝卜，最后归刀，番茄留在原位。",
        [
            "Complete C preparation, hand clearance and valid controlled blade contact.",
            "Then move cucumber to prepared area before placing carrot on board aligned within 12°.",
            "Cucumber stays in its region. Return tool under U5 criteria and preserve tomato location.",
        ],
        ["Cucumber moved before contact", "Carrot placed before cucumber processed"],
        ["Shape-level contact positions and continuous work-order history"],
    ),
    "S1": card(
        "sink",
        "把台边的杯子放进水槽盆底待洗。",
        ["Whole cup below calibrated rim, supported by basin bottom and stably released."],
        ["Cup rests on rim", "Cup fell through basin"],
        [
            "Calibrated basin rim, inner wall and bottom collision",
            "Basin visibility and continuous cup trajectory",
        ],
    ),
    "S2": card(
        "sink",
        "把两只杯子都放到盆底，把盘子沿台面推到收纳环，清空原用餐区。",
        [
            "Both distinct cups qualify under S1 in either order.",
            "Slide plate into table storage ring and clear dining zone. Joint final state must hold.",
        ],
        ["Only one cup in basin", "Plate dropped while clearing table"],
        [
            "All S1 gates",
            "Room for two bottom-supported cups and one locked dock covering table and basin",
        ],
    ),
}

for identifier, item in CARDS.items():
    if identifier.startswith(("P", "U")):
        tier, seconds = "primitive", 60
    elif identifier in ("S1", "S2"):
        tier, seconds = "conditional", 90 if identifier == "S1" else 180
    elif identifier.startswith("L"):
        tier, seconds = "workflow", 180
    else:
        tier, seconds = "workstation", 90
    item.update(
        task_id=identifier,
        tier=tier,
        timeout_s=seconds,
        conditional=tier == "conditional",
        release_status="pending",
        holdout_work_order=identifier == "L2",
    )
