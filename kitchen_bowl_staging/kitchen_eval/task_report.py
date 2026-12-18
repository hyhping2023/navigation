"""Build the portable Chinese task report from the live catalogue and scorer."""
import base64
from collections import Counter
from html import escape
import json

from .catalog import PACKAGE, ROOT, load_catalog
from .dashboard import scored_examples


# Interpretive tags for the report. Official scoring conditions come from the catalogue.
ABILITIES = {
    "A1": ("跨工位移放", "保留指定物体"),
    "A2": ("工具压切", "同源果瓣追踪"),
    "A3": ("工具压切", "计数与分份", "独立承托"),
    "A4": ("工具压切", "保载运输", "水槽放置"),
    "B1": ("嵌套取物", "独立承托"),
    "B2": ("餐具拆叠", "恢复嵌套关系"),
    "B3": ("工具压切", "生鲜拼盘", "组合交付"),
    "B4": ("冷藏取料", "生熟区分", "炉具收尾"),
    "C1": ("冷藏取料", "保留库存", "取后关门"),
    "C2": ("冷藏存放", "保留库存", "关门"),
    "C3": ("按位置选物", "同源果瓣追踪", "冷切装碗"),
    "C4": ("双臂协作", "清理板面", "连续取料"),
    "D1": ("定量加水", "撒盐与归位", "湿热熟度控制"),
    "D2": ("双耳抓持", "双臂协作", "稳定放锅"),
    "D3": ("定量加水", "分段下料", "开盖取糖与归盖", "熟度控制"),
    "D4": ("撒盐与归位", "熟度控制", "双臂保载运输"),
    "E1": ("冷藏取料", "独立承托", "组合交付"),
    "E2": ("同源果瓣追踪", "计数与分份", "生熟区分"),
    "E3": ("冷藏取料", "保载运输", "卸料与收纳"),
    "E4": ("工具压切", "冷热双份交付", "多目标排序"),
}

CATEGORIES = {
    "A": "从整果到等份，检查果瓣身份、数量和去向。",
    "B": "拆叠餐具、独立放稳，再按要求完成拼盘。",
    "C": "从指定位置取放食材，同时照看箱门和库存。",
    "D": "协调锅具、加水、加热与调味，判断何时关火。",
    "E": "跨工位衔接取料、加工和交付，保留整单所需的状态。",
}

SCENES = [
    ("worktables", "固定厨房与 L1 双臂机器人", "双工位全景"),
    ("water-bowl", "炉具桌上盛清水的大水碗，旁边是卡式炉和锅", "大水碗与炉具"),
    ("ring-cutter", "砧板上的圆环切块器", "压切工位"),
    ("seasonings-open", "盐罐和揭盖后的冰糖罐", "调味工位"),
]


def task_row(task):
    code = task["id"]
    rules = task["criteria"]
    tags = "".join(f'<span class="tag">{escape(t)}</span>' for t in ABILITIES[code])
    items = []
    for rule in rules:
        kind = "事件" if rule["kind"] == "event" else "终态"
        need = rule.get("after", [])
        timing = "可在同一物理帧确认" if rule.get("allow_same_sample") else "前置条件"
        deps = f' <small>{timing} · {", ".join(map(escape, need))}</small>' if need else ""
        items.append(f'<li><span class="kind">{kind}</span><div>{escape(rule["label"])} '
                     f'<code>{escape(rule["id"])}</code>{deps}</div></li>')
    return (f'<details class="task" data-group="{task["group"]}" data-role="{task["role"]}" '
            f'id="task-{code}"><summary><span class="task-id">{code}</span>'
            f'<strong>{escape(task["title"])}</strong><span class="tags">{tags}</span>'
            f'<span class="role">{task["role"]}</span><span class="plus" aria-hidden="true"></span></summary>'
            f'<div class="task-body"><div><h4>给机器人的指令</h4><p>{escape(task["instruction"])}</p></div>'
            f'<div><h4>评分条件 · {len(rules)} 项</h4><ol>{"".join(items)}</ol></div></div></details>')


def history_note():
    path = ROOT / "runs/pi05_robocasa_human300_20261206/summary.json"
    if not path.is_file():
        return ""
    run = json.loads(path.read_text(encoding="utf-8"))
    tasks = run["tasks"]
    errors, recovered, success = (sum(t[key] for t in tasks) for key in
                                  ("floor_drop_episodes", "recovered_drop_episodes", "recovered_and_success"))
    rate = f"{recovered / errors:.0%}" if errors else "不可估计（分母为零）"
    return (f'<p class="history"><strong>历史实测 · π0.5 RoboCasa Human300</strong> '
            f'加入调料前的 {run["coverage"]["completed"]} 个回合中，{errors} 个发生落地，'
            f'{recovered} 个至少恢复一次，{success} 个恢复后整单成功。条件恢复率为{rate}。'
            f' <a href="../runs/pi05_robocasa_human300_20261206/index.html">原始报告 ↗</a></p>')


def water_fixture_note():
    path = ROOT / "validation/bowl_water_fixture.json"
    if not path.is_file():
        scene = json.loads((ROOT / "review/scene-check.json").read_text(encoding="utf-8"))
        reach = json.loads((ROOT / "validation/bowl_water_reach.json").read_text(encoding="utf-8"))
        bowl = scene["objects"]["WaterBowl"]
        observations = []
        if bowl["supports"] == ["TableB"] and bowl["speed_m_s"] == 0:
            observations.append(f'仿真运行 {scene["steps"]} 步后，水碗稳定在炉具桌上。')
        if reach["passed"] and reach["arm"] == "right":
            observations.append('右臂通过了接近碗沿和抬升的几何可达性检查。')
        return ('<p class="history"><strong>水碗版验证</strong> ' + "".join(observations)
                + 'D1、D3 的回放来自构造轨迹。带夹爪接触的倒水实测尚待完成。'
                ' <a href="../review/scene-check.json">场景检查 ↗</a>'
                ' <a href="../validation/bowl_water_reach.json">夹爪可达性 ↗</a></p>')
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not receipt.get("completed") or not receipt.get("passed"):
        raise ValueError("The water fixture needs a completed passing receipt before publishing measurements")
    steps = receipt["phases"]
    miss = steps["miss_ended"]["water"]
    short = steps["short_ended"]["water"]
    final = steps["top_up"]["water"]
    dry_dose = steps["short_ended"]["thermal"]["items"]["TomatoLeft"]["dose_s"]
    wet_dose = steps["wet_simmer"]["thermal"]["items"]["TomatoLeft"]["dose_s"]
    return (f'<p class="history"><strong>Isaac Sim 物理夹具实测 · {receipt["hz"]} Hz</strong> '
            f'夹具夹住碗沿，抬起装水的大碗。用夹具设定倾角和落点时，首次有 {miss["spilled_ml"]:.2f} mL 洒到锅外，'
            f'第二次后锅中有 {short["pot_ml"]:.2f} mL，第三次后锅中达到 {final["pot_ml"]:.2f} mL，'
            f'碗中剩余 {final["bowl_ml"]:.2f} mL。水量不足时番茄累计有效受热 {dry_dose:.0f} 秒，'
            f'达标后有效受热 {wet_dose:.2f} 秒，番茄进入软熟区间。'
            f' <a href="../validation/bowl_water_fixture.json">查看水量与接触记录 ↗</a></p>')


def build_task_report():
    catalog = load_catalog()
    if set(catalog) != set(ABILITIES) or {t["group"] for t in catalog.values()} != set(CATEGORIES):
        raise ValueError("Update the report capability map to match the current task catalogue")
    groups = {g: [t for t in catalog.values() if t["group"] == g] for g in CATEGORIES}
    buttons, rows = [], []
    for g, tasks in groups.items():
        name = escape(tasks[0]["category"])
        buttons.append(f'<button type="button" class="group-card" data-group="{g}" aria-pressed="false">'
                       f'<span class="group-meta"><b>{g}</b><small>{len(tasks)} 项</small></span>'
                       f'<strong>{name}</strong><span class="group-desc">{CATEGORIES[g]}</span></button>')
        rows.append(f'<div class="task-group" data-group="{g}"><h3>{g} <span>{name}</span></h3>'
                    + "".join(task_row(t) for t in tasks) + "</div>")
    scenes = []
    for i, (name, alt, caption) in enumerate(SCENES):
        data = base64.b64encode((ROOT / "review" / (name + ".png")).read_bytes()).decode("ascii")
        scenes.append(f'<img src="data:image/png;base64,{data}" alt="{alt}" data-caption="{caption}"'
                      f' width="1120" height="720" {"" if i == 0 else "hidden"}>')
    roles = Counter(t["role"] for t in catalog.values())
    stats = [(len(catalog), "任务", "五类厨房操作"), (roles["工单"], "组合工单", "多阶段交付"),
             (roles["诊断"], "诊断任务", "定位操作难点"),
             (sum(len(t["criteria"]) for t in catalog.values()), "评分条件", "逐项记录证据")]
    payload = {"tasks": {k: {"title": t["title"], "criteria": t["criteria"]} for k,t in catalog.items()},
               "demos": {d["id"]: d for d in scored_examples(catalog)}}
    fragments = {"scenes": "".join(scenes), "scene_count": str(len(scenes)), "groups": "".join(buttons), "tasks": "".join(rows),
                 "stats": "".join(f'<div><dd>{n}</dd><dt>{label}<small>{desc}</small></dt></div>'
                                  for n, label, desc in stats), "history": history_note(), "water_fixture": water_fixture_note(),
                 "data": json.dumps(payload, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).replace("<", "\\u003c")}
    assets = PACKAGE / "report_assets"
    template = (assets / "report.html").read_text(encoding="utf-8")
    fragments.update(css=(assets / "report.css").read_text(encoding="utf-8"),
                     js=(assets / "report.js").read_text(encoding="utf-8"))
    for key, value in fragments.items():
        template = template.replace(f"<!--{{{key}}}-->", value)
    return template
