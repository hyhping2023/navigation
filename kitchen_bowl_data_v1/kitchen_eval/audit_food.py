"""Read-only audit of food sensor trails and scored outcomes for a kitchen suite run."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from .catalog import ROOT, recorded_catalog
from .cooking import FOODS, STATES, THRESHOLDS, ThermalClock
from .scoring import evaluate
from .suite_episode import file_sha, save

DT = 1 / 120
WEDGES = {p: [f"{p}W{i}" for i in range(1, 7)] for p in FOODS}
SOURCE = {item: p for p in FOODS for item in (p, *WEDGES[p])}
# These rubrics include a final food-state requirement even when cooking is not instructed.
DONENESS = {
    "B3": ["pear_whole"], "B4": ["soft_one", "raw_other"], "C3": ["cold_bowl"],
    "D1": ["soft_pot"], "D3": ["base", "dish"], "D4": ["soft", "served"],
    "E2": ["raw_plate", "soft_bowl"], "E4": ["cold_plate", "hot_bowl"],
}
SOFT_COUNTS = {
    "B4": {"soft_one": 1}, "D1": {"soft_pot": 1}, "D3": {"base": 6, "dish": 12},
    "D4": {"soft": 6, "served": 6}, "E2": {"soft_bowl": 3}, "E4": {"hot_bowl": 6},
}
HEAT_COUNTS = {"heat_one": 1, "heat": 1, "heat_half": 3, "heat_t": 6}
CUT_SOURCE = {"cut_apple": ["Apple"], "cut_a": ["Apple"], "cut_pear": ["Pear"],
              "cut_p": ["Pear"], "cut_t": ["TomatoLeft", "TomatoRight"]}


def cut_event_valid(event, active, bodies):
    parent = event.get("parent")
    children = event.get("pieces", [])
    return (parent in WEDGES and sorted(children) == WEDGES[parent]
            and parent not in active and set(children) <= active & bodies
            and event.get("valid") is True
            and bool(set(event.get("blades", [])) & {"Blade1", "Blade2", "Blade3"})
            and event.get("first_impulse_Ns", 0) > 0 and event.get("height", 0) > 0
            and event.get("travel_m", 0) >= .72 * event["height"]
            and 0 <= event.get("peak_alignment_m", math.inf) <= .014)


def food_evidence(records, end_t):
    """Summarize sampled measurements. The recorder also emits every cut and state change."""
    issues, gaps = set(), set()
    events, split, items, offsets = [], set(), {}, {}
    last_t, count, ever_on, max_gap = None, 0, False, 0.
    cut_complete = thermal_complete = stove_complete = True
    final_active = final_thermal = final_support = final_contents = target = None
    for record in records:
        t, f = record["t"], record["facts"]
        if (last_t is None and t != 0) or (last_t is not None and t <= last_t):
            raise ValueError("Invalid physics clock")
        if last_t is not None:
            max_gap = max(max_gap, t - last_t)
        previous_t, last_t, count = last_t, t, count + 1
        previous_support = final_support
        final_active = f.get("active_foods")
        active = set(final_active or [])
        bodies = set(f.get("bodies") or {})
        cuts = f.get("cuts")
        if cuts is None or final_active is None or "bodies" not in f:
            gaps.add("cut or active body channel")
            cut_complete = False
        for event in cuts or []:
            parent = event.get("parent")
            valid = cut_event_valid(event, active, bodies) and parent not in split
            support_pair = (parent, "Board")
            board_seen = support_pair in set(map(tuple, f.get("support") or ()))
            previous_adjacent = previous_t is not None and t - previous_t <= DT + 1e-7
            if not board_seen and previous_adjacent and previous_support is not None:
                board_seen = support_pair in set(map(tuple, previous_support))
                if not board_seen and f.get("support") is not None:
                    issues.add(f"{parent} cut lacks board support on adjacent physics frames")
                    valid = False
            events.append(dict(t=t, valid_stroke_and_bodies=valid,
                               board_support_corroborated=board_seen or (False if previous_adjacent else None),
                               stroke=event))
            if valid:
                split.add(parent)
            else:
                issues.add(f"{parent} cut lacks a unique qualifying stroke and six live bodies")
        if cut_complete:
            expected = {n for p in FOODS for n in (WEDGES[p] if p in split else [p])}
            if expected != active or not active <= bodies:
                issues.add("Active food identities differ from the recorded split history")
        target = f.get("target_tomato", target)
        final_support, final_contents = f.get("support"), f.get("contents")
        if final_support is None or final_contents is None:
            gaps.add("support or container channel")
        final_thermal = f.get("thermal")
        on = (final_thermal or {}).get("stove_on")
        if type(on) is bool:
            ever_on |= on
        else:
            stove_complete = False
        if final_thermal is None or not isinstance(final_thermal.get("items"), dict):
            thermal_complete = False
            gaps.add("thermal samples")
            continue
        thermal_items = final_thermal["items"]
        if final_active is None or set(thermal_items) != active:
            thermal_complete = False
            gaps.add("thermal item inventory")
        supported = final_thermal.get("pot_supported")
        wet_ready = True
        if final_thermal.get("water_required") is True:
            water = f.get("water") or {}
            wet_ready = water.get("water_ready")
            if type(wet_ready) is not bool:
                gaps.add("water volume for wet cooking")
                thermal_complete = False
            elif wet_ready and water.get("wet_dt_s") == 0:
                # The last drop can reach the threshold exactly at the end of a substep.
                wet_ready = False
        if type(on) is not bool or type(supported) is not bool:
            thermal_complete = False
            gaps.add("stove or pot support channel")
        for name, row in thermal_items.items():
            if name not in SOURCE:
                issues.add(f"Unrecognized food body {name}")
                continue
            dose, state = row.get("dose_s"), row.get("state")
            heating, in_pot = row.get("heating"), row.get("in_pot")
            if (type(dose) not in (int, float) or not math.isfinite(dose)
                    or state not in STATES or type(heating) is not bool or type(in_pot) is not bool):
                thermal_complete = False
                gaps.add(f"{name} thermal fields")
                continue
            if dose < 0 or (name in items and dose + 1e-8 < items[name]["max_dose_s"]):
                issues.add(f"{name} cumulative dose became negative or decreased")
            if name in items:
                previous = items[name]
                if dose - previous["max_dose_s"] > t - previous["last_t"] + 1e-7:
                    issues.add(f"{name} dose increase exceeds elapsed simulation time")
            if None not in (on, supported, wet_ready) and heating != bool(on and supported and in_pot and wet_ready):
                issues.add(f"{name} heating conflicts with knob, pot support, occupancy or required water")
            p = SOURCE[name]
            if name != p and name not in offsets and any(e.get("parent") == p for e in cuts or []):
                # The clock transfers whole-fruit exposure before stepping the new bodies.
                profiles = {p: (FOODS[p], "whole"), name: (FOODS[p], "wedge")}
                clock = ThermalClock(profiles)
                inherited = max(0., dose - (DT if heating else 0.))
                clock.equivalent[p] = clock.doses[p] = inherited
                clock.inherit(p, [name])
                offsets[name] = clock.equivalent[name] - inherited
            if p == name or name in offsets:
                profile = FOODS[p], "whole" if p == name else "wedge"
                implied = STATES[sum(dose + offsets.get(name, 0.) + 1e-9 >= v for v in THRESHOLDS[profile])]
                if implied != state:
                    issues.add(f"{name} state conflicts with dose and species/size thresholds")
            observed = items.setdefault(name, dict(max_dose_s=0., states_seen=[], effective_heat_seen=False))
            if state not in observed["states_seen"]:
                observed["states_seen"].append(state)
            observed["last_t"] = t
            observed["max_dose_s"] = max(observed["max_dose_s"], dose)
            observed["effective_heat_seen"] |= bool(heating and in_pot and on and supported and dose > 0)
    if last_t is None or last_t > end_t + 1e-7:
        raise ValueError("Physics trail is empty or extends beyond the score clock")
    # Periodic samples occur at 0.1 s intervals, plus cuts, state and criterion changes.
    if max(max_gap, end_t - last_t) > .1 + DT + 1e-7:
        cut_complete = thermal_complete = stove_complete = False
        gaps.add("physics trail coverage")
    final_states = (final_thermal or {}).get("items") or {}
    foods = {}
    for p in FOODS:
        active = None if final_active is None else sorted(n for n in final_active if SOURCE.get(n) == p)
        parts = {n: row for n, row in items.items() if SOURCE[n] == p}
        for n, row in parts.items():
            row["last_sample"] = final_states.get(n)
            if active is not None and n in active:
                row["last_support"] = None if final_support is None else [b for a, b in final_support if a == n]
                row["last_containers"] = None if final_contents is None else [v for v, ids in final_contents.items() if n in ids]
        foods[p] = dict(active_parts=active, parts=parts)
    return dict(samples=count, last_sample_s=last_t, score_end_s=end_t, target_tomato=target,
                split_fruits=sorted(split) if cut_complete else None, cut_events=events,
                max_dose_s=max((r["max_dose_s"] for r in items.values()), default=None) if thermal_complete else None,
                stove_on_seen=ever_on if stove_complete else None,
                last_stove_on=(final_thermal or {}).get("stove_on"),
                last_off_after_heat=(final_thermal or {}).get("off_after_heat"), foods=foods,
                gaps=sorted(gaps), issues=sorted(issues))


def criterion_history(task, timeline):
    result = {}
    for rule in task["criteria"]:
        key = rule["id"]
        values = [r["states"][key] for r in timeline]
        known = [v for v in values if v is not None]
        losses = sum(a and not b for a, b in zip(known, known[1:]))
        gains = sum(not a and b for a, b in zip(known, known[1:]))
        recoveries = max(0, gains - (1 if known and not known[0] else 0))
        result[key] = dict(kind=rule["kind"], after=rule.get("after", []), final=values[-1],
                           ever_met=True if True in values else None if None in values else False,
                           losses=losses, recoveries=recoveries)
    return result


def cross_check(task, food, criteria):
    issues = list(food["issues"])
    cuts = food["split_fruits"]
    for key, rule in criteria.items():
        sources = ([food["target_tomato"]] if key == "cut_target" else CUT_SOURCE.get(key))
        if cuts is not None and sources and all(sources):
            present = any(p in cuts for p in sources)
            # Tomato cuts additionally require the selected/retrieved stock provenance.
            if (rule["ever_met"] and not present) or (
                key in {"cut_apple", "cut_pear", "cut_a", "cut_p"} and present and rule["ever_met"] is False
            ):
                issues.append(f"{key} score and physical split disagree")
        if food["max_dose_s"] is None or not rule["ever_met"]:
            continue
        needed = SOFT_COUNTS.get(task, {}).get(key)
        if needed or key in HEAT_COUNTS:
            if key == "dish":
                candidates = [r for p, f in food["foods"].items() if p != "Pear"
                              for n, r in f["parts"].items() if n != p]
            else:
                whole = task in {"D1", "B4"}
                candidates = [r for p in ("TomatoLeft", "TomatoRight")
                              for n, r in food["foods"][p]["parts"].items() if (n == p) == whole]
            if needed and sum("soft" in r["states_seen"] for r in candidates) < needed:
                issues.append(f"{key} credited without the necessary observed soft bodies")
            if key in HEAT_COUNTS and sum(r["max_dose_s"] > 0 for r in candidates) < HEAT_COUNTS[key]:
                issues.append(f"{key} credited without the necessary positive item doses")
    def terminal_count(parents, form, state, vessel):
        counts = []
        for parent in parents:
            parts = food["foods"][parent]["parts"]
            counts.append(sum((name == parent) == (form == "whole")
                              and row["last_sample"] is not None
                              and row["last_sample"]["state"] == state
                              and (state != "raw" or row["states_seen"] == ["raw"])
                              and vessel in (row.get("last_containers") or [])
                              for name, row in parts.items()))
        return max(counts, default=0)

    # Necessary ingredient-specific end states, in addition to the replayed stability,
    # fridge, ordering and exact-contents rules. One tomato batch must come from one fruit.
    tomato = ["TomatoLeft", "TomatoRight"]
    target = [food["target_tomato"]] if food["target_tomato"] in tomato else []
    requirements = {
        "pear_whole": [(["Pear"], "whole", "raw", "Plate", 1)],
        "soft_one": [(tomato, "whole", "soft", "Plate", 1)],
        "raw_other": [(tomato, "whole", "raw", "Plate", 1)],
        "cold_bowl": [(target, "wedge", "raw", "BowlSmall", 6)],
        "soft_pot": [(tomato, "whole", "soft", "Pot", 1)],
        "dish": [(tomato, "wedge", "soft", "Pot", 6), (["Apple"], "wedge", "soft", "Pot", 6)],
        "served": [(tomato, "wedge", "soft", "Pot", 6)],
        "raw_plate": [(tomato, "wedge", "raw", "Plate", 3)],
        "soft_bowl": [(tomato, "wedge", "soft", "BowlSmall", 3)],
        "cold_plate": [([fruit], "wedge", "raw", "Plate", 6) for fruit in ("Apple", "Pear")],
        "hot_bowl": [(tomato, "wedge", "soft", "BowlLarge", 6)],
    }
    if not food["gaps"]:
        for key, limits in requirements.items():
            if criteria.get(key, {}).get("final"):
                for parents, form, state, vessel, count in limits:
                    if terminal_count(parents, form, state, vessel) < count:
                        issues.append(f"{key} credited without {count} {state} {form} food bodies in {vessel}")
        if criteria.get("off", {}).get("final") and not (
            food["last_stove_on"] is False and food["last_off_after_heat"] is True
        ):
            issues.append("off credited without final shutoff after heat")
    return issues


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_episode(path, task, cfg, seed):
    manifest, score = (json_file(path / n) for n in ("manifest.json", "result.json"))
    identity = f"{cfg['run_id']}/{task['id']}/{seed}"
    if (score["episode_id"] != identity or manifest["episode_id"] != identity
            or manifest["fingerprint"] != cfg["fingerprint"] or manifest["model"] != cfg["model_name"]
            or manifest["task"] != task["id"] or manifest["seed"] != seed):
        raise ValueError(f"Run provenance mismatch at {path}")
    for name in ("episode.json.gz", "physics.jsonl.gz"):
        if file_sha(path / name) != score["evidence_sha256"].get(name):
            raise ValueError(f"Evidence hash mismatch for {path / name}")
    with gzip.open(path / "episode.json.gz", "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    replay = evaluate(task, trace)
    if not trace["ended"] or replay["final"] != score["final"] or trace["frames"][0]["values"] != score["initial"]:
        raise ValueError(f"Score replay mismatch at {path}")
    criteria = criterion_history(task, replay["timeline"])
    with gzip.open(path / "physics.jsonl.gz", "rt", encoding="utf-8") as stream:
        physics = food_evidence((json.loads(line) for line in stream), replay["final"]["t"])
    return dict(task=task["id"], seed=seed, status="completed", success=score["final"]["success"],
                met=score["final"]["met"], total=score["final"]["total"],
                floor_drops=score["final"]["incidents"], recovered_drops=score["final"]["recovered"],
                criteria=criteria, physics=physics, issues=cross_check(task["id"], physics, criteria))


def audit_run(root):
    cfg = json_file(root / "run.json")
    catalog = recorded_catalog(cfg)
    rows, rules = [], {}
    for key in cfg["tasks"]:
        task = catalog[key]
        rules[key] = dict(title=task["title"], requires=task.get("requires", []),
                          doneness=DONENESS.get(key, []), criteria=task["criteria"])
        for seed in cfg["seeds"]:
            path = root / "episodes" / key / str(seed)
            if (path / "result.json").is_file():
                rows.append(audit_episode(path, task, cfg, seed))
            else:
                status = "error" if (path / "error.json").is_file() else "pending"
                rows.append(dict(task=key, seed=seed, status=status))
    return dict(run_id=cfg["run_id"], model=cfg["model_name"], fingerprint=cfg["fingerprint"],
                rules=rules, episodes=rows)


def physical_fixture(cfg):
    path = ROOT / "validation" / "food_fixture.json"
    if not path.is_file():
        return {"status": "unavailable"}
    data = json_file(path)
    mismatches = []
    for name, digest in data["sha256"].items():
        # Match the execution environment of this run, including past scenes.
        # Some older manifests omit the standalone fixture script itself.
        observed = cfg["versions"].get(name)
        if observed is None:
            local = ROOT / name
            observed = file_sha(local) if local.is_file() else None
        if observed != digest:
            mismatches.append(name)
    return dict(status="matched" if not mismatches and data["passed"] and all(data["checks"].values()) else "unverified",
                mismatches=mismatches, checks=data["checks"], path="validation/food_fixture.json")


def group_counts(rows, keys):
    values = [r["criteria"][key]["final"] for r in rows for key in keys]
    return dict(passed=values.count(True), failed=values.count(False), unknown=values.count(None))


def physical_metrics(rows):
    trails = [r["physics"] for r in rows]
    cuts = [p for p in trails if p["split_fruits"] is not None]
    stove = [p["stove_on_seen"] for p in trails if p["stove_on_seen"] is not None]
    thermal = [p for p in trails if p["max_dose_s"] is not None]
    doses = [p["max_dose_s"] for p in thermal]
    states = [{state for fruit in p["foods"].values() for item in fruit["parts"].values()
               for state in item["states_seen"]} for p in thermal]

    def count(values):
        return dict(count=sum(values) if values else None, known_episodes=len(values))

    return dict(
        split_episodes=count([bool(p["split_fruits"]) for p in cuts]),
        split_fruits=count([len(p["split_fruits"]) for p in cuts]),
        generated_wedges=count([sum(len(e["stroke"]["pieces"]) for e in p["cut_events"]
                                    if e["valid_stroke_and_bodies"]) for p in cuts]),
        stove_on_episodes=count(stove),
        positive_dose_episodes=count([v > 0 for v in doses]),
        soft_episodes=count(["soft" in seen for seen in states]),
        overdone_episodes=count(["overdone" in seen for seen in states]),
        max_item_dose_s=dict(value=max(doses, default=None), known_episodes=len(doses)),
    )


def metrics(report):
    rows = [r for r in report["episodes"] if r["status"] == "completed"]
    groups = {}
    for title in ("cut", "cooking", "doneness"):
        per_task = {}
        for key, spec in report["rules"].items():
            keys = ([r["id"] for r in spec["criteria"] if r["id"].startswith("cut_")] if title == "cut"
                    else spec["doneness"] if title == "doneness"
                    else [r["id"] for r in spec["criteria"] if r["id"] in HEAT_COUNTS or r["id"] in ("base", "soft")])
            if not keys:
                continue
            completed = [r for r in rows if r["task"] == key]
            per_task[key] = dict(episode_count=len(completed), **group_counts(completed, keys))
        groups[title] = dict(tasks=len(per_task), episodes=sum(v["episode_count"] for v in per_task.values()),
                             **{k: sum(v[k] for v in per_task.values()) for k in ("passed", "failed", "unknown")})
    statuses = Counter(r["status"] for r in report["episodes"])
    return dict(scheduled=len(report["episodes"]), completed=statuses["completed"], errors=statuses["error"],
                pending=statuses["pending"], physical_discrepancy_episodes=sum(bool(r["issues"]) for r in rows),
                missing_channel_episodes=sum(bool(r["physics"]["gaps"]) for r in rows),
                physics=physical_metrics(rows), criteria=groups)


def render(report):
    summary = report["summary"]
    physics = summary["physics"]

    def observed(key):
        row = physics[key]
        value = row.get("count", row.get("value"))
        return f'{value:.4g}/{row["known_episodes"]}' if value is not None else "未知/0"

    lines = [
        f'# {report["model"]} 食材判分审计', '',
        f'已完成 {summary["completed"]}/{summary["scheduled"]} 回合。'
        f'物理证据与得分矛盾 {summary["physical_discrepancy_episodes"]} 回合，'
        f'通道缺失 {summary["missing_channel_episodes"]} 回合。',
        '', '下表分母为该项证据完整的已完成回合数。实切原果和生成果瓣按物体总数统计。',
        '', '| 物理指标 | 实测值/已知回合 |',
        '|---|---:|',
        f'| 有效切割回合 | {observed("split_episodes")} |',
        f'| 实切原果（个） | {observed("split_fruits")} |',
        f'| 生成果瓣（瓣） | {observed("generated_wedges")} |',
        f'| 曾开炉回合 | {observed("stove_on_episodes")} |',
        f'| 食材热剂量大于零的回合 | {observed("positive_dose_episodes")} |',
        f'| 食材曾达软熟的回合 | {observed("soft_episodes")} |',
        f'| 食材曾达过熟的回合 | {observed("overdone_episodes")} |',
        f'| 单个食材最高热剂量（秒） | {observed("max_item_dose_s")} |',
        '', '切割按合格压切事件和六个同源独立刚体计。有效加热要求开炉、锅受炉架支撑、食材在锅内。'
        '熟度按食材种类和整果或果瓣的累计热剂量分为生鲜、升温、软熟、过熟。'
        '表中切割得分和熟度得分为通过条件数/已判条件数，问号表示未知条件数，横线表示任务无此条件。'
        '生熟分数含放盘、入碗、先后次序等任务条件。', '',
        '| 任务 | 完成回合 | 完整成功 | 切割得分 | 熟度得分 | 实切原果数 | 最高热剂量（秒） | 掉落/找回 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key, spec in report["rules"].items():
        scheduled = [r for r in report["episodes"] if r["task"] == key]
        rows = [r for r in scheduled if r["status"] == "completed"]

        def fraction(keys):
            if not keys or not rows:
                return "—" if not keys else "?"
            counts = group_counts(rows, keys)
            unknown = counts["unknown"]
            return f'{counts["passed"]}/{counts["passed"] + counts["failed"]}' + (f'，? {unknown}' if unknown else '')

        cut = fraction([r["id"] for r in spec["criteria"] if r["id"].startswith("cut_")])
        done = fraction(spec["doneness"])
        doses = [r["physics"]["max_dose_s"] for r in rows]
        splits = [r["physics"]["split_fruits"] for r in rows]
        dose = "?" if not rows or None in doses else f'{max(doses):.4g}'
        count = "?" if not rows or None in splits else str(sum(len(s) for s in splits))
        success = [r["success"] for r in rows]
        successes = (f"{success.count(True)}/{len(success) - success.count(None)}"
                     + (f"，? {success.count(None)}" if None in success else "")) if rows else "?"
        drop = f'{sum(r["floor_drops"] for r in rows)}/{sum(r["recovered_drops"] for r in rows)}' if rows else "?"
        lines.append(f'| {key} {spec["title"]} | {len(rows)}/{len(scheduled)} | {successes} | {cut} | {done} | {count} | {dose} | {drop} |')
    lines.extend(['', '原始物理轨迹以约 0.1 秒为间隔保存，并额外保存所有压切、熟度状态和评分条件的变化。'
                  '表中热剂量是保存样本中单个食材的最大累计值。每个回合的 JSON 列出各原果和果瓣的剂量、'
                  '出现过的熟度、最后一次采样的位置归属，以及各评分条件失分和恢复的次数。'])
    fixture = report["fixture"]
    if fixture["status"] == "matched":
        lines.extend(['', f'已有独立 PhysX 夹具的 {len(fixture["checks"])} 项检查通过，'
                      '代码与资产哈希匹配。夹具使用特权摆位验证压切、分瓣、份数纠正和热状态继承。'])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out-dir", type=Path, help="Default to the supplied run directory.")
    args = parser.parse_args()
    report = audit_run(args.run)
    report["summary"] = metrics(report)
    report["fixture"] = physical_fixture(json_file(args.run / "run.json"))
    dest = args.out_dir or args.run
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "food_audit.json", report)
    (dest / "food_audit.md").write_text(render(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
