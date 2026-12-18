"""Recompute scores from recorded evidence and publish an offline benchmark report."""

from collections import Counter
import gzip
import hashlib
from html import escape
import json
import math
from pathlib import Path
from statistics import mean

from .catalog import recorded_catalog
from .scoring import evaluate
from .suite_episode import file_sha, save


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_episode(path, task, seed, *, fingerprint=None, episode_id=None, detail=False):
    manifest = read_json(path / "manifest.json")
    receipt = read_json(path / "result.json")
    if (
        manifest["task"] != task["id"]
        or manifest["seed"] != seed
        or manifest["instruction"] != task["instruction"]
    ):
        raise ValueError(f"Task, instruction or seed mismatch in {path}")
    if (fingerprint and manifest["fingerprint"] != fingerprint) or (
        episode_id and manifest["episode_id"] != episode_id
    ):
        raise ValueError(f"Protocol or episode identity mismatch in {path}")
    if "evidence_sha256" in receipt:
        for name in ("episode.json.gz", "physics.jsonl.gz", "actions.jsonl"):
            if file_sha(path / name) != receipt["evidence_sha256"].get(name):
                raise ValueError(f"Evidence hash mismatch: {path/name}")
    with gzip.open(path / "episode.json.gz", "rt", encoding="utf-8") as f:
        trace = json.load(f)
    score = evaluate(task, trace)
    if (
        receipt["episode_id"] != manifest["episode_id"]
        or receipt["final"] != score["final"]
        or receipt["initial"] != trace["frames"][0]["values"]
        or not trace["ended"]
    ):
        raise ValueError(f"Score replay mismatch in {path}")
    steps = []
    count = 0
    with (path / "actions.jsonl").open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            obs = row["observation"]
            image = f"rgb-{i:05}.jpg"
            if (
                row["step"] != i
                or obs["step"] != i
                or obs["episode_id"] != manifest.get("model_episode_id", manifest["episode_id"])
                or obs["episode_seed"] != seed
                or obs["instruction"] != task["instruction"]
                or row["image"] != image
                or hashlib.sha256((path / image).read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError(f"Action/image provenance mismatch in {path} at step {i}")
            if detail:
                steps.append(row)
            count += 1
    if count < 1 or count != receipt["decisions"]:
        raise ValueError(f"Missing model decisions in {path}")
    with gzip.open(path / "physics.jsonl.gz", "rt", encoding="utf-8") as f:
        first = f.readline()
        if not first or json.loads(first)["t"] != 0:
            raise ValueError(f"Missing initial physics evidence in {path}")
        water_rule = next((c for c in task["criteria"] if c["id"] == "water"), None)
        if water_rule:
            # Water counters are cumulative. An absent final channel stays unknown.
            last = first
            for last in f:
                pass
            receipt["water"] = terminal_water(json.loads(last)["facts"].get("water"),
                                              expected_source=water_rule.get("source_body", "MeasuringCup"))
    return receipt, score["timeline"], steps


def rate(success, total):
    return success / total if total else None


def terminal_water(state, *, expected_source=None):
    if not isinstance(state, dict):
        return None
    if "bowl_ml" in state:
        if expected_source == "MeasuringCup" or state.get("source_body") != "WaterBowl" or "cup_ml" in state:
            return None
        source_amount = "bowl_ml"
    else:
        # Cup-era episodes had no source_body field.
        if expected_source == "WaterBowl" or state.get("source_body") not in (None, "MeasuringCup"):
            return None
        source_amount = "cup_ml"
    volumes = (source_amount, "pot_ml", "spilled_ml")
    if any(type(state.get(k)) not in (int, float) or not math.isfinite(state[k]) or state[k] < 0 for k in volumes):
        return None
    if (type(state.get("attempts")) is not int or state["attempts"] < 0
            or "first_attempt_success" not in state or type(state["first_attempt_success"]) not in (bool, type(None))
            or type(state.get("recovered")) is not bool):
        return None
    result = {k: state[k] for k in (*volumes, "attempts", "first_attempt_success", "recovered")}
    if source_amount == "bowl_ml":
        result["source_body"] = state["source_body"]
    return result


def water_metrics(rows):
    completed = [r for r in rows if r["state"] == "completed"]
    observed = [r for r in completed if r.get("water") is not None]
    first_hits = sum(r["water"]["first_attempt_success"] is True for r in observed)
    first_misses = [r for r in observed if r["water"]["first_attempt_success"] is False]
    recovered = [r for r in first_misses if r["water"]["recovered"] is True]
    return dict(available=len(observed), missing=len(completed) - len(observed),
                no_attempt=sum(r["water"]["attempts"] == 0 for r in observed),
                unresolved_first=sum(r["water"]["attempts"] > 0 and
                                     r["water"]["first_attempt_success"] is None for r in observed),
                first_hits=first_hits, first_misses=len(first_misses),
                first_success_rate=rate(first_hits, first_hits + len(first_misses)),
                recovered=len(recovered), recovery_rate=rate(len(recovered), len(first_misses)),
                recovered_and_success=sum(r["final"]["success"] is True for r in recovered))


def summarize(root, write_details=False):
    root = Path(root)
    cfg = read_json(root / "run.json")
    verified = set(cfg.get("reference_tasks", []))
    if (root / "reference_review.json").is_file():
        review = read_json(root / "reference_review.json")
        if review["fingerprint"] != cfg["fingerprint"]:
            raise ValueError("Reference review belongs to a different run")
        verified.update(review["evidence"])
    catalog = recorded_catalog(cfg)
    episodes = []
    groups = []
    for task_id in cfg["tasks"]:
        task = catalog[task_id]
        rows = []
        for seed in cfg["seeds"]:
            path = root / "episodes" / task_id / str(seed)
            row = dict(task=task_id, seed=seed, path=path.relative_to(root).as_posix())
            if (path / "result.json").is_file():
                receipt, timeline, steps = read_episode(
                    path,
                    task,
                    seed,
                    fingerprint=cfg["fingerprint"],
                    episode_id=f'{cfg["run_id"]}/{task_id}/{seed}',
                    detail=write_details,
                )
                row.update(state="completed", **receipt)
                if write_details:
                    (path / "index.html").write_text(
                        episode_page(task, row, timeline, steps), encoding="utf-8"
                    )
            elif (path / "error.json").is_file():
                row.update(state="error", error=read_json(path / "error.json")["error"])
            else:
                row["state"] = "pending"
            rows.append(row)
        complete = [r["final"] for r in rows if r["state"] == "completed"]
        known = [r for r in complete if r["success"] is not None]
        counts = Counter(r["state"] for r in rows)
        conditions = []
        for c in task["criteria"]:
            flags = [r["states"][c["id"]] for r in complete]
            conditions.append(
                dict(
                    id=c["id"],
                    label=c["label"],
                    passed=flags.count(True),
                    failed=flags.count(False),
                    unknown=flags.count(None),
                )
            )
        success = sum(r["success"] for r in known)
        groups.append(
            dict(
                task=task_id,
                title=task["title"],
                category=task["category"],
                role=task["role"],
                scheduled=len(rows),
                completed=len(complete),
                errors=counts["error"],
                pending=counts["pending"],
                success=success,
                failed=len(known) - success,
                unknown=len(complete) - len(known),
                success_rate=rate(success, len(known)),
                floor_drop_episodes=sum(r["incidents"] > 0 for r in complete),
                recovered_drop_episodes=sum(r["recovered"] > 0 for r in complete),
                recovered_and_success=sum(r["recovered"] > 0 and r["success"] is True for r in complete),
                mean_terminal_progress=mean(r["progress"] for r in known) if known else None,
                reference_verified=task_id in verified,
                conditions=conditions,
            )
        )
        if any(c["id"] == "water" for c in task["criteria"]):
            groups[-1]["water"] = water_metrics(rows)
        episodes.extend(rows)
    counts = Counter(r["state"] for r in episodes)
    official = [
        g for g in groups if g["role"] == "工单" and g["reference_verified"] and g["success_rate"] is not None
    ]
    available = [g["success_rate"] for g in groups if g["success_rate"] is not None]
    role_scores = {}
    for role in ("诊断", "工单"):
        subset = [g["success_rate"] for g in groups if g["role"] == role and g["success_rate"] is not None]
        role_scores[role] = dict(tasks=len(subset), observed_macro_success=mean(subset) if subset else None)
    categories = []
    for key in dict.fromkeys(g["category"] for g in groups):
        subset = [g for g in groups if g["category"] == key]
        rates = [g["success_rate"] for g in subset if g["success_rate"] is not None]
        categories.append(
            dict(
                category=key,
                scheduled_tasks=len(subset),
                scored_tasks=len(rates),
                observed_macro_success=mean(rates) if rates else None,
            )
        )
    runtime_error = (
        read_json(root / "run_error.json")["error"] if (root / "run_error.json").is_file() else None
    )
    return dict(
        protocol=cfg["protocol"],
        model=cfg["model_name"],
        seeds=cfg["seeds"],
        run_error=runtime_error,
        coverage=dict(
            scheduled=len(episodes),
            completed=counts["completed"],
            errors=counts["error"],
            pending=counts["pending"],
            scheduled_tasks=len(groups),
            catalog_tasks=len(catalog),
        ),
        verified_workorders=sum(g["role"] == "工单" and g["reference_verified"] for g in groups),
        catalog_workorders=sum(t["role"] == "工单" for t in catalog.values()),
        official_scored_tasks=len(official),
        official_macro_success=mean(g["success_rate"] for g in official) if official else None,
        observed_macro_success=mean(available) if available else None,
        scored_tasks=len(available),
        roles=role_scores,
        categories=categories,
        tasks=groups,
        episodes=episodes,
    )


def document(title, body):
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>body{{margin:2rem auto;padding:0 1rem;max-width:72rem;font:16px/1.55 system-ui,sans-serif;color:#182822}}h1,h2{{line-height:1.2}}h2{{margin-top:2rem}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.45rem .65rem;border-bottom:1px solid #d9e2db;text-align:left}}th{{background:#eef3ef}}a{{color:#106547}}summary{{cursor:pointer}}.frames{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.75rem}}figure{{margin:0}}img{{width:100%;height:auto}}code{{overflow-wrap:anywhere}}</style><main><h1>{escape(title)}</h1>{body}</main></html>"""


def percent(value):
    return "—" if value is None else f"{100*value:.1f}%"


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def episode_page(task, row, timeline, steps):
    final = row["final"]
    state = {True: "满足", False: "未满足", None: "证据不足"}
    conditions = []
    for c in task["criteria"]:
        k = c["id"]
        first = next((f["t"] for f in timeline if f["states"][k] is True), None)
        conditions.append(
            [
                escape(c["label"]),
                state[row["initial"][k]],
                "—" if first is None else f"{first:.2f} s",
                state[final["states"][k]],
            ]
        )
    moments = []
    last = {}
    labels = {c["id"]: c["label"] for c in task["criteria"]}
    for frame in timeline:
        delta = [
            f"{escape(labels[k])} · {state[v]}"
            for k, v in frame["states"].items()
            if k not in last or last[k] != v
        ]
        if delta:
            moments.append([f'{frame["t"]:.2f} s', "<br>".join(delta)])
        last = frame["states"]
    images = []
    for s in steps:
        action = s["action"]
        details = escape(json.dumps(action, ensure_ascii=False))
        images.append(
            f'<figure><img src="{s["image"]}" loading="lazy" alt="第 {s["step"]+1} 次决策的机载图像">'
            f'<figcaption>{s["step"]+1} · {s["observation"]["t"]:.2f} s <details><summary>控制输出</summary>'
            f"<code>{details}</code></details></figcaption></figure>"
        )
    body = f'<p><a href="../../../index.html">返回汇总</a></p><p>{escape(task["instruction"])}</p>'
    body += f'<p>条件 {final["met"]}/{final["total"]}，仿真 {final["t"]:.2f} 秒，{len(steps)} 次决策，终止原因 {escape(row["reason"])}。物体落地 {final["incidents"]} 次，其中 {final["recovered"]} 次重新放稳。</p>'
    if "water" in row:
        w = row["water"]
        if w is None:
            body += "<p>终局水量证据缺失。</p>"
        else:
            first = {True: "达标", False: "不足", None: "尚未判定"}[w["first_attempt_success"]]
            source, remaining = ("大水碗内", w["bowl_ml"]) if "bowl_ml" in w else ("杯内", w["cup_ml"])
            body += (f'<p>加水 {w["attempts"]} 次，首次{first}。终局{source} {remaining:.1f} mL，'
                     f'锅内 {w["pot_ml"]:.1f} mL，洒出 {w["spilled_ml"]:.1f} mL。'
                     + ("首次不足后已补至目标水量。" if w["recovered"] else "") + "</p>")
    body += table(["条件", "开局", "首次满足", "终局"], conditions)
    body += "<details><summary>条件变化时间线</summary>" + table(["时间", "变化"], moments) + "</details>"
    body += '<p><a href="manifest.json">运行配置</a> · <a href="actions.jsonl">观测和动作</a> · <a href="episode.json.gz">条件轨迹</a> · <a href="physics.jsonl.gz">物理记录</a> · <a href="result.json">判分</a></p>'
    body += '<h2>机载画面和模型动作</h2><div class="frames">' + "".join(images) + "</div>"
    return document(f'{task["id"]} {task["title"]} · 种子 {row["seed"]}', body)


def publish(root):
    root = Path(root)
    result = summarize(root, True)
    save(root / "summary.json", result)
    c = result["coverage"]
    body = (
        f'<p>模型 <b>{escape(result["model"])}</b> · 种子 {", ".join(map(str,result["seeds"]))}</p>'
        f'<p>已完成 {c["completed"]}/{c["scheduled"]} 回合，运行错误 {c["errors"]}，待运行 {c["pending"]}。'
        f'本次选择 {c["scheduled_tasks"]}/{c["catalog_tasks"]} 项任务。</p>'
        f'<p>已测任务等权成功率 <b>{percent(result["observed_macro_success"])}</b>（{result["scored_tasks"]} 项）。'
        f'正式工单成功率 <b>{percent(result["official_macro_success"])}</b>，纳入 {result["official_scored_tasks"]} 项。'
        f'本次具备正反参考轨迹的工单 {result["verified_workorders"]}/{result["catalog_workorders"]}。'
        "成功率分母为可判回合，运行错误、待运行与证据不足分别列出。</p>"
        '<p><a href="summary.json">下载完整分数 JSON</a> · <a href="run.json">评测配置与版本</a></p>'
    )
    if result["run_error"]:
        body += "<p>运行中断：" + escape(result["run_error"]) + "</p>"
    if (root / "reference_review.json").is_file():
        body += '<p><a href="reference_review.json">已核验参考轨迹的结果指纹</a></p>'
    body += "<h2>任务类别</h2>" + table(
        ["类别", "有成绩 / 已选任务", "等权成功率"],
        [
            [
                escape(g["category"]),
                f'{g["scored_tasks"]}/{g["scheduled_tasks"]}',
                percent(g["observed_macro_success"]),
            ]
            for g in result["categories"]
        ],
    )
    for role in ("诊断", "工单"):
        rows = []
        for g in result["tasks"]:
            if g["role"] != role:
                continue
            condition = (
                "<details><summary>逐条件</summary>"
                + "".join(
                    f'<p>{escape(v["label"])} · {v["passed"]} 满足 / {v["failed"]} 未满足 / {v["unknown"]} 未知</p>'
                    for v in g["conditions"]
                )
                + "</details>"
            )
            rows.append(
                [
                    g["task"] + " " + escape(g["title"]),
                    f'{g["success"]}/{g["failed"]}/{g["unknown"]}',
                    f'{g["errors"]}/{g["pending"]}',
                    percent(g["success_rate"]),
                    percent(g["mean_terminal_progress"]),
                    "已核验" if g["reference_verified"] else "待验证",
                    condition,
                ]
            )
        if rows:
            score = result["roles"][role]
            body += f'<h2>{role}</h2><p>已测 {score["tasks"]} 项，等权成功率 {percent(score["observed_macro_success"])}。</p>'
            body += table(
                [
                    "任务",
                    "成功/失败/未知",
                    "错误/待运行",
                    "整单成功率",
                    "平均终局条件完成率",
                    "正反参考",
                    "分项",
                ],
                rows,
            )
    water_tasks = [g for g in result["tasks"] if "water" in g]
    if water_tasks:
        body += "<h2>加水与补倒</h2><p>首次达标率按首次倾倒结果可判的回合计算。补倒恢复率按首次水量不足的回合计算。</p>"
        rows = []
        for g in water_tasks:
            w = g["water"]
            rows.append([g["task"], str(w["no_attempt"]), str(w["unresolved_first"]), str(w["missing"]),
                         f'{w["first_hits"]}/{w["first_hits"] + w["first_misses"]} · {percent(w["first_success_rate"])}',
                         f'{w["recovered"]}/{w["first_misses"]} · {percent(w["recovery_rate"])}',
                         str(w["recovered_and_success"])])
        body += table(["任务", "未倒水", "首次仍在进行", "缺少水量记录", "首次达标", "补倒后达标", "补倒后整单成功"], rows)
    rows = []
    for r in result["episodes"]:
        if r["state"] == "completed":
            f = r["final"]
            status = {True: "成功", False: "失败", None: "证据不足"}[f["success"]]
            cells = [
                f'<a href="{r["path"]}/index.html">{r["task"]}</a>',
                str(r["seed"]),
                status,
                f'{sum(v is True for v in r["initial"].values())} → {f["met"]}/{f["total"]}',
                str(r["decisions"]),
                f'{f["t"]:.2f}',
            ]
        else:
            cells = [r["task"], str(r["seed"]), escape(r.get("error", "待运行")), "—", "—", "—"]
        rows.append(cells)
    body += "<h2>逐种子回合</h2>" + table(
        ["任务", "种子", "结果", "开局 → 终局条件数", "决策次数", "仿真秒数"], rows
    )
    (root / "index.html").write_text(document("厨房机器人评测报告", body), encoding="utf-8")
    return result
