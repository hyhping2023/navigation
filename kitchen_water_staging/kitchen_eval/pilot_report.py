"""Render the physical pilot receipts as a self-contained, offline-readable index."""
from html import escape


def render(summary, tasks):
    rows=[]
    details=[]
    for r in summary["episodes"]:
        slug=escape(r["case"])
        task=escape(r["task"])
        sub=tasks[task]
        title=escape(sub["title"])
        baseline={"vlm":"Qwen-Drive 4B","internvl":"InternVL3.5 4B","script":"脚本","hold":"静止"}[r["baseline"]]
        label="备菜位诊断" if r["dock"]=="prep" else "标准驻车位"
        result="证据不足" if r["success"] is None else "成功" if r["success"] else "失败"
        heat="；最大有效受热 "+f'{r["max_food_heat_s"]:.2f} 秒' if r["max_food_heat_s"] is not None else ""
        rows.append(f'<tr><td><a href="#{slug}">{task} {title}</a></td><td>{label}</td><td>{baseline}</td>'
                    f'<td>{r["seed"]}</td><td>{result}</td><td>{r["initial"]} → {r["met"]} / {r["total"]}</td>'
                    f'<td>{r["peak_door_deg"]:.1f}°</td></tr>')
        criteria={item["id"]:escape(item["label"]) for item in sub["criteria"]}
        flags="".join(f'<li>{ {True:"✓", False:"×", None:"?"}[v] } {criteria[k]}</li>' for k,v in r["states"].items())
        actions="".join(f'<figure><a href="{slug}/rgb-{i:02}.jpg"><img loading="lazy" src="{slug}/rgb-{i:02}.jpg" alt="执行第 {i+1} 个动作前的机载画面"></a>'
                        f'<figcaption>{i+1}. {escape(a)}</figcaption></figure>' for i,a in enumerate(r["actions"]))
        details.append(f'<article id="{slug}"><h3>{task} · {label} · {baseline} · 种子 {r["seed"]}</h3>'
                       f'<p>{escape(sub["instruction"])}</p><p>仿真 {r["seconds"]:.2f} 秒，共 {r["decisions"]} 次决策。日志中小碗最大抬升 {r["observed_bowl_lift_cm"]:.2f} 厘米{heat}。</p>'
                       f'<ul>{flags}</ul><details><summary>逐步机载画面与随后选择的动作</summary><div class="frames">{actions}</div></details>'
                       f'<p><a href="{slug}/actions.json">动作记录</a> · <a href="{slug}/manifest.json">运行配置</a> · <a href="{slug}/result.json">终局判分</a></p></article>')
    model=[r for r in summary["episodes"] if r["baseline"] in ("vlm","internvl")]
    controls=len(rows)-len(model)
    sensitivity=""
    if summary.get("settling_replay"):
        s=summary["settling_replay"]
        sensitivity=(f'<section><h2>终止时机对照</h2><p>重放 Qwen 在 B1 种子 11 的原动作，决策结束时复现 '
                     f'{s["before"]["met"]}/{s["before"]["total"]}。维持最后的关节目标 {s["seconds"]:g} 秒后，'
                     f'条件数为 {s["after"]["met"]}/{s["after"]["total"]}。这条物理回放单列，在线模型成绩按原回合记录。'
                     '<a href="settling/B1-qwen-11/result.json">查看配对判分</a></p></section>')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定厨房 · 多种子试跑</title><link rel="stylesheet" href="../../dashboard/style.css">
<style>main.wrap{{max-width:1080px;padding:32px 0}} .lead{{margin:18px 0 24px;max-width:75ch}} .scroll{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;width:100%;background:var(--paper)}}th,td{{text-align:left;border-bottom:1px solid var(--line);padding:8px}}article{{padding:15px 18px;margin:12px 0;background:var(--paper);border:1px solid var(--line);border-radius:8px}}article p,article ul,article details{{margin:8px 0}}article ul{{padding-left:18px;list-style:none}}.frames{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px}}.frames img{{width:100%;height:auto}}figcaption{{font:12px var(--mono)}} </style>
<main class="wrap"><a href="../../dashboard/index.html">← 任务与评分设计</a><h1>固定厨房 · 多种子试跑</h1>
<p class="lead">实际运行 {len(model)} 条模型回合、{controls} 条对照；每条均复算终局并核对观测图像。种子改变模型动作抽样，厨房布局固定。上限为每回合 {summary["decision_limit"]} 次技能选择或 {summary["seconds_limit"]} 秒仿真时间，先到者结束。</p>
<p>标准位底盘驻车，跨站导航和炉钮动作尚未开放给该基线。B1 从备菜位起步，作为独立的可达工位诊断。部分分包含开局已有的支撑和库存条件。</p>
<p><a href="summary.json">机器可读汇总</a> · <a href="../../validation/cooking_fixture.json">炉具物理夹具记录</a></p>
<section><h2>逐回合结果</h2><div class="scroll"><table><thead><tr><th>任务</th><th>开局</th><th>基线</th><th>种子</th><th>终局</th><th>条件数（开局 → 终局）</th><th>最大门角</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
{sensitivity}<section><h2>轨迹与证据</h2>{''.join(details)}</section></main></html>'''
