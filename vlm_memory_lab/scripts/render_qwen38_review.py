"""Create an offline review page from recorded outputs; never invoke the model."""
import argparse
import html
import json
from pathlib import Path


def esc(x):return html.escape(str(x))
def read(p):return json.loads(p.read_text())
def fmt(x):return "—" if x is None else f"{x:.3f}"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",required=True,type=Path)
    a=parser.parse_args();run=a.run_dir
    out=run/"index.html"
    if out.exists():raise RuntimeError("Do not overwrite review")
    d=read(run/"comparison.json");p=read(run/"protocol.json")
    extra=read(run/"interface_scale1000/comparison.json")
    old=read(Path(__file__).resolve().parents[1]/"runs/m4_rgb_presence_20261115_v1/rgb_target_presence.json")
    before={x["case_id"]:x for x in old["rows"]}
    summaries=[]
    for label,s in [("InternVL3.5-4B 历史记录",{"presence_correct":5,"total":6,"positive_detections":2,"positive_total":2,"negative_rejections":3,"negative_total":4,"positive_localizations_passed":0}),
                    ("Qwen27B 原始 RGB（主对照）",d["summary"]["raw"]),
                    ("Qwen27B 448 方形补边（辅助对照）",d["summary"]["letterbox448"])]:
        summaries.append(f'<tr><td>{esc(label)}</td><td>{s["presence_correct"]}/{s["total"]}</td><td>{s["positive_detections"]}/2</td><td>{s["negative_rejections"]}/4</td><td>{s["positive_localizations_passed"]}/2</td></tr>')
    s=extra["summary"]
    summaries.append(f'<tr><td>Qwen27B 独立 0～1000 接口补测</td><td>{s["presence_correct"]}/{s["total"]}</td><td>{sum(x["presence_correct"] and x["expected"]["visible"] for x in extra["rows"])}/2</td><td>{sum(x["presence_correct"] and not x["expected"]["visible"] for x in extra["rows"])}/4</td><td>{s["positive_localizations_passed"]}/2</td></tr>')
    cases=[]
    for x in d["rows"]:
        if x["group"]!="json_presence":continue
        oldrow=before[x["case_id"]]
        cases.append(f'<tr><td>{esc(x["arm"])}</td><td>{esc(x["case_id"])}</td><td>{esc(x["query"])}</td><td>{esc(x["expected"]["visible"])}</td><td>{esc(x["parsed"].get("visible") if isinstance(x["parsed"],dict) else "invalid")}</td><td>{fmt(x["bbox_IoU"])}</td><td>{esc(x["localization_passed"])}</td><td>{fmt(oldrow["bbox_IoU"])}</td></tr>')
    natural=[];perturb=[];raw=[]
    requests={x["id"]:x for x in p["requests"]}
    for x in d["rows"]:
        item=requests[x["id"]]
        if x["group"]=="natural":
            natural.append(f'<tr><td>{esc(x["id"])}</td><td>{esc(x["InternVL_response"])}</td><td>{esc(x["response"])}</td></tr>')
        if x["group"]=="occlusion":
            perturb.append(f'<article><img loading="lazy" src="{esc(item["image"])}" alt="{esc(x["id"])}"><p>{esc(x["region"])} / {esc(x["method"])}</p><p>4B：{esc(x["InternVL_response"])}</p><p>27B：{esc(x["response"])}</p></article>')
        raw.append(f'<details><summary>{esc(x["id"])} · {x["elapsed_seconds"]:.2f} s · {esc(x["finish_reason"])}</summary><p>原始问题：</p><pre>{esc(item["original_prompt"])}</pre><p>27B 原始输出：</p><pre>{esc(x["response"])}</pre></details>')
    content='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen27B 目标识别对照</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1200px;margin:auto;padding:24px;color:#182430;background:#f6f8fb}h1{font-size:30px}h2{margin-top:36px}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border:1px solid #d5dce5;text-align:left}th{background:#eaf0f7}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eaf0f7;padding:12px}.scroll{overflow:auto}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}article,details{background:white;border:1px solid #d5dce5;padding:14px;border-radius:8px}details{margin:8px 0}summary{cursor:pointer}.note{padding:18px;background:#e6edf8;border-radius:8px}a{color:#1458a3}</style>
<h1>Qwen3.8-27B-FP8 与 InternVL3.5-4B 识别对照</h1>
<p>2026-11-15 · 同两张已使用的教室 RGB · 原协议 26 次＋独立坐标接口补测 6 次 · 运动、物理步进与训练均为 0</p>
<p class="note">此实验比较模型及其处理／部署组合，不能单独归因于参数量。两张开发图只有两个真实正例，冰箱没有正例；当前结果不能代表跨视角识别、主动搜索或导航验收。</p>
<h2>识别与定位分别计分</h2><p>存在性判断不要求框正确；定位沿用人工框与 IoU ≥ 0.5。null、格式错误及截断不会被算作正确拒识。主对照使用原始 640×360 图；辅助对照固定撤销 448×448 补边，未选取最有利坐标约定。</p>
<div class="scroll"><table><tr><th>模型与输入</th><th>存在性</th><th>正例检出</th><th>负例拒识</th><th>正例框通过</th></tr>'''+''.join(summaries)+'''</table></div>
<h2>框是否真正落到目标</h2><p>绿色：人工参考；红色：历史 4B 输出；蓝色：27B 有效输出。参考案板框只含可见板身，水槽框只含可见槽体，不含支架或龙头。</p><img src="figures/recognition_comparison.png" alt="原图六次识别对照"><img src="figures/localization_input_comparison.png" alt="两个正例的输入与框定位对照">
<h2>单独的坐标接口适配</h2><p>原协议要求 0～1，但模型输出了 0～1000 整数，因此原协议严格框定位仍为 0/2。发现问题后，单独预登记六次新请求，只修改坐标指令，始终除以 1000 转回原图归一化坐标；未调整人工标签或 IoU 门槛。以下为开发适配结果，不能替换原始失败，也不是留出集成绩。</p><img src="figures/coordinate_interface_comparison.png" alt="0到1000坐标接口的独立补测"><p><a href="interface_scale1000/protocol.json">补测协议</a> · <a href="interface_scale1000/responses.json">补测六次完整响应</a> · <a href="interface_scale1000/comparison.json">补测逐例评分</a></p>
<div class="scroll"><table><tr><th>输入</th><th>案例</th><th>目标</th><th>人工存在</th><th>27B 存在</th><th>27B IoU</th><th>27B 框通过</th><th>历史 4B IoU</th></tr>'''+''.join(cases)+'''</table></div>
<h2>原中文问题</h2><div class="scroll"><table><tr><th>条件</th><th>4B</th><th>27B</th></tr>'''+''.join(natural)+'''</table></div>
<h2>相同水槽遮挡与背景对照</h2><p>复用相同的十张扰动图。遮挡导致回答改变可以支持输入区域依赖，但不是 attention 真值，也不表示目标检测精度通过。27B 本轮没有计算 attention 或输出梯度。</p><div class="gallery">'''+''.join(perturb)+'''</div>
<h2>部署与范围</h2><p>主机 vllm Conda，物理 GPU 0、1，TP=2；vLLM 0.30.0，Transformers 5.10.4，Torch 2.13.0+cu130；API <code>http://127.0.0.1:18527/v1</code>，模型别名 <code>qwen3.8-27b-fp8</code>。4090 实际采用 Marlin 的 FP8 权重压缩，未声称原生 FP8 计算。上下文 8192，单请求限 1 图，关闭 thinking、temperature=0、最多输出 512 tokens。</p><p>首次启动因 PATH 缺少 Conda bin 而失败，日志保留；修正后使用独立第二次启动记录。模型回答没有重试挑选。</p>
<h2>26 次完整输出</h2>'''+''.join(raw)+'''<p><a href="protocol.json">冻结协议</a> · <a href="comparison.json">逐例评分</a> · <a href="responses.json">API 原始记录</a> · <a href="audit.json">独立证据审计</a></p></html>'''
    out.write_text(content)
    print(out)


if __name__=="__main__":main()
