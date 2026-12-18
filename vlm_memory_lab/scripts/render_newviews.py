"""Render all fixed positive examples and an offline, filterable full-response gallery."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

COLORS={'reference':'#39a852','internvl4b':'#df533d','qwen27b':'#3388ee'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();run=args.run_dir.resolve()
    d=json.loads((run/'comparison.json').read_text());sampling=json.loads((run/'sampling.json').read_text())
    figdir=run/'figures';figdir.mkdir(exist_ok=False)
    index={x['id']:x for x in sampling['rows']}
    rows={m:{x['id']:x for x in v['rows']} for m,v in d['models'].items()}
    # All manually positive cases, in the locked protocol order. No favorable selection.
    positives=[x for x in d['models']['qwen27b']['rows'] if x['expected']['visible'] is True]
    panel_w,panel_h=760,490
    sheet=Image.new('RGB',(panel_w*2,panel_h*((len(positives)+1)//2)), '#fafafa')
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    for i,q in enumerate(positives):
        panel=Image.new('RGB',(panel_w,panel_h),'#fafafa');draw=ImageDraw.Draw(panel)
        image=Image.open(run/index[q['image_id']]['image']).convert('RGB');image.thumbnail((740,390))
        px,py=(panel_w-image.width)//2,36;panel.paste(image,(px,py))
        draw.text((10,8),q['id'],font=font,fill='#141414')
        boxes=[('reference',q['expected']['bbox_xyxy_normalized'])]+[(m,rows[m][q['id']]['canonical_source_box']) for m in ['internvl4b','qwen27b']]
        for label,box in boxes:
            if box:
                draw.rectangle((px+box[0]*image.width,py+box[1]*image.height,px+box[2]*image.width,py+box[3]*image.height),outline=COLORS[label],width=3)
        draw.text((10,430),'Green: manual visible body/rim',font=font,fill=COLORS['reference'])
        for j,m in enumerate(['internvl4b','qwen27b']):
            row=rows[m][q['id']];value=row['parsed'];flag=value.get('visible') if isinstance(value,dict) else None
            score='n/a' if row['bbox_IoU'] is None else f"{row['bbox_IoU']:.3f}"
            draw.text((10+j*365,458),f'{m}: visible={flag} IoU={score}',font=font,fill=COLORS[m])
        sheet.paste(panel,((i%2)*panel_w,(i//2)*panel_h))
    sheet.save(figdir/'all_22_positive_boxes.png')
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    specs=[('positive_detections','positive_total','Presence recall'),('negative_rejections','negative_total','Absent-object rejection'),('positive_localizations_passed','positive_total','Localization IoU >= 0.5')]
    for ax,(numerator,denominator,title) in zip(axes,specs):
        for i,m in enumerate(['internvl4b','qwen27b']):
            v=d['models'][m]['summary'];n,total=v[numerator],v[denominator]
            ax.bar(i,n/total,color=COLORS[m],width=.6);ax.text(i,n/total+.035,f'{n}/{total}',ha='center')
        ax.set(ylim=(0,1.17),xticks=[0,1],xticklabels=['InternVL 4B','Qwen 27B'],title=title,ylabel='Fraction')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed same-classroom views; 20 frames + 4 dependent crops\nModel + processing stack comparison, not isolated parameter-count effect',fontsize=11)
    fig.savefig(figdir/'metrics.png',dpi=180);plt.close(fig)
    cards=[]
    for q in d['models']['qwen27b']['rows']:
        old=rows['internvl4b'][q['id']];gt=q['expected'];w,h=index[q['image_id']]['size']
        rectangles=[]
        for label,box in [('reference',gt['bbox_xyxy_normalized']),('internvl4b',old['canonical_source_box']),('qwen27b',q['canonical_source_box'])]:
            if box:
                rectangles.append(f'<rect x="{box[0]*w}" y="{box[1]*h}" width="{(box[2]-box[0])*w}" height="{(box[3]-box[1])*h}" fill="none" stroke="{COLORS[label]}" stroke-width="3" vector-effect="non-scaling-stroke"><title>{label}</title></rect>')
        image=f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(q["id"])}"><image href="{index[q["image_id"]]["image"]}" width="{w}" height="{h}"/>'+''.join(rectangles)+'</svg>'
        outputs=[]
        for m,row in [('internvl4b',old),('qwen27b',q)]:
            score='—' if row['bbox_IoU'] is None else f'{row["bbox_IoU"]:.3f}'
            status='excluded fragment' if gt['visible'] is None else ('correct' if row['presence_correct'] else 'incorrect')
            outputs.append(f'<div class="output"><b style="color:{COLORS[m]}">{m}</b> · presence: {status} · IoU: {score}<pre>{html.escape(row["response"])}</pre></div>')
        failure=gt['visible'] is not None and (not q['presence_correct'] or (gt['visible'] is True and not q['localization_passed']))
        attrs=f'data-target="{html.escape(q["query"])}" data-kind="{q["kind"]}" data-group="{gt["evaluation_group"]}" data-failure="{str(failure).lower()}"'
        cards.append(f'<article {attrs}><h3>{q["id"]}</h3><p>Manual: {gt["evaluation_group"]} · {html.escape(gt["annotation_note"])}</p>{image}<div class="outputs">'+''.join(outputs)+'</div></article>')
    summaries=[]
    for m in ['internvl4b','qwen27b']:
        s=d['models'][m]['summary'];summaries.append(f'<tr><td>{m}</td><td>{s["presence_correct"]}/{s["definite_total"]}</td><td>{s["positive_detections"]}/{s["positive_total"]}</td><td>{s["negative_rejections"]}/{s["negative_total"]}</td><td>{s["positive_localizations_passed"]}/{s["positive_total"]}</td><td>{s["false_positives"]}</td></tr>')
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen27B 新视角识别验证</title>
<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1380px;margin:auto;padding:20px;color:#182232;background:#f3f5f8}h1{line-height:1.2}section,article{background:white;border-radius:12px;padding:20px;margin:18px 0}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:9px 15px;border-bottom:1px solid #ddd;text-align:left}svg,img{width:100%;height:auto;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f4f6fa;padding:12px}.outputs{display:grid;grid-template-columns:1fr 1fr;gap:18px}select{font:inherit;padding:8px;margin:5px}a{color:#1462b5}.filters{position:sticky;top:0;background:#fff;z-index:2;padding:10px;box-shadow:0 2px 8px #ccc}article[hidden]{display:none}@media(max-width:700px){body{padding:10px}.outputs{grid-template-columns:1fr}section,article{padding:12px}}</style>
<h1>Qwen27B 新视角识别验证</h1><p>固定抽样、推理前标注、两模型各 72 次请求。20 张原图＋4 张相关裁切；同一教室的一条保留轨迹，不能视为独立场景泛化或自主搜索通过。新增运动、物理步进和训练均为 0。</p>
<section><h2>实际结果</h2><table><tr><th>模型</th><th>存在性</th><th>正例检出</th><th>负例拒识</th><th>框 IoU≥0.5</th><th>误报</th></tr>'''+''.join(summaries)+'''</table><img src="figures/metrics.png" alt="指标对照"><p>绿色：人工可见物体；红色：旧 4B 主坐标解释；蓝色：新 27B。4B 去补边的预登记次要指标另见 comparison.json，不按最高分选坐标。四项碎片样本不进入存在性和定位分母。</p>
<p><a href="REPORT.md">完整报告</a> · <a href="protocol.json">固定协议与提示</a> · <a href="sampling.json">抽样来源</a> · <a href="annotations_eval_only.json">人工标签</a> · <a href="comparison.json">逐例评分</a> · <a href="audit_v2.json">独立证据审计</a> · <a href="responses_qwen27b.json">27B 原始输出</a> · <a href="responses_internvl4b.json">4B 原始输出</a></p><details><summary>全部 22 个正例框，按协议顺序展示</summary><img loading="lazy" src="figures/all_22_positive_boxes.png" alt="全部正例框对照"></details></section>
<div class="filters"><label>目标 <select id="target"><option value="">全部</option><option>cutting board</option><option>sink basin</option><option>refrigerator</option></select></label><label>图像 <select id="kind"><option value="">全部</option><option value="original">原图</option><option value="fixed_central_crop">固定裁切</option></select></label><label>标签 <select id="group"><option value="">全部</option><option value="positive">正例</option><option value="negative">负例</option><option value="uncertain_fragment">碎片，排除计分</option></select></label><label>27B <select id="failure"><option value="">全部</option><option value="true">存在性或定位失败</option><option value="false">其他</option></select></label><span id="count"></span></div>
<main>'''+''.join(cards)+'''</main><script>const filters=['target','kind','group','failure'];function update(){let count=0;document.querySelectorAll('article').forEach(card=>{card.hidden=filters.some(k=>document.getElementById(k).value&&card.dataset[k]!==document.getElementById(k).value);if(!card.hidden)count++;});document.getElementById('count').textContent=count+' / 72 项';}filters.forEach(k=>document.getElementById(k).addEventListener('change',update));update();</script></html>'''
    (run/'index.html').write_text(document)
    print(json.dumps({'all_positive_panels':len(positives),'gallery_cards':len(cards),'html_bytes':len(document.encode())}))


if __name__=='__main__':
    main()
