"""Retarget legacy presentation links without modifying frozen raw reports."""
from pathlib import Path
import hashlib,json,re,os
F=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for relative,destination in [('evidence/runtime_v2/Runtime_Execution_Report.html','runtime_review.html'),
                             ('evidence/v18/Staged_Approach_Report.html','v18_3d_review.html')]:
    source=F/relative;document=source.read_text();links=[]
    def relocate(match):
        value=match.group(2)
        if value.startswith(('data:','#','http:','https:','javascript:')):return match.group(0)
        path=(source.parent/value).resolve(strict=False)
        if path.is_file() and path.is_relative_to(F):new=os.path.relpath(path,F)
        elif 'Timing_Diagnosis' in value:new='runtime_review.html'
        elif 'arrival_region' in value:new='index.html'
        else:new='history/registration_summary.json'
        links.append(dict(before=value,after=new))
        return match.group(1)+new+match.group(3)
    document=re.sub(r'''(\b(?:href|src)\s*=\s*["'])([^"']+)(["'])''',relocate,document)
    note='<div style="background:#fff2df;color:#24374b;padding:16px;font:16px/1.7 system-ui;overflow-wrap:anywhere">此页保留原实验图表、评分与视频，仅迁移清理后的审阅链接；不是新增评测或当前实时验收。<a href="index.html">返回rgbd-v2final最终总结</a> · <a href="'+relative+'">原冻结HTML</a></div>'
    document,n=re.subn(r'(<body\b[^>]*>)',lambda m:m.group(1)+note,document,count=1,flags=re.I)
    if not n:document=note+document
    target=F/destination;target.write_text(document)
    records.append(dict(source=relative,source_sha256=sha(source),presentation=destination,
        presentation_sha256=sha(target),links_relocated=links,raw_report_unchanged=True,scores_or_media_modified=False))
(F/'presentation_provenance.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(dict(pages=len(records),score_or_media_changes=0)))
