"""Reuse verified completed videos while assembling the final V6.2 HTML."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rgbnav import dashboard
from rgbnav.evaluation import read_json,write_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();root=args.evaluation.resolve();manifest=read_json(root/'manifest.json')
    project=Path(__file__).resolve().parents[1]
    if not all(sha256(project/path)==value for path,value in manifest['evaluation_source_sha256'].items()):
        raise RuntimeError('Frozen runtime source changed; do not reuse rendered results')
    original=dashboard.build_episode;records=[]

    def build(out,plan,case,result,number):
        folder=out/'episodes'/case['id'];receipt_path=folder/'dashboard_receipt.json'
        if receipt_path.exists():
            receipt=read_json(receipt_path)
            files=[out/receipt['dashboard']]+[out/path for path in receipt['panel_videos'].values()]
            if (receipt['case']==case['id'] and receipt['frames']==result['frames']
                    and receipt['causal_source_alignment'] and all(path.exists() for path in files)
                    and sha256(files[0])==receipt['dashboard_sha256']):
                records.append(dict(case=case['id'],reused=True,verified_dashboard_sha256=receipt['dashboard_sha256']))
                return receipt
        value=original(out,plan,case,result,number)
        records.append(dict(case=case['id'],reused=False,verified_dashboard_sha256=value['dashboard_sha256']))
        return value

    dashboard.build_episode=build
    sys.argv=['rgbnav.dashboard','--evaluation',str(root)]
    dashboard.main()
    summary=read_json(root/'summary.json')
    if summary['status']!='completed':
        page=(root/'index.html').read_text()
        banner=f'<p style="background:#fff1ce;padding:12px"><strong>运行中：已完成 {summary["completed_episodes"]}/{summary["expected_episodes"]} 条。以下仅为已提交案例，最终汇总尚未生成。</strong></p>'
        (root/'index.html').write_text(page.replace('<h1>',banner+'<h1>',1))
    write_json(root/'dashboard_cache_validation.json',dict(passed=True,records=records,
        reuse_scope='Same committed physical episode and same frozen runtime; main video SHA and frame count verified; full media QA runs afterward'))


if __name__=='__main__':main()
