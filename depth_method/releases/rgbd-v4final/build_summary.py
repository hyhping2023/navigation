"""Build the final release landing page from the active registration."""
from html import escape
import json
import os
from pathlib import Path

RELEASE = Path(__file__).resolve().parent
ROOT = RELEASE.parents[2]


def main():
    release = json.loads((RELEASE / 'release_selection.json').read_text())
    navigation = release['navigation']
    engineering = release['engineering']
    report = escape(os.path.relpath(ROOT / navigation['report'], RELEASE), quote=True)
    variant = escape(release['policy_variant'])
    task = '通过' if navigation['practical_success'] else '未通过'
    lateral_cm = 100 * navigation['fridge_stop_lateral_m']
    limit_cm = 100 * navigation['fridge_practical_lateral_limit_m']
    page = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>深度导航最终版 rgbd-v4final</title>
<style>
body {{ font: 17px/1.65 system-ui, sans-serif; color: #17251e; background: #f5f8f5; }}
main {{ max-width: 46rem; margin: 3rem auto; padding: 0 1rem; }}
a {{ color: #174f3a; }}
</style>
<main>
<h1>深度导航最终版 rgbd-v4final</h1>
<p>冻结策略 <code>{escape(release['underlying_policy'])}</code>，变体 <code>{variant}</code>。
已核对 {release['source_files']} 份源码，冻结工程回执 {engineering['passed']}/{engineering['total']}。</p>
<h2>case12 连续闭环</h2>
<p>案板和洗手台通过使用验收。冰箱在 {navigation['simulated_seconds']:.1f} 秒降级停稳，横向偏差
{lateral_cm:.2f} 厘米，使用验收上限 {limit_cm:.0f} 厘米。整例{task}，接触 {navigation['contacts']} 次。</p>
<ul>
<li><a href="{report}">完整闭环报告和内嵌 RGB、深度、SAM、地图视频</a></li>
<li><a href="README.md">运行入口和准备方式</a></li>
<li><a href="release_selection.json">冻结来源、参数和工程回执</a></li>
<li><a href="history/v17-final-20261113/archive_sha256.json">v17 最终版归档</a></li>
</ul>
</main>
</html>
"""
    (RELEASE / 'index.html').write_text(page)


if __name__ == '__main__':
    main()
