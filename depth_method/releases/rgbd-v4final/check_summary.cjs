const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { pathToFileURL } = require('url');
const folder = path.resolve(process.argv[2]);
const chrome = '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome';
const scratch = fs.mkdtempSync('/dev/shm/rgbd-final-browser-');
const probes = [];
for (const width of [1280, 390]) {
  const file = path.join(scratch, `probe-${width}.html`);
  const url = pathToFileURL(path.join(folder, 'index.html')).href;
  const inspect = `try { const w=this.contentWindow,d=this.contentDocument; document.getElementById('results').textContent=JSON.stringify({width:w.innerWidth,overflow:d.documentElement.scrollWidth>w.innerWidth+2,title:d.title,text:d.body.innerText,links:[...d.querySelectorAll('a[href]')].map(a=>a.getAttribute('href'))}); } catch(error) { document.getElementById('results').textContent=JSON.stringify({error:String(error)}); }`;
  fs.writeFileSync(file, `<!doctype html><meta charset="utf-8"><pre id="results"></pre><iframe style="width:${width}px;height:900px;border:0" src="${url}" onload="${inspect}"></iframe>`);
  const result=spawnSync(chrome,['--headless','--no-sandbox','--disable-gpu','--allow-file-access-from-files','--disable-background-networking','--no-first-run','--no-default-browser-check','--virtual-time-budget=2000','--dump-dom',`--user-data-dir=${path.join(scratch,'profile-'+width)}`,pathToFileURL(file).href],{encoding:'utf8',maxBuffer:10*1024*1024,timeout:30000,env:{...process.env,TMPDIR:'/dev/shm'}});
  if(result.error||result.status!==0)throw result.error||new Error(result.stderr.slice(-2000));
  const match=result.stdout.match(/<pre id="results">([\s\S]*?)<\/pre>/);
  if(!match||!match[1])throw new Error('Browser inspection did not complete');
  const text=match[1].replace(/&amp;/g,'&').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"');
  probes.push(JSON.parse(text));
}
const missingLinks=probes[0].links.filter(href=>!href.includes('://')&&!fs.existsSync(path.resolve(folder,href.split('#')[0])));
const passed=probes.every(p=>!p.error&&!p.overflow&&p.text.includes('rgbd-v4final')&&p.text.includes('2284/2284')&&p.text.includes('完整导航0次')&&p.text.includes('旧实验清理：完成'))&&!missingLinks.length;
fs.writeFileSync(path.join(folder,'browser_validation.json'),JSON.stringify({passed,missingLinks,viewports:probes.map(({text,links,...data})=>data),scope:'final_selection_and_cleanup_report_not_navigation_acceptance',navigationRunsAdded:0},null,2)+'\n');
fs.rmSync(scratch,{recursive:true,force:true});
if(!passed)throw new Error('Final report validation failed');
process.stdout.write('Final report desktop/mobile and links passed.\n');
