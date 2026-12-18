const {chromium} = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {pathToFileURL} = require('url');

async function verify() {
  const file = path.join(__dirname, 'index.html');
  const measurements = JSON.parse(fs.readFileSync(path.join(__dirname, 'comparison.json')));
  const cases = Object.values(measurements.runs);
  const browser = await chromium.launch({executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome', args: ['--no-sandbox']});
  const results = [];
  try {
    for (const width of [1440, 390]) {
      const context = await browser.newContext({viewport: {width, height: 900}, offline: true});
      const page = await context.newPage();
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      page.on('request', request => { if (/^https?:/.test(request.url())) errors.push(request.url()); });
      await page.goto(pathToFileURL(file).href);
      const videos = page.locator('video');
      if (await videos.count() !== cases.length) throw Error('Video count differs from actual runs');
      const structure = await page.evaluate(() => ({
        width: document.documentElement.scrollWidth, images: [...document.images].every(img => img.complete && img.naturalWidth > 0),
        links: [...document.links].map(link => link.getAttribute('href'))
      }));
      if (!structure.images || structure.width > width+1 || structure.links.some(link => !fs.existsSync(path.resolve(__dirname,link)))) throw Error(JSON.stringify(structure));
      const playback = [];
      for (let i = 0; i < cases.length; i++) {
        await page.locator('summary').nth(i).click();
        const video = videos.nth(i);
        await video.evaluate(async v => {v.muted=true; v.playbackRate=12; await v.play();});
        await page.waitForFunction(i => document.querySelectorAll('video')[i].ended, i, {timeout: 95000});
        const state = await video.evaluate(v => ({duration:v.duration,width:v.videoWidth,height:v.videoHeight, embedded:v.src.startsWith('data:video/webm;base64,')}));
        if (!state.embedded || state.width !== 960 || state.height !== 360 || Math.abs(state.duration-cases[i].seconds) > .5) throw Error(JSON.stringify(state));
        await video.evaluate(v => {v.currentTime=Math.max(0,v.duration-.4);});
        await page.waitForFunction(i => {const v=document.querySelectorAll('video')[i];return !v.seeking && v.currentTime>v.duration-.5;}, i);
        playback.push(state);
      }
      if (errors.length) throw Error(JSON.stringify(errors));
      results.push({width, playback, offline: true, links:structure.links, tail_seek:true, full_playback:true});
      await context.close();
    }
  } finally {await browser.close();}
  const html_sha256 = crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  fs.writeFileSync(path.join(__dirname,'browser_validation.json'), JSON.stringify({passed:true,html_sha256,results},null,2)+'\n');
}
verify().catch(err => { console.error(err); process.exit(1); });
