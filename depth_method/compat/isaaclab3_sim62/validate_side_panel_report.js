const fs = require('fs');
const crypto = require('crypto');
const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');

(async () => {
  const root = process.argv[2];
  const html = fs.readFileSync(root + '/index.html', 'utf8');
  const original = fs.readFileSync(root + '/../kitchen20_sim62_20261115_v1/index.html', 'utf8');
  const table = text => text.match(/id="results"[\s\S]*?<tbody>([\s\S]*?)<\/tbody>/)[1];
  const timelines = text => [...text.matchAll(/<script type="application\/json" class="run-data">([\s\S]*?)<\/script>/g)].map(m => m[1]);
  if (table(html) !== table(original)) throw Error('Original twelve-case scores changed');
  if (JSON.stringify(timelines(html)) !== JSON.stringify(timelines(original))) throw Error('Original fourteen execution timelines changed');
  const browser = await chromium.launch({
    executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
  const errors = [], externalRequests = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => { if (/^https?:/.test(request.url())) externalRequests.push(request.url()); });
  await page.goto('file://' + root + '/index.html', { waitUntil: 'load', timeout: 180000 });
  await page.locator('img').evaluateAll(images => images.forEach(img => img.loading = 'eager'));
  await page.waitForFunction(() => Array.from(document.images).every(img => img.complete && img.naturalWidth > 0), null, { timeout: 90000 });
  const count = await page.locator('video').count();
  if (count !== 18) throw Error('Expected eighteen embedded panel videos: ' + count);
  const media = [];
  for (let i = 0; i < count; i++) {
    const video = page.locator('video').nth(i);
    await video.evaluate(v => { v.muted = true; v.preload = 'auto'; v.load(); });
    await page.waitForFunction(i => { const v = document.querySelectorAll('video')[i]; return v.readyState >= 2 || v.error; }, i, { timeout: 60000 });
    const result = await video.evaluate(async v => {
      if (v.error) return { error: v.error.message };
      await v.play(); await new Promise(r => setTimeout(r, 140)); v.pause();
      const played = v.currentTime > 0;
      const target = Math.max(0.5, v.duration - 0.5);
      await new Promise(resolve => { v.addEventListener('seeked', resolve, { once: true }); v.currentTime = target; });
      return { width: v.videoWidth, height: v.videoHeight, duration: v.duration, played,
        seekedTime: v.currentTime, embedded: v.currentSrc.startsWith('data:video/webm;base64,'), error: null };
    });
    if (result.error || !result.played || !result.embedded || result.width !== 960 || result.height !== 360) {
      throw Error('Composite playback failed: ' + JSON.stringify({ i, ...result }));
    }
    media.push(result);
  }
  const baselineRows = await page.locator('#results + p + .scroll table tbody tr').count();
  const canvases = await page.locator('canvas').count();
  const images = await page.locator('img').count();
  if (baselineRows !== 12 || canvases !== 14 || images !== 71) throw Error('Missing original results, trajectories, or image comparisons');
  const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_desktop.png' });
  await page.locator('#visual-fix video').scrollIntoViewIfNeeded();
  await page.screenshot({ path: root + '/report_video_desktop.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#visual-fix video').scrollIntoViewIfNeeded();
  const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_video_mobile.png' });
  const result = { passed: !desktopOverflow && !mobileOverflow && errors.length === 0 && externalRequests.length === 0,
    embedded_videos: count, media, image_count: images, baseline_case_rows: baselineRows, trajectory_canvases: canvases,
    original_baseline_table_unchanged: true, original_execution_timelines_unchanged: true,
    desktopOverflow, mobileOverflow, errors, externalRequests,
    html_sha256: crypto.createHash('sha256').update(fs.readFileSync(root + '/index.html')).digest('hex') };
  fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
  await browser.close(); if (!result.passed) process.exit(1);
})().catch(error => { console.error(error); process.exit(1); });
