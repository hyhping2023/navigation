const fs = require('fs');
const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');

(async () => {
  const root = process.argv[2];
  const browser = await chromium.launch({
    executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [], externalRequests = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => { if (/^https?:/.test(request.url())) externalRequests.push(request.url()); });
  await page.goto('file://' + root + '/index.html', { waitUntil: 'load', timeout: 240000 });
  const videos = page.locator('video');
  const count = await videos.count();
  if (count !== 17) throw Error('Expected 14 closed-loop and 3 fixed-trajectory embedded videos: ' + count);
  const media = [];
  for (let i = 0; i < count; i++) {
    const video = videos.nth(i);
    await video.evaluate(v => { v.muted = true; v.preload = 'auto'; v.load(); });
    await page.waitForFunction(i => { const v = document.querySelectorAll('video')[i]; return v.readyState >= 2 || v.error; }, i, { timeout: 90000 });
    const result = await video.evaluate(async v => {
      if (v.error) return { error: v.error.message };
      await v.play(); await new Promise(resolve => setTimeout(resolve, 180)); v.pause();
      return { duration: v.duration, width: v.videoWidth, height: v.videoHeight,
        currentTime: v.currentTime, embedded: v.currentSrc.startsWith('data:video/webm;base64,'), error: null };
    });
    if (result.error || !result.embedded || result.width !== 640 || result.height !== 360 || !(result.currentTime > 0)) {
      throw Error('Embedded video failed: ' + JSON.stringify({ i, ...result }));
    }
    media.push(result);
  }
  await page.locator('img').evaluateAll(images => images.forEach(img => img.loading = 'eager'));
  await page.waitForFunction(() => Array.from(document.images).every(img => img.complete && img.naturalWidth > 0), null, { timeout: 90000 });
  const baselineRows = await page.locator('#results + p + .scroll table tbody tr').count();
  if (baselineRows !== 12) throw Error('Baseline table must contain exactly twelve cases: ' + baselineRows);
  const canvases = await page.locator('canvas').count();
  if (canvases !== 14) throw Error('Missing per-run trajectory canvases: ' + canvases);
  const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
  await page.screenshot({ path: root + '/report_desktop.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(200);
  const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
  await page.screenshot({ path: root + '/report_mobile.png' });
  await page.locator('#render').scrollIntoViewIfNeeded();
  await page.screenshot({ path: root + '/report_renderer_comparison_mobile.png' });
  const result = { passed: errors.length === 0 && externalRequests.length === 0 && !desktopOverflow && !mobileOverflow,
    html_sha256: require('crypto').createHash('sha256').update(fs.readFileSync(root + '/index.html')).digest('hex'),
    embedded_videos: count, media, image_count: await page.locator('img').count(),
    trajectory_canvases: canvases, baseline_case_rows: baselineRows, errors, externalRequests,
    desktopOverflow, mobileOverflow, offline_self_contained: externalRequests.length === 0 };
  fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
  await browser.close();
  if (!result.passed) process.exit(1);
})().catch(error => { console.error(error); process.exit(1); });
