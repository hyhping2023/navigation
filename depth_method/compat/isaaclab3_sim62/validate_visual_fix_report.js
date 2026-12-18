const fs = require('fs');
const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');

(async () => {
  const root = process.argv[2];
  const browser = await chromium.launch({
    executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
  const errors = [], externalRequests = [];
  page.on('pageerror', e => errors.push(String(e)));
  page.on('request', r => { if (/^https?:/.test(r.url())) externalRequests.push(r.url()); });
  await page.goto('file://' + root + '/index.html', { waitUntil: 'load' });
  await page.locator('img').evaluateAll(imgs => imgs.forEach(img => img.loading = 'eager'));
  await page.waitForFunction(() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0));
  if (await page.locator('img').count() !== 13) throw Error('Missing comparison images');
  if (await page.locator('video').count() !== 1) throw Error('Expected one corrected visual replay');
  const video = page.locator('video');
  await video.evaluate(v => { v.muted = true; v.preload = 'auto'; v.load(); });
  await page.waitForFunction(() => document.querySelector('video').readyState >= 2 || document.querySelector('video').error);
  const media = await video.evaluate(async v => {
    if (v.error) return { error: v.error.message };
    await v.play(); await new Promise(r => setTimeout(r, 250)); v.pause();
    v.currentTime = 80;
    await new Promise(resolve => v.addEventListener('seeked', resolve, { once: true }));
    return { width: v.videoWidth, height: v.videoHeight, currentTime: v.currentTime, duration: v.duration,
      embedded: v.currentSrc.startsWith('data:video/webm;base64,') };
  });
  if (media.error || media.width !== 640 || media.height !== 360 || !media.embedded || media.currentTime < 79) {
    throw Error('Replay playback/seek failed: ' + JSON.stringify(media));
  }
  const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_desktop.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_mobile.png' });
  const result = { passed: !desktopOverflow && !mobileOverflow && errors.length === 0 && externalRequests.length === 0,
    media, image_count: 13, desktopOverflow, mobileOverflow, errors, externalRequests,
    html_sha256: require('crypto').createHash('sha256').update(fs.readFileSync(root + '/index.html')).digest('hex') };
  fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
  await browser.close(); if (!result.passed) process.exit(1);
})().catch(error => { console.error(error); process.exit(1); });
