const fs = require('fs');
const crypto = require('crypto');
const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');

(async () => {
  const root = process.argv[2];
  const build = JSON.parse(fs.readFileSync(root + '/report_build.json'));
  const browser = await chromium.launch({
    executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, offline: true });
  const errors = [], externalRequests = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => { if (/^https?:/.test(request.url())) externalRequests.push(request.url()); });
  await page.goto('file://' + root + '/index.html', { waitUntil: 'load', timeout: 120000 });
  await page.waitForFunction(() => Array.from(document.images).every(img => img.complete && img.naturalWidth > 0));
  if (await page.locator('video').count() !== 1) throw Error('Expected one video');
  if (await page.locator('img').count() !== build.embedded_images) throw Error('Missing embedded images');
  const video = page.locator('video');
  await video.evaluate(v => { v.muted = true; v.preload = 'auto'; v.load(); });
  await page.waitForFunction(() => document.querySelector('video').readyState >= 2 || document.querySelector('video').error);
  const media = await video.evaluate(async v => {
    if (v.error) throw Error(v.error.message);
    await v.play(); await new Promise(r => setTimeout(r, 200)); v.pause();
    const played = v.currentTime > 0;
    v.currentTime = 0; v.playbackRate = 8;
    await v.play();
    await new Promise((resolve,reject) => { const timer=setTimeout(()=>reject(Error('Full playback timeout')),45000); v.addEventListener('ended',()=>{clearTimeout(timer);resolve();},{once:true}); });
    const fullPlaybackEnded = v.ended;
    v.playbackRate = 1;
    await new Promise(resolve => { v.addEventListener('seeked', resolve, { once: true }); v.currentTime = v.duration - .1; });
    return { played, fullPlaybackEnded, width: v.videoWidth, height: v.videoHeight, duration: v.duration,
      seekedTime: v.currentTime, embedded: v.currentSrc.startsWith('data:video/webm;base64,') };
  });
  if (!media.played || !media.fullPlaybackEnded || !media.embedded || media.width !== 960 || media.height !== 360) throw Error('Playback failed');
  const outcome = JSON.parse(fs.readFileSync(root + '/runs/kitchen20_12/result.json')).outcome;
  await page.waitForFunction(outcome => document.querySelector('.video-status').textContent.includes(outcome), outcome);
  const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_desktop.png' });
  await video.scrollIntoViewIfNeeded();
  await page.screenshot({ path: root + '/report_video_desktop.png' });
  await page.setViewportSize({ width: 390, height: 844 });
  await video.scrollIntoViewIfNeeded();
  const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  await page.screenshot({ path: root + '/report_video_mobile.png' });
  const result = { passed: !desktopOverflow && !mobileOverflow && !errors.length && !externalRequests.length,
    media, embedded_videos: 1, embedded_images: build.embedded_images, desktopOverflow, mobileOverflow,
    timeline_synchronized: await page.locator('.video-status').textContent(), errors, externalRequests,
    html_sha256: crypto.createHash('sha256').update(fs.readFileSync(root + '/index.html')).digest('hex') };
  fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
  await browser.close(); if (!result.passed) process.exit(1);
})().catch(error => { console.error(error); process.exit(1); });
