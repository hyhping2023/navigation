const { chromium } = require('/tmp/navigation-report-browser/node_modules/playwright');
const fs = require('fs'), path = require('path'), os = require('os'), assert = require('assert/strict');
const { pathToFileURL } = require('url');

(async () => {
  const root = path.resolve(process.argv[2]);
  const expected = JSON.parse(fs.readFileSync(path.join(root, 'embedded_media_validation.json')));
  const detached = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'startup-reverse-')), 'report.html');
  fs.copyFileSync(path.join(root, 'index.html'), detached);
  const source = pathToFileURL(detached).href, errors = [], requests = [], media = [];
  const browser = await chromium.launch({
    executablePath: '/tmp/navigation-report-chrome/chrome-linux64/chrome', headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage']
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
    await context.setOffline(true);
    const page = await context.newPage();
    page.on('pageerror', e => errors.push(String(e)));
    page.on('request', r => {
      const url = r.url();
      if (url !== source && !url.startsWith('data:') && !url.startsWith('blob:')) requests.push(url);
    });
    await page.goto(source, { waitUntil: 'load', timeout: 120000 });
    assert.equal(await page.locator('video').count(), expected.videos.length);
    for (const row of expected.videos) {
      const info = await page.locator(`video[data-case-id="${row.id}"]`).evaluate(async v => {
        const src = v.getAttribute('src');
        function wait(event) {
          return new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error(`${v.dataset.caseId}: ${event} timeout`)), 20000);
            v.addEventListener(event, () => { clearTimeout(timer); resolve(); }, { once: true });
            v.addEventListener('error', () => { clearTimeout(timer); reject(new Error('Media decode failed')); }, { once: true });
          });
        }
        v.muted = true; v.preload = 'auto';
        const loaded = wait('loadeddata'); v.load(); await loaded;
        const width = v.videoWidth, height = v.videoHeight, duration = v.duration;
        const seek = wait('seeked'); v.currentTime = Math.min(.5, duration / 2); await seek;
        const canvas = document.createElement('canvas'); canvas.width = 128; canvas.height = 53;
        const ctx = canvas.getContext('2d'); ctx.drawImage(v, 0, 0, 128, 53);
        const pixels = ctx.getImageData(0, 0, 128, 53).data;
        let sum = 0, squared = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          const x = (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3; sum += x; squared += x * x;
        }
        const count = pixels.length / 4, variance = squared / count - (sum / count) ** 2;
        const before = v.currentTime; await v.play(); await new Promise(r => setTimeout(r, 200));
        const played = v.currentTime > before + .02; v.pause();
        v.preload = 'none'; v.removeAttribute('src'); v.load(); v.setAttribute('src', src);
        return { width, height, duration, variance, played,
          embedded: src.startsWith('data:video/mp4;base64,'), posterEmbedded: v.poster.startsWith('data:image/') };
      });
      assert(info.embedded && info.posterEmbedded && info.played && info.variance > 10);
      assert.equal(info.width, row.width); assert.equal(info.height, row.height);
      assert(Math.abs(info.duration - row.duration_s) < .03);
      media.push({ id: row.id, ...info });
    }
    const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
    await page.screenshot({ path: path.join(root, 'report_desktop.png') });
    await page.setViewportSize({ width: 390, height: 844 });
    const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
    await page.screenshot({ path: path.join(root, 'report_mobile.png') });
    assert(!desktopOverflow && !mobileOverflow); assert.deepEqual(errors, []); assert.deepEqual(requests, []);
    const receipt = { passed: true, detached_single_file: true, browser_offline: true,
      embedded_videos: media.length, all_videos_played_and_seeked: true,
      desktopOverflow, mobileOverflow, errors, externalRequests: requests, media };
    fs.writeFileSync(path.join(root, 'report_browser_validation.json'), JSON.stringify(receipt, null, 2) + '\n');
    console.log(JSON.stringify({ passed: true, embedded_videos: media.length, externalRequests: requests.length }));
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exit(1); });
