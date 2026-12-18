const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { chromium } = require('/tmp/navigation-sim62-report-browser/node_modules/playwright');

(async () => {
  const root = path.resolve(process.argv[2] || __dirname);
  const browser = await chromium.launch({
    executablePath: '/home/data/huangyehua/.cache/ms-playwright/chromium-1140/chrome-linux/chrome',
    headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, reducedMotion: 'reduce' });
  const errors = [], externalRequests = [], checks = {};
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => { if (/^https?:/.test(request.url())) externalRequests.push(request.url()); });
  const assert = (condition, message) => { if (!condition) throw Error(message); };
  try {
    await page.goto('file://' + root + '/index.html', { waitUntil: 'load', timeout: 120000 });
    await page.waitForFunction(() => window.reportReady && Array.from(document.images).filter(img => img.getAttribute('src')).every(img => img.complete && img.naturalWidth > 0));
    const state = await page.evaluate(() => window.reportState());
    assert(state.completeCount === 16 && state.reference === 80.4, 'Incorrect evidence summary');
    assert(state.rejectionCounts.no_same_instance_metric_measurement === 14 && state.rejectionCounts.target_measurement_jump === 2, 'Incorrect rejection counts');
    assert((await page.locator('#probe-table tbody tr').count()) === 16, 'Missing complete observations');
    assert((await page.locator('#distance-chart [data-point]').count()) === 16, 'Missing plotted measurements');
    checks.summary_and_all_16_observations = true;
    checks.desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
    await page.screenshot({ path: root + '/report_desktop.png' });
    await page.locator('#issue1').scrollIntoViewIfNeeded();
    await page.screenshot({ path: root + '/evidence01_desktop.png' });
    await page.locator('#global-mask').click();
    assert(await page.locator('[data-frame="804"] .mask').isHidden(), 'Initial mask toggle failed');
    await page.locator('#global-mask').click();
    await page.locator('[data-zoom="804"]').click();
    assert(await page.locator('#image-dialog').isVisible(), 'Original image zoom failed');
    checks.raw_image_zoom = await page.locator('#dialog-image').evaluate(img => ({ width: img.naturalWidth, height: img.naturalHeight, embedded: img.src.startsWith('data:image/png;base64,') }));
    assert(checks.raw_image_zoom.width === 1280 && checks.raw_image_zoom.height === 720 && checks.raw_image_zoom.embedded, 'Original PNG not embedded');
    await page.locator('#close-dialog').click();
    await page.locator('#frame-select').selectOption('1104');
    assert((await page.locator('#full-log').textContent()).includes('target_measurement_jump'), 'Jump rejection not displayed');
    assert((await page.locator('#trace-steps').textContent()).includes('当时在旋转'), 'Moving observation context missing');
    await page.locator('#next-frame').click();
    assert((await page.evaluate(() => window.reportState())).currentSeq === 1109, 'Next frame failed');
    await page.locator('#prev-frame').click();
    assert((await page.evaluate(() => window.reportState())).currentSeq === 1104, 'Previous frame failed');
    await page.locator('#frame-select').selectOption('1404');
    await page.waitForFunction(() => document.querySelector('#selected-rgb').complete && document.querySelector('#selected-depth').complete);
    const log = JSON.parse(await page.locator('#full-log').textContent());
    assert(log.actual_runtime_inner_rejection.reason === 'different_instance', 'Missing inner radius rejection');
    assert(Math.abs(log.actual_runtime_inner_rejection.distance_m - .4715469571945989) < 1e-10, 'Incorrect measured distance');
    assert(log.mask.horizontal_complete && log.actual_applied_vw.every(x => x === 0) && log.observation_state.observe_since_s === 140.1, 'Incorrect stopped-view evidence');
    assert(log.actual_runtime_association.reason === log.offline_probe.association.reason, 'Runtime/offline mismatch');
    await page.locator('#selected-mask-toggle').click();
    assert(await page.locator('#selected-mask').isHidden(), 'Selected mask toggle failed');
    await page.locator('#selected-mask-toggle').click();
    await page.locator('#frame-select').scrollIntoViewIfNeeded();
    await page.screenshot({ path: root + '/evidence02_desktop.png' });
    await page.locator('#probe-table').evaluate(table => table.closest('details').open = true);
    await page.locator('#probe-table tr[data-seq="1439"]').click();
    assert((await page.evaluate(() => window.reportState())).currentSeq === 1439, 'Table selection failed');
    await page.locator('#probe-table').evaluate(table => table.closest('details').open = false);
    await page.locator('#frame-select').selectOption('1404');
    checks.frame_selection_masks_and_stopped_view = true;
    const video = page.locator('video');
    assert(await video.count() === 1, 'Expected one original video');
    await video.evaluate(v => { v.preload = 'auto'; v.load(); });
    await page.waitForFunction(() => document.querySelector('video').readyState >= 2 || document.querySelector('video').error, { timeout: 60000 });
    const media = await video.evaluate(async v => {
      if (v.error) throw Error(v.error.message);
      v.muted = true; await v.play(); await new Promise(r => setTimeout(r, 250)); v.pause();
      const played = v.currentTime > 0;
      await new Promise(resolve => { v.addEventListener('seeked', resolve, { once: true }); v.currentTime = v.duration - .1; });
      return { played, width: v.videoWidth, height: v.videoHeight, duration: v.duration,
        seekedTime: v.currentTime, embedded: v.currentSrc.startsWith('data:video/webm;base64,') };
    });
    assert(media.played && media.embedded && media.width === 960 && media.height === 360, 'Video playback failed');
    assert(media.seekedTime > 157.6, 'End seeking failed');
    await page.waitForFunction(() => document.querySelector('#video-status').textContent.includes('v4_recovery_budget_exhausted'));
    await page.locator('#frame-seek').click();
    await page.waitForFunction(() => Math.abs(document.querySelector('video').currentTime - 140.4) < .05);
    await page.waitForFunction(() => document.querySelector('#video-status').textContent.includes('#1404'));
    checks.embedded_video = media;
    checks.precise_event_seek = await page.locator('#video-status').textContent();
    await page.locator('#time-scrub').evaluate(el => { el.value = '157.6'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    assert((await page.locator('#snap-status').textContent()).includes('v4_recovery_budget_exhausted'), 'Timeline final state missing');
    assert((await page.locator('#snap-age').textContent()).includes('77.2'), 'Reference age not computed at terminal time');
    assert((await page.locator('#snap-recovery').textContent()) === '3 / 3', 'Recovery count wrong');
    await page.locator('#time-scrub').evaluate(el => { el.value = '140.4'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    await page.locator('#issue3').scrollIntoViewIfNeeded();
    await page.screenshot({ path: root + '/evidence03_desktop.png' });
    checks.timeline_final_state_and_age = true;
    const downloadPromise = page.waitForEvent('download');
    await page.locator('#download-evidence').click();
    const download = await downloadPromise;
    await download.saveAs(root + '/embedded_evidence_export.json');
    const exported = JSON.parse(fs.readFileSync(root + '/embedded_evidence_export.json'));
    assert(exported.complete_view_probes.length === 16 && exported.provenance.new_navigation_runs === 0, 'Structured export failed');
    checks.structured_export = true;
    await page.setViewportSize({ width: 390, height: 844 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: root + '/report_mobile.png' });
    checks.mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
    await page.locator('#frame-select').scrollIntoViewIfNeeded();
    await page.screenshot({ path: root + '/evidence02_mobile.png' });
    await page.locator('#frame-select').selectOption('1104');
    assert((await page.evaluate(() => window.reportState())).currentSeq === 1104, 'Mobile selection failed');
    await page.locator('#replay').scrollIntoViewIfNeeded();
    await page.screenshot({ path: root + '/replay_mobile.png' });
    assert(!checks.desktopOverflow && !checks.mobileOverflow && errors.length === 0 && externalRequests.length === 0,
      'Layout, script or external dependency failed: ' + JSON.stringify({checks,errors,externalRequests}));
    const result = { passed: true, local_file_offline: true, ...checks, errors, externalRequests,
      html_sha256: crypto.createHash('sha256').update(fs.readFileSync(root + '/index.html')).digest('hex') };
    fs.writeFileSync(root + '/browser_validation.json', JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify(result));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exit(1); });
