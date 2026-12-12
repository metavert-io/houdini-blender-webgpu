// koi clearance: over SECS seconds with two feedings, the worst overlap between fish, the least water under a belly (over the real pebble tops) and over a back
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
const SECS = +(process.argv[2] || 45), URL = process.argv[3] || BASE + '/garden.html?shot&season=summer&hour=11&drift=0';
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext = () => ({ accept() {}, on() {}, dispose() {}, prune() {}, invalidate() {} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errs = []; p.on('pageerror', e => errs.push(String(e).slice(0, 200))); p.on('console', m => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
await p.goto(URL); await p.waitForFunction('window.__demo && window.__demo.ready', null, { timeout: 90000 }); await p.waitForTimeout(3000);
const r = await p.evaluate(secs => new Promise(res => {
  const D = window.__demo, t0 = performance.now(); let overlap = -9, under = 9, over = 9, n = 0, fed = 0, maxDy = 0; const ys = D.koi.fish.map(f => f.y);
  const tick = () => { const t = (performance.now() - t0) / 1000; const c = D.koi.check(); overlap = Math.max(overlap, c.overlap); under = Math.min(under, c.under); over = Math.min(over, c.over); n++;
    D.koi.fish.forEach((f, i) => { maxDy = Math.max(maxDy, Math.abs(f.y - ys[i])); ys[i] = f.y; });
    if (fed === 0 && t > 5) { D.feed(-3.0, 0.5); fed = 1; } if (fed === 1 && t > secs / 2) { D.feed(1.5, -1.5); fed = 2; }
    if (t < secs) requestAnimationFrame(tick); else res({ frames: n, worstOverlap_mm: +(overlap * 1000).toFixed(1), leastUnderBelly_cm: +(under * 100).toFixed(1), leastOverBack_cm: +(over * 100).toFixed(1), maxRisePerFrame_mm: +(maxDy * 1000).toFixed(1) }); };
  requestAnimationFrame(tick); }), SECS);
console.log(JSON.stringify(r), 'errors', JSON.stringify(errs.slice(0, 4))); await b.close();
