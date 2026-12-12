// the tour in real time: pace, smoothness, handing back; recording keys; the UI buttons
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext = () => ({ accept() {}, on() {}, dispose() {}, prune() {}, invalidate() {} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errs = []; p.on('pageerror', e => errs.push(String(e).slice(0, 300))); p.on('console', m => { if (m.type() === 'error') errs.push(m.text().slice(0, 300)); });
await p.goto(BASE + '/garden.html?season=autumn&hour=15&drift=0&tour=1'); await p.waitForFunction('window.__demo && window.__demo.ready && window.__demo.collide.ready', null, { timeout: 90000 });
const rec = await p.evaluate(() => new Promise(res => { const D = window.__demo, W = D.walker, t0 = performance.now(); let px = W.position.x, py = W.position.y, pz = W.position.z, yaw = W.yaw, last = t0, maxV = 0, maxYaw = 0, n = 0, sumV = 0;
  const tick = () => { const now = performance.now(), dt = (now - last) / 1000; last = now; if (dt > 0 && n > 2) { const v = Math.hypot(W.position.x - px, W.position.y - py, W.position.z - pz) / dt; let dy = W.yaw - yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); if (dt < 0.05) { maxV = Math.max(maxV, v); maxYaw = Math.max(maxYaw, Math.abs(dy) / dt); sumV += v; } }
    px = W.position.x; py = W.position.y; pz = W.position.z; yaw = W.yaw; n++;
    if (now - t0 < 30000) requestAnimationFrame(tick); else res({ playing: D.tour.playing, progress: +D.tour.progress.toFixed(3), frames: n, meanSpeed: +(sumV / n).toFixed(2), maxSpeed: +maxV.toFixed(2), maxTurnDegPerSec: +(maxYaw * 57.3).toFixed(0), tourButton: document.getElementById('jg-tour')?.textContent }); };
  requestAnimationFrame(tick); }));
console.log('30 s of the tour:', JSON.stringify(rec));
await p.keyboard.press('KeyW'); await p.waitForTimeout(1500);
console.log('after a key:', await p.evaluate(() => { const D = window.__demo, W = D.walker; return JSON.stringify({ playing: D.tour.playing, free: W.free, eyeAboveGround: +(W.position.y - W.groundAt(W.position.x, W.position.z)).toFixed(2), button: document.getElementById('jg-tour')?.textContent }); }));
// record a path: three views, then play it
for (const [x, z, tx, tz] of [[0, 9, 0, 5], [-1.5, 6, -3, 2], [1.2, 3.2, 1, 0]]) { await p.evaluate(([x, z, tx, tz]) => { const W = window.__demo.walker, g = W.groundAt(x, z); W.set({ x, y: g + 1.55, z }, { x: tx, y: g + 1.0, z: tz }); }, [x, z, tx, tz]); await p.waitForTimeout(300); await p.keyboard.press('KeyK'); await p.waitForTimeout(200); }
console.log('recorded:', await p.evaluate(() => window.__demo.tour.keys.length), 'address:', (await p.evaluate(() => location.search)).slice(0, 160));
await p.keyboard.press('KeyP'); await p.waitForTimeout(2500);
console.log('playing mine:', await p.evaluate(() => JSON.stringify({ playing: window.__demo.tour.playing, name: window.__demo.tour.name, progress: +window.__demo.tour.progress.toFixed(2) })));
await p.waitForTimeout(9000);
console.log('at its end:', await p.evaluate(() => { const D = window.__demo, W = D.walker; return JSON.stringify({ playing: D.tour.playing, free: W.free, at: [W.position.x, W.position.y, W.position.z].map(v => +v.toFixed(2)) }); }));
// the Throw switch and a click
await p.click('#jg-throw'); await p.mouse.click(640, 420); await p.waitForTimeout(2500);
console.log('throw switch:', await p.evaluate(() => JSON.stringify(window.__demo.rays.stats)), 'note:', await p.evaluate(() => document.getElementById('jg-note')?.textContent));

console.log('errors', JSON.stringify(errs.slice(0, 5))); await b.close();
