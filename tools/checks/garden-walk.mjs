// walking against the real geometry: face each obstacle from 2.2 m, hold W for 4 s, and see where the walker ends up
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
const URL = process.argv[2] || BASE + '/garden.html?shot&season=summer&hour=11&drift=0';
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext = () => ({ accept() {}, on() {}, dispose() {}, prune() {}, invalidate() {} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errs = []; p.on('pageerror', e => errs.push(String(e).slice(0, 200))); p.on('console', m => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
await p.goto(URL); await p.waitForFunction('window.__demo && window.__demo.ready && window.__demo.collide && window.__demo.collide.ready', null, { timeout: 90000 }); await p.waitForTimeout(1500);
const lay = await p.evaluate(async () => { const m = await (await fetch('data/garden/garden.json')).json(); return { L: m.layout, rocks: m.stones.rocks, steps: m.stones.stepping }; });
const tall = lay.rocks.filter(r => r.kind === 'tall' && r.top > 0.6)[0], boulder = lay.rocks.filter(r => r.kind === 'boulder' && r.size > 0.9)[0];
const targets = { lantern: [-6.9, 0.9], basin: [9.6, 8.6], 'deer scarer': [6.9, -1.6], pine: [lay.L.pine.x, lay.L.pine.z], cherry: [lay.L.cherry.x, lay.L.cherry.z], 'maple a': [lay.L.maple_a.x, lay.L.maple_a.z], azalea: [-9.2, 3.2], 'tall stone': tall && [tall.x, tall.z], boulder: boulder && [boulder.x, boulder.z] };
for (const [name, t] of Object.entries(targets)) {
  if (!t) continue; const rows = [];
  for (const ang of [0.4, 2.5, 4.6]) {
    const sx = t[0] + Math.sin(ang) * 2.2, sz = t[1] + Math.cos(ang) * 2.2;
    const ok = await p.evaluate(([sx, sz, tx, tz]) => { const W = window.__demo.walker; if (!W.canStand(sx, sz)) return false; const g = W.groundAt(sx, sz); W.set({ x: sx, y: g + 1.55, z: sz }, { x: tx, y: g + 1.55, z: tz }); return true; }, [sx, sz, t[0], t[1]]);
    if (!ok) { rows.push('(cannot start there)'); continue; }
    await p.evaluate(([tx, tz]) => { const D = window.__demo; D.__min = 9; D.__track = true; const tick = () => { const q = D.walker.position; D.__min = Math.min(D.__min, Math.hypot(q.x - tx, q.z - tz)); if (D.__track) requestAnimationFrame(tick); }; requestAnimationFrame(tick); }, t);
    await p.keyboard.down('KeyW'); await p.waitForTimeout(4000); await p.keyboard.up('KeyW'); await p.waitForTimeout(150);
    await p.evaluate(() => { window.__demo.__track = false; });
    rows.push(await p.evaluate(([sx, sz, tx, tz]) => { const D = window.__demo, W = D.walker, q = W.position, o = {}; const g = W.groundAt(q.x, q.z);
      D.collide.capsule(q.x, g + 0.12, g + 1.62, q.z, 0.2, o, g + 0.34, g + 0.06);
      const walked = Math.hypot(q.x - sx, q.z - sz), toCentre = Math.hypot(q.x - tx, q.z - tz), past = ((q.x - tx) * (sx - tx) + (q.z - tz) * (sz - tz)) < 0;
      return `closest ${D.__min.toFixed(2)} m${past ? ', went round' : ', stopped'}, inside ${(Math.hypot(o.x, o.z) * 1000).toFixed(0)} mm`; }, [sx, sz, t[0], t[1]]));
  }
  console.log(name.padEnd(12), rows.join(' | '));
}
// stepping stones: standing on one, the eye is higher than on the ground beside it by the stone's height
const st = lay.steps[Math.floor(lay.steps.length / 2)];
console.log('step stone  ', await p.evaluate(([x, y, z]) => { const W = window.__demo.walker; return `top ${y.toFixed(3)} m; ground under you on it ${W.groundAt(x, z).toFixed(3)} m; 0.6 m to the side ${W.groundAt(x + 0.6, z).toFixed(3)} m`; }, st));
console.log('collider    ', await p.evaluate('JSON.stringify(window.__demo.collide.stats)'), 'fps', await p.evaluate('window.__demo.fps.toFixed(0)'));
console.log('errors', JSON.stringify(errs.slice(0, 4))); await b.close();
