// clicks as rays, thrown pebbles, and the tour's path checked against the garden
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
const URL = process.argv[2] || BASE + '/garden.html?shot&season=autumn&hour=15&drift=0';
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext = () => ({ accept() {}, on() {}, dispose() {}, prune() {}, invalidate() {} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errs = []; p.on('pageerror', e => errs.push(String(e).slice(0, 300))); p.on('console', m => { if (m.type() === 'error') errs.push(m.text().slice(0, 300)); });
await p.goto(URL); await p.waitForFunction('window.__demo && window.__demo.ready && window.__demo.collide && window.__demo.collide.ready', null, { timeout: 90000 }); await p.waitForTimeout(2000);
// 1. what rays hit
console.log('picks:', await p.evaluate(() => { const D = window.__demo, P = D.rays, out = [];
  const aim = (name, o, t) => { const d = { x: t[0] - o[0], y: t[1] - o[1], z: t[2] - o[2] }, l = Math.hypot(d.x, d.y, d.z); d.x /= l; d.y /= l; d.z /= l; const h = P.pick({ x: o[0], y: o[1], z: o[2] }, d); out.push(name + ' -> ' + (h ? `${h.name} (${h.kind}) at ${h.t.toFixed(2)} m` : 'nothing')); };
  aim('lantern', [-4.5, 1.5, 3.0], [-6.9, 0.55, 0.9]); aim('pine trunk', [-5.5, 2.2, -4.5], [-8.3, 1.8, -7.0]); aim('pond', [0, 1.6, 6], [-2.5, 0, 0.5]); aim('ground', [0, 1.6, 9], [0.6, 0.1, 7.0]);
  aim('beach pebbles', [-1.2, 1.2, 6.2], [-3.2, 0.03, 3.9]); aim('maple leaves', [3.0, 1.6, 8.5], [5.1, 3.6, 4.5]); { let arm = null; D.scene.traverse(o => { if (o.name === 'deer_scarer_arm' && !arm) arm = o; }); const w = arm.getWorldPosition(new (D.walker.position.constructor)()); aim('deer scarer', [w.x + 1.6, w.y + 0.9, w.z + 2.2], [w.x, w.y, w.z]); } aim('sky', [0, 1.6, 9], [0, 30, 0]);
  
  return out.join(' | '); }));
// 2. what hits set off
console.log('acts:', await p.evaluate(async () => { const D = window.__demo, P = D.rays, out = [];
  const leavesBefore = D.scene ? 0 : 0;
  const h = P.pick({ x: 3.0, y: 1.6, z: 8.5 }, (() => { const d = { x: 2.1, y: 2.0, z: -4.0 }, l = Math.hypot(d.x, d.y, d.z); return { x: d.x / l, y: d.y / l, z: d.z / l }; })());
  out.push('shake maple: ' + (h ? h.kind + ' ' + h.name + ' handled ' + P.act(h) : 'no hit'));
  const w = P.pick({ x: 0, y: 1.6, z: 6 }, (() => { const d = { x: -2.5, y: -1.6, z: -5.5 }, l = Math.hypot(d.x, d.y, d.z); return { x: d.x / l, y: d.y / l, z: d.z / l }; })());
  out.push('pond: ' + (w ? w.kind + ' handled ' + P.act(w) : 'no hit'));
  return out.join(' | '); }));
// 3. throw pebbles: one into the pond, one at the lantern, one at a pine trunk, one onto the pebble beach
const throwAt = async (o, t, speed) => p.evaluate(([o, t, speed]) => { const D = window.__demo; const d = { x: t[0] - o[0], y: t[1] - o[1], z: t[2] - o[2] }, l = Math.hypot(d.x, d.y, d.z); const V = D.walker.position.constructor; D.rays.throwPebble(new V(o[0], o[1], o[2]), new V(d.x / l, d.y / l, d.z / l), speed); }, [o, t, speed]);
await p.evaluate(() => { const W = window.__demo.walker; W.set({ x: 0, y: W.groundAt(0, 6.5) + 1.55, z: 6.5 }, { x: -2.5, y: 0, z: 0.5 }); });
const v0 = await p.evaluate(() => Math.max(...window.__demo.koi.fish.map(f => f.v)));
await throwAt([0, 1.6, 6.5], [-2.6, 0.6, 0.8], 8); await p.waitForTimeout(1800);
const v1 = await p.evaluate(() => Math.max(...window.__demo.koi.fish.map(f => f.v)));
await throwAt([-4.5, 1.5, 3.0], [-6.9, 0.7, 0.9], 9); await throwAt([-5.5, 2.2, -4.5], [-8.3, 2.0, -7.0], 9); await throwAt([-1.2, 1.5, 6.4], [-3.0, 0.3, 4.2], 6);
await p.waitForTimeout(5000);
console.log('throws:', await p.evaluate(() => JSON.stringify(window.__demo.rays.stats)), '| fastest koi before', v0.toFixed(2), 'after the splash', v1.toFixed(2), 'm/s |',
  await p.evaluate(() => { const D = window.__demo; return D.rays.pebbles.map(q => `${q.asleep ? 'at rest' : 'moving'} at ${q.p.x.toFixed(2)}, ${q.p.y.toFixed(2)}, ${q.p.z.toFixed(2)}`).join(' ; '); }));
// 4. the tour's path, measured without waiting for it: clearance from the ground, from anything solid, from foliage; pace and turning
console.log('tour:', await p.evaluate(() => { const D = window.__demo, T = D.tour, W = D.walker, C = D.collide, V = W.position.constructor, pt = T.build(T.ROUND, true), eye = new V(), gaze = new V(), prevE = new V(), prevD = new V(), dir = new V(), o = {};
  let minGround = 9, solids = [], leaves = [], maxTurn = 0, n = 0; const step = 0.05;
  for (let d = 0; d < pt.total; d += step, n++) {
    T.at(pt, d, eye, gaze); const g = Math.max(W.groundAt(eye.x, eye.z), 0); minGround = Math.min(minGround, eye.y - g);
    if (C.capsule(eye.x, eye.y - 0.1, eye.y + 0.1, eye.z, 0.3, o)) solids.push(`${o.name} at ${eye.x.toFixed(1)}, ${eye.y.toFixed(1)}, ${eye.z.toFixed(1)}`);
    dir.copy(gaze).sub(eye).normalize(); const h = D.rays.pick(eye, dir, 0.45); if (h && h.kind === 'leaves') leaves.push(`${h.name} at ${eye.x.toFixed(1)}, ${eye.y.toFixed(1)}, ${eye.z.toFixed(1)}`);
    if (n) maxTurn = Math.max(maxTurn, Math.acos(Math.min(1, dir.dot(prevD))) / step); prevD.copy(dir);
  }
  const uniq = a => [...new Set(a.map(s => s.replace(/ at .*/, '')))].map(k => k + ' x' + a.filter(s => s.startsWith(k)).length + ' (first: ' + a.find(s => s.startsWith(k)).replace(/.* at /, '') + ')');
  return `length ${pt.total.toFixed(1)} m (${(pt.total / 0.95 / 0.8).toFixed(0)} s or so); lowest eye ${minGround.toFixed(2)} m above ground or water; sharpest turn ${(maxTurn * 57.3).toFixed(0)} degrees per metre; inside solids: ${solids.length ? uniq(solids).join(', ') : 'never'}; lens in foliage: ${leaves.length ? uniq(leaves).join(', ') : 'never'}`; }));
console.log('errors', JSON.stringify(errs.slice(0, 5))); await b.close();
