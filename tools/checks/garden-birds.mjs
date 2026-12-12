// usage: node tools/checks/garden-birds.mjs [url-suffix] [seconds]   — the 60 s+ check: feet on the drawn surfaces, legs within their bones, no NaN, no console errors, head steps, a scare and a landing
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
import fs from 'node:fs';
const suffix = process.argv[2] ?? '&wind=0.9', SECS = +(process.argv[3] ?? 75), out = process.argv[4] ?? null;      // a file to keep the full numbers in, if wanted
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext = () => ({ accept() {}, dispose() {}, prune() {}, on() {}, off() {}, send() {}, invalidate() {}, data: {} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errors = [];
p.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errors.push('[' + m.type() + '] ' + m.text().slice(0, 300)); });
p.on('pageerror', e => errors.push('[pageerror] ' + String(e).slice(0, 400)));
await p.goto(BASE + '/garden.html?shot&drift=0' + suffix); await p.waitForFunction('window.__demo && window.__demo.ready', null, { timeout: 60000 }); await p.waitForTimeout(3000);
console.log('setup', JSON.stringify(await p.evaluate(fs.readFileSync(new URL('./garden-birds.page.js', import.meta.url), 'utf8'))));
const T0 = Date.now(), el = () => (Date.now() - T0) / 1000, wait = async s => { const ms = s * 1000 - (Date.now() - T0); if (ms > 0) await p.waitForTimeout(ms); };
const notes = [];
// 1. watch: walk in to 4.2 m from a bird that is down, walk an arc round it, back off again (following it if it moves; another if it leaves)
await wait(SECS * 0.14);
const down = () => p.evaluate(() => { const bs = window.__bt.birds().filter(b => ['perch', 'look', 'peck', 'preen', 'hop'].includes(b.state) && b.p[1] < 2.2); bs.sort((a, c) => (a.kind === 'ground' ? 0 : a.kind === 'branch' ? 2 : 1) - (c.kind === 'ground' ? 0 : c.kind === 'branch' ? 2 : 1)); return bs[0] ?? null; });
const at = i => p.evaluate(i => window.__bt.birds()[i], i);
let target = await down(), a0 = 0, seenWatch = 0, picked = null;
notes.push('watch target ' + JSON.stringify(target && { i: target.i, state: target.state, kind: target.kind }));
for (let k = 0; k <= 70 && target; k++) {
  let t = await at(target.i); if (['fly', 'takeoff', 'away', 'land'].includes(t.state)) { const n = await down(); if (!n) break; target = n; t = n; notes.push('  (it left; now watching bird ' + n.i + ' on ' + n.kind + ')'); }
  const [x, y, z] = t.p; if (k === 0) a0 = Math.atan2(2.5 - x, 14 - z);
  const u = k / 70, r = u < 0.3 ? 7.5 - 3.3 * (u / 0.3) : u < 0.75 ? 4.2 : 4.2 + 5 * (u - 0.75) / 0.25, a = a0 + (u > 0.3 && u < 0.75 ? (u - 0.3) * 2.2 : u >= 0.75 ? 0.99 : 0);
  await p.evaluate(([cx, cy, cz, tx, ty, tz]) => window.__bt.cam(cx, cy, cz, tx, ty, tz), [x + Math.sin(a) * r, y + 1.5, z + Math.cos(a) * r, x, y, z]); await p.waitForTimeout(220);
  if (t.watch) seenWatch++;
  if (k === 40) { picked = await p.evaluate(i => { const d = window.__demo, b = d.birds.list[i], o = d.camera.position, dir = b.p.clone().setY(b.p.y + 0.04 * b.size).sub(o).normalize(); const hit = d.birds.pick({ origin: o, direction: dir }), miss = d.birds.pick({ origin: o, direction: dir.clone().setY(dir.y + 0.4).normalize() });
      return { want: i, hit, miss, dist: +o.distanceTo(b.p).toFixed(3), watch: b.watch, state: b.state, headYaw: +b.hYaw.toFixed(2) }; }, target.i); }
}
notes.push('pick (ray from the camera at the bird, then one aimed 0.4 above it) ' + JSON.stringify(picked) + '; steps with the bird watching: ' + seenWatch + ' of 71');
// 2. scare: everything within 3 m of a bird that is down
await wait(SECS * 0.5);
const sc = await p.evaluate(() => { const d = window.__demo, all = window.__bt.birds(), bs = all.filter(b => ['perch', 'look', 'peck', 'preen', 'drink'].includes(b.state)); if (!bs.length) return null; const t = bs[0];
  const inRange = all.filter(b => b.state !== 'away' && Math.hypot(b.p[0] - t.p[0], b.p[1] - t.p[1], b.p[2] - t.p[2]) <= 3).map(b => ({ i: b.i, was: b.state }));
  const n = d.birds.scare(t.p[0], t.p[1], t.p[2], 3); return { at: t.i, kind: t.kind, returned: n, inRange }; });
await p.waitForTimeout(700);
if (sc) { const now = await p.evaluate(() => window.__bt.birds().map(b => b.state)); for (const o of sc.inRange) o.after = now[o.i];
  sc.allUp = sc.inRange.every(o => ['takeoff', 'fly', 'land', 'away'].includes(o.after)); }
notes.push('scare(x, y, z, 3) at bird ' + JSON.stringify(sc) + '  (after = 0.7 s later)');
// 3. walk up to another bird (following it) until it flees on its own
await wait(SECS * 0.68);
target = await p.evaluate(() => window.__bt.birds().filter(b => ['perch', 'look', 'peck'].includes(b.state) && b.p[1] < 1.2)[0] ?? null);
if (target) { let fled = null, a0 = null;
  for (let k = 0; k <= 44 && fled === null; k++) { const t = await at(target.i), [x, y, z] = t.p; if (a0 === null) a0 = Math.atan2(2.5 - x, 14 - z); const r = 6 - 4.6 * k / 44;
    await p.evaluate(([cx, cy, cz, tx, ty, tz]) => window.__bt.cam(cx, cy, cz, tx, ty, tz), [x + Math.sin(a0) * r, y + 1.4, z + Math.cos(a0) * r, x, y, z]); await p.waitForTimeout(180);
    const st = await p.evaluate(i => { const b = window.__demo.birds.list[i]; return [b.state, window.__demo.camera.position.distanceTo(b.p)]; }, target.i); if (['takeoff', 'fly'].includes(st[0])) fled = st[1]; }
  notes.push('walking up to bird ' + target.i + ' (' + target.kind + '): it flew at ' + (fled === null ? 'never' : fled.toFixed(2) + ' m')); await p.evaluate(() => window.__bt.cam(0.5, 15, 17, 0, 0, -1)); }
await wait(SECS);
const res = await p.evaluate(() => window.__bt.stop());
res.notes = notes; res.errors = [...new Set(errors)]; res.errorCount = errors.length;
if (out) fs.writeFileSync(out, JSON.stringify(res, null, 1));
const mm = v => (v * 1000).toFixed(2);
console.log(`ran ${res.seconds.toFixed(1)} s, ${res.frames} frames (${res.fps.toFixed(1)} fps, longest step ${(res.dtMax * 1000).toFixed(0)} ms); birds.update ${res.updMsPerFrame.toFixed(3)} ms a frame`);
console.log(`surfaces checked against (triangles read from the scene): ${JSON.stringify(res.src)}`);
console.log('feet in standing frames: distance from the drawn sole to the drawn surface under it, mm');
for (const k of Object.keys(res.feet).sort()) { const s = res.feet[k]; console.log(`  ${k.padEnd(46)} n=${String(s.n).padStart(6)}  mean ${mm(s.mean)}  max ${mm(s.max)}  over 2 mm: ${s.over2}${s.none ? '  (no surface found: ' + s.none + ')' : ''}${/^(ground|shore)/.test(k) ? '   [to the bare ground mesh, max ' + mm(s.maxAbsRaw) + ']' : ''}`); }
const planted = Object.entries(res.feet).filter(([k]) => !k.includes('|')), pn = planted.reduce((a, [, s]) => a + s.n, 0), pmax = Math.max(...planted.map(([, s]) => s.max)), pover = planted.reduce((a, [, s]) => a + s.over2, 0);
console.log(`  PLANTED FEET, all surfaces: ${pn} foot-frames, largest distance ${mm(pmax)} mm, over 2 mm: ${pover}`);
console.log('toe tips of planted feet (4 per foot), mm: height above (+) / depth inside (-) the drawn surface under each tip; on a branch, the distance from the tip to the nearest wood');
for (const k of Object.keys(res.toes).sort()) { const s = res.toes[k]; console.log(`  ${k.padEnd(10)} n=${String(s.n).padStart(6)}  mean |d| ${mm(s.mean)}  highest ${mm(s.max)}  deepest ${mm(s.min ?? 0)}  beyond 2 mm: ${s.over2} (${(100 * s.over2 / Math.max(1, s.n)).toFixed(1)}%), beyond 3 mm: ${s.over3 || 0}${s.none ? '  (nothing drawn under the tip: ' + s.none + ')' : ''}`); }
console.log(`legs: bone length error max ${(res.bone * 1e6).toFixed(3)} um; planted feet beyond reach max ${mm(res.overOn)} mm; NaN ${res.nan}`);
console.log(`wind (${res.swayN} planted branch foot-frames; the wood there moves up to ${mm(res.swayAmp)} mm): against the bird's own sway the wood under a foot is off by up to ${mm(res.swayRigid)} mm; with the foot swayed by its own wood, ${mm(res.swayFoot)} mm; reach left with that included ${mm(-res.overOnSway)} mm (negative = beyond the bones)`);
console.log(`head: largest step in one update ${res.head.maxStep.toFixed(4)} rad ${JSON.stringify(res.head.maxStepAt)}; fastest ${res.head.maxRate.toFixed(2)} rad/s; steps by size (0.03 rad bins) ${JSON.stringify(res.head.hist)}`);
console.log(`      watching engaged ${res.head.engage}x, released ${res.head.release}x; within 0.45 s of either: largest step ${res.head.maxStepNearToggle.toFixed(4)} rad, fastest ${res.head.maxRateNearToggle.toFixed(2)} rad/s; bird-updates spent watching ${res.head.watchUpdates}`);
console.log(`events: takeoffs ${res.events.takeoff}, landings ${res.events.land}, hops ${res.events.hop}; airborne foot-frames ${JSON.stringify(Object.fromEntries(Object.entries(res.air).map(([k, v]) => [k, v.n])))}`);
for (const n of notes) console.log('  ' + n);
console.log(`console errors/warnings: ${res.errorCount}` + (res.errors.length ? '\n  ' + res.errors.slice(0, 8).join('\n  ') : ''));
if (res.worst.length) console.log('worst planted feet:', JSON.stringify(res.worst.slice(0, 12)));
if (res.log.length) console.log('log:', [...new Set(res.log)].slice(0, 10));
await b.close();
