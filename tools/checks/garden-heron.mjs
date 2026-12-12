// usage: node tools/checks/garden-heron.mjs [seconds=180] [extra query, e.g. "season=winter&hour=9"]
// The garden's heron, checked on every frame for three minutes: no planted foot may move, every planted foot must lie on the
// pond's bed (pondBedAt) in water of the allowed depth, no leg bone may change length and no foot may be out of the leg's
// reach, nothing may be NaN, the console must stay clean. Feet are checked twice over: from the bones as they were sent to
// the renderer, and from the skinned vertices of the foot itself. The script makes the heron walk, strike, notice the visitor
// and walk off, and take off and land five times: by scare(), by the visitor walking up to it, by a click on it and by a
// pebble thrown into the water beside it (both through play.js), and by nightfall. Needs the dev server on :4390. Vite's hot
// reload is stubbed out, so a file saved elsewhere cannot restart the page half way through.
import { chromium } from '../../web/node_modules/playwright/index.mjs';
const BASE = process.env.BASE || 'http://127.0.0.1:4390';      // where the pages are served (cd web && npm run dev)
const SECONDS = +(process.argv[2] || 180), EXTRA = process.argv[3] ? '&' + process.argv[3] : '';
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
await p.route('**/@vite/client', r => r.fulfill({ contentType: 'application/javascript',
  body: 'export const createHotContext = () => ({ accept(){}, dispose(){}, prune(){}, on(){}, off(){}, send(){}, invalidate(){} }); export const updateStyle = () => {}; export const removeStyle = () => {}; export const injectQuery = u => u;' }));
const errors = [], warnings = [];
p.on('console', m => { if (m.type() === 'error') errors.push(m.text().slice(0, 300)); else if (m.type() === 'warning') warnings.push(m.text().slice(0, 200)); });
p.on('pageerror', e => errors.push('pageerror: ' + String(e).slice(0, 500)));
await p.goto(BASE + '/garden.html?shot&drift=0' + EXTRA);
await p.waitForFunction('window.__demo && window.__demo.ready', null, { timeout: 90000 });
const has = await p.evaluate('!!window.__demo.heron');
if (!has) { console.log('FAIL: no heron on the page (state.heron is ' + (await p.evaluate('String(window.__demo.heron)')) + ')'); for (const e of errors) console.log('  error:', e); await b.close(); process.exit(1); }

// record after every update of the heron
await p.evaluate(() => {
  const h = window.__demo.heron, R = (window.__rec = { frames: 0, shown: 0, drift: 0, bedErr: 0, lenErr: 0, gap: 0, reach: 0, stretch: 0, toeErr: 0, neckErr: 0, depthMin: 9, depthMax: -9, outOfPond: 0, badHold: 0, nan: 0, plantedFrames: 0,
    airFrames: 0, modes: {}, timeline: [], hipJump: 0, tipJump: 0, minDVis: 99, cpu: 0, cpuMax: 0, cpuOver: 0, worst: {}, skinLowMin: 9, skinLowMax: -9, skinSunk: 9, watching: 0, wary: 0, alert: 0, stepLen: [], holds: 0, clear: 99 });
  const ref = [null, null]; let lastMode = '', lastHips = null, lastTip = null; const upd = h.update;
  h.update = (dt, t, v) => {
    const t0 = performance.now(); upd(dt, t, v); const ms = performance.now() - t0; R.cpu += ms; R.cpuMax = Math.max(R.cpuMax, ms); if (ms > 0.3) R.cpuOver++;
    const q = h.probe(true); R.frames++; R.modes[q.mode] = (R.modes[q.mode] || 0) + 1;
    if (q.mode !== lastMode) { R.timeline.push([+t.toFixed(2), q.mode]); lastMode = q.mode; }
    if (!q.visible) { ref[0] = ref[1] = null; lastHips = lastTip = null; return; }
    R.shown++; if (q.nan) R.nan++; R.stretch = Math.max(R.stretch, q.stretch); R.neckErr = Math.max(R.neckErr, q.neckLen); R.minDVis = Math.min(R.minDVis, q.dVis);
    if (q.watching) R.watching++; if (q.wary) R.wary++; if (q.alert) R.alert++;
    const note = (k, v, extra) => { if (!(v <= R[k])) { R[k] = v; R.worst[k] = { t: +t.toFixed(2), mode: q.mode, ...extra }; } };
    if (lastHips && dt > 0) { note('hipJump', Math.hypot(q.hips[0] - lastHips[0], q.hips[1] - lastHips[1], q.hips[2] - lastHips[2]) / Math.max(dt, 1 / 240), {}); note('tipJump', Math.hypot(q.tip[0] - lastTip[0], q.tip[1] - lastTip[1], q.tip[2] - lastTip[2]) / Math.max(dt, 1 / 240), {}); }
    lastHips = q.hips; lastTip = q.tip;
    // in the air, well away from where it left or will land: how far the hips pass above the trees, stones and fence under them
    if ((q.mode === 'fly' && h.debug.tMode > 1.5 && q.hips[2] > -24) || (q.mode === 'return' && h.debug.fly.len - h.debug.fly.s > 4 && q.hips[2] > -24)) { const c = q.hips[1] - h.obstacleAt(q.hips[0], q.hips[2]); if (c < R.clear) { R.clear = c; R.worst.clear = { t: +t.toFixed(2), mode: q.mode, at: q.hips.map(x => +x.toFixed(2)) }; } }
    q.feet.forEach((f, i) => {
      for (const e of f.lens) note('lenErr', Math.abs(e), { foot: i }); note('gap', f.gap, { foot: i }); note('reach', f.reach, { foot: i });
      if (f.planted) {
        R.plantedFrames++;
        const key = f.hold.join(',');
        if (!ref[i] || ref[i].key !== key) { if (ref[i] && (q.mode === 'walk' || q.mode === 'stand')) R.stepLen.push(Math.hypot(f.hold[0] - ref[i].hold[0], f.hold[2] - ref[i].hold[2])); ref[i] = { key, sole: f.sole, hold: f.hold }; R.holds++; }
        note('drift', Math.hypot(f.sole[0] - ref[i].sole[0], f.sole[1] - ref[i].sole[1], f.sole[2] - ref[i].sole[2]), { foot: i });
        note('bedErr', Math.abs(f.sole[1] - f.bed), { foot: i, sole: f.sole }); for (const e of f.toes) note('toeErr', Math.abs(e), { foot: i });
        R.skinLowMin = Math.min(R.skinLowMin, f.skinLow); R.skinLowMax = Math.max(R.skinLowMax, f.skinLow); if (f.skinSunk < R.skinSunk) { R.skinSunk = f.skinSunk; R.worst.skinSunk = { t: +t.toFixed(2), mode: q.mode, sole: f.sole }; }
        if (f.depth < R.depthMin) { R.depthMin = f.depth; R.worst.depthMin = { t: +t.toFixed(2), sole: f.sole }; } if (f.depth > R.depthMax) { R.depthMax = f.depth; R.worst.depthMax = { t: +t.toFixed(2), sole: f.sole }; }
        if (!f.inPond) R.outOfPond++; if (!f.ok) R.badHold++;
      } else R.airFrames++;                                              // (its reference is kept: a foot that lands again on the same hold is still compared with where it first stood)
    });
  };
});

const T0 = Date.now(), el = () => (Date.now() - T0) / 1000, log = [], missed = [];
const say = async s => { const st = await p.evaluate('window.__demo.heron.state'); log.push(`${el().toFixed(1).padStart(6)} s  ${s}  [${st}]`); };
const until = async (cond, max, label, need = true) => { const t = el(); while (el() - t < max) { if (await p.evaluate(cond)) { await say(label + ' after ' + (el() - t).toFixed(1) + ' s'); return true; } await p.waitForTimeout(100); }
  await say((need ? 'TIMED OUT waiting: ' : 'did not happen: ') + label); if (need) missed.push(label); return false; };
const H = 'window.__demo.heron', veranda = `(() => { const D = window.__demo, V = D.camera.position.constructor; D.walker.set(new V(3.6, 1.5, 12.9), new V(-0.2, 0.8, 0)); })()`;
const comeBack = async () => { await until(`${H}.state === 'away'`, 25, 'gone'); await p.evaluate(`(() => { ${veranda}; ${H}.debug.awayFor = 1.5; })()`); await until(`${H}.state === 'return'`, 8, 'coming back'); await until(`${H}.state === 'stand'`, 25, 'landed and settled'); await p.waitForTimeout(1500); };
await say('start'); await p.waitForTimeout(4000);
// 1. a walk
await p.evaluate(`${H}.debug.tStand = 0`); await until(`${H}.state === 'walk'`, 6, 'walking'); await until(`${H}.state === 'stand'`, 45, 'walk finished');
// 2. a strike
await p.evaluate(`${H}.debug.tStrike = 0`); await until(`${H}.state === 'stalk'`, 6, 'stalking'); await until(`${H}.state === 'stand'`, 14, 'strike finished');
// 3. another walk, and scare() in the middle of a step
await p.evaluate(`${H}.debug.tStand = 0`); await until(`${H}.state === 'walk'`, 6, 'walking again'); await until(`!!${H}.debug.swing && ${H}.debug.swing.tau > 0.3`, 6, 'a foot in the air');
await say('scare() -> ' + await p.evaluate(`${H}.scare()`)); await until(`${H}.state === 'fly'`, 5, 'airborne'); await comeBack();
// 4. the visitor comes to 5 m, on the side that leaves the heron most room to walk off: alert, and after a while a wary walk
const approach = async (d, pick) => p.evaluate(([d, pick]) => { const D = window.__demo, h = D.heron, P = h.position, V = D.camera.position.constructor, g = h.grid, here = h.nearestCore(P.x, P.z, 1), id = here >= 0 ? g.comp[here] : -1;
  let best = null, bn = -1;
  for (const turn of pick ? [-1.2, -0.6, 0, 0.6, 1.2] : [window.__turn ?? 0]) { const a = Math.atan2(3.6 - P.x, 12.9 - P.z) + turn, vx = P.x + Math.sin(a) * d, vz = P.z + Math.cos(a) * d; let n = 0;
    for (let k = 0; k < g.gw * g.gd; k++) if (g.comp[k] === id) { const x = g.cellX(k), z = g.cellZ(k), dh = Math.hypot(x - P.x, z - P.z); if (dh > 0.6 && dh < 4.5 && Math.hypot(x - vx, z - vz) > d + 0.8) n++; }
    if (n > bn) { bn = n; best = [vx, vz, turn]; } }
  window.__turn = best[2]; D.walker.set(new V(best[0], 1.5, best[1]), new V(P.x, 0.4, P.z)); return { cellsFartherOff: bn, turn: best[2] }; }, [d, pick]);
await p.evaluate(`${H}.debug.patience = 2.5`);
await say('visitor at 5 m ' + JSON.stringify(await approach(5.0, true))); await until(`${H}.debug.alert === true`, 3, 'alert');
if (await until(`${H}.debug.wary === true && ${H}.state === 'walk'`, 9, 'walking off, neck up', false)) await until(`${H}.state === 'stand'`, 40, 'wary walk finished');
// 5. the visitor comes to 2.6 m: it goes
await say('visitor at 2.6 m ' + JSON.stringify(await approach(2.6, false))); await until(`${H}.state === 'fly'`, 5, 'airborne'); await comeBack();
// 6. a click on it, as play.js does it: the ray's nearest hit must be the heron, and acting on the hit must send it off
const click = await p.evaluate(() => { const D = window.__demo, h = D.heron, P = h.position, V = D.camera.position.constructor, out = [];
  for (const [ox, oy, oz] of [[0, 1.3, 4], [3, 1.6, 2.5], [-3, 1.6, 2.5], [0, 3, 1.5]]) { const o = new V(P.x + ox, oy, P.z + oz), d = new V(P.x, P.y + 0.05, P.z).sub(o).normalize(), hit = D.rays.pick(o, d);
    out.push(hit ? hit.kind + ' ' + hit.t.toFixed(2) : 'nothing'); if (hit && hit.kind === 'heron') return { tries: out, acted: D.rays.act(hit), direct: h.pick({ origin: o, direction: d }) ?? 'n/a' }; }
  return { tries: out, acted: false }; });
await say('click ' + JSON.stringify(click)); if (!click.acted) missed.push('a ray that hits the heron'); else { await until(`${H}.state === 'fly'`, 5, 'airborne'); await comeBack(); }
// 7. a pebble dropped into the water two metres from it
const peb = await p.evaluate(() => { const D = window.__demo, h = D.heron, P = h.position, V = D.camera.position.constructor; let l = Math.hypot(-1.0 - P.x, 0.4 - P.z), ux = (-1.0 - P.x) / l, uz = (0.4 - P.z) / l;
  const o = new V(P.x + ux * 2.0, 1.6, P.z + uz * 2.0); D.rays.throwPebble(o, new V(0, -1, 0), 2.5); return [+o.x.toFixed(2), +o.z.toFixed(2), D.rays.stats.thrown]; });
await say('pebble thrown at ' + JSON.stringify(peb)); await until(`window.__demo.rays.stats.splashes > 0`, 4, 'splash'); await until(`${H}.state === 'fly'`, 5, 'airborne'); await comeBack();
// 8. nightfall: it leaves for its roost; in the morning it comes back
const hour0 = await p.evaluate('window.__demo.hour');
await p.evaluate('window.__demo.setHour(20.6)'); await say('hour 20.6'); await until(`${H}.state === 'fly' || ${H}.state === 'takeoff'`, 6, 'leaving at dusk'); await until(`${H}.state === 'away'`, 25, 'gone');
await p.waitForTimeout(2500); await say('still away in the dark: ' + await p.evaluate(`${H}.state === 'away' && !${H}.visible`));
await p.evaluate(`window.__demo.setHour(${hour0}); ${H}.debug.awayFor = 1.5`); await say('hour ' + hour0); await until(`${H}.state === 'return'`, 8, 'coming back'); await until(`${H}.state === 'stand'`, 25, 'landed and settled');
// 9. left alone for the rest of the time
while (el() < SECONDS) await p.waitForTimeout(500);
await say('end');

const R = await p.evaluate('window.__rec'), ev = await p.evaluate(`${H}.probe().events`), fps = await p.evaluate('window.__demo.fps');
await b.close();
const mm = x => (x * 1000).toFixed(3) + ' mm';
console.log(log.join('\n'));
console.log(`\n${el().toFixed(0)} s, ${R.frames} frames (heron on show in ${R.shown}); feet down in ${R.plantedFrames} foot-frames on ${R.holds} footholds, in the air in ${R.airFrames}; fps at the end ${fps.toFixed(1)}`);
console.log('time in each state (frames):', JSON.stringify(R.modes));
console.log('events:', JSON.stringify(ev), '| frames alert', R.alert, '| walking off wary', R.wary, '| watching a koi', R.watching);
const sl = R.stepLen.filter(x => x > 0.01).sort((a, b) => a - b); if (sl.length) console.log(`foot moves on the bed: ${sl.length}, each foot set down ${(sl[0] * 100).toFixed(1)} to ${(sl[sl.length - 1] * 100).toFixed(1)} cm from where it stood, median ${(sl[sl.length >> 1] * 100).toFixed(1)} cm`);
const checks = [
  ['planted-foot drift (bones)', R.drift, 0.002, mm], ['sole against pondBedAt (bones)', R.bedErr, 0.003, mm], ['foot skin over its foothold, least', -R.skinLowMin, 0.003, x => mm(-x)], ['foot skin over its foothold, most', R.skinLowMax, 0.003, mm],
  ['foot skin under the bed anywhere, deepest', -R.skinSunk, 0.003, x => mm(-x)], ['toe tips against pondBedAt (planted)', R.toeErr, 0.003, mm], ['leg bone length error', R.lenErr, 1e-5, mm],
  ['tarsus end to foot joint', R.gap, 1e-5, mm], ['hip-to-foot / leg length', R.reach, 1.0, x => x.toFixed(4)], ['planted leg over-reach', R.stretch, 1e-9, mm], ['neck bone length error', R.neckErr, 1e-5, mm],
  ['least depth at a planted foot', -R.depthMin, -0.03, x => mm(-x)], ['greatest depth at a planted foot', R.depthMax, 0.22, mm], ['planted feet outside the pond', R.outOfPond, 0, String], ['planted feet on a bad foothold', R.badHold, 0, String],
  ['frames with NaN', R.nan, 0, String], ['console errors', errors.length, 0, String], ['takeoffs', -ev.takeoffs, -5, x => String(-x)], ['landings', -ev.landings, -5, x => String(-x)], ['strikes', -ev.strikes, -1, x => String(-x)],
  ['least height over trees, stones, fence in flight', -R.clear, -0.3, x => (-x).toFixed(2) + ' m'], ['steps in the script that did not happen', missed.length, 0, String],
];
let fail = 0;
for (const [name, v, lim, fmt] of checks) { const ok = v <= lim; if (!ok) fail++; console.log(`${ok ? 'ok  ' : 'FAIL'}  ${name.padEnd(44)} ${fmt(v).padStart(12)}   (limit ${fmt(lim)})`); }
console.log(`info  fastest the hips moved ${R.hipJump.toFixed(2)} m/s ${JSON.stringify(R.worst.hipJump || {})}; fastest the bill tip moved ${R.tipJump.toFixed(2)} m/s ${JSON.stringify(R.worst.tipJump || {})}`);
console.log(`info  heron.update: ${(R.cpu / R.frames).toFixed(4)} ms a frame on average, ${R.cpuMax.toFixed(3)} ms at worst, over 0.3 ms in ${R.cpuOver} of ${R.frames} frames; nearest the visitor came ${R.minDVis.toFixed(2)} m`);
if (fail) for (const k of ['drift', 'bedErr', 'toeErr', 'skinSunk', 'lenErr', 'gap', 'reach', 'depthMin', 'depthMax', 'clear']) if (R.worst[k]) console.log('  worst', k, JSON.stringify(R.worst[k]));
for (const m of missed) console.log('  missed:', m);
for (const e of [...new Set(errors)].slice(0, 10)) console.log('  error:', e);
for (const w of [...new Set(warnings)].slice(0, 6)) console.log('  warning:', w);
console.log(fail ? `\n${fail} CHECK(S) FAILED` : '\nALL CHECKS PASSED');
process.exit(fail ? 1 : 0);
