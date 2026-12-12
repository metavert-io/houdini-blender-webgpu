// Japanese garden — the camera on a spline.
// A tour is a list of keys: where the eye is and what it looks at. The eye rides a centripetal Catmull-Rom spline through
// the positions (it passes through every key and does not overshoot or loop at uneven spacing), the gaze rides a second
// spline through the look-at points, and both are read at the same place along the path. The path is measured, so the
// camera moves at an even pace (metres a second, slower where a key says so) instead of rushing the long gaps; a one-way
// tour eases in and out, a round trip loops. Any touch hands the camera back to walking where it is.
//   K adds the current view as a key, Backspace removes the last, P plays what you have recorded; the address bar then
//   carries the path (?tour=x,y,z,tx,ty,tz;...) so it can be shared. ?tour=1 starts the garden's own tour.
import * as THREE from 'three/webgpu';

// The garden's own round: veranda, stepping stones, the pebble beach, over the bridge, up the stream to the fall, round by
// the pine, the lantern and the stone court, and home. p = eye, q = what it looks at, v = pace here (1 = cruising).
export const ROUND = [
  { p: [3.6, 1.5, 12.9], q: [-0.2, 0.8, 0.0], v: 0.7 },
  { p: [1.25, 1.62, 10.3], q: [0.0, 0.5, 4.6] },
  { p: [0.0, 1.58, 7.5], q: [-1.6, 0.2, 3.0] },
  { p: [-1.3, 1.25, 5.5], q: [-4.0, 0.0, 1.0] },
  { p: [-2.5, 0.72, 4.5], q: [-5.6, 0.05, 0.2], v: 0.55 },
  { p: [0.3, 1.5, 3.7], q: [1.0, 0.4, 0.2] },
  { p: [1.1, 1.78, 1.3], q: [3.6, 0.1, -3.0] },
  { p: [1.25, 1.62, -2.7], q: [5.9, 0.15, -2.3] },
  { p: [4.35, 0.8, -0.95], q: [6.7, 0.42, -3.7], v: 0.55 },
  { p: [6.15, 1.25, -2.35], q: [7.7, 0.75, -5.5], v: 0.7 },
  { p: [7.3, 1.72, -4.9], q: [9.5, 1.45, -8.5], v: 0.7 },
  { p: [8.55, 2.02, -6.95], q: [10.0, 1.78, -9.2], v: 0.5 },
  { p: [7.5, 2.6, -6.1], q: [8.9, 1.2, -7.6], v: 0.6 },          // drawing back from the fall, and round: the gaze swings by way of the stream below
  { p: [6.2, 3.2, -5.4], q: [7.2, 0.7, -4.9], v: 0.7 },
  { p: [4.6, 3.4, -4.9], q: [5.2, 0.2, -2.0] },
  { p: [2.6, 3.2, -4.6], q: [0.6, 0.2, -1.2] },
  { p: [0.2, 2.9, -4.2], q: [-3.6, 0.6, -3.4] },
  { p: [-3.7, 2.45, -3.1], q: [-8.2, 2.3, -7.1], v: 0.8 },
  { p: [-5.1, 1.55, 2.7], q: [-6.9, 0.6, 0.9], v: 0.7 },
  { p: [-6.5, 1.5, 9.4], q: [-8.6, 0.3, 7.6] },
  { p: [-2.0, 1.6, 12.4], q: [0.4, 0.8, 4.0] },
];

/** Centripetal Catmull-Rom through pts (arrays of 3), closed or open; returns f(i, u) -> point on segment i at u in 0..1. */
function spline(pts, closed) {
  const n = pts.length, at = i => pts[closed ? ((i % n) + n) % n : Math.max(0, Math.min(n - 1, i))];
  const out = [0, 0, 0];
  return (i, u) => {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    const dt = (a, b) => Math.max(Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])), 1e-3);       // knot spacing = the square root of the distance
    const t0 = 0, t1 = t0 + dt(p0, p1), t2 = t1 + dt(p1, p2), t3 = t2 + dt(p2, p3), t = t1 + (t2 - t1) * u;
    for (let k = 0; k < 3; k++) {
      const a1 = (t1 - t) / (t1 - t0) * p0[k] + (t - t0) / (t1 - t0) * p1[k], a2 = (t2 - t) / (t2 - t1) * p1[k] + (t - t1) / (t2 - t1) * p2[k], a3 = (t3 - t) / (t3 - t2) * p2[k] + (t - t2) / (t3 - t2) * p3[k];
      const b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2, b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3;
      out[k] = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2;
    }
    return out;
  };
}

export function makeTour({ walker, onChange = () => {}, cruise = 0.95 }) {
  let path = null, playing = false, s = 0, clock = 0, name = '';
  const mine = [];                                                    // the keys the visitor has recorded
  const P = new THREE.Vector3(), Q = new THREE.Vector3();

  /** Measure a list of keys into something that can be played. */
  function build(keys, closed) {
    const n = keys.length, segs = closed ? n : n - 1, SUB = 48, pos = spline(keys.map(k => k.p), closed), tgt = spline(keys.map(k => k.q), closed);
    const len = new Float32Array(segs * SUB + 1), pace = new Float32Array(segs * SUB + 1); let prev = pos(0, 0).slice(), total = 0;
    for (let i = 0; i < segs; i++) for (let j = 1; j <= SUB; j++) {
      const c = pos(i, j / SUB); total += Math.hypot(c[0] - prev[0], c[1] - prev[1], c[2] - prev[2]); prev = c.slice(); len[i * SUB + j] = total;
      const a = keys[i].v ?? 1, b = keys[(i + 1) % n].v ?? 1, u = j / SUB; pace[i * SUB + j] = a + (b - a) * u * u * (3 - 2 * u);
    }
    pace[0] = keys[0].v ?? 1;
    return { keys, closed, segs, SUB, pos, tgt, len, pace, total };
  }
  /** Eye and gaze at distance d along the path. */
  function at(pt, d, eye, gaze) {
    const { len, SUB, segs } = pt; d = pt.closed ? ((d % pt.total) + pt.total) % pt.total : Math.max(0, Math.min(pt.total, d));
    let lo = 0, hi = len.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (len[m] <= d) lo = m; else hi = m; }
    const f = (d - len[lo]) / Math.max(len[hi] - len[lo], 1e-6), g = Math.min(lo + f, segs * SUB - 1e-4), i = Math.floor(g / SUB), u = g / SUB - i;
    const a = pt.pos(i, u); eye.set(a[0], a[1], a[2]); const b = pt.tgt(i, u); gaze.set(b[0], b[1], b[2]);
    return pt.pace[lo] + (pt.pace[hi] - pt.pace[lo]) * f;
  }
  function play(keys, closed, label) {
    if (!keys || keys.length < 2) return false;
    path = build(keys, closed); s = 0; clock = 0; playing = true; name = label; onChange(true, name); return true;
  }
  function stop(release = true) { if (!playing) return; playing = false; if (release) walker.release(); onChange(false, name); }
  function update(dt) {
    if (!playing) return false;
    clock += dt;
    let pace = at(path, s, P, Q);
    if (!path.closed) pace *= Math.min(1, 0.15 + clock / 1.5, 0.15 + (path.total - s) / 1.4);       // ease away from the first key and into the last
    else pace *= Math.min(1, 0.15 + clock / 1.5);
    s += cruise * pace * dt;
    if (!path.closed && s >= path.total) { at(path, path.total, P, Q); walker.pose(P, Q); stop(); return false; }
    at(path, s, P, Q); walker.pose(P, Q); return true;
  }
  // ---- recording, and the address bar
  const round2 = v => Math.round(v * 100) / 100;
  const encode = keys => keys.map(k => [...k.p, ...k.q].map(round2).join(',')).join(';');
  const decode = str => str.split(';').map(t => t.split(',').map(Number)).filter(a => a.length === 6 && a.every(Number.isFinite)).map(a => ({ p: a.slice(0, 3), q: a.slice(3) }));
  function share() { const u = new URL(location.href); if (mine.length >= 2) u.searchParams.set('tour', encode(mine)); else u.searchParams.delete('tour'); history.replaceState(null, '', u.toString().replace(/%2C/g, ',').replace(/%3B/g, ';')); }
  function addKey() { const p = walker.position, q = walker.lookTarget(new THREE.Vector3(), 4); mine.push({ p: [p.x, p.y, p.z], q: [q.x, q.y, q.z] }); share(); return mine.length; }
  function dropKey() { mine.pop(); share(); return mine.length; }
  function load(str) { mine.length = 0; mine.push(...decode(str)); return mine.length; }

  return { update, stop, addKey, dropKey, load, build, at, ROUND,
    playRound() { return play(ROUND, true, 'round'); }, playMine() { return play(mine, false, 'mine'); },
    get playing() { return playing; }, get keys() { return mine; }, get name() { return name; }, get progress() { return path ? s / path.total : 0; }, get length() { return path ? path.total : 0; } };
}
