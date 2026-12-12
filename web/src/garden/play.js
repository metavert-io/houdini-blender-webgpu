// Japanese garden — what a click means, exactly.
// Every click is a ray from the eye. It is tested against the real triangles of everything solid (collide.js), the ground's
// height field, the pond's surface, the leaf sprays of each tree, the birds, the heron and the wind bell; the nearest thing
// answers. That is "hitscan": no projectile, the hit is known the instant the ray is cast. On top of it:
//   - things respond: the wind bell rings, the deer scarer tips, a bird flies off, a branch shakes its leaves (petals, snow) loose,
//     the pond takes food for the koi;
//   - you can throw a pebble (T, or the Throw switch then click): a small rigid body that flies, bounces off whatever the same
//     triangles say is in its way, splashes into the pond and sends the koi off;
//   - ?debug=rays shows each ray, its hit, the surface normal there and what a ray costs;
//   - ?stress=32 lets that many sources fire rays every frame at moving targets, and reports the cost.
import * as THREE from 'three/webgpu';

const TREE_OF = { maple_a: 0, maple_b: 1 };

export function makePlay(c) {
  const { scene, camera, collider, heightAt, bedAt, water, waterY, koi, audio, falling, season, sprays, params } = c;
  const hit = {}, tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), ray = new THREE.Ray();
  const debug = params.get('debug') === 'rays', stressN = Math.max(0, Math.min(256, parseInt(params.get('stress') || '0', 10) || 0));
  if (debug || stressN) collider.timing = true;

  // ---- leaf sprays, in a grid of half-metre cells, so a ray can ask "do I pass through foliage, and whose?"
  // Each spray is a small sphere, filed under every cell it reaches into; a ray then visits only the cells it crosses.
  const CELL = 0.5, cells = new Map(), sx = [], sy = [], sz = [], sr = [], sn = [], fb = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
  const keyOf = (i, j, k) => ((i + 512) * 1024 + (j + 512)) * 1024 + (k + 512);
  for (const [name, pack] of Object.entries(sprays)) {
    if (!pack) continue;
    for (let i = 0, n = pack.P.length / 3; i < n; i++) {
      const x = pack.P[3 * i], y = pack.P[3 * i + 1], z = pack.P[3 * i + 2], r = Math.min(0.3, Math.max(0.07, pack.misc[6 * i] * 0.5)), id = sx.length;
      sx.push(x); sy.push(y); sz.push(z); sr.push(r); sn.push(name);
      fb[0] = Math.min(fb[0], x - r); fb[1] = Math.min(fb[1], y - r); fb[2] = Math.min(fb[2], z - r); fb[3] = Math.max(fb[3], x + r); fb[4] = Math.max(fb[4], y + r); fb[5] = Math.max(fb[5], z + r);
      for (let a = Math.floor((x - r) / CELL); a <= Math.floor((x + r) / CELL); a++) for (let b = Math.floor((y - r) / CELL); b <= Math.floor((y + r) / CELL); b++) for (let e = Math.floor((z - r) / CELL); e <= Math.floor((z + r) / CELL); e++) {
        const key = keyOf(a, b, e); let list = cells.get(key); if (!list) cells.set(key, list = []); list.push(id); }
    }
  }
  const leafy = {}, fol = { t: 0, name: '' };
  /** The first leaf spray a ray passes through before tMax (only foliage that is on the tree now counts): fills fol { t, name }, returns true. */
  function rayFoliage(o, d, tMax) {
    // clip the ray to the box that holds all the foliage
    let t0 = 0, t1 = tMax;
    for (let a = 0; a < 3; a++) { const oa = a === 0 ? o.x : a === 1 ? o.y : o.z, da = a === 0 ? d.x : a === 1 ? d.y : d.z;
      if (Math.abs(da) < 1e-9) { if (oa < fb[a] || oa > fb[a + 3]) return false; continue; }
      let u = (fb[a] - oa) / da, v = (fb[a + 3] - oa) / da; if (u > v) { const w = u; u = v; v = w; } if (u > t0) t0 = u; if (v < t1) t1 = v; if (t0 > t1) return false; }
    for (const k in leafy) delete leafy[k];
    // walk the cells the ray crosses (Amanatides and Woo)
    const px = o.x + d.x * t0, py = o.y + d.y * t0, pz = o.z + d.z * t0;
    let i = Math.floor(px / CELL), j = Math.floor(py / CELL), k = Math.floor(pz / CELL);
    const si = d.x > 0 ? 1 : -1, sj = d.y > 0 ? 1 : -1, sk = d.z > 0 ? 1 : -1;
    const dxi = Math.abs(d.x) > 1e-9 ? CELL / Math.abs(d.x) : Infinity, dyi = Math.abs(d.y) > 1e-9 ? CELL / Math.abs(d.y) : Infinity, dzi = Math.abs(d.z) > 1e-9 ? CELL / Math.abs(d.z) : Infinity;
    let tx = dxi === Infinity ? Infinity : t0 + ((d.x > 0 ? (i + 1) * CELL - px : px - i * CELL) / Math.abs(d.x)), ty = dyi === Infinity ? Infinity : t0 + ((d.y > 0 ? (j + 1) * CELL - py : py - j * CELL) / Math.abs(d.y)), tz = dzi === Infinity ? Infinity : t0 + ((d.z > 0 ? (k + 1) * CELL - pz : pz - k * CELL) / Math.abs(d.z));
    let best = Infinity, bestId = -1;
    for (let guard = 0; guard < 400; guard++) {
      const list = cells.get(keyOf(i, j, k));
      if (list) for (let q = 0; q < list.length; q++) {
        const id = list[q], nm = sn[id]; let on = leafy[nm]; if (on === undefined) on = leafy[nm] = c.hasLeaves(nm); if (!on) continue;
        const ax_ = sx[id] - o.x, ay = sy[id] - o.y, az = sz[id] - o.z, along = ax_ * d.x + ay * d.y + az * d.z; if (along < 0 || along > tMax) continue;
        const off2 = ax_ * ax_ + ay * ay + az * az - along * along, r2 = sr[id] * sr[id]; if (off2 > r2) continue;
        const th = Math.max(along - Math.sqrt(r2 - off2), 0); if (th < best) { best = th; bestId = id; }
      }
      const tNext = Math.min(tx, ty, tz); if (best <= tNext || tNext > t1) break;                    // the nearest hit lies in a cell already seen
      if (tx <= ty && tx <= tz) { i += si; tx += dxi; } else if (ty <= tz) { j += sj; ty += dyi; } else { k += sk; tz += dzi; }
    }
    if (bestId < 0) return false; fol.t = best; fol.name = sn[bestId]; return true;
  }
  /** Where a ray meets the ground (or the pebbles lying on it): march, then halve the last step until it is exact to a millimetre. */
  function rayGround(o, d, tMax) {
    if (d.y > 0 && o.y > 3.2) return Infinity;                         // above the highest ground and climbing
    let t0 = 0, t = 0.05;
    for (let i = 0; i < 300 && t < tMax; i++) {
      const y = o.y + d.y * t, g = bedAt(o.x + d.x * t, o.z + d.z * t);
      if (y < g) {
        let a = t0, b = t; for (let k = 0; k < 12; k++) { const m = (a + b) / 2; if (o.y + d.y * m < bedAt(o.x + d.x * m, o.z + d.z * m)) b = m; else a = m; }
        return b;
      }
      t0 = t; t += Math.max(0.03, Math.min((y - g) * 0.45, 1.5));        // the higher above the ground, the longer the stride (the ground is nowhere steeper than that allows; pebbles are caught by the short strides near it)
    }
    return Infinity;
  }
  const bellAt = c.bell ? c.bell.getWorldPosition(new THREE.Vector3()) : null;
  const sphereT = (o, d, cx, cy, cz, r) => { const px = cx - o.x, py = cy - o.y, pz = cz - o.z, along = px * d.x + py * d.y + pz * d.z, off2 = px * px + py * py + pz * pz - along * along; return along > 0 && off2 < r * r ? along - Math.sqrt(r * r - off2) : Infinity; };

  /** The nearest thing along a ray: { kind, name, t, x, y, z, nx, ny, nz } (kind: solid | ground | pebble | pond | leaves | bird | heron | bell) or null. */
  function pick(o, d, tMax = 80) {
    let best = null; const take = (kind, name, t, nx = 0, ny = 1, nz = 0, extra = null) => { if (t < (best ? best.t : tMax)) best = { kind, name, t, x: o.x + d.x * t, y: o.y + d.y * t, z: o.z + d.z * t, nx, ny, nz, ...extra }; };
    if (collider.raycast(o.x, o.y, o.z, d.x, d.y, d.z, tMax, hit)) take('solid', hit.name, hit.t, hit.nx, hit.ny, hit.nz);
    const tg = rayGround(o, d, best ? best.t : tMax);
    if (tg < Infinity) {
      const x = o.x + d.x * tg, z = o.z + d.z * tg, e = 0.03, gx = bedAt(x + e, z) - bedAt(x - e, z), gz = bedAt(x, z + e) - bedAt(x, z - e), l = Math.hypot(gx, 2 * e, gz);
      take(bedAt(x, z) > heightAt(x, z) + 0.004 ? 'pebble' : 'ground', bedAt(x, z) > heightAt(x, z) + 0.004 ? 'pebble' : 'ground', tg, -gx / l, 2 * e / l, -gz / l);
    }
    if (d.y < -1e-4 && o.y > waterY) { const tw = (waterY - o.y) / d.y, x = o.x + d.x * tw, z = o.z + d.z * tw; if (water.inPond(x, z) && heightAt(x, z) < waterY - 0.01) take('pond', 'pond', tw); }
    if (rayFoliage(o, d, best ? best.t : tMax)) take('leaves', fol.name, fol.t, -d.x, -d.y, -d.z);
    ray.origin.copy(o); ray.direction.copy(d);
    const b = c.birds?.pick?.(ray); if (b && b.distance != null) take('bird', 'bird', b.distance, -d.x, -d.y, -d.z, { index: b.index });
    const h = c.heron?.pick?.(ray); if (h != null && h !== false) take('heron', 'heron', typeof h === 'number' ? h : h.distance, -d.x, -d.y, -d.z);
    if (bellAt) take('bell', 'wind bell', sphereT(o, d, bellAt.x, bellAt.y - 0.03, bellAt.z, 0.11), -d.x, -d.y, -d.z);
    return best;
  }

  // ---- what a hit sets off
  function shake(x, y, z, name, strength = 1) {
    c.stir(x, y, z, strength);                                         // the foliage there is jolted (a strong, short gust at that spot)
    const tree = name.replace(/^(tree|twig):/, ''), n = Math.round(30 * strength);
    if (season.snow.value > 0.3) falling.burst(x, y, z, n + 12, 'snow', 0, 0.55);
    else if (season.blossom.value > 0.5 && tree === 'cherry') falling.burst(x, y, z, n + 10, 'petal');
    else if (c.hasLeaves(tree) && tree in TREE_OF) falling.burst(x, y, z, Math.round(n * (season.t.value > 1.5 ? 1 : 0.3)), 'leaf', TREE_OF[tree], 0.55);      // autumn leaves let go easily; green ones mostly hold
    c.birds?.scare?.(x, y, z, 1.6);
  }
  function act(h) {
    if (!h) return false;
    if (h.kind === 'bird') { c.birds.scare(h.x, h.y, h.z, 0.6); return true; }
    if (h.kind === 'heron') { c.heron.scare(); return true; }
    if (h.kind === 'bell') { c.ringBell(); return true; }
    if (h.kind === 'solid' && h.name === 'deer scarer') { c.tipScarer(); return true; }
    if (h.kind === 'leaves' || (h.kind === 'solid' && /^(tree|twig):/.test(h.name))) { shake(h.x, h.y, h.z, h.name); return true; }
    if (h.kind === 'pond') { water.poke(h.x, h.z, 0.008, 0.08); koi.feed(h.x, h.z); return true; }
    return false;
  }

  // ---- thrown pebbles: small rigid bodies against the same triangles
  const MAXP = 40, R = 0.028, G = 9.81;
  const pg = new THREE.IcosahedronGeometry(1, 2); pg.scale(1.25, 0.72, 1.0);
  const pm = new THREE.MeshStandardNodeMaterial({ color: 0x6f7378, roughness: 0.55, metalness: 0 });
  const pmesh = new THREE.InstancedMesh(pg, pm, MAXP); pmesh.castShadow = true; pmesh.receiveShadow = true; pmesh.frustumCulled = false; pmesh.count = 0; scene.add(pmesh);
  // a splash: droplets thrown up in a crown where something goes into the water, each one falling back and ringing the surface
  const MAXD = 120, drops = [], dmesh = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshStandardNodeMaterial({ color: 0xdfeaf0, roughness: 0.12, metalness: 0 }), MAXD);
  dmesh.frustumCulled = false; dmesh.count = 0; dmesh.layers.set(1); scene.add(dmesh);                 // (layer 1: drawn, but not in the pond's mirror pass)
  let nextD = 0;
  function splash(x, z, speed) {
    const n = Math.min(46, Math.round(18 + speed * 3.5));
    for (let k = 0; k < n; k++) {
      const d = drops[nextD] || (drops[nextD] = { p: new THREE.Vector3(), v: new THREE.Vector3() }); nextD = (nextD + 1) % MAXD;
      const a = Math.random() * 6.2832, jet = k < 4, out = jet ? Math.random() * 0.15 : 0.35 + Math.random() * 0.9, up = (jet ? 2.6 + Math.random() * 1.2 : 1.1 + Math.random() * 1.5) * Math.min(1.25, 0.55 + speed * 0.09);
      d.p.set(x + Math.cos(a) * 0.02, waterY + 0.005, z + Math.sin(a) * 0.02); d.v.set(Math.cos(a) * out, up, Math.sin(a) * out);
      d.r = 0.007 + Math.random() * 0.010; d.age = 0; d.alive = true;
    }
  }
  const peb = []; let nextP = 0; const m4 = new THREE.Matrix4(), q4 = new THREE.Quaternion(), s3 = new THREE.Vector3(R, R, R), dq = new THREE.Quaternion(), ax = new THREE.Vector3();
  const stats = { thrown: 0, bounces: 0, splashes: 0 };
  function throwPebble(o, d, speed = 9.5) {
    const p = peb[nextP] || (peb[nextP] = { p: new THREE.Vector3(), v: new THREE.Vector3(), q: new THREE.Quaternion(), w: new THREE.Vector3() }); nextP = (nextP + 1) % MAXP;
    camera.getWorldDirection(tmp); tmp2.crossVectors(tmp, camera.up).normalize();
    p.p.copy(o).addScaledVector(tmp2, 0.16).addScaledVector(camera.up, -0.18).addScaledVector(d, 0.35);        // from the hand, not the eye
    p.v.copy(d).multiplyScalar(speed).addScaledVector(camera.up, 1.6);
    p.w.set(Math.random() * 20 - 10, Math.random() * 20 - 10, Math.random() * 20 - 10); p.q.identity();
    p.alive = true; p.asleep = false; p.wet = false; p.age = 0; p.hits = 0; stats.thrown++;
    return p;
  }
  const panOf = (x, z) => { camera.getWorldDirection(tmp); tmp2.crossVectors(tmp, camera.up).normalize(); const dx = x - camera.position.x, dz = z - camera.position.z, dist = Math.hypot(dx, dz); return [1 / (1 + dist * dist / 40), Math.max(-1, Math.min(1, (dx * tmp2.x + dz * tmp2.z) / (dist + 0.5)))]; };
  function bounce(p, nx, ny, nz, rest, fric) {
    const vn = p.v.x * nx + p.v.y * ny + p.v.z * nz; if (vn >= 0) return 0;
    p.v.x -= (1 + rest) * vn * nx; p.v.y -= (1 + rest) * vn * ny; p.v.z -= (1 + rest) * vn * nz;
    const vn2 = p.v.x * nx + p.v.y * ny + p.v.z * nz; p.v.x = (p.v.x - vn2 * nx) * (1 - fric) + vn2 * nx; p.v.y = (p.v.y - vn2 * ny) * (1 - fric) + vn2 * ny; p.v.z = (p.v.z - vn2 * nz) * (1 - fric) + vn2 * nz;
    p.w.multiplyScalar(0.6).add(tmp.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).multiplyScalar(-vn * 6)); p.hits++; stats.bounces++;
    return -vn;
  }
  function stepPebble(p, dt) {
    p.age += dt;
    const inWater = water.inPond(p.p.x, p.p.z) && p.p.y < waterY && heightAt(p.p.x, p.p.z) < waterY - 0.01;
    if (inWater && !p.wet) {                                           // through the surface: a splash, rings, and the fish are off
      p.wet = true; stats.splashes++; const sp = p.v.length();
      water.poke(p.p.x, p.p.z, Math.min(0.03, 0.006 + sp * 0.0022), 0.11); splash(p.p.x, p.p.z, sp); const [g, pan] = panOf(p.p.x, p.p.z); audio.plop(g, pan);
      koi.startle(p.p.x, p.p.z, 2.6); c.birds?.scare?.(p.p.x, waterY, p.p.z, 3.2); c.heronNear?.(p.p.x, p.p.z, 4.5);
      p.v.multiplyScalar(0.35);
    }
    p.v.y -= (inWater ? G * 0.55 : G) * dt; if (inWater) p.v.multiplyScalar(Math.exp(-dt * 3.2));
    const sp = p.v.length(), L = sp * dt;
    if (sp > 1e-4 && collider.raycast(p.p.x, p.p.y, p.p.z, p.v.x / sp, p.v.y / sp, p.v.z / sp, L + R, hit, 1)) {
      p.p.set(hit.x + hit.nx * R, hit.y + hit.ny * R, hit.z + hit.nz * R);
      const hard = bounce(p, hit.nx, hit.ny, hit.nz, hit.name.startsWith('tree') || hit.name === 'shrub' ? 0.25 : 0.42, 0.25);
      if (hard > 1.2) { const [g, pan] = panOf(hit.x, hit.z); audio.click(Math.min(1, hard / 6) * g, pan); if (hit.name.startsWith('tree')) shake(hit.x, hit.y, hit.z, hit.name, 0.5); else c.birds?.scare?.(hit.x, hit.y, hit.z, 2.2); }
    } else p.p.addScaledVector(p.v, dt);
    const gy = bedAt(p.p.x, p.p.z);
    if (p.p.y - R < gy) {                                              // the ground, or the pebbles lying on it
      const e = 0.03, gx = bedAt(p.p.x + e, p.p.z) - bedAt(p.p.x - e, p.p.z), gz = bedAt(p.p.x, p.p.z + e) - bedAt(p.p.x, p.p.z - e), l = Math.hypot(gx, 2 * e, gz);
      p.p.y = gy + R; const onStones = gy > heightAt(p.p.x, p.p.z) + 0.004;
      const hard = bounce(p, -gx / l, 2 * e / l, -gz / l, onStones ? 0.38 : 0.22, onStones ? 0.3 : 0.55);
      if (hard > 1.5 && !inWater) { const [g, pan] = panOf(p.p.x, p.p.z); if (onStones) audio.click(Math.min(1, hard / 6) * g, pan); c.birds?.scare?.(p.p.x, p.p.y, p.p.z, 2.2); }
      if (p.v.length() < 0.35) { p.asleep = true; p.v.set(0, 0, 0); }
    }
    if (p.p.y < -3 || p.age > 30) { p.asleep = true; if (p.p.y < -3) p.alive = false; }
    const ang = p.w.length() * dt; if (ang > 1e-5) { ax.copy(p.w).normalize(); dq.setFromAxisAngle(ax, ang); p.q.premultiply(dq); }
    if (inWater) p.w.multiplyScalar(Math.exp(-dt * 4));
  }

  // ---- debug: the last ray, its hit and normal, a readout; and the stress test
  let hud = null, line = null, lineP = null, lastPick = null, rayUs = 0, lastRays = 0, lastMs = 0, pointer = null;
  if (debug || stressN) {
    hud = document.createElement('div'); hud.id = 'jg-rays';
    hud.style.cssText = 'position:fixed;left:14px;top:14px;z-index:20;font:12px/1.5 ui-monospace,Menlo,monospace;color:#e9f1ea;background:rgba(8,14,10,.72);padding:10px 12px;border-radius:8px;white-space:pre;pointer-events:none;max-width:60vw';
    document.body.appendChild(hud);
    const N = 2 + 2 * Math.max(stressN, 1); lineP = new Float32Array(N * 6);
    const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.BufferAttribute(lineP, 3));
    line = new THREE.LineSegments(lg, new THREE.LineBasicNodeMaterial({ color: 0xffd35a, transparent: true, opacity: 0.9, depthTest: false })); line.frustumCulled = false; line.renderOrder = 50; line.layers.set(1); scene.add(line);
  }
  const seg = (i, ax_, ay, az, bx, by, bz) => { lineP.set([ax_, ay, az, bx, by, bz], 6 * i); };
  // stress: sources stand in a ring round the garden and fire at the koi, the birds and the visitor
  const sources = Array.from({ length: stressN }, (_, i) => ({ a: i / Math.max(stressN, 1) * 6.2832, r: 6 + (i % 5) * 1.3 }));
  const RAYS_EACH = Math.max(1, Math.min(64, parseInt(params.get('rays') || '16', 10) || 16));
  const counts = {}, so = new THREE.Vector3(), sd = new THREE.Vector3();
  function stress(t) {
    const t0 = performance.now(); let n = 0; for (const k in counts) counts[k] = 0;
    const o = so, d = sd, fish = koi.fish;
    sources.forEach((s, i) => {
      const a = s.a + t * 0.05; o.set(Math.cos(a) * s.r, 0, Math.sin(a) * s.r); o.y = Math.max(heightAt(o.x, o.z), waterY) + 1.5;
      for (let k = 0; k < RAYS_EACH; k++) {
        const f = fish[(i * 7 + k) % fish.length], toFish = k % 3 !== 0;
        if (toFish) d.set(f.x - o.x + (Math.random() - 0.5) * 0.3, f.y - o.y, f.z - o.z + (Math.random() - 0.5) * 0.3); else d.set(camera.position.x - o.x + (Math.random() - 0.5), camera.position.y - 0.4 - o.y, camera.position.z - o.z + (Math.random() - 0.5));
        const len = d.length(); d.multiplyScalar(1 / len);
        const h = pick(o, d, len + 2); n++; const kind = h ? (h.kind === 'solid' ? h.name.replace(/:.*/, '') : h.kind) : 'nothing'; counts[kind] = (counts[kind] || 0) + 1;
        if (k === 0) { const e = h ? h.t : len; seg(2 + 2 * i, o.x, o.y, o.z, o.x + d.x * e, o.y + d.y * e, o.z + d.z * e); if (h) seg(3 + 2 * i, h.x, h.y, h.z, h.x + h.nx * 0.25, h.y + h.ny * 0.25, h.z + h.nz * 0.25); }
      }
    });
    lastRays = n; lastMs = performance.now() - t0;
  }
  let hudT = 0, fpsS = 0, msS = 0;
  function drawHud(dt, t) {
    hudT += dt; msS += (lastMs - msS) * Math.min(1, dt * 3); if (hudT < 0.2) return; hudT = 0;
    const s = collider.stats, per = s.rays ? s.rayMs / s.rays * 1000 : 0, L = [];
    L.push(`collider   ${s.triangles.toLocaleString()} triangles, ${s.nodes.toLocaleString()} nodes, depth ${s.depth}, built in ${s.buildMs.toFixed(0)} ms`);
    L.push(`one ray    ${per.toFixed(2)} µs against the triangles (average over ${s.rays.toLocaleString()} rays)`);
    if (lastPick) L.push(`hit        ${lastPick.name} (${lastPick.kind}) at ${lastPick.t.toFixed(2)} m   point ${lastPick.x.toFixed(2)}, ${lastPick.y.toFixed(2)}, ${lastPick.z.toFixed(2)}   normal ${lastPick.nx.toFixed(2)}, ${lastPick.ny.toFixed(2)}, ${lastPick.nz.toFixed(2)}`); else if (debug) L.push('hit        nothing under the pointer');
    if (stressN) { L.push(`stress     ${stressN} sources × ${RAYS_EACH} rays = ${lastRays} full queries a frame (${Math.round(lastRays * (c.state.fps || 60)).toLocaleString()} a second)`);
      L.push(`           ${msS.toFixed(2)} ms a frame, ${(msS / Math.max(lastRays, 1) * 1000).toFixed(1)} µs a query (triangles + ground + pond + foliage + creatures); page at ${(c.state.fps || 0).toFixed(0)} fps`);
      L.push('           hits: ' + Object.entries(counts).filter(([, v]) => v).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ')); }
    L.push(`pebbles    ${stats.thrown} thrown, ${stats.bounces} bounces, ${stats.splashes} splashes`);
    hud.textContent = L.join('\n');
  }

  function update(dt, t) {
    let live = 0;
    for (let i = 0; i < peb.length; i++) {
      const p = peb[i]; if (!p || !p.alive) { pmesh.setMatrixAt(i, m4.makeScale(0, 0, 0)); continue; }
      if (!p.asleep) { const n = Math.max(1, Math.min(4, Math.ceil(dt / 0.008))); for (let k = 0; k < n && !p.asleep; k++) stepPebble(p, dt / n); live++; }
      pmesh.setMatrixAt(i, m4.compose(p.p, p.q, s3));
    }
    pmesh.count = peb.length; if (peb.length) pmesh.instanceMatrix.needsUpdate = true;
    let wet = 0;
    for (let i = 0; i < drops.length; i++) {
      const d = drops[i]; if (!d.alive) { dmesh.setMatrixAt(i, m4.makeScale(0, 0, 0)); continue; }
      d.age += dt; d.v.y -= G * dt; d.p.addScaledVector(d.v, dt); wet++;
      if (d.p.y < waterY && d.v.y < 0) { d.alive = false; if (i % 3 === 0 && water.inPond(d.p.x, d.p.z)) water.poke(d.p.x, d.p.z, 0.0016, 0.03); dmesh.setMatrixAt(i, m4.makeScale(0, 0, 0)); continue; }
      const r = d.r * Math.min(1, d.age * 30); dmesh.setMatrixAt(i, m4.makeScale(r, r * (1 + Math.min(1.5, Math.abs(d.v.y) * 0.25)), r).setPosition(d.p));      // a drop stretches along its fall
    }
    if (drops.length) { dmesh.count = drops.length; dmesh.instanceMatrix.needsUpdate = true; }
    if (hud) {
      if (stressN) stress(t);
      if (debug && pointer) { lastPick = pick(pointer.o, pointer.d); const h = lastPick, o = pointer.o, d = pointer.d;
        if (h) { seg(0, o.x + d.x * 0.6, o.y + d.y * 0.6 - 0.12, o.z + d.z * 0.6, h.x, h.y, h.z); seg(1, h.x, h.y, h.z, h.x + h.nx * 0.3, h.y + h.ny * 0.3, h.z + h.nz * 0.3); } else { seg(0, 0, 0, 0, 0, 0, 0); seg(1, 0, 0, 0, 0, 0, 0); } }
      line.geometry.attributes.position.needsUpdate = true; drawHud(dt, t);
    }
    return live;
  }
  return { pick, act, throwPebble, update, stats, shake,
    /** The pointer's ray, for the debug overlay's live probe. */
    probe(o, d) { if (debug) (pointer || (pointer = { o: new THREE.Vector3(), d: new THREE.Vector3() })).o.copy(o), pointer.d.copy(d); },
    get pebbles() { return peb; } };
}
