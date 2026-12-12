// Japanese garden — koi. A handful of fish cruise the pond. Each one steers by summing gentle pulls (its own course, a slow
// wander, the shallows turning it back toward deep water, room from the stones and from its neighbours, food) and turns
// toward the result at a limited, smoothed rate, so paths are long curves and never snap. Fish are solid to each other:
// they give way, and a last check keeps any two bodies from overlapping. Each keeps its belly clear of the bed, so none
// can end up under the pebbles. The body is bent by a travelling wave in the vertex shader whose strength follows the
// fish's speed; fins flutter; fish near the surface leave small wakes.
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, attribute, positionGeometry, normalGeometry, positionWorld, normalWorld, transformNormalToView, mix, smoothstep, sin, cos, uv, varying, mx_noise_float, mx_fractal_noise_float, abs, fract, floor } from 'three/tsl';

const MAXFOOD = 24;
// The body seen from above, as three discs along its length (offset along the body, radius; both times the fish's size).
const DISCS = [[0.165, 0.060], [0.015, 0.066], [-0.135, 0.046]];
const GAP = 0.012;                                                    // water always left between two fish

/** geometry: Blender's koi (0.55 m, head toward +z, optional _fin attribute) or null for a simple stand-in.
 *  heightAt(x, z): the bed as a fish meets it (ground or pebble tops); groundAt(x, z): the ground alone, which gives the lie of the pond;
 *  obstacles: [{x, z, r}] stones standing in the water. */
export function makeKoi(scene, geometry, { heightAt, groundAt = heightAt, water, waterY, caustics, obstacles = [], count = 9 }) {
  let g = geometry;
  if (!g) {                                                          // stand-in: a tapered spindle
    g = new THREE.CapsuleGeometry(0.06, 0.36, 4, 10); g.rotateX(Math.PI / 2); g.scale(0.75, 1, 1);
    const p = g.attributes.position; for (let i = 0; i < p.count; i++) { const z = p.getZ(i), k = 1 - 0.75 * Math.max(0, -z / 0.24) ** 1.5; p.setX(i, p.getX(i) * k); p.setY(i, p.getY(i) * k); }
    const u = new Float32Array(p.count * 2); for (let i = 0; i < p.count; i++) { u[2 * i] = 0.5 - p.getZ(i) / 0.48; u[2 * i + 1] = Math.atan2(p.getX(i), -p.getY(i)) / 6.2832 + 0.5; }
    g.setAttribute('uv', new THREE.BufferAttribute(u, 2)); g.computeVertexNormals();
  }
  g = g.clone();
  const finName = g.attributes._fin ? '_fin' : (g.attributes._FIN ? '_FIN' : null);
  const data = new Float32Array(count * 4);                           // swim phase, turn rate, stroke strength, seed + 10 * kind
  const attr = new THREE.InstancedBufferAttribute(data, 4); attr.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aKoi', attr);
  // Where each fish is. (three.js applies an InstancedMesh's own matrix before a custom position, which would bend the fish in
  // world space; so the matrices stay identity and the body is bent first, then turned and placed here.)
  const xf = new Float32Array(count * 4), pose = new Float32Array(count * 4);              // x, y, z, heading | size, pitch, roll, -
  const xfA = new THREE.InstancedBufferAttribute(xf, 4), poseA = new THREE.InstancedBufferAttribute(pose, 4);
  xfA.setUsage(THREE.DynamicDrawUsage); poseA.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aXf', xfA); g.setAttribute('aPose', poseA);
  const X = attribute('aXf', 'vec4'), Pz = attribute('aPose', 'vec4');
  const turn = v => {                                                 // roll, then pitch (nose up), then heading
    const cr = cos(Pz.z), sr = sin(Pz.z), a = vec3(v.x.mul(cr).sub(v.y.mul(sr)), v.x.mul(sr).add(v.y.mul(cr)), v.z);
    const cp = cos(Pz.y), sp = sin(Pz.y), b = vec3(a.x, a.y.mul(cp).add(a.z.mul(sp)), a.z.mul(cp).sub(a.y.mul(sp)));
    const ch = cos(X.w), sh = sin(X.w); return vec3(b.x.mul(ch).add(b.z.mul(sh)), b.y, b.z.mul(ch).sub(b.x.mul(sh)));
  };
  // Fins are single sheets, so both sides are drawn. Under water nothing glints: the skin is soft, lit from above, and the
  // light the ripples focus plays over the fish's back exactly as it does over the bed.
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.62, metalness: 0.0, side: THREE.DoubleSide });
  const a = attribute('aKoi', 'vec4');
  const fin = finName ? attribute(finName, 'float') : float(0);
  mat.positionNode = Fn(() => {
    const p = positionGeometry, z = p.z;                              // head at +0.27, tail at -0.27
    const back = smoothstep(0.20, -0.28, z);                          // 0 at the head, 1 at the tail
    const env = back.mul(back).mul(0.88).add(0.05);
    const wave = sin(a.x.sub(z.mul(9.0))).mul(env).mul(a.z).mul(0.075);
    const head = sin(a.x.sub(0.6)).mul(smoothstep(0.05, 0.27, z)).mul(a.z).mul(-0.008);      // the head answers the tail a little
    const curl = a.y.mul(back.mul(back)).mul(0.07).sub(a.y.mul(smoothstep(0.0, 0.27, z)).mul(0.015));   // the whole body bends into a turn
    const flutter = sin(a.x.mul(1.7).add(p.y.mul(40.0))).mul(fin).mul(0.006).mul(a.z.add(0.5));          // fins ripple
    // the paired fins scull: they sweep back and forth a little, out of step with the tail
    const paired = fin.mul(smoothstep(0.03, 0.06, abs(p.x)));
    const scull = sin(a.x.mul(0.5).add(p.x.sign().mul(0.8))).mul(paired).mul(abs(p.x).sub(0.03)).mul(0.35);
    return turn(vec3(p.x.add(wave).add(head).add(curl).add(flutter), p.y.add(flutter.mul(0.6)).add(scull.mul(0.5)), p.z.sub(scull)).mul(Pz.x)).add(X.xyz);
  })();
  mat.normalNode = transformNormalToView(turn(normalGeometry));
  const seedV = varying(fract(a.w)), kindV = varying(floor(a.w.div(10.0))), finV = varying(fin);
  mat.colorNode = Fn(() => {
    const u = uv(), q = vec2(u.x.mul(3.2), u.y.mul(2.4));
    const n1 = mx_fractal_noise_float(vec3(q.add(seedV.mul(17.0)), seedV.mul(3.0)), 2, 2.0, 0.5), n2 = mx_noise_float(vec3(q.mul(1.7).add(seedV.mul(41.0)), 7.0));
    const back = smoothstep(0.12, 0.42, float(0.5).sub(abs(u.y.sub(0.5))));           // 1 along the back, 0 at the belly
    const white = vec3(0.86, 0.84, 0.78), red = vec3(0.80, 0.16, 0.03), black = vec3(0.03, 0.03, 0.035), gold = vec3(0.86, 0.52, 0.08);
    const patched = mix(white, red, smoothstep(0.02, 0.10, n1.add(back.mul(0.25)).sub(0.12)));
    const sanke = mix(patched, black, smoothstep(0.30, 0.36, n2).mul(back));
    const c = mix(mix(patched, sanke, smoothstep(0.5, 0.6, kindV)), mix(gold, gold.mul(1.25), back), smoothstep(1.5, 1.6, kindV)).toVar();
    c.mulAssign(mix(0.8, 1.0, back));
    // scales: rows of small overlapping arcs along the body, each a touch darker at its edge
    const su = u.x.mul(46.0), sv = u.y.mul(30.0).add(floor(su).mul(0.5));
    const cell = vec2(fract(su), fract(sv)).sub(vec2(0.35, 0.5));
    const scale = smoothstep(0.30, 0.52, cell.length()).mul(smoothstep(0.08, 0.2, u.x)).mul(float(1).sub(smoothstep(0.72, 0.82, u.x))).mul(float(1).sub(finV));
    c.mulAssign(float(1).sub(scale.mul(0.16)));
    c.assign(mix(c, c.mul(1.25).add(0.05), finV.mul(0.35)));                        // fins are thinner and paler
    if (caustics) c.mulAssign(mix(float(1), caustics(positionWorld), smoothstep(-0.1, 0.6, normalWorld.y)));
    return c;
  })();
  const mesh = new THREE.InstancedMesh(g, mat, count);
  { const I = new THREE.Matrix4(); for (let i = 0; i < count; i++) mesh.setMatrixAt(i, I); }
  mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);

  // food pellets: small floating crumbs the fish come up for
  const foodMat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8 }); foodMat.colorNode = vec3(0.42, 0.26, 0.12);
  const foodMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.011, 6, 4), foodMat, MAXFOOD); foodMesh.frustumCulled = false; scene.add(foodMesh);
  const food = [], zero = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < MAXFOOD; i++) foodMesh.setMatrixAt(i, zero);

  // ---------------------------------------------------------------- the water each fish needs
  const depthAt = (x, z) => waterY - heightAt(x, z);
  // (heightAt is the bed as a fish meets it: the page passes the ground or the top of the pebbles lying on it, whichever is higher)
  const needOf = size => 0.08 + 0.19 * size;                          // back under the surface, belly and fins clear of the bed
  const bellyOf = size => 0.028 + 0.078 * size;                       // body centre above the bed: a finger of water, then half the fish
  /** How far (x, z) is inside the nearest stone standing in the water (negative = clear by that much), and the way out. */
  const stone = { d: 0, nx: 0, nz: 0 };
  function stoneAt(x, z) {
    stone.d = -9; stone.nx = 0; stone.nz = 0;
    for (const o of obstacles) { const dx = x - o.x, dz = z - o.z, l = Math.hypot(dx, dz), d = o.r - l; if (d > stone.d) { stone.d = d; stone.nx = dx / (l + 1e-6); stone.nz = dz / (l + 1e-6); } }
    return stone;
  }

  let seed = 99; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const fish = [];
  for (let i = 0; i < count; i++) {
    const size = 0.8 + rnd() * 0.65; let x = 0, z = 0, tries = 0, ok = false;
    do { x = water.bounds.x0 + rnd() * (water.bounds.x1 - water.bounds.x0); z = water.bounds.z0 + rnd() * (water.bounds.z1 - water.bounds.z0);
      ok = depthAt(x, z) > needOf(size) + 0.2 && stoneAt(x, z).d < -0.5 && fish.every(o => Math.hypot(o.x - x, o.z - z) > 0.9);
    } while (!ok && ++tries < 600);
    fish.push({ x, z, y: waterY - 0.3, th: rnd() * 6.283, v: 0.12, w: 0, size, phase: rnd() * 6.283, s1: rnd() * 100, s2: rnd() * 100, depth: 0.2 + rnd() * 0.16, lift: 0, liftT: 0,
      nextRise: 10 + rnd() * 40, stroke: 0.4, wake: 0, cruise: 0.11 + rnd() * 0.07, target: null, slow: 1, depthNow: 0.3 });
    data[4 * i + 3] = rnd() * 0.98 + 10 * (i % 5 === 4 ? 2 : (i % 2));
  }
  let lure = null;                                                    // where the water was last touched: a mild curiosity
  const scares = []; let clockNow = 0;                                // splashes that frighten: { x, z, r, t }
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
  const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

  function step(f, dt, t) {
    const fx = Math.sin(f.th), fz = Math.cos(f.th);                   // heading (th = 0 faces +z)
    let dx = fx, dz = fz;                                             // 1. keep going
    // 2. a slow wander to left and right
    const wn = Math.sin(t * 0.17 + f.s1) * 0.6 + Math.sin(t * 0.071 + f.s2) * 0.4;
    dx += -fz * wn * 0.55; dz += fx * wn * 0.55;
    // 3. the shallows: where the water ahead is not deep enough for this fish, turn toward deeper water (up the slope of the depth)
    const need = needOf(f.size), look = 0.6 * f.size, ax = f.x + fx * look, az = f.z + fz * look, h = 0.25, sw = 0.13 * f.size;
    // (the least water anywhere under its path: ahead on both flanks, and under itself; the way to deeper water is read from the ground, which is smooth)
    const dHere = Math.min(depthAt(ax, az), depthAt(ax + fz * sw, az - fx * sw), depthAt(ax - fz * sw, az + fx * sw), depthAt(f.x + fx * look * 0.5, f.z + fz * look * 0.5), depthAt(f.x, f.z));
    const gx = (groundAt(ax - h, az) - groundAt(ax + h, az)) / (2 * h), gz = (groundAt(ax, az - h) - groundAt(ax, az + h)) / (2 * h);
    const push = sstep(need + 0.24, need + 0.02, dHere), gl = Math.hypot(gx, gz) + 1e-4;
    dx += gx / gl * push * push * 3.4; dz += gz / gl * push * push * 3.4;
    // 4. stones standing in the water: steer round them
    const so = stoneAt(ax, az); if (so.d > -0.45) { const k = sstep(-0.45, -0.05, so.d); dx += so.nx * k * 3.0; dz += so.nz * k * 3.0; }
    // 5. the other fish: keep some water between bodies, step to the right of one coming head-on, and ease off behind one that is in the way
    let slow = 1;
    const hx = f.x + fx * 0.2 * f.size, hz = f.z + fz * 0.2 * f.size;                // this fish's head
    for (const o of fish) if (o !== f) {
      const cx = o.x - f.x, cz = o.z - f.z; if (cx * cx + cz * cz > 2.2) continue;
      const ox = Math.sin(o.th), oz = Math.cos(o.th);
      for (const [off, r] of DISCS) {
        const px = o.x + ox * off * o.size - hx, pz = o.z + oz * off * o.size - hz, d = Math.hypot(px, pz) + 1e-5, gap = d - r * o.size - 0.062 * f.size;
        if (gap > 0.42) continue;
        const wgt = (1 - Math.max(gap, 0) / 0.42) ** 2, ahead = (px * fx + pz * fz) / d;
        dx -= px / d * wgt * 1.5; dz -= pz / d * wgt * 1.5;
        if (ahead > 0.35) { dx += fz * wgt * ahead * 1.1; dz -= fx * wgt * ahead * 1.1; slow = Math.min(slow, 0.12 + 0.88 * sstep(0.03, 0.34, gap)); }
      }
    }
    // 6. food, or failing that, curiosity about a touch on the water
    let vT = f.cruise * (0.8 + 0.3 * Math.sin(t * 0.23 + f.s2)) * Math.sqrt(f.size), eager = 0;
    const mx = f.x + fx * 0.26 * f.size, mz = f.z + fz * 0.26 * f.size;              // its mouth
    if (!f.target || !f.target.alive) { f.target = null; let best = 4.5; for (const c of food) if (c.alive && c.depth > need) { const d = Math.hypot(c.x - mx, c.z - mz) + c.takers * 0.6; if (d < best) { best = d; f.target = c; } } if (f.target) f.target.takers++; }
    const goal = f.target || (lure && t - lure.t < 12 && lure.depth > need ? lure : null);
    if (goal) {
      const tx = goal.x - mx, tz = goal.z - mz, d = Math.hypot(tx, tz) + 1e-4, isFood = goal === f.target;
      if (d < 6 && (isFood || d > 0.5)) { const k = (isFood ? 2.4 : 0.9) * sstep(6, 3.5, d); dx += tx / d * k; dz += tz / d * k; eager = isFood ? 1 : 0.35;
        vT = Math.max(vT, (isFood ? 0.42 : 0.24) * sstep(0.02, 1.1, d) + 0.04); }
      if (isFood) { f.liftT = sstep(1.0, 0.25, d);                     // rise to it, and take it
        if (d < 0.05 + 0.02 * f.size) { goal.alive = false; f.target = null; water.poke(goal.x, goal.z, 0.006, 0.055); f.stroke = Math.min(1.3, f.stroke + 0.5); } }
    } else f.liftT = 0;
    // 7. fright: a splash nearby sends it off, fast at first, and puts food out of mind for a moment
    for (const s of scares) {
      const age = t - s.t, sx = f.x - s.x, sz = f.z - s.z, d = Math.hypot(sx, sz) + 1e-4; if (age > 3 || age < 0 || d > s.r) continue;
      const k = (1 - age / 3) * sstep(s.r, s.r * 0.3, d); dx += sx / d * k * 5; dz += sz / d * k * 5; vT = Math.max(vT, 0.62 * k + 0.08); f.liftT = 0; f.stroke = Math.min(1.3, f.stroke + k * dt * 6);
    }
    // turn toward the sum, at a limited rate that itself changes smoothly
    const err = wrap(Math.atan2(dx, dz) - f.th);
    const wT = Math.max(-1.25, Math.min(1.25, err * 1.5));
    f.w += (wT - f.w) * (1 - Math.exp(-dt * 2.6));
    f.th += f.w * dt;
    f.slow += (slow - f.slow) * (1 - Math.exp(-dt * (slow < f.slow ? 5 : 1.5)));    // brake promptly, pick up again gently
    vT *= (1 - 0.25 * Math.min(1, Math.abs(f.w))) * f.slow;            // ease off in a tight turn, and behind another fish
    const acc = (vT - f.v) * (1 - Math.exp(-dt * 1.6)); f.v += acc;
    f.x += Math.sin(f.th) * f.v * dt; f.z += Math.cos(f.th) * f.v * dt;
    // the tail works harder when speeding up or turning; otherwise the fish glides on small strokes
    const want = 0.28 + f.v * 2.2 + Math.abs(f.w) * 0.35 + Math.max(0, acc / dt) * 1.2 + eager * 0.15;
    f.stroke += (Math.min(1.25, want) - f.stroke) * (1 - Math.exp(-dt * 2.0));
    f.phase += dt * (2.4 + f.v * 16 / f.size);
    // now and then a koi drifts up and mouths the surface
    f.nextRise -= dt; if (f.nextRise < 0) { f.nextRise = 18 + rnd() * 45; f.riseFor = 3.2; }
    if (f.riseFor > 0) { f.riseFor -= dt; f.liftT = Math.max(f.liftT, Math.sin(Math.min(1, (3.2 - f.riseFor) / 3.2) * Math.PI)); if (f.riseFor <= 1.6 && !f.kissed) { f.kissed = true; water.poke(f.x + Math.sin(f.th) * 0.24 * f.size, f.z + Math.cos(f.th) * 0.24 * f.size, 0.0035, 0.05); } } else f.kissed = false;
    f.lift += (f.liftT - f.lift) * (1 - Math.exp(-dt * 1.4));
    // a fish close under the surface leaves a faint wake
    f.depthNow = f.depth * (1 - 0.8 * f.lift);
    f.wake += f.v * dt; if (f.wake > 0.16 && f.depthNow < 0.12 && f.v > 0.1) { f.wake = 0; water.poke(f.x, f.z, 0.0009 + f.v * 0.002, 0.05); }
  }

  /** Bodies are solid: wherever two fish (or a fish and a stone) would overlap, move them apart. Steering has already
   *  made room in almost every case, so these corrections are a few millimetres at most. */
  function separate() {
    for (let it = 0; it < 2; it++) {
      for (let i = 0; i < count; i++) {
        const A = fish[i], ax = Math.sin(A.th), az = Math.cos(A.th);
        for (let j = i + 1; j < count; j++) {
          const B = fish[j]; if ((A.x - B.x) ** 2 + (A.z - B.z) ** 2 > 1.4) continue;
          const bx = Math.sin(B.th), bz = Math.cos(B.th);
          for (const [oa, ra] of DISCS) for (const [ob, rb] of DISCS) {
            const px = A.x + ax * oa * A.size - (B.x + bx * ob * B.size), pz = A.z + az * oa * A.size - (B.z + bz * ob * B.size), d = Math.hypot(px, pz) + 1e-6;
            const over = ra * A.size + rb * B.size + GAP - d; if (over <= 0) continue;
            const k = over * 0.5 / d, wa = B.size / (A.size + B.size) * 2, wb = 2 - wa;         // the smaller fish gives more
            A.x += px * k * wa; A.z += pz * k * wa; B.x -= px * k * wb; B.z -= pz * k * wb;
          }
        }
        for (const [oa, ra] of DISCS) { const so = stoneAt(A.x + ax * oa * A.size, A.z + az * oa * A.size), over = so.d + ra * A.size + GAP; if (over > 0) { A.x += so.nx * over; A.z += so.nz * over; } }
      }
    }
  }

  function update(dt, t) {
    clockNow = t;
    if (dt <= 0) return;
    const n = dt > 1 / 45 ? 2 : 1, h = dt / n;
    for (const c of food) { c.takers = 0; if (c.alive) { c.age += dt; if (c.age > 70) c.alive = false; c.x += Math.sin(t * 0.3 + c.ph) * 0.004 * dt; } }
    for (let k = 0; k < n; k++) { for (const f of fish) step(f, h, t); separate(); }
    fish.forEach((f, i) => {
      // height: its own cruising depth, but never with its belly in the bed (head, middle and tail are all checked)
      const fx = Math.sin(f.th), fz = Math.cos(f.th);
      // (the bed from its tail to a body length ahead of its nose, both flanks: it rises in good time for what is coming, never in a jump)
      let bed = -9; for (let k = -4; k <= 10; k++) for (const sx of [-0.05, 0.05]) bed = Math.max(bed, heightAt(f.x + (fx * k * 0.07 + fz * sx) * f.size, f.z + (fz * k * 0.07 - fx * sx) * f.size));
      const want = waterY - f.depthNow - 0.04 * f.size + Math.sin(t * 0.5 + f.s1) * 0.012, ceiling = Math.max(want, waterY - 0.02 - 0.062 * f.size);
      const target = Math.min(Math.max(want, bed + bellyOf(f.size)), ceiling);          // above the bed, but its back stays under the surface
      f.y = f.placed ? f.y + Math.max(-0.16 * dt, Math.min(0.30 * dt, target - f.y)) : target; f.placed = true;
      xf.set([f.x, f.y, f.z, f.th], 4 * i);
      pose.set([f.size, f.lift * 0.22, f.w * 0.10, 0], 4 * i);
      data[4 * i] = f.phase; data[4 * i + 1] = f.w; data[4 * i + 2] = f.stroke;
    });
    for (let i = 0; i < MAXFOOD; i++) { const c = food[i]; if (c && c.alive) { p.set(c.x, waterY + 0.004, c.z); s.setScalar(1); q.identity(); foodMesh.setMatrixAt(i, m4.compose(p, q, s)); } else foodMesh.setMatrixAt(i, zero); }
    xfA.needsUpdate = true; poseA.needsUpdate = true; attr.needsUpdate = true; foodMesh.instanceMatrix.needsUpdate = true;
  }
  /** Scatter a pinch of food at (x, z). Thrown into the shallows it lands a little further out, where the fish can reach it. */
  function feed(x, z) {
    for (let k = 0; k < 10 && depthAt(x, z) < 0.42; k++) {
      const gx = depthAt(x + 0.2, z) - depthAt(x - 0.2, z), gz = depthAt(x, z + 0.2) - depthAt(x, z - 0.2), gl = Math.hypot(gx, gz); if (gl < 1e-5) break;
      x += gx / gl * 0.12; z += gz / gl * 0.12;
    }
    for (let k = 0; k < 5; k++) {
      let i = food.findIndex(c => !c.alive); if (i < 0) i = food.length < MAXFOOD ? food.length : (rnd() * MAXFOOD) | 0;
      const a = rnd() * 6.283, r = Math.sqrt(rnd()) * 0.22, fx = x + Math.cos(a) * r, fz = z + Math.sin(a) * r;
      if (!water.inPond(fx, fz) || stoneAt(fx, fz).d > -0.05) continue;
      food[i] = { x: fx, z: fz, alive: true, age: 0, takers: 0, ph: rnd() * 6, depth: depthAt(fx, fz) }; water.poke(fx, fz, 0.0015, 0.035);
    }
  }
  /** For tests: the worst overlap between two fish (metres, <= 0 when none touch), the least water under a belly, the least over a back. */
  function check() {
    let overlap = -9, under = 9, over = 9;
    for (let i = 0; i < count; i++) { const A = fish[i], ax = Math.sin(A.th), az = Math.cos(A.th);
      for (const [oa] of DISCS) under = Math.min(under, A.y - 0.062 * A.size - heightAt(A.x + ax * oa * A.size, A.z + az * oa * A.size));
      over = Math.min(over, waterY - (A.y + 0.062 * A.size));
      for (let j = i + 1; j < count; j++) { const B = fish[j], bx = Math.sin(B.th), bz = Math.cos(B.th);
        for (const [oa, ra] of DISCS) for (const [ob, rb] of DISCS) overlap = Math.max(overlap, ra * A.size + rb * B.size - Math.hypot(A.x + ax * oa * A.size - B.x - bx * ob * B.size, A.z + az * oa * A.size - B.z - bz * ob * B.size)); } }
    return { overlap, under, over };
  }
  return { mesh, fish, update, feed, check, lureTo(x, z, t) { lure = { x, z, t, depth: depthAt(x, z) }; },
    /** Something hit the water at (x, z): fish within r metres dart away. */
    startle(x, z, r = 2.4) { scares.push({ x, z, r, t: clockNow }); if (scares.length > 6) scares.shift(); lure = null; } };
}
