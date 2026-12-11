// Japanese garden — a few small birds: white-eyes (mejiro) in the trees, tree sparrows (suzume) on the ground, the stones,
// the lantern and the fence. One mesh from Blender (birds.glb, pipeline/blender/garden_birds.py) is drawn once, instanced;
// the two species differ in colour, size and bill. The mesh is in its flight pose and the vertex shader makes the rest:
// wings fold or beat about the shoulder, the head turns on the neck, the tail flicks and fans, the legs come down, the
// body tips about the hips, fluffs up, rolls, and only then is turned to its heading and put in its place (the instance
// matrices stay identity: see koi.js).
//
// Motion: where a bird is and which way it faces are always continuous. A perched bird only turns in eased hop-turns;
// on the ground it moves in short arcs; a flight is one smooth curve from where it stands to where it will stand,
// travelled with an eased start and stop, lifted over whatever lies between and bowed away from trunks and from you.
// Everything else (pitch, wings, crouch, head ...) chases a target value, so no pose ever jumps either; only the head
// moves in the quick steps real birds use.
//
// Grounding: a bird on the ground or a stone stands at the height field's height there (or on the stones' own surface, read
// from the stones pack), and has a soft dark patch under it, drawn out down-sun: the sun's shadow map is too coarse to
// show a bird's shadow. Perches on the made things are found by dropping a ray on the placed props.
//
// ?birdtest=1  all birds in a row at x = 1.6..3.4, z = 8.5 in fixed poses (try &cam=2.5,0.45,9.7,2.5,0.22,8.5)
// ?birdtest=2  all of them flying from perch to perch without rest      ?birdtest=3  normal behaviour, four times as restless
import * as THREE from 'three/webgpu';
import { float, vec3, attribute, positionGeometry, normalGeometry, transformNormalToView, mix, min, abs, sign, step, sin, cos, smoothstep, dot, length } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { look, season } from './env.js';
import * as foliage from './foliage.js';                             // sway(): so a bird on a branch moves with the branch

const SPECIES = [0, 1, 0, 1, 1, 0, 1];                               // 0 white-eye, 1 tree sparrow. In rain only the first two stay, in winter the first four
const COUNT = SPECIES.length, STRIDE = 24;                           // floats per bird sent to the shader
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const TREES = ['maple_a', 'maple_b', 'cherry', 'pine'];
// how much each species likes each kind of place
const LIKES = [
  { branch: 1.0, rock: 0.04, step: 0.02, lantern: 0.3, basin: 0.3, shore: 0.1, fence: 0.07, bridge: 0.05, ground: 0.0 },
  { branch: 0.10, rock: 0.4, step: 0.3, lantern: 3.0, basin: 0.5, shore: 0.25, fence: 0.6, bridge: 0.8, ground: 1.6 },
];
const STAY = { branch: [5, 13], rock: [5, 12], step: [4, 9], lantern: [6, 14], basin: [1, 2], shore: [1, 2], fence: [6, 15], bridge: [4, 10] };

export async function makeBirds(scene, url, ctx = {}) {
  const { layout: L, meta, packs, heightAt, shoreAt, waterY = 0, water } = ctx;
  if (!L || !heightAt || !shoreAt) return null;
  const TEST = parseInt(new URLSearchParams(location.search).get('birdtest') || '0', 10) || 0, HASTE = TEST === 3 ? 4 : 1;
  let gltf; try { gltf = await new GLTFLoader().loadAsync(url); } catch { return null; }
  let src = null; gltf.scene.traverse(o => { if (o.isMesh && !src) src = o; });
  const ga = n => src?.geometry.attributes[n.toLowerCase()] ?? src?.geometry.attributes[n];
  const NEED = ['_FOLD', '_FOLDN', '_WING', '_HEAD', '_TAIL', '_LEG', '_FLUFF', '_COLA', '_COLB'];
  if (!src || NEED.some(n => !ga(n))) { console.warn('birds: birds.glb lacks the attributes the shader needs'); return null; }

  // ================================================================ the mesh and its shader
  const g = new THREE.BufferGeometry(), nv = src.geometry.attributes.position.count;
  g.setIndex(src.geometry.index); g.setAttribute('position', src.geometry.attributes.position); g.setAttribute('normal', src.geometry.attributes.normal);
  { // WebGPU allows eight vertex buffers, so the extras share one: fold 3, folded normal 3, rig 4 (wing, head, tail, leg), white-eye colour 3 + fluff, sparrow colour 3
    const K = 17, a = new Float32Array(nv * K), put = (name, n, at) => { const s = ga(name); for (let i = 0; i < nv; i++) for (let c = 0; c < n; c++) a[i * K + at + c] = s.array[i * s.itemSize + c]; };
    put('_FOLD', 3, 0); put('_FOLDN', 3, 3); put('_WING', 1, 6); put('_HEAD', 1, 7); put('_TAIL', 1, 8); put('_LEG', 1, 9); put('_COLA', 3, 10); put('_FLUFF', 1, 13); put('_COLB', 3, 14);
    const ib = new THREE.InterleavedBuffer(a, K), at = (name, n, o) => g.setAttribute(name, new THREE.InterleavedBufferAttribute(ib, n, o));
    at('aFold', 3, 0); at('aFoldN', 3, 3); at('aRig', 4, 6); at('aColA', 4, 10); at('aColB', 3, 14);
  }
  const inst = new Float32Array(COUNT * STRIDE), instBuf = new THREE.InstancedInterleavedBuffer(inst, STRIDE, 1); instBuf.setUsage(THREE.DynamicDrawUsage);
  ['aXf', 'aPose', 'aWing', 'aHead', 'aTail', 'aPerch'].forEach((n, k) => g.setAttribute(n, new THREE.InterleavedBufferAttribute(instBuf, 4, 4 * k)));
  // aXf x, y, z, heading | aPose size, pitch, roll, crouch | aWing stroke at the root, extra at the tip, fold, legs down
  // aHead un-pitch, yaw, nod, tilt | aTail pitch, fan, fluff (m), species | aPerch wood to the root, height in the tree, tree height, how much it rides the branch
  const U = src.userData, pivot = (k, d) => vec3(...(Array.isArray(U[k]) && U[k].length === 3 ? U[k] : d));
  const HIP = pivot('hip', [0, 0.026, -0.004]), SH = Array.isArray(U.shoulder) ? U.shoulder : [0.009, 0.0505, 0.013], NECK = pivot('neck', [0, 0.0455, 0.025]),
    TAILB = pivot('tail_base', [0, 0.0418, -0.029]), BILL = pivot('bill_base', [0, 0.0465, 0.0476]), CEN = pivot('centre', [0, 0.04, 0]);
  const hipY = Array.isArray(U.hip) ? U.hip[1] : 0.026;
  const X = attribute('aXf', 'vec4'), Po = attribute('aPose', 'vec4'), W = attribute('aWing', 'vec4'), H = attribute('aHead', 'vec4'), T = attribute('aTail', 'vec4'), Pe = attribute('aPerch', 'vec4');
  const fold = attribute('aFold', 'vec3'), foldN = attribute('aFoldN', 'vec3'), rig = attribute('aRig', 'vec4'), cA = attribute('aColA', 'vec4'), cB = attribute('aColB', 'vec3');
  const rx = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x, v.y.mul(c).add(v.z.mul(s)), v.z.mul(c).sub(v.y.mul(s))); };     // nose up for a positive angle
  const ry = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s))); };
  const rz = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x.mul(c).sub(v.y.mul(s)), v.x.mul(s).add(v.y.mul(c)), v.z); };
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.75, metalness: 0 });
  {
    const side = sign(rig.x), span = abs(rig.x), isWing = step(0.001, span), hw = min(rig.y, 1.0), isBill = step(1.5, rig.y), tl = rig.z, leg = rig.w, sp = T.w, fluff = T.z;
    let p = positionGeometry.add(normalGeometry.mul(fluff.mul(cA.w))), n = normalGeometry;
    const bd = p.sub(BILL); p = mix(p, BILL.add(vec3(bd.x.mul(mix(1.0, 1.5, sp)), bd.y.mul(mix(1.0, 1.5, sp)), bd.z.mul(mix(1.0, 0.8, sp)))), isBill);   // the sparrow's bill is short and stout
    // wings: beat about the shoulder (the tip lags), or lie folded
    const S = vec3(side.mul(SH[0]), SH[1], SH[2]), d = p.sub(S), ang = side.mul(W.x.add(W.y.mul(span).mul(span))), ca = cos(ang), sa = sin(ang);
    const flapped = S.add(vec3(d.x.mul(ca).sub(d.y.mul(sa)), d.x.mul(sa).add(d.y.mul(ca)), d.z));
    const folded = positionGeometry.add(fold).add(vec3(side.mul(fluff), 0, 0));
    p = mix(p, mix(flapped, folded, W.z), isWing);
    n = mix(n, mix(vec3(n.x.mul(ca).sub(n.y.mul(sa)), n.x.mul(sa).add(n.y.mul(ca)), n.z), foldN, W.z), isWing);
    // head: tilt, nod, turn, then undo part of the body's pitch so the bill stays level
    const head = v => rx(ry(rx(rz(v, H.w.mul(hw)), H.z.mul(hw)), H.y.mul(hw)), H.x.mul(hw));
    p = NECK.add(head(p.sub(NECK))); n = head(n);
    // tail: fan, then flick
    const tb = min(tl.mul(3.0), 1.0), tv = p.sub(TAILB);
    p = TAILB.add(rx(vec3(tv.x.mul(T.y.mul(tl).add(1.0)), tv.y, tv.z), T.x.mul(tb))); n = rx(n, T.x.mul(tb));
    // body: tip about the hips, sink onto the legs; the legs stay under it
    let q = HIP.add(rx(p.sub(HIP), Po.y)).sub(vec3(0, Po.w, 0)); n = rx(n, Po.y);
    const e = positionGeometry.add(fold), down = leg.mul(W.w);
    q = mix(q, vec3(e.x, e.y.mul(float(1).sub(Po.w.div(hipY))), e.z), down); n = mix(n, foldN, down);
    q = CEN.add(rz(q.sub(CEN), Po.z)); n = rz(n, Po.z);
    let world = ry(q.mul(Po.x), X.w).add(X.xyz);
    if (typeof foliage.sway === 'function') world = world.add(foliage.sway(X.xyz, Pe.x, Pe.y, Pe.z).mul(Pe.w));        // the same sway as the wood under its feet
    mat.positionNode = world;
    mat.normalNode = transformNormalToView(ry(n, X.w).normalize());
    const col = mix(cA.xyz, cB, sp);
    mat.colorNode = col;
    mat.roughnessNode = mix(mix(0.16, 0.78, smoothstep(0.0008, 0.004, dot(col, vec3(0.333)))), 0.4, isBill);           // the eye is a wet bead, the bill horn, the rest feathers
  }
  const mesh = new THREE.InstancedMesh(g, mat, COUNT);
  { const I = new THREE.Matrix4(); for (let i = 0; i < COUNT; i++) mesh.setMatrixAt(i, I); }
  mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true; mesh.name = 'birds'; scene.add(mesh);
  // A soft dark patch under a bird that is on, or low over, the ground or a stone. (The birds do cast into the sun's shadow map, but
  // at about a centimetre a texel and with its bias a 12 cm bird leaves almost nothing; this is what makes them sit on the ground.)
  const blob = new Float32Array(COUNT * 8), blobBuf = new THREE.InstancedInterleavedBuffer(blob, 8, 1); blobBuf.setUsage(THREE.DynamicDrawUsage);
  const bg = new THREE.BufferGeometry(); bg.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]), 3)); bg.setIndex([0, 2, 1, 0, 3, 2]);
  bg.setAttribute('aBlob', new THREE.InterleavedBufferAttribute(blobBuf, 4, 0)); bg.setAttribute('aSlope', new THREE.InterleavedBufferAttribute(blobBuf, 4, 4));      // x, y, z, half-width | slope in x, slope in z, darkness, length / width
  const blobMat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  { const c = attribute('aBlob', 'vec4'), sl = attribute('aSlope', 'vec4'), l = positionGeometry, d = look.sunDir.xz.normalize();              // drawn out along the sun's bearing
    const ox = d.x.mul(l.z).mul(sl.w).add(d.y.mul(l.x)).mul(c.w), oz = d.y.mul(l.z).mul(sl.w).sub(d.x.mul(l.x)).mul(c.w);
    blobMat.positionNode = vec3(c.x.add(ox), c.y.add(ox.mul(sl.x)).add(oz.mul(sl.y)), c.z.add(oz));                                               // and lying along the slope it falls on
    // darkest under the bird (which stands at 0.55 along the patch, toward the sun) and fading away down-sun: it joins the feet to the ground
    const along = l.z.sub(0.55), q = along.div(mix(1.55, 0.45, step(0.0, along)));
    blobMat.colorNode = vec3(0.012, 0.014, 0.018); blobMat.opacityNode = smoothstep(1.0, 0.12, length(vec3(l.x, q, 0))).mul(sl.z); }
  const blobs = new THREE.InstancedMesh(bg, blobMat, COUNT);
  { const I = new THREE.Matrix4(); for (let i = 0; i < COUNT; i++) blobs.setMatrixAt(i, I); }
  blobs.frustumCulled = false; blobs.castShadow = false; blobs.receiveShadow = false; blobs.layers.set(1); blobs.renderOrder = 3; blobs.name = 'bird_shadows'; scene.add(blobs);

  // ================================================================ what the garden looks like to a bird
  let seed = 20261211; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296), rr = (a, b) => a + (b - a) * rnd();
  const G = L.garden, VZ = (L.veranda?.z ?? G.zmax) - 1.1;                                  // nothing a bird does reaches under the eave
  const CELL = 0.1, gx0 = G.xmin - 0.5, gz0 = G.zmin - 0.5, gw = Math.ceil((G.xmax - G.xmin + 1) / CELL), gd = Math.ceil((G.zmax - G.zmin + 1) / CELL);
  const top = new Float32Array(gw * gd).fill(-1e3), occ = new Uint8Array(gw * gd);          // the stones' upper surface; where a ground bird cannot be
  const cellOf = (x, z) => { const i = Math.floor((x - gx0) / CELL), j = Math.floor((z - gz0) / CELL); return i < 0 || j < 0 || i >= gw || j >= gd ? -1 : j * gw + i; };
  const st = packs?.stones;
  if (st?.P && st.idx) {
    const P = st.P, ix = st.idx;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3, ax = P[a], ay = P[a + 1], az = P[a + 2], bx = P[b], by = P[b + 1], bz = P[b + 2], cx = P[c], cy = P[c + 1], cz = P[c + 2];
      const i0 = Math.max(0, Math.floor((Math.min(ax, bx, cx) - gx0) / CELL)), i1 = Math.min(gw - 1, Math.floor((Math.max(ax, bx, cx) - gx0) / CELL));
      const j0 = Math.max(0, Math.floor((Math.min(az, bz, cz) - gz0) / CELL)), j1 = Math.min(gd - 1, Math.floor((Math.max(az, bz, cz) - gz0) / CELL));
      const den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz); if (Math.abs(den) < 1e-10) continue;
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const px = gx0 + (i + 0.5) * CELL, pz = gz0 + (j + 0.5) * CELL;
        const w1 = ((bz - cz) * (px - cx) + (cx - bx) * (pz - cz)) / den, w2 = ((cz - az) * (px - cx) + (ax - cx) * (pz - cz)) / den, w3 = 1 - w1 - w2;
        if (w1 < -0.01 || w2 < -0.01 || w3 < -0.01) continue;
        const y = w1 * ay + w2 * by + w3 * cy, k = j * gw + i; if (y > top[k]) top[k] = y;
      }
    }
  }
  const topAt = (x, z) => {                                              // the stones' surface at (x, z), or far below if there is none
    const fx = (x - gx0) / CELL - 0.5, fz = (z - gz0) / CELL - 0.5, i = Math.floor(fx), j = Math.floor(fz);
    if (i < 0 || j < 0 || i >= gw - 1 || j >= gd - 1) return -1e3;
    const a = top[j * gw + i], b = top[j * gw + i + 1], c = top[(j + 1) * gw + i], d = top[(j + 1) * gw + i + 1];
    if (a < -900 || b < -900 || c < -900 || d < -900) return top[Math.round(fz) * gw + Math.round(fx)];
    const u = fx - i, v = fz - j; return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
  };
  const surfaceAt = (x, z) => Math.max(heightAt(x, z), topAt(x, z));
  const block = (x, z, r) => { for (let dz = -r; dz <= r + 1e-6; dz += CELL) for (let dx = -r; dx <= r + 1e-6; dx += CELL) if (dx * dx + dz * dz <= r * r + 1e-6) { const k = cellOf(x + dx, z + dz); if (k >= 0) occ[k] = 1; } };
  for (let k = 0; k < top.length; k++) if (top[k] > -900) { const x = gx0 + (k % gw + 0.5) * CELL, z = gz0 + (Math.floor(k / gw) + 0.5) * CELL; if (top[k] - heightAt(x, z) > 0.14) occ[k] = 1; }   // tall stones
  for (const s of L.azaleas ?? []) block(s[0], s[1], s[2] + 0.12);
  for (const k of ['lantern', 'basin', 'deer_scarer']) if (L[k]) block(L[k].x, L[k].z, 0.5);
  if (L.bridge) for (let u = -0.1; u <= 1.1; u += 0.05) block(L.bridge.a[0] + (L.bridge.b[0] - L.bridge.a[0]) * u, L.bridge.a[1] + (L.bridge.b[1] - L.bridge.a[1]) * u, 0.55);
  for (const s of L.stream ?? []) block(s[0], s[2], 0.6);

  const mk = (x, y, z, kind, more) => Object.assign({ p: new THREE.Vector3(x, y, z), kind, face: null, sway: null, shelter: false, tree: null, taken: -1, low: kind === 'rock' || kind === 'step' || kind === 'shore' || kind === 'bridge' }, more);
  const perches = [], trunks = [];                                      // trunks: x, y, z points up each trunk, for flights to keep clear of
  const porch = new THREE.Vector3(((L.veranda?.xmin ?? -6) + (L.veranda?.xmax ?? 8)) / 2 + 1.5, heightAt(0, L.veranda?.z ?? G.zmax) + 2.0, (L.veranda?.z ?? G.zmax) + 1.5);   // about where a visitor's eyes are

  // ---- branches: up-facing wood on a limb, not too high, thinned out. Read from whatever trees are loaded.
  for (const name of TREES) {
    const wood = packs?.[name + '_wood'], spr = packs?.[name + '_sprays']; if (!wood?.P || !wood.N || !wood.wind || !spr) continue;
    const P = wood.P, Nn = wood.N, wd = wood.wind, ws = wd.itemSize || 3, ns = Nn.itemSize || 4, n = P.length / 3;
    const bx = spr.meta?.base?.[0] ?? L[name]?.x ?? 0, bz = spr.meta?.base?.[2] ?? L[name]?.z ?? 0, treeH = spr.meta?.height ?? L[name]?.height ?? 4;
    const cand = [], ring = new Map();
    for (let i = 0; i < n; i++) {
      const h = wd[ws * i + 1], order = wd[ws * i + 2], x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
      if (order < 0.5) { const k = Math.floor(h / 0.45); let r = ring.get(k); if (!r) ring.set(k, r = [0, 0, 0, 0]); r[0] += x; r[1] += y; r[2] += z; r[3]++; }
      if (y - heightAt(x, z) < 0.5) { const k = cellOf(x, z); if (k >= 0) block(x, z, 0.12); }
      if (order >= 0.5 && Nn[ns * i + 1] > 108 && h > 1.2 && h < 4.0 && (ws < 4 || wd[ws * i + 3] > 0.004)) cand.push(i);
    }
    for (const r of ring.values()) trunks.push(r[0] / r[3], r[1] / r[3], r[2] / r[3]);
    // of a sample of them, prefer the ones a visitor on the veranda can see: few leaf sprays round the spot or between it and the porch
    const sample = []; let at = Math.floor(rnd() * cand.length);
    for (let k = 0; k < Math.min(cand.length, 160); k++) { at = (at + 7919) % cand.length; sample.push(cand[at]); }
    const SP = spr.P, ns3 = SP ? SP.length / 3 : 0, hidden = new Map();
    for (const i of sample) { const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2]; let dx = porch.x - x, dy = porch.y - y, dz = porch.z - z; const dl = Math.hypot(dx, dy, dz); dx /= dl; dy /= dl; dz /= dl;
      let n = 0; for (let j = 0; j < ns3; j++) { const ex = SP[3 * j] - x, ey = SP[3 * j + 1] - y, ez = SP[3 * j + 2] - z, along = clamp(ex * dx + ey * dy + ez * dz, 0, 2.4);
        const qx = ex - dx * along, qy = ey - dy * along, qz = ez - dz * along; if (qx * qx + qy * qy + qz * qz < 0.09) n++; }
      hidden.set(i, n + rnd()); }
    sample.sort((a, b) => hidden.get(a) - hidden.get(b));
    const chosen = [];
    for (const i of sample) { if (chosen.length >= 14) break; const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
      if (z > VZ - 0.4 || chosen.some(j => (P[3 * j] - x) ** 2 + (P[3 * j + 1] - y) ** 2 + (P[3 * j + 2] - z) ** 2 < 0.45 * 0.45)) continue;
      chosen.push(i); }
    for (const i of chosen) {
      const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2], path = wd[ws * i], h = wd[ws * i + 1];
      // which way the limb runs: toward the nearest wood a little further out along it (or, at a tip, away from wood further in)
      let best = 0.3 * 0.3, dx = x - bx, dz = z - bz;
      for (const out of [1, -1]) {
        for (let j = 0; j < n; j++) { const dp = (wd[ws * j] - path) * out; if (dp < 0.08 || dp > 0.3) continue;
          const ex = P[3 * j] - x, ey = P[3 * j + 1] - y, ez = P[3 * j + 2] - z, d2 = ex * ex + ey * ey + ez * ez; if (d2 < best) { best = d2; dx = ex * out; dz = ez * out; } }
        if (best < 0.3 * 0.3) break;
      }
      perches.push(mk(x, y, z, 'branch', { face: Math.atan2(dx, dz) + Math.PI / 2, sway: [path, h, treeH], tree: name, shelter: h < 0.62 * treeH, height: h, leaves: Math.floor(hidden.get(i)) }));
    }
  }
  // ---- stones: the highest fairly level point of each rock, and the stepping stones
  const rocks = meta?.stones?.rocks ?? [];
  for (const r of rocks) {
    let x = r.x, y = r.top, z = r.z, found = false;
    if (st?.P && st.N) { const P = st.P, Nn = st.N, ns = Nn.itemSize || 4; let hi = -1e3;
      for (let i = 0; i < P.length / 3; i++) { const ex = P[3 * i] - r.x, ez = P[3 * i + 2] - r.z; if (ex * ex + ez * ez < 0.36 && Nn[ns * i + 1] > 100 && P[3 * i + 1] > hi && P[3 * i + 1] < r.top + 0.02) { hi = P[3 * i + 1]; x = P[3 * i]; y = hi; z = P[3 * i + 2]; found = true; } }
    }
    if (!found && st?.P) continue;
    if (y < waterY + 0.05 || y - heightAt(x, z) < 0.06 || z > VZ - 0.3 || Math.hypot(x - (L.lantern?.x ?? 99), z - (L.lantern?.z ?? 99)) < 0.5) continue;
    if (perches.some(o => o.p.distanceToSquared(new THREE.Vector3(x, y, z)) < 0.16)) continue;
    perches.push(mk(x, y, z, 'rock', { tall: y - heightAt(x, z) > 1.5 }));
  }
  for (const s of meta?.stones?.stepping ?? []) { if (s[2] > VZ - 0.6) continue; const ty = topAt(s[0], s[2]); perches.push(mk(s[0], ty > -900 && Math.abs(ty - s[1]) < 0.06 ? ty : s[1], s[2], 'step')); }
  // ---- the made things. Their tops are found by dropping a ray onto the placed prop; failing that, from heights measured on
  //      props.glb (the lantern's finial 0.851 above its base, the basin's rim 0.382, the fence's top rail 1.715).
  const ray = new THREE.Raycaster(), from = new THREE.Vector3(), down = new THREE.Vector3(0, -1, 0);
  const dropOn = (name, x, z, slot = null) => { const o = scene.getObjectByName(name); if (!o) return null; o.updateMatrixWorld(true); ray.set(from.set(x, 40, z), down);
    const hit = ray.intersectObject(o, true)[0]; return !hit || (slot && hit.object.userData.slot !== slot) ? null : hit.point.y; };
  if (L.lantern) { const lr = rocks.find(r => Math.abs(r.x - L.lantern.x) < 0.05 && Math.abs(r.z - L.lantern.z) < 0.05);
    perches.push(mk(L.lantern.x, dropOn('lantern', L.lantern.x, L.lantern.z) ?? (lr ? lr.top : heightAt(L.lantern.x, L.lantern.z)) - 0.02 + 0.851, L.lantern.z, 'lantern')); }
  if (L.basin) { const b = L.basin, yaw = b.yaw * Math.PI / 180, by = heightAt(b.x, b.z) - 0.02, placed = !!scene.getObjectByName('basin');
    for (const a of [0.2, 2.0, -1.9]) {                                  // on the crest of the rim, wherever that is at this angle (the bowl is not round)
      let x = 0, y = -1e3, z = 0, blocked = false;
      for (let r = 0.15; r < 0.245; r += 0.01) { const lx = r * Math.sin(a), lz = r * Math.cos(a), wx = b.x + lx * Math.cos(yaw) + lz * Math.sin(yaw), wz = b.z - lx * Math.sin(yaw) + lz * Math.cos(yaw);
        const hy = placed ? dropOn('basin', wx, wz) : (Math.abs(r - 0.18) < 0.006 ? by + 0.382 : null); if (hy === null) continue;
        if (placed && dropOn('basin', wx, wz, 'granite') === null) { blocked = true; break; }                    // the ladle lies across the rim there
        if (hy > y) { x = wx; y = hy; z = wz; } }
      if (!blocked && y > -900) perches.push(mk(x, y, z, 'basin', { face: Math.atan2(b.x - x, b.z - z), drink: true })); } }
  { const runs = [], Wd = 1.8;                                          // as props.js lays the panels
    for (let x = G.xmin; x < G.xmax - 0.01; x += Wd) runs.push([x, G.zmin, 0]);
    const nb = runs.length; for (let z = G.zmax; z > G.zmin + 0.01; z -= Wd) runs.push([G.xmin, z, 90]);
    const nl = runs.length; for (let z = G.zmin; z < G.zmax - 0.01; z += Wd) runs.push([G.xmax, z, -90]);
    for (const [k, lx] of [[4, 0.65], [7, 1.12], [10, 0.65], [nb + 2, 1.12], [nb + 5, 0.65], [nl + 9, 0.65], [nl + 11, 1.12]]) { const r = runs[k]; if (!r) continue;
      const a = r[2] * Math.PI / 180, y = heightAt(r[0] + Math.cos(a) * Wd / 2, r[1] - Math.sin(a) * Wd / 2) - 0.04 + 1.715;
      perches.push(mk(r[0] + lx * Math.cos(a) + 0.004 * Math.sin(a), y, r[1] - lx * Math.sin(a) + 0.004 * Math.cos(a), 'fence', { face: a })); } }
  if (L.bridge) { const a = L.bridge.a, b = L.bridge.b, yaw = Math.atan2(b[0] - a[0], b[1] - a[1]) + Math.PI, cx = (a[0] + b[0]) / 2, cz = (a[1] + b[1]) / 2;
    for (const [lx, lz] of [[-0.36, -1.25], [0.38, 1.15]]) { const x = cx + lx * Math.cos(yaw) + lz * Math.sin(yaw), z = cz - lx * Math.sin(yaw) + lz * Math.cos(yaw);
      perches.push(mk(x, dropOn('bridge', x, z) ?? L.bridge.top, z, 'bridge', { face: yaw + Math.PI / 2 * Math.sign(lx) })); } }

  // ---- the ground: where a sparrow may stand, and a few open patches to forage in
  const inPond = (x, z) => (water?.inPond ? water.inPond(x, z) : heightAt(x, z) < waterY - 0.004);
  const groundOK = (x, z) => {
    if (x < G.xmin + 0.6 || x > G.xmax - 0.6 || z < G.zmin + 0.6 || z > VZ - 0.2) return false;
    if (shoreAt(x, z) < 0.12 || heightAt(x, z) < waterY + 0.015) return false;
    const k = cellOf(x, z); if (k < 0) return false;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) if (occ[k + j * gw + i]) return false;
    const h = 0.06; return Math.abs(surfaceAt(x + h, z) - surfaceAt(x - h, z)) < 0.045 && Math.abs(surfaceAt(x, z + h) - surfaceAt(x, z - h)) < 0.045;
  };
  const patches = [];
  for (const [x, z, r] of [[2.3, 8.3, 1.3], [-1.9, 6.9, 1.2], [4.0, 6.9, 1.0], [-6.3, 7.9, 1.3], [-5.9, 2.6, 1.0], [2.2, -4.6, 1.2], [-5.6, -3.6, 1.2], [8.3, 4.6, 1.1], [-9.6, 5.0, 1.0]]) {
    let ok = 0; for (let k = 0; k < 40; k++) { const a = rnd() * 6.283, d = Math.sqrt(rnd()) * r; if (groundOK(x + Math.cos(a) * d, z + Math.sin(a) * d)) ok++; }
    if (ok >= 22) patches.push({ x, z, r, n: 0, show: 1 + 1.6 * sstep(-3, 8, z) });                // the ones in front of the veranda are liked best
  }
  // ---- the pond's edge: places to stand with the bill over water
  if (water?.bounds) { const B = water.bounds, spots = [];
    for (let z = B.z0 - 0.4; z < Math.min(B.z1 + 0.4, VZ - 1); z += 0.1) for (let x = B.x0 - 0.4; x < B.x1 + 0.4; x += 0.1) {
      const y = heightAt(x, z); if (y < waterY + 0.006 || y > waterY + 0.05) continue;
      const k = cellOf(x, z); if (k < 0 || occ[k] || topAt(x, z) > y + 0.02) continue;
      const gx = heightAt(x + 0.08, z) - heightAt(x - 0.08, z), gz = heightAt(x, z + 0.08) - heightAt(x, z - 0.08), gl = Math.hypot(gx, gz); if (gl < 1e-4) continue;
      const dx = -gx / gl, dz = -gz / gl, wx = x + dx * 0.075, wz = z + dz * 0.075;
      if (!inPond(wx, wz) || heightAt(wx, wz) > waterY - 0.006 || !inPond(x + dx * 0.3, z + dz * 0.3)) continue;
      spots.push([x, y, z, Math.atan2(dx, dz), wx, wz, rnd()]);
    }
    spots.sort((a, b) => a[6] - b[6]); let kept = 0;
    for (const s of spots) { if (kept >= 6) break; if (perches.some(o => o.kind === 'shore' && Math.hypot(o.p.x - s[0], o.p.z - s[2]) < 2.2)) continue;
      perches.push(mk(s[0], s[1], s[2], 'shore', { face: s[3], drink: true, wx: s[4], wz: s[5] })); kept++; }
  }
  // what a flight has to clear at (x, z)
  const fenceTop = 1.95;
  const obstacleAt = (x, z) => {
    let h = Math.max(surfaceAt(x, z), waterY);
    for (const s of L.azaleas ?? []) { const d = Math.hypot(x - s[0], z - s[1]); if (d < s[2] + 0.15) h = Math.max(h, heightAt(s[0], s[1]) + s[3]); }
    if (L.lantern && Math.hypot(x - L.lantern.x, z - L.lantern.z) < 0.55) h = Math.max(h, heightAt(L.lantern.x, L.lantern.z) + 0.95);
    if (L.basin && Math.hypot(x - L.basin.x, z - L.basin.z) < 0.5) h = Math.max(h, heightAt(L.basin.x, L.basin.z) + 0.8);
    if (Math.abs(x - G.xmin) < 0.35 || Math.abs(x - G.xmax) < 0.35 || Math.abs(z - G.zmin) < 0.35) h = Math.max(h, heightAt(clamp(x, -19.5, 19.5), clamp(z, -19.5, 19.5)) + fenceTop);
    return h;
  };
  // beyond the fence, among the cedars: where they go at dusk and in the rain
  const exits = [[-9.5, 5.5, G.zmin - 6.5], [1.5, 6.5, G.zmin - 6.8], [9, 5.5, G.zmin - 6], [G.xmin - 5.8, 5.5, -5], [G.xmax + 5.8, 5.5, -2], [G.xmin - 5.8, 6, 2.5], [G.xmax + 5.8, 6, -8]]
    .map(e => new THREE.Vector3(e[0], heightAt(clamp(e[0], -19.5, 19.5), clamp(e[2], -19.5, 19.5)) + e[1], e[2]));

  // ================================================================ the birds
  const birds = [];
  for (let i = 0; i < COUNT; i++) {
    const sp = SPECIES[i];
    birds.push({ i, sp, size: (sp ? 1.12 : 0.94) * rr(0.97, 1.03), p: new THREE.Vector3(), heading: rnd() * 6.283, state: 'away', perch: null, patch: null, exit: exits[i % exits.length],
      vis: 0, visT: 0, nightAt: 0.22 + 0.045 * ((i * 3) % COUNT), nightOut: false, rainOut: false, snowOut: false, waitGo: 0, alarmIn: -1,
      tLeft: 0, tLook: rnd(), tFlick: rr(1, 5), tShuf: rr(2, 6), tPreen: rr(8, 30), flick: 0, preen: 0, sips: 0, sipT: 0, act: 0, tAct: 0, hops: 0, bump: 0, groundFor: 0,
      turning: false, tnT: 0, tnD: 0.3, tn0: 0, tnDy: 0, baseY: 0,
      hx0: 0, hy0: 0, hz0: 0, hx1: 0, hy1: 0, hz1: 0, hT: 0, hD: 0.2, hY0: 0, hDy: 0, hH: 0.02, swNew: false, preenSide: 1,
      pitch: 0.45, roll: 0, crouch: 0.005, fold: 1, leg: 1, fluff: 0, tailP: 0, tailF: 0, hYaw: 0, hNod: 0, hTilt: 0, amp: 0, sway: 0,
      pitchT: 0.45, rollT: 0, crouchT: 0.005, foldT: 1, legT: 1, fluffT: 0, tailPT: 0, tailFT: 0, hYawT: 0, hNodT: 0, hTiltT: 0, ampT: 0, swayT: 0, kPitch: 14, sw0: 0, sw1: 0, sw2: 4,
      phase: rnd() * 6.283, freq: sp ? 11.3 : 12.7, beat: 1,
      fPhase: 0, fT: 0, fDur: 1, fTa: 0.28, fTd: 0.42, fVc: 4, fLen: 1, fK: 0, fBound: false, fAmp: 0.04, fY0: 0, fDy: 0, fTurn: 0.2, fExit: false, fAlarm: false,
      c0: new THREE.Vector3(), c1: new THREE.Vector3(), c2: new THREE.Vector3(), c3: new THREE.Vector3(), arc: new Float32Array(65), dest: null, destPatch: null });
  }
  const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), v3 = new THREE.Vector3(), tc1 = new THREE.Vector3(), tc2 = new THREE.Vector3(), camNow = new THREE.Vector3(0, -99, 0);
  const wts = new Float32Array(perches.length + patches.length);
  const restPitch = pe => (pe && !pe.low ? 0.5 : 0.42);
  const leafOn = tree => (tree === 'maple_a' ? season.leaf.mapleA.value : tree === 'maple_b' ? season.leaf.mapleB.value : tree === 'cherry' ? season.leaf.cherry.value : 1);
  const bez = (out, a, b, c, d, u) => { const v = 1 - u, k0 = v * v * v, k1 = 3 * v * v * u, k2 = 3 * v * u * u, k3 = u * u * u; return out.set(k0 * a.x + k1 * b.x + k2 * c.x + k3 * d.x, k0 * a.y + k1 * b.y + k2 * c.y + k3 * d.y, k0 * a.z + k1 * b.z + k2 * c.z + k3 * d.z); };
  const bezTan = (out, a, b, c, d, u) => { const v = 1 - u, k0 = 3 * v * v, k1 = 6 * v * u, k2 = 3 * u * u; return out.set(k0 * (b.x - a.x) + k1 * (c.x - b.x) + k2 * (d.x - c.x), k0 * (b.y - a.y) + k1 * (c.y - b.y) + k2 * (d.y - c.y), k0 * (b.z - a.z) + k1 * (c.z - b.z) + k2 * (d.z - c.z)); };
  const segDist = (p, a, b) => { v1.subVectors(b, a); const l2 = v1.lengthSq(), u = l2 > 1e-8 ? clamp(v2.subVectors(p, a).dot(v1) / l2, 0, 1) : 0; return v2.copy(a).addScaledVector(v1, u).distanceTo(p); };

  /** Lay a flight from where the bird is to B: a curve lifted over what lies between, bowed to whichever side keeps clearer of trunks and of the camera. */
  function plan(b, B, { free = false } = {}) {
    const A = b.p, dx = B.x - A.x, dz = B.z - A.z, dh = Math.hypot(dx, dz), ux = dh > 1e-3 ? dx / dh : Math.sin(b.heading), uz = dh > 1e-3 ? dz / dh : Math.cos(b.heading);
    const bowSize = (0.07 + 0.09 * rnd()) * dh, first = rnd() < 0.5 ? 1 : -1, keep = Math.min(1.7, A.distanceTo(camNow) * 0.9); let bestK = 0, bestScore = -1e9, bestH1 = 0, bestH2 = 0;
    const lay = (k, h1, h2) => { const bow = k * bowSize;
      tc1.set(A.x + ux * dh * 0.3 + uz * bow, A.y + h1, A.z + uz * dh * 0.3 - ux * bow); tc2.set(B.x - ux * dh * 0.3 + uz * bow * 0.8, B.y + h2, B.z - uz * dh * 0.3 - ux * bow * 0.8);
      if (!free) { tc1.z = Math.min(tc1.z, VZ); tc2.z = Math.min(tc2.z, VZ); } };
    for (let c = 0; c < 3; c++) {
      const k = c === 0 ? first : c === 1 ? -first : 0;
      let h1 = clamp(0.22 * dh, 0.22, 1.5) + Math.max(0, B.y - A.y) * 0.5, h2 = clamp(0.18 * dh, 0.18, 1.1) + Math.max(0, A.y - B.y) * 0.35, raised = 0;
      for (let it = 0; it < 5; it++) {
        lay(k, h1, h2); let lack = 0;
        for (let s = 1; s <= 11; s++) { const u = s / 12; bez(v1, A, tc1, tc2, B, u); lack = Math.max(lack, obstacleAt(v1.x, v1.z) + 0.3 * Math.min(1, Math.min(u, 1 - u) * 5) - v1.y); }
        if (lack <= 0) break; h1 += lack * 1.4; h2 += lack * 1.4; raised += lack;
      }
      let clear = 9, camD = 9;
      for (let s = 1; s <= 15; s++) { const u = s / 16; bez(v1, A, tc1, tc2, B, u);
        camD = Math.min(camD, v1.distanceTo(camNow));
        if (u > 0.12 && u < 0.88) for (let j = 0; j < trunks.length; j += 3) clear = Math.min(clear, Math.hypot(v1.x - trunks[j], v1.y - trunks[j + 1], v1.z - trunks[j + 2])); }
      const score = (camD < keep ? -100 : Math.min(camD, 3) * 0.5) + Math.min(clear, 0.7) * 3 - raised * 0.3 + (k === 0 ? -0.05 : 0);
      if (score > bestScore) { bestScore = score; bestK = k; bestH1 = h1; bestH2 = h2; }
    }
    if (bestScore < -50) return false;                                  // every way there passes too near the visitor
    lay(bestK, bestH1, bestH2); b.c0.copy(A); b.c1.copy(tc1); b.c2.copy(tc2); b.c3.copy(B);
    let len = 0; b.arc[0] = 0; v2.copy(A);
    for (let s = 1; s <= 64; s++) { bez(v1, b.c0, b.c1, b.c2, b.c3, s / 64); len += v1.distanceTo(v2); b.arc[s] = len; v2.copy(v1); }
    b.fLen = Math.max(len, 1e-3); b.fTa = Math.min(0.28, 0.12 + len * 0.08); b.fTd = Math.min(0.42, 0.16 + len * 0.12);
    b.fVc = Math.min((b.sp ? 4.2 : 4.6) * (b.fAlarm ? 1.2 : 1), 2 * b.fLen / (b.fTa + b.fTd)); b.fDur = b.fLen / b.fVc + (b.fTa + b.fTd) / 2;
    b.fBound = b.fDur - b.fTa - b.fTd > 0.6; b.fAmp = b.sp ? 0.045 : 0.035; b.fK = 0;
    return true;
  }
  /** Start for B (a perch, a spot on the ground, or the way out). Returns false if there is no good way there. */
  function launch(b, B, dest, destPatch, { exit = false, alarm = false, instant = false } = {}) {
    b.fAlarm = alarm; if (!plan(b, B, { free: exit || instant })) return false;
    if (dest) dest.taken = b.i; if (destPatch) destPatch.n++; b.swNew = !!dest?.sway;
    b.dest = dest; b.destPatch = destPatch; b.fExit = exit;
    const want = Math.atan2(b.c1.x - b.c0.x, b.c1.z - b.c0.z);
    if (instant) { b.heading = want; b.fPhase = 2; b.fT = 0; b.state = 'fly'; leaveGround(b); }
    else { b.fY0 = b.heading; b.fDy = wrap(want - b.heading); b.fTurn = Math.abs(b.fDy) < 0.12 ? 0 : Math.max(0.16, Math.abs(b.fDy) * (alarm ? 0.16 : 0.21)); b.fPhase = b.fTurn > 0 ? 0 : 1; b.fT = 0; b.state = 'takeoff'; b.baseY = b.p.y; }
    b.turning = false; b.preen = 0; b.sips = 0;
    return true;
  }
  function leaveGround(b) { if (b.perch) { if (b.perch.taken === b.i) b.perch.taken = -1; b.perch = null; } if (b.patch) { b.patch.n = Math.max(0, b.patch.n - 1); b.patch = null; } }
  function arrive(b) {
    b.p.copy(b.c3); b.perch = b.dest; b.patch = b.destPatch; b.dest = null; b.destPatch = null;
    if (b.swNew && b.perch?.sway) { b.sw0 = b.perch.sway[0]; b.sw1 = b.perch.sway[1]; b.sw2 = b.perch.sway[2]; b.sway = 0; b.swNew = false; }   // (a flight too short to hand over on the way)
    if (b.fExit) { b.state = 'away'; b.vis = 0; b.visT = 0; b.perch = null; b.patch = null; return; }
    b.fPhase = 3; b.fT = 0; b.state = 'land';
  }
  function settleDown(b) {
    const pe = b.perch;
    if (pe) { b.state = 'perch'; const s = STAY[pe.kind] ?? [5, 12], calm = 1 + 1.2 * season.snow.value + 3 * season.rain.value; b.tLeft = TEST === 2 ? rr(0.3, 0.8) : rr(s[0], s[1]) * (b.sp ? 1 : 0.75) * calm / HASTE;
      b.sips = pe.drink ? 3 + Math.floor(rnd() * 3) : 0; b.sipT = 0;
      if (pe.face !== null) { let dy = wrap(pe.face - b.heading); if (pe.kind === 'branch' && Math.abs(dy) > Math.PI / 2) dy = wrap(dy + Math.PI); if (Math.abs(dy) > 0.25) turn(b, dy + rr(-0.12, 0.12)); }
    } else { b.state = 'look'; b.act = 0; b.tAct = rr(0.3, 0.9); b.groundFor = TEST === 2 ? rr(0.3, 0.8) : rr(12, 32) / HASTE; }
    b.tLook = rr(0.1, 0.5); b.tShuf = rr(2.5, 7); b.tFlick = rr(0.6, 4); b.tPreen = rr(9, 32);
  }
  function turn(b, dy) { b.turning = true; b.tnT = 0; b.tn0 = b.heading; b.tnDy = dy; b.tnD = Math.max(0.2, Math.abs(dy) * 0.21); b.baseY = b.p.y; }

  /** Choose where to go next and set off. */
  function decide(b, alarm = false) {
    const rain = season.rain.value > 0.35, blossom = season.blossom.value > 0.5, like = LIKES[b.sp], keep = Math.min(1.9, b.p.distanceTo(camNow) - 0.03); let total = 0;
    for (let k = 0; k < perches.length; k++) { const pe = perches[k]; let w = 0;
      if (pe.taken < 0 && pe !== b.perch) {
        const d = pe.p.distanceTo(b.p), dc = pe.p.distanceTo(camNow);
        w = like[pe.kind] ?? 0;
        if (d < 0.6 || dc < (alarm ? 5 : 3.4) || segDist(camNow, b.p, pe.p) < keep) w = 0;                       // never toward the visitor, nor past them
        else {
          w /= 1 + (d / 8) * (d / 8);
          if (pe.kind === 'branch') { if (b.sp === 0 && blossom && pe.tree === 'cherry') w *= 7; if (b.sp === 1 && pe.height > 2.4) w *= 0.3;
            w *= 0.3 + 0.7 / (1 + pe.leaves * leafOn(pe.tree) / 45); }                                                // the more leaves hide a spot from the veranda, the less it is used
          if (pe.tall) w *= 0.3; if (pe.low) w *= 1 + sstep(-3, 8, pe.p.z);
          if (rain) w *= pe.shelter ? 4 : (pe.kind === 'branch' ? 0.2 : 0);
          if (alarm) w *= pe.kind === 'branch' ? 3 : 1;
          if (TEST === 2 && pe.kind === 'shore') w = 0;
        }
      }
      wts[k] = w; total += w; }
    for (let k = 0; k < patches.length; k++) { const pa = patches[k]; let w = 0;
      if (!rain && !alarm && TEST !== 2 && pa !== b.patch) { const d = Math.hypot(pa.x - b.p.x, pa.z - b.p.z), dc = Math.hypot(pa.x - camNow.x, pa.z - camNow.z);
        if (dc > pa.r + 3.2 && segDist(camNow, b.p, v3.set(pa.x, b.p.y, pa.z)) >= keep) { w = like.ground * pa.show * (pa.n > 0 ? 2.4 : 1) / (1 + (d / 9) * (d / 9)); if (season.snow.value > 0.5) w *= 0.6; } }
      wts[perches.length + k] = w; total += w; }
    if (total <= 0) return false;
    let pick = rnd() * total, k = 0; for (; k < wts.length - 1; k++) { pick -= wts[k]; if (pick <= 0) break; }
    while (k > 0 && wts[k] <= 0) k--;
    if (k < perches.length) return launch(b, perches[k].p, perches[k], null, { alarm });
    const pa = patches[k - perches.length];
    for (let tries = 0; tries < 14; tries++) { const a = rnd() * 6.283, d = Math.sqrt(rnd()) * pa.r, x = pa.x + Math.cos(a) * d, z = pa.z + Math.sin(a) * d;
      if (!groundOK(x, z) || Math.hypot(x - camNow.x, z - camNow.z) < 3.2 || birds.some(o => o !== b && (Math.hypot(o.p.x - x, o.p.z - z) < 0.3 || (o.destPatch === pa && Math.hypot(o.c3.x - x, o.c3.z - z) < 0.3)))) continue;
      return launch(b, v3.set(x, surfaceAt(x, z), z), null, pa, { alarm }); }
    return false;
  }
  function startle(b) { for (const o of birds) if (o !== b && o.alarmIn < 0 && o.p.distanceTo(b.p) < 1.7 && (o.state === 'perch' || o.state === 'preen' || o.state === 'drink' || o.state === 'look' || o.state === 'peck' || o.state === 'hop')) o.alarmIn = rr(0.06, 0.3); }

  // ---- states
  function looking(b, dt, slow) {                                       // the head: quick turns to somewhere new, then still
    b.tLook -= dt; if (b.tLook > 0) return;
    b.tLook = rr(0.35, 1.7) * slow;
    const toCam = wrap(Math.atan2(camNow.x - b.p.x, camNow.z - b.p.z) - b.heading), near = b.p.distanceTo(camNow) < 7;
    b.hYawT = near && rnd() < 0.3 && Math.abs(toCam) < 1.5 ? toCam * 0.9 : rr(-1.25, 1.25) * (rnd() < 0.3 ? 0.3 : 1);
    b.hTiltT = rnd() < 0.3 ? rr(-0.32, 0.32) : 0; b.hNodT = rr(-0.14, 0.2);
  }
  function hopTurn(b, dt) {                                             // an eased turn on the spot, with the small hop that goes with it
    b.tnT += dt; const u = Math.min(1, b.tnT / b.tnD), k = u * u * (3 - 2 * u);
    b.heading = b.tn0 + b.tnDy * k; b.p.y = b.baseY + 0.007 * Math.sin(Math.PI * u) * Math.min(1, Math.abs(b.tnDy));
    b.crouchT = u < 0.8 ? 0.004 : 0.014; if (u >= 1) { b.turning = false; b.heading = wrap(b.heading); b.p.y = b.baseY; }
  }
  function perched(b, dt, t, wind) {
    const pe = b.perch, snow = season.snow.value, rain = season.rain.value, slow = 1 + snow * 0.8 + rain * 1.5;
    b.pitchT = restPitch(pe) + (wind > 0.9 ? -0.08 : 0); b.kPitch = 14; b.rollT = 0; b.foldT = 1; b.ampT = 0; b.legT = 1; b.tailFT = 0; b.swayT = pe.sway ? 1 : 0;
    b.crouchT = (pe.low ? 0.009 : 0.007) + snow * 0.006 + rain * 0.007 + (wind > 0.9 ? 0.002 : 0); b.fluffT = (b.sp ? 0.0012 : 0.0003) + snow * 0.0022 + rain * 0.0024; b.tailPT = pe.low ? 0.14 + 0.14 * snow : 0.03;
    if (b.turning) { hopTurn(b, dt); return; }
    looking(b, dt, slow);
    b.tFlick -= dt; if (b.tFlick <= 0) { b.tFlick = rr(1.5, 7) * slow; b.flick = 0.1; }
    if (b.flick > 0) { b.flick -= dt; b.tailPT += 0.5; if (b.sp) b.foldT = 0.9; }
    if (b.sips > 0 && b.state !== 'preen') {                            // drinking: bow to the water, then lift the bill to swallow
      b.state = 'drink'; b.sipT += dt; const c = b.sipT % 1.5;
      if (c < 0.55) { b.pitchT = -0.4; b.hNodT = -0.5; b.hYawT = 0; b.hTiltT = 0; b.kPitch = 9; b.tailPT = 0.45; b.crouchT = 0.012; }
      else if (c < 1.2) { b.pitchT = 0.62; b.hNodT = 0.4; b.hYawT = 0; b.kPitch = 9; }
      if (c >= 0.42 && c - dt < 0.42 && pe.kind === 'shore') water?.poke?.(pe.wx, pe.wz, 0.0035, 0.05);
      if (b.sipT > b.sips * 1.5) { b.sips = 0; b.state = 'perch'; b.tLeft = Math.min(b.tLeft, rr(0.6, 2)); }
      return;
    }
    if (b.preen > 0) {                                                  // preening: the bill worked through the feathers over one shoulder, then a shake
      b.preen -= dt; const side = b.preenSide;
      if (b.preen > 0.7) { b.hYawT = side * 2.15; b.hNodT = -0.35 + 0.16 * Math.sin(t * 19); b.hTiltT = side * 0.25; b.fluffT += 0.0012; b.foldT = 0.93; }
      else { b.hYawT = 0; b.hTiltT = 0; b.hNodT = 0; b.fluffT += 0.003 * sstep(0, 0.3, b.preen) ; b.rollT = 0.1 * Math.sin(t * 46) * sstep(0.1, 0.5, b.preen); b.tailFT = 0.6; }
      if (b.preen <= 0) b.state = 'perch';
      return;
    }
    b.tPreen -= dt; if (b.tPreen <= 0 && b.tLeft > 4) { b.tPreen = rr(14, 40) * slow; b.preen = rr(2.2, 4); b.preenSide = rnd() < 0.5 ? 1 : -1; b.state = 'preen'; return; }
    b.tShuf -= dt; if (b.tShuf <= 0) { b.tShuf = rr(3, 9) * slow;        // shift: a small turn (or, across a limb or rail, sometimes right round)
      let dy = rr(0.3, 0.9) * (rnd() < 0.5 ? 1 : -1);
      if (pe.drink) dy = rr(-0.25, 0.25) - wrap(b.heading - pe.face);                                                                          // keeps facing the water
      else if (pe.face !== null) { const off = wrap(b.heading - pe.face), flip = Math.abs(off) > Math.PI / 2, home = flip ? wrap(off - Math.PI) : off; dy = rnd() < 0.18 ? Math.PI * (rnd() < 0.5 ? 1 : -1) - home : rr(-0.3, 0.3) - home; }
      if (wind > 0.9 && pe.face === null) dy = wrap(Math.atan2(-look.windDir.value.x, -look.windDir.value.y) - b.heading) * 0.8;              // in a strong wind, face into it
      if (Math.abs(dy) > 0.08) turn(b, dy); }
    b.tLeft -= dt;
  }
  function onGround(b, dt, t) {
    b.pitchT = 0.42; b.kPitch = 20; b.rollT = 0; b.foldT = 1; b.ampT = 0; b.legT = 1; b.tailFT = 0; b.tailPT = 0.14 + 0.14 * season.snow.value; b.swayT = 0;
    b.crouchT = 0.009 + season.snow.value * 0.005; b.fluffT = (b.sp ? 0.0012 : 0.0003) + season.snow.value * 0.0022;
    if (b.bump > 0) { b.bump -= dt; b.crouchT = 0.015; b.tailPT = 0.3; }
    b.groundFor -= dt;
    if (b.turning) { hopTurn(b, dt); return; }
    if (b.act === 1) {                                                  // a hop: a short arc, turning as it goes
      b.hT += dt; const u = Math.min(1, b.hT / b.hD), k = u * u * (3 - 2 * u);
      b.p.set(b.hx0 + (b.hx1 - b.hx0) * k, b.hy0 + (b.hy1 - b.hy0) * k + 4 * b.hH * u * (1 - u), b.hz0 + (b.hz1 - b.hz0) * k); b.heading = b.hY0 + b.hDy * k;
      b.crouchT = 0.003; b.tailPT = 0.3; b.pitchT = 0.36;
      if (u >= 1) { b.heading = wrap(b.heading); b.act = 0; b.state = 'look'; b.bump = 0.07; b.tAct = b.hops > 0 ? rr(0.04, 0.12) : rr(0.15, 1.1); }
      return;
    }
    if (b.act === 2) {                                                  // pecking: tip forward, bill to the ground, up again
      b.tAct -= dt; const c = b.tAct % 0.42;
      if (c > 0.2) { b.pitchT = -0.5; b.kPitch = 15; b.hNodT = -0.45; b.hYawT *= 0.2; b.hTiltT = 0; b.tailPT = 0.38; b.crouchT = 0.012; }
      if (b.tAct <= 0) { b.act = 0; b.state = 'look'; b.tAct = rr(0.2, 1.0); b.tLook = rr(0.05, 0.3); }
      return;
    }
    looking(b, dt, 0.7);
    b.tFlick -= dt; if (b.tFlick <= 0) { b.tFlick = rr(1.5, 6); b.flick = 0.1; } if (b.flick > 0) { b.flick -= dt; b.tailPT += 0.45; b.foldT = 0.9; }
    b.tAct -= dt; if (b.tAct > 0) return;
    if (b.hops <= 0 && rnd() < 0.36) { b.act = 2; b.state = 'peck'; b.tAct = 0.42 * (1 + Math.floor(rnd() * 3)) - 0.02; return; }
    // the next hop: mostly onward, kept inside the patch, away from the visitor and off each other's toes
    const pa = b.patch; if (b.hops <= 0) b.hops = 1 + Math.floor(rnd() * 3); b.hops--;
    for (let tries = 0; tries < 7; tries++) {
      let dir = b.heading + rr(-0.7, 0.7) * (1 + tries * 0.5);
      if (pa && Math.hypot(b.p.x - pa.x, b.p.z - pa.z) > pa.r * 0.8) dir = Math.atan2(pa.x - b.p.x, pa.z - b.p.z) + rr(-0.6, 0.6);
      const dc = Math.hypot(b.p.x - camNow.x, b.p.z - camNow.z); if (dc < 4) dir = Math.atan2(b.p.x - camNow.x, b.p.z - camNow.z) + rr(-0.8, 0.8);
      const len = rr(0.05, 0.1), x = b.p.x + Math.sin(dir) * len, z = b.p.z + Math.cos(dir) * len;
      if (!groundOK(x, z)) continue; const y = surfaceAt(x, z); if (Math.abs(y - b.p.y) > 0.05) continue;
      let crowd = false; for (const o of birds) if (o !== b && o.vis > 0.5 && Math.hypot(o.p.x - x, o.p.z - z) < 0.13) crowd = true; if (crowd) continue;
      const dy = wrap(dir - b.heading);
      if (Math.abs(dy) > 1.0) { turn(b, dy); b.hops++; return; }
      b.act = 1; b.state = 'hop'; b.hT = 0; b.hD = 0.15 + len * 0.6; b.hH = 0.014 + len * 0.12; b.hx0 = b.p.x; b.hy0 = b.p.y; b.hz0 = b.p.z; b.hx1 = x; b.hy1 = y; b.hz1 = z; b.hY0 = b.heading; b.hDy = dy;
      return;
    }
    b.tAct = rr(0.3, 0.8); b.hops = 0;                                 // nowhere to go just now: stand and look about
  }
  function flying(b, dt, t) {
    b.swayT = b.fPhase < 2 && b.perch?.sway ? 1 : 0; b.hYawT *= Math.exp(-dt * 6); b.hTiltT = 0; b.hNodT = 0; b.fluffT = b.sp ? 0.0012 : 0.0003; b.kPitch = 10;
    if (b.fPhase === 0) {                                               // turn to face the way out
      b.fT += dt; const u = Math.min(1, b.fT / b.fTurn), k = u * u * (3 - 2 * u);
      b.heading = b.fY0 + b.fDy * k; b.p.y = b.baseY + 0.007 * Math.sin(Math.PI * u) * Math.min(1, Math.abs(b.fDy)); b.crouchT = u < 0.75 ? 0.004 : 0.015;
      if (u >= 1) { b.p.y = b.baseY; b.heading = wrap(b.heading); b.fPhase = 1; b.fT = 0; }
      return;
    }
    if (b.fPhase === 1) {                                               // crouch
      b.fT += dt; b.crouchT = 0.016; b.pitchT = restPitch(b.perch) - 0.14; b.foldT = 0.8; b.tailPT = 0.3;
      if (b.fT >= (b.fAlarm ? 0.07 : 0.11)) { b.fPhase = 2; b.fT = 0; leaveGround(b); }
      return;
    }
    if (b.fPhase === 3) {                                               // down: a last flutter, then fold and settle
      b.fT += dt; b.p.copy(b.c3); b.rollT = 0; b.pitchT = restPitch(b.perch); b.kPitch = 12; b.legT = 1; b.tailFT = b.fT < 0.12 ? 0.6 : 0; b.tailPT = b.fT < 0.16 ? 0.35 : 0.1;
      b.ampT = b.fT < 0.09 ? 0.6 : 0; b.foldT = b.fT < 0.09 ? 0 : 1; b.crouchT = b.fT < 0.13 ? 0.016 : 0.008; b.swayT = b.perch?.sway ? 1 : 0;
      if (b.fT >= 0.34) settleDown(b);
      return;
    }
    // in the air
    b.fT += dt; const T = b.fDur, tau = Math.min(b.fT, T), ta = b.fTa, td = b.fTd;
    let s; if (tau < ta) { const x = tau / ta; s = b.fVc * ta * (x * x * x - x * x * x * x / 2); } else if (tau < T - td) s = b.fVc * (ta / 2 + tau - ta); else { const x = (T - tau) / td; s = b.fLen - b.fVc * td * (x * x * x - x * x * x * x / 2); }
    s = clamp(s, 0, b.fLen); const arc = b.arc; let k = b.fK; while (k < 63 && arc[k + 1] < s) k++; b.fK = k;
    const u = (k + (s - arc[k]) / Math.max(arc[k + 1] - arc[k], 1e-6)) / 64;
    bez(b.p, b.c0, b.c1, b.c2, b.c3, u); bezTan(v1, b.c0, b.c1, b.c2, b.c3, clamp(u, 0.02, 0.98));
    // small birds bound: a burst of wingbeats, then wings shut for a moment, rising and sinking as they go
    let beating = true, env = 0;
    if (b.fBound) { env = sstep(ta, ta + 0.3, tau) * sstep(T - td, T - td - 0.3, tau); const psi = ((tau - ta) / 0.46 + 0.1) % 1; b.p.y -= b.fAmp * Math.cos(6.2832 * psi) * env - b.fAmp * env * 0.3; beating = env < 0.5 || psi < 0.3 || psi > 0.72; }
    const hd = Math.hypot(v1.x, v1.z); if (hd > 1e-4) { const want = Math.atan2(v1.x, v1.z), d = wrap(want - b.heading) * (1 - Math.exp(-dt * 16)); b.heading += d; if (dt > 0) b.rollT = clamp(-d / dt * 0.2, -0.5, 0.5); }
    // the flare: body up, tail spread and down, to brake; onto flat ground or a stone it levels out again before the feet touch, so the tail clears
    const low = !b.dest || b.dest.low, ease = low ? sstep(T - 0.2, T - 0.05, tau) : 0, flare = sstep(T - td * 1.1, T - (low ? 0.17 : 0.04), tau) * (1 - 0.55 * ease), climb = Math.atan2(v1.y, hd);
    b.pitchT = clamp(0.12 + 0.6 * climb, -0.4, 0.75) * (1 - flare) + (low ? 0.8 : 0.92) * flare; if (ease > 0) b.kPitch = 16;
    b.ampT = beating ? 1 : 0; b.foldT = beating ? 0 : 1; b.beat = tau < ta ? 1.15 : 1 - 0.18 * flare;
    b.legT = tau > T - 0.26 ? 1 : 0; b.crouchT = 0.002; b.tailFT = Math.max(tau < ta ? 0.5 : 0.15, flare); b.tailPT = -0.45 * flare * (1 - ease) + 0.25 * ease;
    b.state = tau < ta + 0.05 ? 'takeoff' : tau > T - td ? 'land' : 'fly';
    if (b.fExit) b.visT = tau > T - 0.7 ? 0 : 1; else b.visT = 1;
    // a branch moves in the wind: let go of the old one's sway, then take up the new one's as the feet come down
    if (b.swNew && b.sway < 0.03) { b.sw0 = b.dest.sway[0]; b.sw1 = b.dest.sway[1]; b.sw2 = b.dest.sway[2]; b.swNew = false; }
    if (b.dest?.sway && !b.swNew && tau > T - 0.3) b.swayT = 1;
    if (b.fT >= T) arrive(b);
  }

  // ---- who is in the garden: none at night, two in the rain, four in the snow
  function present(b) {
    const n = look.night.value, r = season.rain.value, s = season.snow.value;
    b.nightOut = b.nightOut ? n > b.nightAt - 0.07 : n > b.nightAt;
    b.rainOut = b.i >= 2 && (b.rainOut ? r > 0.15 : r > 0.35); b.snowOut = b.i >= 4 && (b.snowOut ? s > 0.45 : s > 0.55);
    return !(b.nightOut || b.rainOut || b.snowOut);
  }
  function putDown(b) {                                                 // at the start: simply be somewhere suitable
    const like = LIKES[b.sp]; let best = null, bestW = 0;
    for (const pe of perches) { if (pe.taken >= 0 || pe.kind === 'basin' || pe.kind === 'shore') continue;
      let w = (like[pe.kind] ?? 0) * rr(0.3, 1); if (pe.kind === 'branch' && b.sp === 0 && season.blossom.value > 0.5 && pe.tree === 'cherry') w *= 7;
      if (season.rain.value > 0.35) w *= pe.shelter ? 4 : 0.001; if (pe.p.distanceTo(camNow) < 3.4) w = 0; if (w > bestW) { bestW = w; best = pe; } }
    const pa = patches[0];
    if (b.sp === 1 && pa && (b.i === 1 || b.i === 4) && season.rain.value < 0.35) for (let tries = 0; tries < 30; tries++) { const a = rnd() * 6.283, d = Math.sqrt(rnd()) * pa.r * 0.7, x = pa.x + Math.cos(a) * d, z = pa.z + Math.sin(a) * d;
      if (!groundOK(x, z) || birds.some(o => o !== b && Math.hypot(o.p.x - x, o.p.z - z) < 0.3)) continue;
      b.p.set(x, surfaceAt(x, z), z); b.patch = pa; pa.n++; b.perch = null; b.vis = b.visT = 1; b.heading = rnd() * 6.283; settleDown(b); return; }
    if (!best) { b.p.copy(b.exit); return; }
    b.perch = best; best.taken = b.i; b.p.copy(best.p); b.vis = b.visT = 1; b.heading = best.face !== null ? best.face + (rnd() < 0.5 && best.kind === 'branch' ? Math.PI : 0) : rnd() * 6.283;
    if (best.sway) { b.sw0 = best.sway[0]; b.sw1 = best.sway[1]; b.sw2 = best.sway[2]; b.sway = b.swayT = 1; }
    settleDown(b); b.tLeft = TEST === 2 ? rr(0.2, 1.2) : rr(2, 10) / HASTE; b.pitch = b.pitchT = restPitch(best);
  }
  camNow.copy(porch);                                                   // until the first frame says where the visitor really is
  for (const b of birds) { b.p.copy(b.exit); if (TEST !== 1 && present(b)) putDown(b); }

  // ---- ?birdtest=1: a row of fixed poses for a close look
  const FIXED = [
    { sp: 0, x: 1.6, yaw: 1.57, pitch: 0.5, fold: 1, leg: 1, crouch: 0.008 },                                             // white-eye perched, side on
    { sp: 1, x: 1.9, yaw: -1.57, pitch: 0.42, fold: 1, leg: 1, crouch: 0.009, hYaw: 0.9, tailP: 0.14, fluff: 0.0012 },    // sparrow, side on, looking at you
    { sp: 0, x: 2.2, yaw: 0.35, pitch: 0.5, fold: 1, leg: 1, crouch: 0.008, hTilt: 0.25 },                                // white-eye facing you
    { sp: 1, x: 2.5, yaw: 0.9, pitch: -0.5, hNod: -0.45, fold: 1, leg: 1, crouch: 0.012, tailP: 0.38, fluff: 0.0012 },    // sparrow pecking
    { sp: 1, x: 2.8, yaw: 1.57, up: 0.22, pitch: 0.15, flapA: 1.0, flapB: 0.4, fluff: 0.0012, tailF: 0.3 },               // sparrow in the air, wings up
    { sp: 0, x: 3.1, yaw: 2.3, up: 0.22, pitch: 0.1, flapA: -0.6, flapB: -0.4 },                                          // white-eye in the air, wings down
    { sp: 1, x: 3.4, yaw: -2.4, pitch: 0.5, fold: 1, leg: 1, crouch: 0.015, fluff: 0.0036, hYaw: 0.6 },                   // sparrow fluffed up (winter)
  ];
  function writeFixed() {
    birds.forEach((b, i) => { const f = FIXED[i % FIXED.length], o = i * STRIDE, z = 8.5, y = surfaceAt(f.x, z) + (f.up ?? 0), pitch = f.pitch ?? 0;
      b.sp = f.sp; b.p.set(f.x, y, z); b.heading = f.yaw; b.state = 'test'; b.vis = 1;
      inst.set([f.x, y, z, f.yaw, f.sp ? 1.12 : 0.94, pitch, 0, f.crouch ?? 0, f.flapA ?? 0, f.flapB ?? 0, f.fold ?? 0, f.leg ?? 0,
        -pitch * (pitch > 0 ? 0.82 : 0.25), f.hYaw ?? 0, f.hNod ?? 0, f.hTilt ?? 0, f.tailP ?? 0, f.tailF ?? 0, f.fluff ?? 0, f.sp, 0, 0, 4, 0], o); b.size = f.sp ? 1.12 : 0.94; shade(b); });
    instBuf.needsUpdate = true; blobBuf.needsUpdate = true;
  }
  if (TEST === 1) writeFixed();

  const chase = (cur, goal, rate, dt) => cur + (goal - cur) * (1 - Math.exp(-rate * dt));
  /** dt, t seconds; wind 0..1.5; cam: the camera's position (they keep their distance) */
  function update(dt, t, wind = 0, cam = null) {
    if (cam) camNow.copy(cam);
    if (TEST === 1) { for (const b of birds) shade(b); blobBuf.needsUpdate = true; return; }
    if (!(dt > 0)) return;
    for (let i = 0; i < COUNT; i++) {
      const b = birds[i], here = present(b), still = b.state === 'perch' || b.state === 'look' || b.state === 'preen' || b.state === 'drink' || b.state === 'peck';
      if (b.state === 'away') {
        if (here) { b.waitGo += dt; if (b.waitGo > 1.5 + b.i * 1.3) { b.vis = 0; b.fold = 0; b.leg = 0; b.amp = 1; b.pitch = 0.1; b.sway = 0; if (decideFrom(b)) b.waitGo = 0; else b.waitGo -= 1; } } else b.waitGo = 0;
      } else if (!here && still && !b.turning) { b.waitGo += dt; if (b.waitGo > 0.4 + ((b.i * 5) % COUNT) * 0.9) { if (launch(b, b.exit, null, null, { exit: true })) b.waitGo = 0; else b.waitGo -= 0.5; } }
      else if (here) b.waitGo = 0;
      // the visitor too close, or a neighbour gone up in alarm
      if (still && here && b.alarmIn < 0 && b.p.distanceTo(camNow) < (b.sp ? 2.2 : 2.4)) b.alarmIn = 0;
      if (b.alarmIn >= 0) { b.alarmIn -= dt; if (b.alarmIn < 0 && still && !b.turning) { if (decide(b, true) || decide(b, false)) startle(b); else b.alarmIn = 0.3; } else if (b.alarmIn < 0 && !still) b.alarmIn = -1; }

      switch (b.state) {
        case 'perch': case 'preen': case 'drink': perched(b, dt, t, wind); if (b.state === 'perch' && b.tLeft <= 0 && !b.turning && here) { if (!decide(b)) b.tLeft = rr(1, 3); } break;
        case 'look': case 'hop': case 'peck': onGround(b, dt, t); if (b.state === 'look' && b.act === 0 && b.groundFor <= 0 && !b.turning && here) { if (!decide(b)) b.groundFor = rr(2, 5); } break;
        case 'takeoff': case 'fly': case 'land': flying(b, dt, t); break;
      }
      // every pose value follows its target; nothing is set outright
      b.pitch = chase(b.pitch, b.pitchT, b.kPitch, dt); b.roll = chase(b.roll, b.rollT, 9, dt); b.crouch = chase(b.crouch, b.crouchT, 26, dt);
      b.fold = chase(b.fold, b.foldT, 30, dt); b.leg = chase(b.leg, b.legT, 14, dt); b.fluff = chase(b.fluff, b.fluffT, 6, dt);
      b.tailP = chase(b.tailP, b.tailPT, 24, dt); b.tailF = chase(b.tailF, b.tailFT, 12, dt); b.amp = chase(b.amp, b.ampT, 26, dt);
      b.hYaw = chase(b.hYaw, b.hYawT, 30, dt); b.hNod = chase(b.hNod, b.hNodT, 22, dt); b.hTilt = chase(b.hTilt, b.hTiltT, 20, dt);
      b.sway = chase(b.sway, b.swayT, 10, dt); b.vis = chase(b.vis, b.state === 'away' ? 0 : b.visT, 5, dt);
      b.phase += dt * 6.2832 * b.freq * b.beat; if (b.phase > 6283.2) b.phase -= 6283.2;
      const sw = Math.sin(b.phase), up = Math.max(0, Math.cos(b.phase)), o = i * STRIDE;
      inst[o] = b.p.x; inst[o + 1] = b.p.y; inst[o + 2] = b.p.z; inst[o + 3] = b.heading;
      inst[o + 4] = b.size * b.vis; inst[o + 5] = b.pitch; inst[o + 6] = b.roll; inst[o + 7] = b.crouch;
      inst[o + 8] = b.amp * (0.14 + 0.98 * sw); inst[o + 9] = b.amp * 0.5 * Math.sin(b.phase - 1.1); inst[o + 10] = b.fold + (1 - b.fold) * 0.3 * up * b.amp; inst[o + 11] = b.leg;
      inst[o + 12] = -b.pitch * (b.pitch > 0 ? 0.82 : 0.25); inst[o + 13] = b.hYaw; inst[o + 14] = b.hNod; inst[o + 15] = b.hTilt;
      inst[o + 16] = b.tailP; inst[o + 17] = b.tailF; inst[o + 18] = b.fluff; inst[o + 19] = b.sp;
      inst[o + 20] = b.sw0; inst[o + 21] = b.sw1; inst[o + 22] = b.sw2; inst[o + 23] = b.sway;
      shade(b);
    }
    instBuf.needsUpdate = true; blobBuf.needsUpdate = true;
  }
  /** The dark patch under bird b: darkest under the body, drawn out down-sun, softer and larger as the bird rises; none on a branch, a rail or over water. */
  function shade(b) {
    const o = b.i * 8; blob[o + 6] = 0;
    if (b.vis < 0.02 || (b.perch && !b.perch.low) || heightAt(b.p.x, b.p.z) < waterY) return;
    const h = Math.max(0, b.p.y - surfaceAt(b.p.x, b.p.z)); if (h > 0.45) return;
    const sun = look.sunDir.value, hl = Math.max(Math.hypot(sun.x, sun.z), 1e-3), slant = 1 / Math.max(sun.y / hl, 0.28), rain = season.rain.value, grow = 1 + 2.5 * h;
    const half = (0.05 + 0.022 * Math.min(slant, 1.7) * (1 - rain)) * b.size * grow, wide = 0.042 * b.size * grow, far = 0.55 * half + h * Math.min(slant, 2.5);
    const x = b.p.x - sun.x / hl * far, z = b.p.z - sun.z / hl * far, e = 0.04, ground = heightAt(x, z), stone = topAt(x, z) > ground - 0.002, f = 1 - h / 0.45;
    // moss.js piles 2 cm of moss on the ground within a few metres of the camera: lie on top of that, not under it
    const lift = stone ? 0.004 : 0.005 + 0.018 * sstep(5.3, 3.0, Math.hypot(x - camNow.x, z - camNow.z));
    blob[o] = x; blob[o + 1] = Math.max(ground, topAt(x, z)) + lift; blob[o + 2] = z; blob[o + 3] = wide; blob[o + 7] = half / wide;
    blob[o + 4] = clamp((surfaceAt(x + e, z) - surfaceAt(x - e, z)) / (2 * e), -0.6, 0.6); blob[o + 5] = clamp((surfaceAt(x, z + e) - surfaceAt(x, z - e)) / (2 * e), -0.6, 0.6);
    blob[o + 6] = 0.66 * f * f * b.vis * (1 - 0.45 * rain) * clamp(1.3 - look.night.value * 2, 0, 1);
  }
  /** Back from beyond the fence: pick somewhere and fly in from the bird's way out. */
  function decideFrom(b) {
    b.p.copy(b.exit); b.perch = null; b.patch = null;
    const like = LIKES[b.sp], rain = season.rain.value > 0.35; let best = null, bestW = 0;
    for (const pe of perches) { if (pe.taken >= 0) continue; let w = (pe.kind === 'branch' ? 1 : (like[pe.kind] ?? 0) * (b.sp ? 1.5 : 0.2)) * rr(0.2, 1);
      if (pe.kind === 'basin' || pe.kind === 'shore' || pe.p.distanceTo(camNow) < 4) w = 0; if (rain) w *= pe.shelter ? 4 : 0.02; if (pe.kind === 'branch' && b.sp === 0 && season.blossom.value > 0.5 && pe.tree === 'cherry') w *= 5;
      if (w > bestW) { bestW = w; best = pe; } }
    if (!best) return false;
    b.visT = 1; return launch(b, best.p, best, null, { instant: true });
  }
  if (TEST !== 1) { for (const b of birds) if (b.state !== 'away') { b.vis = 1; } update(1e-4, 0, 0, null); }
  return { update, list: birds, perches, patches, mesh, shadows: blobs };
}
