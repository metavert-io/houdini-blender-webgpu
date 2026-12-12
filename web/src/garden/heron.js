// Japanese garden — the grey heron (aosagi) that wades the pond's shallows. One skinned mesh from Blender (heron.glb,
// pipeline/blender/garden_heron.py) on 31 bones, and every bone is placed here, on the CPU, every frame. The bones are taken
// out of their hierarchy and kept flat, in world space: each one gets "where its joint is" and "how it is turned from its
// rest pose", which is exactly what the solvers below produce.
//
// Legs. A foot that is down is a foothold: a point on the pond's bed (ctx.bedAt: the ground or the pebbles lying on it), the
// bed's slope there, and a bearing. The foot joint is put on it and stays there, to the bit, until that foot is lifted. The
// body is then placed over the feet (never further from a foothold than a leg can reach), and each leg is solved from its
// hip to its foot joint: the thigh takes an angle that follows how folded the leg is, and the shank and tarsus are the two
// bones of an analytic two-bone solve whose bend (the ankle, a bird's "backward knee") always points behind. Toes are
// hinged at the foot joint and each is tipped until its tip meets the bed.
//
// Neck. Six bones solved by FABRIK from the shoulders to where the skull should be, started every frame from a drawn
// posture (the resting S, alert, stalking, flying ...) so the answer is a steady function of the target, with a limit on
// the bend at every joint. The head then looks along the gaze, and the twist between body and head is shared down the neck.
//
// Life. It stands still for long spells, looks about, follows a koi that passes, now and then stalks and stabs at the
// water. It walks by lifting one foot, carrying it low over the water and setting it on a foothold chosen by sampling the
// bed, while the other stays put. At about 6 m from you it stands tall and watches you; at 3 m, or on scare(), it crouches,
// opens its wings and leaves over the north fence; a minute or two later it comes back and lands with its legs reaching for
// the bed. It is away at night.
//
// ?herontest=1  calm: never minds the visitor      2  restless: walks and strikes without the long waits
//           3  takes off and comes back over and over (and never minds the visitor)      &heronat=x,z  start (and land) near there
import * as THREE from 'three/webgpu';
import { attribute, float, vec3, mix, smoothstep, positionWorld, normalWorld } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { look, season } from './env.js';
import { caustics } from './water.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
const chase = (cur, goal, rate, dt) => cur + (goal - cur) * (1 - Math.exp(-rate * dt));
const RAD = Math.PI / 180;
const DEPTH_MIN = 0.03, DEPTH_MAX = 0.22;                              // the water it will stand in
const ALERT_AT = 6.0, ALERT_OFF = 7.2, FLEE_AT = 3.0, LAND_CLEAR = 8.0;   // metres from the visitor
// neck postures: the bearing of each of the six neck bones above the horizon, shoulders first, in the plane the bird faces
const POSTURE = {
  rest: [38, 78, 124, 150, 106, 62], hunch: [22, 68, 158, 166, 112, 52], alert: [76, 84, 91, 93, 88, 80], walk: [44, 66, 108, 114, 84, 58],
  stalk: [20, 32, 60, 58, 32, 12], reach: [14, 16, 22, 20, 12, 4], fly: [30, 96, 170, 186, 110, 20],
};

export async function makeHeron(scene, url, ctx = {}) {
  const { bedAt, heightAt, shoreAt, water, waterY = 0, stones = [], koi = null, layout: L = {}, meta = {}, packs = {} } = ctx;
  if (!bedAt || !water) return null;
  const Q = new URLSearchParams(location.search), TEST = parseInt(Q.get('herontest') || '0', 10) || 0;
  const AT = Q.get('heronat') ? Q.get('heronat').split(',').map(Number) : null, CALM = TEST > 0;
  let gltf; try { gltf = await new GLTFLoader().loadAsync(url); } catch { return null; }
  let mesh = null; gltf.scene.traverse(o => { if (o.isSkinnedMesh && !mesh) mesh = o; });
  if (!mesh || !mesh.skeleton) { console.warn('heron: heron.glb has no skinned mesh'); return null; }
  const RIG = (() => { try { return JSON.parse(mesh.userData.rig); } catch { return null; } })();
  if (!RIG) { console.warn('heron: heron.glb lacks its rig notes'); return null; }

  // ================================================================ the mesh, its material, its bones
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, metalness: 0, side: THREE.DoubleSide });
  { const g = mesh.geometry, col = attribute(g.attributes._col ? '_col' : '_COL', 'vec3'), gloss = attribute(g.attributes._gloss ? '_gloss' : '_GLOSS', 'float');
    mat.colorNode = col.mul(mix(float(1), caustics(positionWorld), smoothstep(-0.1, 0.6, normalWorld.y)));     // under water the ripples' light plays over the legs as over the bed
    mat.roughnessNode = mix(mix(float(0.82), float(0.42), smoothstep(0.5, 1.0, gloss)), float(0.12), smoothstep(1.5, 2.0, gloss)); }
  mesh.material = mat; mesh.removeFromParent(); mesh.position.set(0, 0, 0); mesh.quaternion.identity(); mesh.scale.set(1, 1, 1); mesh.updateMatrixWorld(true);
  mesh.frustumCulled = false; mesh.castShadow = true; mesh.receiveShadow = true; mesh.name = 'heron';
  const rigRoot = new THREE.Group(); rigRoot.name = 'heron_bones';
  const B = {};                                                          // by name: the bone, its joint at rest, its rest turn
  mesh.skeleton.bones.forEach((b, i) => {
    const m = new THREE.Matrix4().copy(mesh.skeleton.boneInverses[i]).invert(), p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3(); m.decompose(p, q, s);
    B[b.name] = { bone: b, rest: p, q0: q };
  });
  for (const k in B) { const b = B[k].bone; rigRoot.add(b); b.position.copy(B[k].rest); b.quaternion.copy(B[k].q0); b.scale.set(1, 1, 1); }
  const NEED = ['body', 'head', 'tail', 'neck1', 'neck6', 'thigh_L', 'shank_R', 'tarsus_L', 'foot_R', 'toeM_L', 'wingA_L', 'wingC_R'];
  if (NEED.some(n => !B[n])) { console.warn('heron: bones missing', NEED.filter(n => !B[n])); return null; }
  scene.add(rigRoot, mesh);
  const set = (b, q, p) => { b.bone.position.copy(p); b.bone.quaternion.multiplyQuaternions(q, b.q0); };

  // ---- measurements, all from the rest pose (the page's axes: x across, y up, z forward; +x is the bird's left)
  const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), X = V(1, 0, 0), Y = V(0, 1, 0), Z = V(0, 0, 1);
  const HIP0 = B.body.rest, PITCH0 = RIG.pitch0, SOLE = RIG.sole;
  const U0 = V(0, Math.sin(PITCH0), Math.cos(PITCH0)), W0 = V(0, Math.cos(PITCH0), -Math.sin(PITCH0));      // along the body; its dorsal side
  const NECK = [1, 2, 3, 4, 5, 6].map(k => B['neck' + k]), NSEG = RIG.neck_seg, NN = NECK.length;
  const ND0 = V().subVectors(B.neck2.rest, B.neck1.rest).normalize();
  const BILL0 = V(...RIG.bill_tip).sub(B.head.rest), HF0 = BILL0.clone().normalize(), HV0 = V().crossVectors(HF0, X).normalize();           // head: along the bill, and up
  const qHeadRestInv = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(X, HV0, HF0)).invert();
  const legs = [1, -1].map(side => {
    const sx = side > 0 ? '_L' : '_R', thigh = B['thigh' + sx], shank = B['shank' + sx], tarsus = B['tarsus' + sx], foot = B['foot' + sx];
    const frameInv = (a, b) => { const d = V().subVectors(b, a).normalize(), n = X.clone().addScaledVector(d, -d.x).normalize();
      return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(d, n, V().crossVectors(d, n))).invert(); };
    const toes = Object.entries(RIG.toes).map(([name, [bearing, len]]) => ({ b: B[name + sx], a: bearing * RAD * side, len, hind: Math.abs(bearing) > 90, tilt: 0 }));
    return { side, thigh, shank, tarsus, foot, toes, a: thigh.rest.distanceTo(shank.rest), b: shank.rest.distanceTo(tarsus.rest), c: tarsus.rest.distanceTo(foot.rest),
      fi: [frameInv(thigh.rest, shank.rest), frameInv(shank.rest, tarsus.rest), frameInv(tarsus.rest, foot.rest)],
      hip: V(), knee: V(), ankle: V(), n: V(), dir: V(0, -1, 0) };
  });
  const LEG = legs[0], LTOT = LEG.a + LEG.b + LEG.c, REACH = LTOT * 0.972, STAND = LEG.thigh.rest.y - LEG.foot.rest.y;      // how high the hips stand over the foot joints
  const RATIO0 = LEG.thigh.rest.distanceTo(LEG.foot.rest) / LTOT;
  const PHI0 = (() => { const e = V().subVectors(LEG.foot.rest, LEG.thigh.rest).normalize(), k = V().subVectors(LEG.shank.rest, LEG.thigh.rest); return Math.acos(clamp(k.dot(e) / LEG.a, -1, 1)); })();
  const TRACK = 0.076, FOOT_FWD = LEG.foot.rest.z - HIP0.z;             // feet this far apart across; foot joints this far ahead of the hips
  const wings = [1, -1].map(side => { const sx = side > 0 ? '_L' : '_R'; return { side, A: B['wingA' + sx], Bn: B['wingB' + sx], C: B['wingC' + sx] }; });

  // ================================================================ where it may wade
  let seed = 4721; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296), rr = (a, b) => a + (b - a) * rnd();
  const WB = water.bounds, CELL = 0.1, gw = Math.ceil((WB.x1 - WB.x0) / CELL), gd = Math.ceil((WB.z1 - WB.z0) / CELL);
  const blocked = new Uint8Array(gw * gd), ok = new Uint8Array(gw * gd), core = new Uint8Array(gw * gd), comp = new Int16Array(gw * gd).fill(-1), dist = new Int32Array(gw * gd);
  const cellOf = (x, z) => { const i = Math.floor((x - WB.x0) / CELL), j = Math.floor((z - WB.z0) / CELL); return i < 0 || j < 0 || i >= gw || j >= gd ? -1 : j * gw + i; };
  const cellX = k => WB.x0 + (k % gw + 0.5) * CELL, cellZ = k => WB.z0 + (Math.floor(k / gw) + 0.5) * CELL;
  const depthAt = (x, z) => waterY - bedAt(x, z);
  const blockDisc = (x, z, r) => { for (let dz = -r; dz <= r + 1e-6; dz += CELL / 2) for (let dx = -r; dx <= r + 1e-6; dx += CELL / 2) if (dx * dx + dz * dz <= r * r + 1e-6) { const k = cellOf(x + dx, z + dz); if (k >= 0) blocked[k] = 1; } };
  const pads = [];                                                      // lily pads: x, z, radius
  { const li = packs.lily_pads?.inst; if (li) for (let i = 0; i + 5 < li.length; i += 6) pads.push([li[i], li[i + 2], 0.115 * li[i + 3] + 0.05]); }
  for (const s of stones) blockDisc(s.x, s.z, s.r + 0.2);
  for (const p of pads) blockDisc(p[0], p[1], p[2] + 0.03);
  { const P = packs.stones?.P; if (P) for (let i = 0; i < P.length; i += 3) { const x = P[i], y = P[i + 1], z = P[i + 2]; if (x < WB.x0 || x > WB.x1 || z < WB.z0 || z > WB.z1 || y < waterY - 0.3) continue;
      if (y > bedAt(x, z) + 0.03 && bedAt(x, z) < waterY) blockDisc(x, z, 0.14); } }                              // any stone that stands in or leans over the water
  { const P = packs.blades?.P; if (P) for (let i = 0; i < P.length; i += 3) { const x = P[i], y = P[i + 1], z = P[i + 2]; if (y > waterY + 0.03 || x < WB.x0 || x > WB.x1 || z < WB.z0 || z > WB.z1) continue;
      const k = cellOf(x, z); if (k >= 0 && bedAt(x, z) < waterY - 0.01) blockDisc(x, z, 0.08); } }               // iris clumps growing in the shallows
  if (L.bridge) { const a = L.bridge.a, b = L.bridge.b; for (let u = -0.15; u <= 1.15; u += 0.03) blockDisc(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, 1.0); }
  const sm = meta.stream?.map, inStream = (x, z) => !!sm && x > sm.x0 - 0.3 && z < sm.z0 + sm.h * sm.cell + 0.3 && x < sm.x0 + sm.w * sm.cell + 0.3;     // where the stream has its own water
  const standable = (x, z) => { const d = depthAt(x, z); return d >= DEPTH_MIN + 0.004 && d <= DEPTH_MAX - 0.004 && water.inPond(x, z) && (!shoreAt || shoreAt(x, z) < -0.04) && !inStream(x, z); };
  for (let k = 0; k < gw * gd; k++) ok[k] = !blocked[k] && standable(cellX(k), cellZ(k)) ? 1 : 0;
  for (let j = 1; j < gd - 1; j++) for (let i = 1; i < gw - 1; i++) { const k = j * gw + i; let all = ok[k];
    for (let b = -1; b <= 1 && all; b++) for (let a = -1; a <= 1; a++) if (!ok[k + b * gw + a]) { all = 0; break; }
    core[k] = all; }                                                     // room for both feet and the toes all round
  const VZ = L.veranda?.z ?? 11;                                        // the veranda's side of the garden is +z
  // what hides a standing heron from someone on the veranda: the taller stones and the lantern
  const EYE = V((L.veranda ? (L.veranda.xmin + L.veranda.xmax) / 2 : 1) + 2.6, 1.5, VZ + 1.5), screens = (meta.stones?.rocks ?? []).filter(r => r.top > waterY + 0.4).map(r => [r.x, r.z, 0.45 * r.size + 0.1, r.top]);
  if (L.lantern) screens.push([L.lantern.x, L.lantern.z, 0.35, 1.0]);
  const seenAt = (x, z) => { const dx = x - EYE.x, dz = z - EYE.z, l2 = dx * dx + dz * dz;
    for (const s of screens) { const u = ((s[0] - EYE.x) * dx + (s[1] - EYE.z) * dz) / l2; if (u <= 0.05 || u >= 0.98) continue; const px = EYE.x + dx * u - s[0], pz = EYE.z + dz * u - s[1];
      if (px * px + pz * pz < s[2] * s[2] && EYE.y + (0.5 - EYE.y) * u < s[3]) return false; }
    return true; };
  // how much it likes to be at each cell: rather the far side than the veranda's, rather a hand deep, rather in view than behind a stone
  const pref = new Float32Array(gw * gd);
  for (let k = 0; k < gw * gd; k++) if (core[k]) { const x = cellX(k), z = cellZ(k), d = depthAt(x, z); pref[k] = (0.25 + sstep(2.2, -2.6, z)) * (0.4 + 0.6 * sstep(0.03, 0.09, d) * sstep(0.22, 0.15, d)) * (seenAt(x, z) ? 1 : 0.35); }
  const prefAt = k => pref[k];
  const comps = [];                                                     // connected patches of shallows
  for (let k0 = 0; k0 < gw * gd; k0++) if (core[k0] && comp[k0] < 0) {
    const id = comps.length, st = [k0], cells = []; comp[k0] = id; let w = 0;
    while (st.length) { const k = st.pop(); cells.push(k); w += prefAt(k); const i = k % gw, j = Math.floor(k / gw);
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const i2 = i + a, j2 = j + b; if (i2 < 0 || j2 < 0 || i2 >= gw || j2 >= gd) continue; const k2 = j2 * gw + i2; if (core[k2] && comp[k2] < 0) { comp[k2] = id; st.push(k2); } } }
    comps.push({ id, cells, w });
  }
  if (!comps.length) { console.warn('heron: no shallows to wade in'); mesh.visible = false; return null; }
  comps.sort((a, b) => b.w - a.w);
  // how much room there is round each cell: steps (of 10 a cell, 14 on the diagonal) to the edge of the shallows, up to 60
  const room = new Uint8Array(gw * gd);
  { for (let k = 0; k < gw * gd; k++) room[k] = core[k] ? 60 : 0;
    const relax = (k, k2, c) => { if (room[k2] + c < room[k]) room[k] = room[k2] + c; };
    for (let j = 1; j < gd - 1; j++) for (let i = 1; i < gw - 1; i++) { const k = j * gw + i; if (!core[k]) continue; relax(k, k - 1, 10); relax(k, k - gw, 10); relax(k, k - gw - 1, 14); relax(k, k - gw + 1, 14); }
    for (let j = gd - 2; j >= 1; j--) for (let i = gw - 2; i >= 1; i--) { const k = j * gw + i; if (!core[k]) continue; relax(k, k + 1, 10); relax(k, k + gw, 10); relax(k, k + gw + 1, 14); relax(k, k + gw - 1, 14); } }
  const heap = [];
  /** The way through the shallows from cell k0 to cell k1 (both in one patch), keeping to the middle of the band: a list of points, or null. */
  function route(k0, k1) {
    if (k0 < 0 || k1 < 0 || comp[k0] !== comp[k1] || comp[k0] < 0) return null;
    dist.fill(-1); heap.length = 0; const push = (d, k) => { let i = heap.length; heap.push([d, k]); while (i > 0) { const p = (i - 1) >> 1; if (heap[p][0] <= d) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } };
    const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === i) break; [heap[m], heap[i]] = [heap[i], heap[m]]; i = m; } } return top; };
    push(0, k1); const done = new Uint8Array(gw * gd), best = dist; best[k1] = 0;
    while (heap.length) { const [d, k] = pop(); if (done[k]) continue; done[k] = 1; if (k === k0) break; const i = k % gw, j = Math.floor(k / gw);
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { if (!a && !b) continue; const i2 = i + a, j2 = j + b; if (i2 < 0 || j2 < 0 || i2 >= gw || j2 >= gd) continue;
        const k2 = j2 * gw + i2; if (!core[k2] || done[k2]) continue; const nd = d + Math.round((a && b ? 14 : 10) * (1 + 22 / (room[k2] + 4))); if (best[k2] < 0 || nd < best[k2]) { best[k2] = nd; push(nd, k2); } } }
    if (!done[k0]) return null;
    const out = []; let k = k0;
    for (let guard = 0; guard < 4000 && k !== k1; guard++) { const i = k % gw, j = Math.floor(k / gw); let nb = -1, bd = best[k];
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const i2 = i + a, j2 = j + b; if (i2 < 0 || j2 < 0 || i2 >= gw || j2 >= gd) continue; const k2 = j2 * gw + i2; if (done[k2] && best[k2] < bd) { bd = best[k2]; nb = k2; } }
      if (nb < 0) break; k = nb; out.push([cellX(k), cellZ(k)]); }
    return out;
  }
  /** The nearest cell of the shallows to (x, z) that the body may stand over. */
  function nearestCore(x, z, maxR = 1.2) { let best = -1, bd = maxR * maxR; const i0 = Math.floor((x - WB.x0) / CELL), j0 = Math.floor((z - WB.z0) / CELL), R = Math.ceil(maxR / CELL);
    for (let j = Math.max(0, j0 - R); j <= Math.min(gd - 1, j0 + R); j++) for (let i = Math.max(0, i0 - R); i <= Math.min(gw - 1, i0 + R); i++) { const k = j * gw + i; if (!core[k]) continue;
      const d = (cellX(k) - x) ** 2 + (cellZ(k) - z) ** 2; if (d < bd) { bd = d; best = k; } }
    return best; }

  // ================================================================ footholds
  const tA = V(), tB = V(), tC = V(), tD = V(), tE = V(), tF = V(), tG = V(), tH = V(), hA = V(), hB = V(), qH = new THREE.Quaternion(), qA = new THREE.Quaternion(), qB = new THREE.Quaternion(), qC = new THREE.Quaternion(), m4 = new THREE.Matrix4();
  const fwdOf = (yaw, out) => out.set(Math.sin(yaw), 0, Math.cos(yaw)), leftOf = (yaw, out) => out.set(Math.cos(yaw), 0, -Math.sin(yaw));
  /** Is (x, z) a place to set a foot? In the band of depth, clear of stones, pads and reeds, and fairly even under the toes. */
  function footOK(x, z) {
    const k = cellOf(x, z); if (k < 0 || !ok[k]) return false;
    const h = bedAt(x, z), d = waterY - h; if (d < DEPTH_MIN || d > DEPTH_MAX) return false;
    for (const s of stones) if ((x - s.x) ** 2 + (z - s.z) ** 2 < (s.r + 0.1) ** 2) return false;
    for (const p of pads) if ((x - p[0]) ** 2 + (z - p[1]) ** 2 < p[2] * p[2]) return false;
    const e = 0.05; return Math.max(Math.abs(bedAt(x + e, z) - h), Math.abs(bedAt(x - e, z) - h), Math.abs(bedAt(x, z + e) - h), Math.abs(bedAt(x, z - e) - h)) < 0.04;
  }
  /** A foothold at (x, z) for a foot of leg `leg` pointing along `yaw`: the point on the bed, the bed's slope, and how far each toe tips to meet it. */
  function makeHold(leg, x, z, yaw) {
    const y = bedAt(x, z), e = 0.035, gx = clamp((bedAt(x + e, z) - bedAt(x - e, z)) / (2 * e), -0.36, 0.36), gz = clamp((bedAt(x, z + e) - bedAt(x, z - e)) / (2 * e), -0.36, 0.36);
    const h = { p: V(x, y, z), n: V(-gx, 1, -gz).normalize(), yaw, tilt: [0, 0, 0, 0] };
    const l = tA.crossVectors(h.n, fwdOf(yaw, tB)).normalize(), f = tB.crossVectors(l, h.n);
    leg.toes.forEach((t, i) => { const wx = x + (l.x * Math.sin(t.a) + f.x * Math.cos(t.a)) * t.len, wz = z + (l.z * Math.sin(t.a) + f.z * Math.cos(t.a)) * t.len, wy = y + (l.y * Math.sin(t.a) + f.y * Math.cos(t.a)) * t.len;
      h.tilt[i] = -Math.asin(clamp((bedAt(wx, wz) - wy) / t.len, -0.42, 0.42)); });
    return h;
  }

  // ================================================================ state
  const feet = legs.map(leg => ({ leg, side: leg.side, planted: true, hold: null, from: null, to: null, tau: 0, dur: 1.2, p: V(), q: new THREE.Quaternion(), droop: 0, close: 0, ext: 0,
    wasUnder: true, freeT: 0, freeFrom: V(), tilt: [0, 0, 0, 0] }));
  const body = { p: V(), yaw: 0, pitch: PITCH0, roll: 0, q: new THREE.Quaternion(), lat: V(), fwd: V(), crouch: 0, pitchT: PITCH0, crouchT: 0, lean: 0, leanT: 0, placed: false };
  const neck = { ang: POSTURE.rest.map(a => a * RAD), goal: 'rest', rate: 3, p: Array.from({ length: NN + 1 }, () => V()), gaze: V(0, 0, 1), gazeT: V(0, 0, 1), headQ: new THREE.Quaternion(), tip: V(),
    gYaw: 0, gPitch: -0.1, gFast: false, lookYaw: 0, lookPitch: -0.12, tLook: 2, off: V(), offT: V(), ik: 0, ikT: 0, target: V(), koi: null, tKoi: 0, koiFor: 0, koiRest: rr(2, 5), tilt: 0 };
  const wing = { open: 0, openT: 0, psi: 0, amp: 0, ampT: 0, freq: 2.5, mean: 0.15 };
  const S = { mode: 'away', t: 0, tMode: 0, tStand: rr(6, 14), tStrike: rr(25, 50), alert: false, tAlert: 0, patience: rr(7, 13), wary: false, steps: 0, route: null, goal: -1, swing: null, pause: 0, scared: false, awayFor: 0,
    strike: null, fly: null, visible: false, home: comps[0], dVis: 99, events: { steps: 0, strikes: 0, takeoffs: 0, landings: 0, pokes: 0 }, stretch: 0, bob: 0 };
  const visitor = V(0, -99, 0);
  const poke = (x, z, a, r) => { if (water.inPond(x, z)) { water.poke(x, z, a, r); S.events.pokes++; } };

  // ================================================================ the body, over the feet
  function orient() {                                                    // body.q from yaw, roll, pitch; and the axes that go with it
    qA.setFromAxisAngle(Y, body.yaw); qB.setFromAxisAngle(Z, body.roll); qC.setFromAxisAngle(X, PITCH0 - body.pitch);
    body.q.copy(qA).multiply(qB).multiply(qC); body.lat.copy(X).applyQuaternion(qA.multiply(qB)); fwdOf(body.yaw, body.fwd);
  }
  const bodyPt = (rest, out) => out.subVectors(rest, HIP0).applyQuaternion(body.q).add(body.p);
  /** Keep the hips within a leg's reach of every foot that is down (and of a foot in the air, which must not be left behind). */
  function holdHips() {
    for (let it = 0; it < 4; it++) { let moved = false;
      for (const f of feet) { bodyPt(f.leg.thigh.rest, tA); tB.subVectors(tA, f.p); const d = tB.length();
        if (d > REACH && (f.planted || S.mode === 'walk' || S.mode === 'stand')) { body.p.addScaledVector(tB, -(d - REACH) / d); moved = true; } }
      if (!moved) break; }
  }
  /** Where the hips want to be when the bird stands on its feet: over them (leaning to the one that carries the weight), as high as the legs like. */
  function standTarget(out, wSwing = 0.5) {
    const a = feet[0], b = feet[1], sw = S.swing; let wa = 0.5, wb = 0.5;
    if (sw) { const k = sw === a ? wSwing : 1 - wSwing; wa = k; wb = 1 - k; }
    out.set(a.p.x * wa + b.p.x * wb, 0, a.p.z * wa + b.p.z * wb).addScaledVector(body.fwd, -FOOT_FWD + body.lean);
    const ya = a.planted ? a.p.y : a.hold.p.y + SOLE, yb = b.planted ? b.p.y : b.hold.p.y + SOLE;
    out.y = (sw ? (sw === a ? yb : ya) * 0.7 + (sw === a ? ya : yb) * 0.3 : (ya + yb) / 2) + STAND - body.crouch;
    return out;
  }

  // ================================================================ legs
  /** Solve one leg from its hip to the foot joint at f.p (a free foot out of reach is brought back to what the leg can do). */
  function solveLeg(f) {
    const g = f.leg, H = bodyPt(g.thigh.rest, g.hip), e1 = tA.subVectors(f.p, H); let d = e1.length();
    if (d > LTOT * 0.985) { if (f.planted) S.stretch = Math.max(S.stretch, d - LTOT * 0.985); else { f.p.copy(H).addScaledVector(e1, LTOT * 0.985 / d); d = LTOT * 0.985; } }
    if (d < 0.1) { d = 0.1; if (!f.planted) f.p.copy(H).addScaledVector(e1.lengthSq() > 1e-9 ? e1.normalize() : e1.set(0, -1, 0), d); }
    e1.subVectors(f.p, H).normalize(); g.dir.copy(e1);
    const n = g.n.copy(body.lat).addScaledVector(e1, -body.lat.dot(e1)).normalize(), e2 = tB.crossVectors(e1, n);
    // the thigh: further forward the more the leg is folded, and never so far that shank and tarsus could not reach the foot
    const bc = (g.b + g.c) * 0.996, phiMax = Math.acos(clamp((g.a * g.a + d * d - bc * bc) / (2 * g.a * d), -1, 1)), lo = Math.abs(g.b - g.c) + 0.01;
    const phiMin = d < g.a + lo ? Math.acos(clamp((g.a * g.a + d * d - lo * lo) / (2 * g.a * d), -1, 1)) : 0;
    const phi = clamp(PHI0 + (RATIO0 - d / LTOT) * 1.9, Math.min(phiMin + 0.02, phiMax), phiMax);
    const K = g.knee.copy(H).addScaledVector(e1, g.a * Math.cos(phi)).addScaledVector(e2, g.a * Math.sin(phi));
    // shank and tarsus: two bones from the knee to the foot joint, the ankle behind
    const f1 = tC.subVectors(f.p, K), dk = f1.length(); f1.divideScalar(dk); const f2 = tD.crossVectors(f1, n);
    const ca = clamp((g.b * g.b + dk * dk - g.c * g.c) / (2 * g.b * dk), -1, 1), sa = Math.sqrt(1 - ca * ca);
    const A = g.ankle.copy(K).addScaledVector(f1, g.b * ca).addScaledVector(f2, -g.b * sa);
    const turn = (bone, from, to, k) => { const dd = tE.subVectors(to, from).normalize(); m4.makeBasis(dd, n, tF.crossVectors(dd, n)); qA.setFromRotationMatrix(m4).multiply(g.fi[k]); set(bone, qA, from); };
    turn(g.thigh, H, K, 0); turn(g.shank, K, A, 1); turn(g.tarsus, A, f.p, 2);
    // the foot: flat on its foothold's slope when down; toes hanging, then in line with the leg, when it is in the air
    set(g.foot, f.q, f.p);
    for (let i = 0; i < g.toes.length; i++) { const t = g.toes[i], a2 = t.hind ? t.a + (Math.PI * Math.sign(t.a) - t.a) * f.close * 0.35 : t.a * (1 - 0.72 * f.close);
      qA.setFromAxisAngle(Y, a2 - t.a); qB.setFromAxisAngle(tE.set(Math.cos(a2), 0, -Math.sin(a2)), f.tilt[i] + (t.hind ? 0.3 : 0.55) * f.close);
      qC.copy(f.q).multiply(qB).multiply(qA); set(t.b, qC, f.p); }
  }
  /** The turn of a foot whose sole lies on a slope with normal n, toes along yaw; `droop` lets the toes hang by that angle. */
  function footQ(out, n, yaw, droop) {
    const l = tA.crossVectors(n, fwdOf(yaw, tB)).normalize(), f = tB.crossVectors(l, n); m4.makeBasis(l, n, f); out.setFromRotationMatrix(m4);
    if (droop) out.multiply(qA.setFromAxisAngle(X, droop));
    return out;
  }
  /** Where a trailing foot hangs behind the flying body (k = 0 dangling under it, 1 stretched out behind). */
  function trailPt(f, k, out) {
    bodyPt(f.leg.thigh.rest, out); const back = 0.985 * LTOT * (0.55 + 0.45 * k);
    tG.copy(U0).applyQuaternion(body.q); tH.copy(W0).applyQuaternion(body.q);
    return out.addScaledVector(tG, -back * Math.cos((1 - k) * 1.25 + 0.06)).addScaledVector(tH, -back * Math.sin((1 - k) * 1.25 + 0.06)).addScaledVector(body.lat, -f.side * 0.012 * k);
  }
  function plant(f, hold) { f.planted = true; f.hold = hold; f.p.copy(hold.p).addScaledVector(hold.n, SOLE); footQ(f.q, hold.n, hold.yaw, 0); f.droop = 0; f.close = 0; f.ext = 0; for (let i = 0; i < 4; i++) f.tilt[i] = hold.tilt[i]; }
  function ripple(f) {                                                    // a ring where a foot breaks the surface, going in or coming out
    const under = f.p.y - SOLE < waterY;
    if (under !== f.wasUnder && S.visible) poke(f.p.x, f.p.z, under ? 0.0034 : 0.0026, 0.05);
    f.wasUnder = under;
  }

  // ================================================================ walking
  /** Somewhere to walk to in the same patch of shallows. wary: it is being watched from close by, and wants more water between itself and the visitor. */
  function pickGoal(wary = false) {
    const here = nearestCore(body.p.x, body.p.z, 0.6); if (here < 0) return false;
    const cells = comps.find(c => c.id === comp[here])?.cells; if (!cells) return false;
    let best = -1, bw = 0; const dNow = Math.hypot(body.p.x - visitor.x, body.p.z - visitor.z);
    for (let tries = 0; tries < (wary ? 80 : 40); tries++) { const k = cells[(rnd() * cells.length) | 0], x = cellX(k), z = cellZ(k), d = Math.hypot(x - body.p.x, z - body.p.z);
      if (d < 0.6 || d > (TEST === 2 || wary ? 4.5 : 3.0)) continue; const dv = Math.hypot(x - visitor.x, z - visitor.z); if (wary && dv < dNow + 0.8) continue;
      const w = prefAt(k) * (0.4 + rnd()) * (0.3 + room[k] / 30) * (CALM ? 1 : wary ? sstep(dNow, dNow + 3, dv) : sstep(ALERT_AT + 0.5, ALERT_AT + 4, dv)) * (AT ? sstep(3.5, 1.0, Math.hypot(x - AT[0], z - AT[1])) + 0.02 : 1); if (w > bw) { bw = w; best = k; } }
    if (best < 0) return false;
    const r = route(here, best); if (!r || r.length < 4 || r.length > 90) return false;
    S.route = r; S.goal = best; S.steps = 0; S.wary = wary; return true;
  }
  /** Lift one foot for a step along the route (or, with square, to stand with the feet side by side). Feet take turns. The new
   *  foothold is the best of a fan of places sampled on the bed ahead of the standing foot. False when there is nowhere to go. */
  function beginStep(square = false) {
    const a = feet[0], b = feet[1]; let want = body.yaw, left = 9;
    if (S.route && !square) { let near = 0, nd = 1e9; S.route.forEach((p, i) => { const d = (p[0] - body.p.x) ** 2 + (p[1] - body.p.z) ** 2; if (d < nd) { nd = d; near = i; } });
      const c = S.route[Math.min(S.route.length - 1, near + 5)], e = S.route[S.route.length - 1]; left = Math.hypot(e[0] - body.p.x, e[1] - body.p.z);
      if (left < 0.16) return false; want = Math.atan2(c[0] - body.p.x, c[1] - body.p.z); }
    fwdOf(want, tG);
    const sw = S.lastSwing ? (S.lastSwing === a ? b : a) : (a.p.x * tG.x + a.p.z * tG.z < b.p.x * tG.x + b.p.z * tG.z ? a : b), st = sw === a ? b : a;       // (the first step is taken by the foot that is further back)
    const len0 = square ? 0 : Math.min(rr(0.14, 0.2), Math.max(0.04, left - 0.04)); let best = null, bs = -1e9;
    for (const da of square ? [0] : [0, 0.28, -0.28, 0.6, -0.6, 1.0, -1.0]) for (const lk of square ? [0] : [1, 0.6, 0.3]) {
      const dy = wrap(want + da - st.hold.yaw), yaw = st.hold.yaw + clamp(dy, -0.4, 0.4), len = len0 * lk * clamp(1.3 - Math.abs(dy) / 0.4, 0.15, 1);
      fwdOf(yaw, tA); leftOf(yaw, tB); const nx = st.hold.p.x + tB.x * sw.side * TRACK + tA.x * len, nz = st.hold.p.z + tB.z * sw.side * TRACK + tA.z * len;
      for (let ring = 0; ring < 3; ring++) for (let k = 0; k < (ring ? 6 : 1); k++) { const an = k * 1.047 + ring * 0.5, x = nx + Math.cos(an) * ring * 0.03, z = nz + Math.sin(an) * ring * 0.03;
        if (!footOK(x, z)) continue;
        const lat = ((x - st.hold.p.x) * tB.x + (z - st.hold.p.z) * tB.z) * sw.side, dyb = Math.abs(bedAt(x, z) - st.hold.p.y); if (lat < 0.05 || lat > 0.13 || dyb > 0.11) continue;
        const gain = (x - st.hold.p.x) * tG.x + (z - st.hold.p.z) * tG.z, e = 0.05, rough = Math.abs(bedAt(x + e, z) - bedAt(x - e, z)) + Math.abs(bedAt(x, z + e) - bedAt(x, z - e));
        const kc = cellOf(x, z), sc = (square ? 0 : gain * 3) - ring * 0.05 - rough * 1.2 - dyb * 0.8 - Math.abs(da) * 0.12 + (kc >= 0 ? room[kc] * 0.002 : 0);
        if (sc > bs && (square || gain > 0.02)) { bs = sc; best = [x, z, yaw]; } } }
    if (!best || (Math.hypot(best[0] - sw.hold.p.x, best[1] - sw.hold.p.z) < 0.015 && Math.abs(wrap(best[2] - sw.hold.yaw)) < 0.05)) return false;
    sw.from = sw.hold; sw.to = makeHold(sw.leg, best[0], best[1], best[2]); sw.planted = false; sw.tau = 0;
    sw.dur = clamp(0.95 + Math.hypot(best[0] - sw.hold.p.x, best[1] - sw.hold.p.z) * 2.2, 0.9, 1.6) * (TEST === 2 ? 0.8 : 1) * rr(0.92, 1.1);
    S.swing = sw; S.lastSwing = sw; S.steps++; S.events.steps++; return true;
  }
  /** Carry the lifted foot: straight up out of the water, forward low over it, straight down onto the new foothold. */
  function swingFoot(f, dt) {
    f.tau = Math.min(1, f.tau + dt / f.dur); const u = f.tau, A = f.from, Bh = f.to, h = sstep(0, 1, sstep(0.14, 0.86, u));
    const lift = sstep(0, 0.34, u) * sstep(1, 0.66, u), base = A.p.y + (Bh.p.y - A.p.y) * h, apex = Math.max(waterY + 0.065, Math.max(A.p.y, Bh.p.y) + 0.07);
    tA.lerpVectors(A.n, Bh.n, h).normalize();
    f.p.set(A.p.x + (Bh.p.x - A.p.x) * h, base + (apex - base) * lift, A.p.z + (Bh.p.z - A.p.z) * h).addScaledVector(tA, SOLE);
    f.droop = 0.95 * sstep(0, 0.3, u) * sstep(1, 0.7, u); f.close = sstep(0.04, 0.34, u) * sstep(0.98, 0.72, u);
    tC.copy(tA); footQ(f.q, tC, A.yaw + wrap(Bh.yaw - A.yaw) * h, f.droop);
    for (let i = 0; i < 4; i++) f.tilt[i] = A.tilt[i] + (Bh.tilt[i] - A.tilt[i]) * h;
    if (u >= 1) { plant(f, Bh); S.swing = null; S.pause = TEST === 2 ? rr(0.1, 0.3) : rr(0.25, 0.9); }
  }

  // ================================================================ neck and head
  const NECK_BEND = 78 * RAD, ROOT_BEND = 62 * RAD, dirs = Array.from({ length: NN }, () => V()), qs = Array.from({ length: NN }, () => new THREE.Quaternion());
  function limit(dir, prev, max) { const c = clamp(dir.dot(prev), -1, 1), a = Math.acos(c); if (a <= max) return; tE.crossVectors(prev, dir); if (tE.lengthSq() < 1e-10) { dir.copy(prev); return; }
    dir.copy(prev).applyAxisAngle(tE.normalize(), max); }
  function solveNeck(dt) {
    const P = neck.p, goal = POSTURE[neck.goal]; for (let i = 0; i < NN; i++) neck.ang[i] = chase(neck.ang[i], goal[i] * RAD, neck.rate, dt);
    bodyPt(NECK[0].rest, P[0]);
    // the gaze, kept as a bearing off the body's own and a pitch: the head swings round by the front, never through the back, and no
    // faster than a bird's head does (a stab at the water is the one thing quicker)
    { const gl = neck.gazeT.length() || 1, yT = clamp(wrap(Math.atan2(neck.gazeT.x, neck.gazeT.z) - body.yaw), -2.6, 2.6), pT = clamp(Math.asin(clamp(neck.gazeT.y / gl, -1, 1)), -1.42, 1.2);
      const k = 1 - Math.exp(-(neck.gFast ? 45 : neck.goal === 'alert' ? 7 : 5) * dt), cap = (neck.gFast ? 60 : 6.5) * dt;
      neck.gYaw += clamp((yT - neck.gYaw) * k, -cap, cap); neck.gPitch += clamp((pT - neck.gPitch) * k, -cap, cap);
      const cp = Math.cos(neck.gPitch); neck.gaze.set(Math.sin(body.yaw + neck.gYaw) * cp, Math.sin(neck.gPitch), Math.cos(body.yaw + neck.gYaw) * cp); }
    // the drawn posture, in the plane the body faces (turned a little toward what it looks at)
    const turn = clamp(neck.gYaw, -1.2, 1.2) * 0.35;
    for (let i = 0; i < NN; i++) { const yaw = body.yaw + turn * (i + 1) / NN, c = Math.cos(neck.ang[i]) * NSEG; P[i + 1].set(P[i].x + Math.sin(yaw) * c, P[i].y + Math.sin(neck.ang[i]) * NSEG, P[i].z + Math.cos(yaw) * c); }
    // where the skull should be: the posture's own end, moved by what the head is doing, or the point a strike or a look calls for
    neck.off.lerp(neck.offT, 1 - Math.exp(-5 * dt)); neck.ik = chase(neck.ik, neck.ikT, 14, dt);
    const H = tF.copy(P[NN]).add(neck.off); if (neck.ik > 0.001) H.lerp(neck.target, neck.ik);
    const root = tD.copy(ND0).applyQuaternion(body.q);
    if (H.distanceToSquared(P[NN]) > 1e-8) for (let it = 0; it < 5; it++) {
      P[NN].copy(H); for (let i = NN - 1; i >= 1; i--) P[i].sub(P[i + 1]).normalize().multiplyScalar(NSEG).add(P[i + 1]);
      for (let i = 1; i <= NN; i++) { const d = tA.subVectors(P[i], P[i - 1]).normalize(); if (i === 1) limit(d, root, ROOT_BEND); else limit(d, tB.subVectors(P[i - 1], P[i - 2]).normalize(), NECK_BEND);
        P[i].copy(P[i - 1]).addScaledVector(d, NSEG); }
      if (P[NN].distanceToSquared(H) < 1e-8) break;
    }
    // the head looks along the gaze, level; the twist from the body's facing to the head's is shared out along the neck
    const last = tA.subVectors(P[NN], P[NN - 1]).normalize(), g = tB.copy(neck.gaze); if (g.dot(last) < -0.5) { g.addScaledVector(last, -(g.dot(last) + 0.5)).normalize(); }      // (it cannot look back down its own neck)
    const l = leftOf(body.yaw + neck.gYaw, tC); l.addScaledVector(g, -l.dot(g)); if (l.lengthSq() < 1e-6) l.copy(body.lat); l.normalize(); if (neck.tilt) l.applyAxisAngle(g, neck.tilt);
    m4.makeBasis(l, tE.crossVectors(g, l), g); neck.headQ.setFromRotationMatrix(m4).multiply(qHeadRestInv);
    let q = qB.copy(body.q);
    for (let i = 0; i < NN; i++) { dirs[i].subVectors(P[i + 1], P[i]).normalize(); tE.copy(ND0).applyQuaternion(q); qA.setFromUnitVectors(tE, dirs[i]); qs[i].multiplyQuaternions(qA, q); q = qs[i]; }
    // twist: what turn about the last bone takes the carried frame's "left" to the head's "left"
    const carried = tE.copy(X).applyQuaternion(qs[NN - 1]), headL = tD.copy(X).applyQuaternion(neck.headQ), ax = dirs[NN - 1];
    carried.addScaledVector(ax, -carried.dot(ax)).normalize(); headL.addScaledVector(ax, -headL.dot(ax)); let tw = 0;
    if (headL.lengthSq() > 1e-4) { headL.normalize(); tw = Math.atan2(tA.crossVectors(carried, headL).dot(ax), carried.dot(headL)); }
    for (let i = 0; i < NN; i++) { qA.setFromAxisAngle(dirs[i], tw * (i + 1) / (NN + 1)); qC.multiplyQuaternions(qA, qs[i]); set(NECK[i], qC, P[i]); }
    set(B.head, neck.headQ, P[NN]); neck.tip.copy(BILL0).applyQuaternion(neck.headQ).add(P[NN]);
  }
  /** Where the skull must be for the bill's tip to touch `tip` while the head looks along `dir`. */
  function headFor(tip, dir, out) {
    const l = hA.crossVectors(Y, dir); if (l.lengthSq() < 1e-6) l.copy(body.lat); l.normalize(); m4.makeBasis(l, hB.crossVectors(dir, l), dir); qH.setFromRotationMatrix(m4).multiply(qHeadRestInv);
    return out.copy(BILL0).applyQuaternion(qH).negate().add(tip);
  }
  function lookAbout(dt, t) {
    // a koi that swims within reach of its eyes is followed for a spell (one fish, until it is gone or the heron loses interest); then it looks about again
    neck.tKoi -= dt; neck.koiRest -= dt;
    if (neck.koi) { const k = neck.koi, dx = k.x - body.p.x, dz = k.z - body.p.z; neck.koiFor -= dt;
      if (neck.koiFor <= 0 || dx * dx + dz * dz > 2.7 * 2.7 || Math.abs(wrap(Math.atan2(dx, dz) - body.yaw)) > 1.9) { neck.koi = null; neck.koiRest = rr(4, 9); neck.tLook = 0; } }
    else if (koi && neck.koiRest <= 0 && neck.tKoi <= 0) { neck.tKoi = 0.35; let bd = 2.3 * 2.3;
      for (const k of koi.fish) { const dx = k.x - body.p.x, dz = k.z - body.p.z, d = dx * dx + dz * dz; if (d < bd && Math.abs(wrap(Math.atan2(dx, dz) - body.yaw)) < 1.5) { bd = d; neck.koi = k; neck.koiFor = rr(3, 7); } } }
    if (neck.koi) { const k = neck.koi; neck.gazeT.set(k.x - neck.p[NN].x, k.y - neck.p[NN].y, k.z - neck.p[NN].z).normalize(); neck.tilt = 0;
      const d = Math.hypot(k.x - body.p.x, k.z - body.p.z); neck.offT.set((k.x - body.p.x) / d * 0.035, -0.035, (k.z - body.p.z) / d * 0.035); return; }
    neck.tLook -= dt;
    if (neck.tLook <= 0) { neck.tLook = rr(2.2, 6.5) * (TEST === 2 ? 0.5 : 1); const toV = wrap(Math.atan2(visitor.x - body.p.x, visitor.z - body.p.z) - body.yaw);
      neck.lookYaw = rnd() < 0.22 && Math.abs(toV) < 1.7 ? toV : rr(-1.25, 1.25) * (rnd() < 0.35 ? 0.3 : 1); neck.lookPitch = rr(-0.3, 0.06); neck.tilt = rnd() < 0.25 ? rr(-0.2, 0.2) : 0; }
    const yaw = body.yaw + neck.lookYaw, cp = Math.cos(neck.lookPitch); neck.gazeT.set(Math.sin(yaw) * cp, Math.sin(neck.lookPitch), Math.cos(yaw) * cp);
    neck.offT.set(Math.sin(yaw) * 0.012, 0.004 * Math.sin(t * 0.9), Math.cos(yaw) * 0.012);
  }

  // ================================================================ wings and tail
  function poseWings() {
    const o = wing.open, k = wing.amp, s = Math.sin(wing.psi);
    const a = o * (wing.mean + 0.62 * k * s), b = o * (-0.08 + 0.30 * k * Math.sin(wing.psi - 0.9)), c = o * (-0.06 + 0.40 * k * Math.sin(wing.psi - 1.6));
    const sweep = o * (0.06 + 0.34 * k * Math.max(0, Math.cos(wing.psi - 0.25)));                   // the hand folds back on the way up
    for (const w of wings) {
      const u = tA.copy(U0).applyQuaternion(body.q); qA.setFromAxisAngle(u, w.side * a).multiply(body.q);
      const ps = bodyPt(w.A.rest, tB); set(w.A, qA, ps);
      const pe = tC.subVectors(w.Bn.rest, w.A.rest).applyQuaternion(qA).add(ps);
      qB.setFromAxisAngle(tD.copy(U0).applyQuaternion(qA), w.side * b).multiply(qA); set(w.Bn, qB, pe);
      const pw = tE.subVectors(w.C.rest, w.Bn.rest).applyQuaternion(qB).add(pe);
      qC.setFromAxisAngle(tD.copy(U0).applyQuaternion(qB), w.side * c).multiply(qB); qA.setFromAxisAngle(tD.copy(W0).applyQuaternion(qC), w.side * sweep).multiply(qC); set(w.C, qA, pw);
    }
    if (mesh.morphTargetInfluences) mesh.morphTargetInfluences[0] = 1 - sstep(0, 1, o);
    set(B.tail, qA.setFromAxisAngle(body.lat, -0.25 * wing.open * (S.mode === 'return' ? S.flare || 0 : 0)).multiply(body.q), bodyPt(B.tail.rest, tB));
  }

  // ================================================================ flying
  const ground = (x, z) => (heightAt ? heightAt(clamp(x, -19.5, 19.5), clamp(z, -19.5, 19.5)) : 0);
  const G = L.garden ?? { xmin: -13.6, xmax: 13.6, zmin: -12.6, zmax: 11.4 };
  // what stands in the air: the tops of the trees, bamboos, cedars and stones on a half-metre grid (a flight keeps above it or beside it)
  const CAN = 0.5, CN = 128, canopy = new Float32Array(CN * CN).fill(-9);
  for (const name of ['maple_a_sprays', 'maple_b_sprays', 'cherry_sprays', 'pine_sprays', 'bamboo_sprays', 'cedar_sprays', 'maple_a_wood', 'maple_b_wood', 'cherry_wood', 'pine_wood', 'bamboo_wood', 'cedar_wood', 'stones']) {
    const P = packs[name]?.P; if (!P) continue;
    for (let i = 0; i < P.length; i += 3) { const a = Math.floor(P[i] / CAN) + CN / 2, b = Math.floor(P[i + 2] / CAN) + CN / 2; if (a < 0 || b < 0 || a >= CN || b >= CN) continue; if (P[i + 1] > canopy[b * CN + a]) canopy[b * CN + a] = P[i + 1]; } }
  for (const s of L.azaleas ?? []) for (let dz = -s[2]; dz <= s[2]; dz += CAN / 2) for (let dx = -s[2]; dx <= s[2]; dx += CAN / 2) { const a = Math.floor((s[0] + dx) / CAN) + CN / 2, b = Math.floor((s[1] + dz) / CAN) + CN / 2;
    if (a >= 0 && b >= 0 && a < CN && b < CN) canopy[b * CN + a] = Math.max(canopy[b * CN + a], ground(s[0], s[1]) + s[3]); }
  const obstacleAt = (x, z) => { const a = Math.floor(x / CAN) + CN / 2, b = Math.floor(z / CAN) + CN / 2; let h = Math.max(ground(x, z), waterY);
    if (a >= 0 && b >= 0 && a < CN && b < CN) h = Math.max(h, canopy[b * CN + a]);
    if (x > G.xmin - 0.5 && x < G.xmax + 0.5 && z > G.zmin - 0.5 && z < G.zmax + 0.5 && (Math.abs(x - G.xmin) < 0.5 || Math.abs(x - G.xmax) < 0.5 || Math.abs(z - G.zmin) < 0.5)) h = Math.max(h, ground(x, z) + 1.95);      // the fence
    return h; };
  // The way out and in: between the small maple and the bamboo grove north of the pond, over the fence, then up between two stands of cedar.
  const LANE = [[0.5, 2.3, -7.4], [0.4, 3.0, -10.2], [-0.2, 3.7, -12.6], [-1.3, 5.6, -16.0], [-1.8, 7.8, -19.6], [-0.8, 10.8, -24.5], [0.6, 15, -36], [1.5, 18.5, -50]]
    .map(([x, h, z], i) => V(x, i < 3 ? ground(x, z) + h : h, z));
  const curveOf = pts => { const c = new THREE.CatmullRomCurve3(pts, false, 'centripetal'); c.arcLengthDivisions = 400; return c; };      // (fine enough that speed along it is even)
  /** How far the curve falls short of clearing what stands under it by `margin` (metres; <= 0 when it clears), between d0 and d1 metres along it. */
  function shortfall(curve, margin, d0, d1) {
    const len = curve.getLength(); let lack = -9;
    for (let d = Math.max(d0, 0); d <= Math.min(d1, len); d += 0.35) { curve.getPointAt(d / len, tG); lack = Math.max(lack, obstacleAt(tG.x, tG.z) + margin - tG.y); }
    return lack;
  }
  /** Leaving: up and away from the visitor, round to the lane. A few ways to begin are tried, the straightest first; one that clears
   *  everything as it stands is taken at once, otherwise the best of them after lifting each over what is in its way. */
  function flightOut() {
    const p0 = body.p, away = tA.set(p0.x - visitor.x, 0, p0.z - visitor.z); if (away.lengthSq() < 1e-4) away.set(0, 0, 0); else away.normalize().multiplyScalar(sstep(12, 4, S.dVis));      // (a visitor far off does not bend its way)
    const toLane = tB.subVectors(LANE[0], p0).setY(0), dg = toLane.length(); toLane.normalize(); let best = null, bs = -1e9;
    for (const turn of [0, 0.45, -0.45, 0.9, -0.9]) for (const rise of [1, 1.6]) {
      const c = Math.cos(turn), s = Math.sin(turn), dx = (toLane.x * c + toLane.z * s) * 0.75 + away.x * 0.5, dz = (toLane.z * c - toLane.x * s) * 0.75 + away.z * 0.5, dl = Math.hypot(dx, dz) || 1;
      const pts = [p0.clone(), V(p0.x + dx / dl * 1.7, p0.y + 0.45 * rise, p0.z + dz / dl * 1.7)];
      if (dg > 4.5) pts.push(V(p0.x + dx / dl * 1.4 + toLane.x * dg * 0.5, Math.max(p0.y + 0.9 * rise, (p0.y + LANE[0].y) / 2 + 0.2 * rise), p0.z + dz / dl * 1.4 + toLane.z * dg * 0.5));
      for (const g of LANE) pts.push(g.clone());
      let curve = curveOf(pts), lack = shortfall(curve, 0.45, 1.0, 26), raised = 0;
      for (let it = 0; it < 3 && lack > 0; it++) { raised += lack; for (let i = 1; i < pts.length - LANE.length + 2; i++) pts[i].y += lack * (i === 1 ? 0.7 : 1.15); curve = curveOf(pts); lack = shortfall(curve, 0.45, 1.0, 26); }
      let near = 9; for (let i = 1; i <= 12; i++) { curve.getPointAt(i / 12 * Math.min(1, 9 / curve.getLength()), tG); near = Math.min(near, Math.hypot(tG.x - visitor.x, tG.y - visitor.y, tG.z - visitor.z)); }
      if (lack <= 0 && !raised && near >= Math.min(3, S.dVis - 0.25)) return curve;
      const sc = -Math.max(lack, 0) * 4 - raised * 0.5 - Math.abs(turn) * 0.5 - (rise - 1) * 0.6 + Math.min(near, 3) * 1.2; if (sc > bs) { bs = sc; best = curve; } }
    return best;
  }
  /** Coming back: down the lane, then a long shallow descent to the footholds. */
  function flightIn(spot) {
    const end = spot.hips, n = LANE.length, from = tA.subVectors(LANE[0], end).setY(0).normalize(), d = Math.hypot(LANE[0].x - end.x, LANE[0].z - end.z);
    const pts = []; for (let i = n - 1; i >= 0; i--) pts.push(LANE[i].clone().setY(LANE[i].y - (i < 3 ? 0.35 : 0.8)));
    const k0 = pts.length; if (d > 4.5) pts.push(V(end.x + from.x * d * 0.5, end.y + 1.2, end.z + from.z * d * 0.5));
    pts.push(V(end.x + from.x * 1.6, end.y + 0.42, end.z + from.z * 1.6), V(end.x + from.x * 0.5, end.y + 0.09, end.z + from.z * 0.5), end.clone());
    const far = c => c.getLength() - 26;
    let curve = curveOf(pts), lack = shortfall(curve, 0.4, far(curve), curve.getLength() - 2.0);
    for (let it = 0; it < 3 && lack > 0 && pts.length - 3 > k0 - 1; it++) { for (let i = k0 - 1; i < pts.length - 3; i++) pts[i].y += lack * 1.15; curve = curveOf(pts); lack = shortfall(curve, 0.4, far(curve), curve.getLength() - 2.0); }
    return curve;
  }
  /** A place to come down: two footholds side by side in the shallows, well away from the visitor. */
  function landingSpot() {
    let best = null, bw = 0;
    for (const c of comps.slice(0, 3)) for (let tries = 0; tries < 60; tries++) {
      const k = c.cells[(rnd() * c.cells.length) | 0], x = cellX(k), z = cellZ(k); if (!CALM && Math.hypot(x - visitor.x, z - visitor.z) < LAND_CLEAR) continue;
      const w = prefAt(k) * (0.5 + rnd()) * (0.2 + room[k] / 30) * (c === S.home ? 1 : 0.35) * (AT ? sstep(3.0, 0.5, Math.hypot(x - AT[0], z - AT[1])) + 0.01 : 1); if (w <= bw) continue;
      const yaw = Math.atan2(x - LANE[0].x, z - LANE[0].z) + (rnd() < 0.5 ? 1 : -1) * rr(0.25, 0.7); leftOf(yaw, tA); fwdOf(yaw, tB);      // it turns a little as it comes down, and so stands side-on to the house
      const ax = x + tA.x * TRACK / 2 + tB.x * FOOT_FWD, az = z + tA.z * TRACK / 2 + tB.z * FOOT_FWD, bx = x - tA.x * TRACK / 2 + tB.x * FOOT_FWD, bz = z - tA.z * TRACK / 2 + tB.z * FOOT_FWD;
      if (!footOK(ax, az) || !footOK(bx, bz) || Math.abs(bedAt(ax, az) - bedAt(bx, bz)) > 0.07) continue;
      bw = w; best = { x, z, yaw, a: [ax, az], b: [bx, bz] };
    }
    if (!best) return null;
    best.holds = [makeHold(legs[0], best.a[0], best.a[1], best.yaw), makeHold(legs[1], best.b[0], best.b[1], best.yaw)];
    best.hips = V(best.x, (best.holds[0].p.y + best.holds[1].p.y) / 2 + SOLE + STAND - 0.02, best.z);
    return best;
  }
  function startTakeoff(calm = false) {
    S.mode = 'takeoff'; S.tMode = 0; S.scared = false; S.strike = null; S.route = null; S.alert = false; S.wary = false; S.tAlert = 0; S.events.takeoffs++;
    S.fly = { curve: flightOut(), s: 0, len: 0, v: 0, calm, yaw0: body.yaw, legs: 0 }; S.fly.len = S.fly.curve.getLength();
    S.fly.curve.getTangentAt(0.03, tA); S.fly.yawGo = Math.atan2(tA.x, tA.z);
  }

  // ================================================================ one frame
  function place(spot) {                                                 // stand it on two footholds, at once
    feet.forEach((f, i) => { plant(f, spot.holds[i]); f.wasUnder = true; });
    body.yaw = spot.yaw; body.pitch = body.pitchT = PITCH0; body.roll = 0; body.crouch = 0; orient(); standTarget(body.p); S.swing = null;
    S.mode = 'stand'; S.tMode = 0; S.visible = true; mesh.visible = true; wing.open = wing.openT = 0; wing.amp = 0;
  }
  function start() {
    const night = look.night.value > 0.55; if (night && !TEST) return;
    let k = -1;
    if (AT) k = nearestCore(AT[0], AT[1], 3);
    if (k < 0) { let bw = 0; for (const c of S.home.cells) { const x = cellX(c), z = cellZ(c); const w = prefAt(c) * (0.6 + 0.4 * rnd()) * (0.2 + room[c] / 30) * (0.35 + sstep(-0.6, -3.2, z) * sstep(-5.2, -3.6, x) * sstep(-0.9, -2.4, x)); if (w > bw) { bw = w; k = c; } } }
    if (k < 0) return;
    const x = cellX(k), z = cellZ(k);
    // side-on to the veranda, bill toward the open water, turned a little toward the house
    const sx = x - EYE.x, sz = z - EYE.z; let side = Math.atan2(sz, -sx); if (Math.sin(side) * (-1.0 - x) + Math.cos(side) * (0.4 - z) < 0) side += Math.PI;
    const yaw0 = side + clamp(wrap(Math.atan2(-sx, -sz) - side), -0.4, 0.4);
    for (let tries = 0; tries < 80; tries++) { const yaw = tries === 0 ? yaw0 : tries < 4 ? yaw0 + rr(-0.5, 0.5) : rr(-Math.PI, Math.PI), dx = tries < 8 ? 0 : rr(-0.2, 0.2), dz = tries < 8 ? 0 : rr(-0.2, 0.2);
      leftOf(yaw, tA); fwdOf(yaw, tB); const cx = x + dx, cz = z + dz;
      const ax = cx + tA.x * TRACK / 2 + tB.x * FOOT_FWD, az = cz + tA.z * TRACK / 2 + tB.z * FOOT_FWD, bx = cx - tA.x * TRACK / 2 + tB.x * FOOT_FWD, bz = cz - tA.z * TRACK / 2 + tB.z * FOOT_FWD;
      if (footOK(ax, az) && footOK(bx, bz)) { place({ yaw, holds: [makeHold(legs[0], ax, az, yaw), makeHold(legs[1], bx, bz, yaw)] }); return; } }
  }

  function update(dt, t, visitorPos) {
    if (visitorPos) visitor.copy(visitorPos);
    if (!(dt > 0)) return; dt = Math.min(dt, 0.05); S.t = t; S.tMode += dt; S.stretch = 0; neck.gFast = false;
    const night = look.night.value, calm = CALM;
    if (S.mode === 'away') {
      S.awayFor -= dt;
      if (S.awayFor <= 0 && (night < 0.4 || TEST)) { const spot = landingSpot(); if (spot) { S.spot = spot; S.fly = { curve: flightIn(spot), s: 0, v: 7.8, legs: 1 }; S.fly.len = S.fly.curve.getLength();
        S.mode = 'return'; S.tMode = 0; S.visible = true; mesh.visible = true; wing.open = wing.openT = 1; wing.amp = wing.ampT = 0.9; neck.goal = 'fly'; for (let i = 0; i < NN; i++) neck.ang[i] = POSTURE.fly[i] * RAD;
        for (const f of feet) { f.planted = false; f.ext = 1; f.close = 1; f.wasUnder = false; } S.fly.curve.getPointAt(0, body.p); body.pitch = 0.12;
        S.fly.curve.getTangentAt(0, tE); body.yaw = Math.atan2(tE.x, tE.z); body.roll = 0; neck.gYaw = 0; neck.gPitch = -0.1; S.scared = false; } else S.awayFor = 4; }      // (it appears already heading in)
      if (S.mode === 'away') return;
    }
    S.dVis = Math.hypot(body.p.x - visitor.x, body.p.y + 0.2 - visitor.y, body.p.z - visitor.z);
    const grounded = S.mode === 'stand' || S.mode === 'walk' || S.mode === 'stalk';

    // ---- what it decides
    if (grounded && !calm) {
      if (S.scared || S.dVis < FLEE_AT) startTakeoff();
      else if (night > 0.6 && !S.swing && !S.strike) startTakeoff(true);                                           // off to roost at dusk
      else { const was = S.alert; S.alert = S.dVis < (S.alert ? ALERT_OFF : ALERT_AT); if (S.alert && !was) { S.route = null; S.strike = null; if (S.mode === 'stalk') { S.mode = 'stand'; S.tMode = 0; } } }
    } else if (grounded && S.scared) startTakeoff();
    if (TEST === 3 && grounded && S.tMode > 5 && !S.swing) startTakeoff();

    if (S.mode === 'stand') {
      body.pitchT = S.alert ? PITCH0 + 0.14 : PITCH0 - 0.04 * season.snow.value; body.crouchT = S.alert ? -0.004 : 0.004 + 0.012 * Math.max(season.snow.value, season.rain.value); body.leanT = 0;
      neck.goal = S.alert ? 'alert' : (season.snow.value > 0.5 || season.rain.value > 0.5 ? 'hunch' : 'rest'); neck.rate = S.alert ? 5 : 2.2; neck.ikT = 0;
      if (S.alert) { neck.gazeT.set(visitor.x - neck.p[NN].x, visitor.y - neck.p[NN].y, visitor.z - neck.p[NN].z).normalize(); neck.offT.set(0, 0, 0); neck.tilt = 0;
        // watched from close by for a while, it walks off along the shore, neck still up, to put more water between you
        S.tAlert += dt; if (S.tAlert > S.patience && !S.swing) { S.tAlert = 0; S.patience = rr(7, 13); if (pickGoal(true)) { S.mode = 'walk'; S.tMode = 0; S.pause = 0.2; } } }
      else { S.tAlert = 0; lookAbout(dt, t); S.tStand -= dt; S.tStrike -= dt;
        if (S.tStrike <= 0 && !S.swing) { if (beginStalk()) { S.mode = 'stalk'; S.tMode = 0; } S.tStrike = TEST === 2 ? rr(7, 12) : rr(35, 80); }
        else if (S.tStand <= 0 && TEST !== 1) { if (pickGoal()) { S.mode = 'walk'; S.tMode = 0; S.pause = 0.2; } else S.tStand = rr(3, 8); } }
    } else if (S.mode === 'walk') {
      body.pitchT = PITCH0 - (S.alert ? 0.05 : 0.16); body.crouchT = 0.014; body.leanT = 0.012; neck.goal = S.alert ? 'alert' : 'walk'; neck.rate = 2.5; neck.ikT = 0;
      if (S.alert) { neck.gazeT.set(visitor.x - neck.p[NN].x, visitor.y - neck.p[NN].y, visitor.z - neck.p[NN].z).normalize(); neck.offT.set(0, 0, 0); } else lookAbout(dt, t);
      if (!S.swing) { S.pause -= dt;
        if (S.pause <= 0) { const more = (!S.alert || S.wary) && S.route && S.steps < (TEST === 2 ? 26 : 16) && beginStep();
          if (!more) { S.route = null; const a = feet[0], b = feet[1], apart = Math.abs((a.p.x - b.p.x) * body.fwd.x + (a.p.z - b.p.z) * body.fwd.z);
            if (!(apart > 0.05 && S.steps < 30 && beginStep(true))) { S.mode = 'stand'; S.tMode = 0; S.wary = false; S.tStand = TEST === 2 ? rr(1.5, 4) : rr(18, 50); } } } }
    } else if (S.mode === 'stalk') stalk(dt, t);

    // ---- feet and body
    if (S.mode === 'takeoff' || S.mode === 'fly' || S.mode === 'return') fly(dt, t);
    else {
      if (S.swing) swingFoot(S.swing, dt);
      body.pitch = chase(body.pitch, body.pitchT, 2.6, dt); body.crouch = chase(body.crouch, body.crouchT, 3, dt); body.lean = chase(body.lean, body.leanT, 2.5, dt);
      const a = feet[0], b = feet[1], ya = a.planted ? a.hold.yaw : a.from.yaw + wrap(a.to.yaw - a.from.yaw) * sstep(0.14, 0.86, a.tau), yb = b.planted ? b.hold.yaw : b.from.yaw + wrap(b.to.yaw - b.from.yaw) * sstep(0.14, 0.86, b.tau);
      body.yaw = wrap(body.yaw + wrap(ya + wrap(yb - ya) / 2 - body.yaw) * (1 - Math.exp(-3.2 * dt)));
      body.roll = chase(body.roll, clamp((a.p.y - b.p.y) * 2.2, -0.1, 0.1) + (S.swing ? S.swing.side * 0.035 * Math.sin(Math.PI * S.swing.tau) : 0), 3, dt);
      orient(); standTarget(tF, 0.26); tF.y += 0.0035 * Math.sin(t * 1.3);                                         // (it breathes)
      if (!body.placed) { body.p.copy(tF); body.placed = true; } else { const k = 1 - Math.exp(-(S.mode === 'settle' ? 5 : 3.4) * dt); body.p.x += (tF.x - body.p.x) * k; body.p.z += (tF.z - body.p.z) * k; body.p.y += (tF.y - body.p.y) * (1 - Math.exp(-5 * dt)); }
      holdHips();
      wing.openT = 0; wing.ampT = 0; wing.open = chase(wing.open, wing.openT, 3.2, dt); if (wing.open < 0.002) wing.open = 0; wing.amp = chase(wing.amp, 0, 6, dt);
      if (S.mode === 'settle' && S.tMode > 1.1) { S.mode = 'stand'; S.tMode = 0; S.tStand = rr(8, 20); S.events.landings++; }
    }
    for (const f of feet) { solveLeg(f); ripple(f); }
    solveNeck(dt); poseWings();
    set(B.body, body.q, body.p);
    rigRoot.updateMatrixWorld(true);
  }

  // ---- stalking and the strike
  function beginStalk() {
    for (let tries = 0; tries < 14; tries++) { const yaw = body.yaw + rr(-0.5, 0.5), r = rr(0.58, 0.68), x = body.p.x + Math.sin(yaw) * r, z = body.p.z + Math.cos(yaw) * r;
      if (!water.inPond(x, z) || depthAt(x, z) < 0.05 || stones.some(s => Math.hypot(x - s.x, z - s.z) < s.r + 0.12) || pads.some(p => Math.hypot(x - p[0], z - p[1]) < p[2] + 0.04)) continue;
      S.strike = { x, z, yaw, phase: 0, t: 0, wait: TEST === 2 ? rr(1.2, 2.0) : rr(2.4, 4.5), hit: false, from: V(), sway: rr(0, 6) }; return true; }
    return false;
  }
  function stalk(dt, t) {
    const k = S.strike; if (!k) { S.mode = 'stand'; S.tMode = 0; return; } k.t += dt;
    const tipGoal = tA.set(k.x, waterY - 0.05, k.z);
    if (k.phase === 0) {                                                 // lower the body, reach the neck out over the water, and hold very still
      body.pitchT = 0.2; body.crouchT = 0.035; body.leanT = 0.02; neck.goal = 'stalk'; neck.rate = 1.6; neck.ikT = 0; neck.tilt = 0;
      const sway = Math.sin(k.t * 1.7 + k.sway) * 0.014 * sstep(0.8, 1.8, k.t);                                      // the slow side-to-side look that judges the depth
      neck.offT.set(body.lat.x * sway, -0.02, body.lat.z * sway);
      const far = 0.32 * sstep(k.wait, k.wait - 0.6, k.t); neck.gazeT.set(k.x + Math.sin(k.yaw) * far - neck.p[NN].x, waterY - neck.p[NN].y, k.z + Math.cos(k.yaw) * far - neck.p[NN].z).normalize();      // the bill slanted at the water ahead, dropping to the mark just before it goes
      if (k.t > k.wait) { k.phase = 1; k.t = 0; k.from.copy(neck.p[NN]); }
    } else if (k.phase === 1) {                                          // the stab: the neck straightens along the line to the mark, the body tips after it
      body.pitchT = -0.26; body.crouchT = 0.075; body.leanT = 0.075; neck.goal = 'reach'; neck.rate = 14;
      const u = clamp(k.t / 0.13, 0, 1), e = u * u; tB.subVectors(tipGoal, k.from).normalize(); neck.gazeT.copy(tB); neck.gFast = true;
      headFor(tipGoal, tB, tC); neck.target.lerpVectors(k.from, tC, e); neck.ikT = 1; neck.ik = Math.max(neck.ik, e); neck.offT.set(0, 0, 0);
      body.pitch = chase(body.pitch, body.pitchT, 16, dt); body.crouch = chase(body.crouch, body.crouchT, 16, dt); body.lean = chase(body.lean, body.leanT, 16, dt);
      if (!k.hit && neck.tip.y < waterY + 0.004) { k.hit = true; poke(neck.tip.x, neck.tip.z, 0.009, 0.06); S.events.strikes++; }
      if (k.t > 0.3) { if (!k.hit) { k.hit = true; poke(k.x, k.z, 0.009, 0.06); S.events.strikes++; } poke(k.x, k.z, -0.004, 0.09); k.phase = 2; k.t = 0; }
    } else {                                                             // up again, empty-billed, with a shake of the head
      body.pitchT = PITCH0; body.crouchT = 0.004; body.leanT = 0; neck.goal = 'rest'; neck.rate = 2.6; neck.ikT = 0;
      neck.tilt = 0.35 * Math.sin(k.t * 26) * sstep(0.5, 0.7, k.t) * sstep(1.3, 0.9, k.t);
      const yaw = body.yaw + 0.2; neck.gazeT.set(Math.sin(yaw), -0.1 + 0.25 * sstep(0.2, 0.9, k.t), Math.cos(yaw)).normalize(); neck.offT.set(0, 0, 0);
      if (k.t > 1.9) { S.strike = null; neck.tilt = 0; S.mode = 'stand'; S.tMode = 0; S.tStand = Math.max(S.tStand, rr(3, 8)); }
    }
  }

  // ---- leaving, and coming back
  function fly(dt, t) {
    const F = S.fly, c = F.curve;
    if (S.mode === 'takeoff') {
      // crouch on planted feet, open and raise the wings, turn toward the way out
      const u = S.tMode / 0.42; body.pitchT = 0.36; body.crouchT = 0.085 * sstep(0, 0.8, u); body.pitch = chase(body.pitch, body.pitchT, 9, dt); body.crouch = chase(body.crouch, body.crouchT, 14, dt);
      body.yaw = wrap(body.yaw + clamp(wrap(F.yawGo - body.yaw), -0.9, 0.9) * (1 - Math.exp(-4 * dt)) * (Math.abs(wrap(body.yaw - F.yaw0)) < 0.7 ? 1 : 0));
      if (S.swing) { swingFoot(S.swing, dt * 2.5); }
      orient(); standTarget(tF, 0.5); body.p.lerp(tF, 1 - Math.exp(-12 * dt)); holdHips();
      wing.open = sstep(0.1, 0.95, u); wing.mean = 0.15; wing.amp = wing.open; wing.psi = 1.35; neck.goal = 'stalk'; neck.rate = 7; neck.ikT = 0; neck.offT.set(0, 0, 0);
      fwdOf(F.yawGo, tA); neck.gazeT.set(tA.x, 0.25, tA.z).normalize();
      if (u >= 1 && !S.swing) { S.mode = 'fly'; S.tMode = 0; F.curve = flightOut(); F.len = F.curve.getLength(); F.s = 0; F.v = 1.1; wing.freq = 3.1; wing.psi = 1.5; }
      return;
    }
    const leaving = S.mode === 'fly', rem = F.len - F.s;
    if (leaving) F.v = Math.min(7.8, F.v + (1.7 + 1.7 * sstep(0.2, 1.4, S.tMode)) * dt);
    else F.v = Math.min(7.8, Math.sqrt(0.3 * 0.3 + 2 * 2.6 * Math.max(rem, 0)));
    F.s = Math.min(F.len, F.s + F.v * dt); const uu = F.s / F.len;
    c.getPointAt(uu, tF); c.getTangentAt(uu, tE);
    body.p.copy(tF);
    const yawT = Math.atan2(tE.x, tE.z), climb = Math.asin(clamp(tE.y, -1, 1)), dyaw = wrap(yawT - body.yaw); F.yawRate = chase(F.yawRate || 0, dyaw / Math.max(dt, 1e-3), 4, dt);
    S.flare = leaving ? 0 : sstep(3.6, 0.5, rem);
    body.yaw = wrap(body.yaw + dyaw * (1 - Math.exp(-(leaving ? 5 : 6 + 8 * S.flare) * dt))); if (!leaving && rem < 1.2) body.yaw = wrap(body.yaw + wrap(S.spot.yaw - body.yaw) * (1 - Math.exp(-6 * dt)));
    body.pitchT = leaving ? clamp(0.2 + climb * 0.7, 0.05, 0.6) * sstep(6, 1.5, S.tMode) + 0.12 * sstep(1.5, 6, S.tMode) + 0.3 * sstep(0.5, 0, S.tMode) : clamp(0.10 + climb * 0.5, 0, 0.3) * (1 - S.flare) + 0.82 * S.flare;
    body.pitch = chase(body.pitch, body.pitchT, 5, dt); body.roll = chase(body.roll, clamp(-F.yawRate * 0.3, -0.45, 0.45) * (1 - S.flare), 4, dt); body.crouch = 0; orient();
    // wings: deep slow beats to climb, steady ones to travel, a glide in, then hard braking beats
    wing.open = 1; wing.freq = chase(wing.freq, leaving ? (S.tMode < 1.6 ? 3.0 : 2.5) : (S.flare > 0.25 ? 3.3 : 2.4), 2, dt);
    wing.ampT = leaving ? (S.tMode < 1.8 ? 1.0 : 0.82) : (rem > 14 ? 0.8 : S.flare > 0.2 ? 1.0 : 0.16); wing.amp = chase(wing.amp, wing.ampT, 3.5, dt); wing.mean = chase(wing.mean, leaving ? 0.14 : 0.14 + 0.2 * S.flare, 3, dt);
    wing.psi += dt * 6.2832 * wing.freq; body.p.y += 0.035 * wing.amp * Math.sin(wing.psi - 2.2) * (leaving ? sstep(0.3, 1, S.tMode) : 1 - S.flare);     // the body rides up on each downstroke
    // neck: stretched out at first, drawn back into the flying S; reaching forward again to land
    neck.goal = leaving ? (S.tMode < 0.9 ? 'reach' : 'fly') : (S.flare > 0.35 ? 'stalk' : 'fly'); neck.rate = leaving ? 2.2 : 3.2; neck.ikT = 0; neck.offT.set(0, 0, 0); neck.tilt = 0;
    fwdOf(body.yaw, tA); neck.gazeT.set(tA.x, leaving ? 0.05 : -0.12 - 0.3 * S.flare, tA.z).normalize();
    // legs: pushed straight as it leaves the bed, dangling, then trailing; brought forward and down for the footholds as it lands
    F.legs = leaving ? sstep(0.25, 1.5, S.tMode) : 1 - sstep(3.4, 0.9, rem);
    feet.forEach((f, i) => {
      if (leaving) {
        if (f.planted) { bodyPt(f.leg.thigh.rest, tA); if (tA.distanceTo(f.p) > REACH * 0.995) { f.planted = false; f.freeT = 0; f.freeFrom.copy(f.p); poke(f.p.x, f.p.z, 0.006, 0.07); } else return; }
        f.freeT += dt; const k = sstep(0, 0.55, f.freeT); trailPt(f, F.legs, tB); f.p.lerpVectors(f.freeFrom, tB, k); f.ext = chase(f.ext, 1, 5, dt); f.close = chase(f.close, 1, 6, dt);
      } else if (!f.planted) {
        const h = S.spot.holds[i], k = sstep(3.0, 0.45, rem); trailPt(f, F.legs, tB); tC.copy(h.p).addScaledVector(h.n, SOLE); f.p.lerpVectors(tB, tC, k * k);
        f.ext = 1 - sstep(0.2, 0.95, k); f.close = 1 - sstep(0.5, 1, k);
        bodyPt(f.leg.thigh.rest, tA); if (k >= 1 && tA.distanceTo(tC) <= REACH) { plant(f, h); poke(h.p.x, h.p.z, 0.007, 0.07); return; }
      } else return;
      // a foot in the air: toes in line with the leg when trailing, hanging when it reaches for the bed
      tD.subVectors(f.p, bodyPt(f.leg.thigh.rest, tA)).normalize(); const l = tA.copy(body.lat).addScaledVector(tD, -body.lat.dot(tD)).normalize(); m4.makeBasis(l, tC.crossVectors(tD, l), tD); qA.setFromRotationMatrix(m4);
      const hy = leaving ? body.yaw : S.spot.yaw; footQ(qB, Y, hy, 0.7); f.q.copy(qB).slerp(qA, f.ext); for (let j = 0; j < 4; j++) f.tilt[j] *= 0.9;
    });
    if (leaving && uu >= 1) { S.mode = 'away'; S.visible = false; mesh.visible = false; S.awayFor = TEST === 3 ? rr(3, 5) : rr(60, 120); body.placed = false; return; }
    if (!leaving && uu >= 1 && feet.every(f => f.planted)) { S.mode = 'settle'; S.tMode = 0; S.swing = null; body.pitchT = PITCH0; body.crouchT = 0.03; body.placed = true; neck.goal = 'rest'; neck.rate = 2; }
    else if (!leaving && uu >= 1) for (const f of feet) if (!f.planted) plant(f, S.spot.holds[feet.indexOf(f)]);
  }

  /** The visitor clicked on it, or threw something near it: off it goes. */
  function scare() { if (!S.visible || S.mode === 'away' || S.mode === 'fly' || S.mode === 'takeoff') return false; S.scared = true; return true; }      // (on its way down it lands first, then goes)
  /** Does this ray (a THREE.Ray, or anything with origin and direction) hit the bird? The distance along it, or null.
   *  The body and the head are spheres (the body's grows with the open wings), the neck and the legs capsules. */
  const sph = new THREE.Sphere(), seg0 = V(), seg1 = V(), hit = V(), rayOwn = new THREE.Ray();
  function pick(rayIn) {
    if (!S.visible || !rayIn) return null; const ray = typeof rayIn.intersectSphere === 'function' ? rayIn : rayOwn.set(rayIn.origin, rayIn.direction); let best = Infinity;
    const ball = (c, r) => { sph.center.copy(c); sph.radius = r; if (ray.intersectSphere(sph, hit)) best = Math.min(best, hit.distanceTo(ray.origin)); };
    const stick = (a, b, r) => { const d2 = ray.distanceSqToSegment(a, b, seg0, seg1); if (d2 < r * r) best = Math.min(best, seg0.distanceTo(ray.origin)); };
    ball(tA.copy(body.p).addScaledVector(tB.copy(U0).applyQuaternion(body.q), 0.05), 0.2 + 0.3 * wing.open); ball(tA.copy(neck.p[NN]).addScaledVector(neck.gaze, 0.05), 0.08);
    for (let i = 0; i < NN; i += 2) stick(neck.p[i], neck.p[i + 2], 0.05);
    for (const f of feet) stick(f.leg.hip, f.p, 0.05);
    return best < Infinity ? best : null;
  }
  // the skin of each foot (the vertices that follow its foot joint and toes): for tests that look at the mesh itself, not the bones
  const footSkin = legs.map(g => { const own = new Set([g.foot, ...g.toes.map(t => t.b)].map(b => mesh.skeleton.bones.indexOf(b.bone))), si = mesh.geometry.attributes.skinIndex, sw = mesh.geometry.attributes.skinWeight, out = [];
    for (let i = 0; i < si.count; i++) { let best = 0, bw = -1; for (let c = 0; c < 4; c++) { const w = sw.getComponent(i, c); if (w > bw) { bw = w; best = si.getComponent(i, c); } } if (own.has(best)) out.push(i); }
    return out; });
  /** For tests: the skeleton as it was last sent to the renderer. With deep, also the skinned vertices of each planted foot against the bed. */
  function probe(deep = false) {
    const out = { mode: S.mode, visible: S.visible, alert: S.alert, t: S.t, events: S.events, hips: body.p.toArray(), yaw: body.yaw, pitch: body.pitch, stretch: S.stretch, open: wing.open, dVis: S.dVis, feet: [],
      tip: neck.tip.toArray(), head: B.head.bone.position.toArray(), neckLen: 0, nan: false, watching: !!neck.koi && S.mode === 'stand' && !S.alert, wary: S.wary };
    for (let i = 0; i < NN; i++) out.neckLen = Math.max(out.neckLen, Math.abs((i < NN - 1 ? NECK[i + 1] : B.head).bone.position.distanceTo(NECK[i].bone.position) - NSEG));
    for (const f of feet) { const g = f.leg, fp = g.foot.bone.position, up = tA.set(0, 1, 0).applyQuaternion(qA.copy(g.foot.bone.quaternion).multiply(qB.copy(g.foot.q0).invert()));
      const sole = tB.copy(fp).addScaledVector(up, -SOLE), ends = tC.copy(g.tarsus.bone.position).addScaledVector(tD.subVectors(fp, g.tarsus.bone.position).normalize(), g.c);
      const toes = g.toes.map(t => { const q = qA.copy(t.b.bone.quaternion).multiply(qB.copy(t.b.q0).invert()), tip = tE.set(Math.sin(t.a) * t.len, -SOLE, Math.cos(t.a) * t.len).applyQuaternion(q).add(t.b.bone.position); return tip.y - bedAt(tip.x, tip.z); });
      let skinLow = null, skinSunk = null;                                // the lowest vertex of the foot's skin over the foothold's own level; the deepest any vertex lies under the bed below it
      if (deep && f.planted) { mesh.updateMatrixWorld(); skinLow = 9; skinSunk = 9; for (const i of footSkin[feet.indexOf(f)]) { mesh.getVertexPosition(i, tE); skinLow = Math.min(skinLow, tE.y - f.hold.p.y - (f.hold.n.x * (f.hold.p.x - tE.x) + f.hold.n.z * (f.hold.p.z - tE.z)) / f.hold.n.y); skinSunk = Math.min(skinSunk, tE.y - bedAt(tE.x, tE.z)); } }
      out.feet.push({ planted: f.planted, sole: sole.toArray(), hold: f.hold ? f.hold.p.toArray() : null, bed: bedAt(sole.x, sole.z), depth: depthAt(sole.x, sole.z), toes, skinLow, skinSunk,
        lens: [g.shank.bone.position.distanceTo(g.thigh.bone.position) - g.a, g.tarsus.bone.position.distanceTo(g.shank.bone.position) - g.b, fp.distanceTo(g.tarsus.bone.position) - g.c],
        gap: ends.distanceTo(fp), reach: fp.distanceTo(g.thigh.bone.position) / LTOT, inPond: water.inPond(sole.x, sole.z), ok: footOK(sole.x, sole.z) });
      for (const b of [g.thigh, g.shank, g.tarsus, g.foot]) if (!(b.bone.position.lengthSq() < 1e9) || !(b.bone.quaternion.lengthSq() < 9)) out.nan = true; }
    for (const k in B) { const b = B[k].bone; if (Number.isNaN(b.position.x + b.position.y + b.position.z + b.quaternion.x + b.quaternion.w)) out.nan = true; }
    return out;
  }

  start();
  if (S.mode !== 'away') { update(1e-3, 0, null); } else { mesh.visible = false; S.awayFor = TEST ? 1 : rr(20, 40); }
  // update, mesh, state, scare, pick and position are what the page uses; the rest is for tests and screenshots
  return { update, mesh, scare, pick, probe, get state() { return S.mode; }, get visible() { return S.visible; }, get position() { return body.p; },
    feet, body, neck, debug: S, grid: { ok, core, comp, gw, gd, cellX, cellZ, comps }, nearestCore, obstacleAt };
}
