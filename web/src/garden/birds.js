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
// Legs: solved, not posed. Each leg is two bones from a knee hidden in the flank feathers to the foot (the feathered shin back
// and down to the ankle, the bare tarsus forward and down to the foot; the ankle always bends backward). Every frame the page
// works out where each foot is: standing, it is the exact point of the DRAWN surface under it (the ground mesh's own triangle,
// a stone's, the top of the limb, the rail, the lantern's finial ... see "surfaces as they are drawn"), with that surface's
// slope and curve so the toes lie along it or close round a twig; in a hop or a flight the feet stay where they stand until the
// leg is at full stretch (push-off), are drawn up, then reach for the place they will land and touch when the leg can reach it;
// the body's crouch on landing bends the legs. The vertex shader gets the two places per bird (a small uniform array) and
// bends each leg to its place with the two-bone solve. If a place is out of reach the body is lowered (standing) or the foot
// comes off (in the air): a leg never stretches. `legOf` is the same arithmetic on the CPU, for the checks.
// On a branch in the wind the wood under each foot moves a little differently from the wood under the bird, so each foot is
// also given the triangle of wood it stands on and the shader sways the foot exactly as that triangle is swayed.
// On moss near the visitor (moss.js piles strands 2 cm high within 5.5 m of the camera) the feet settle a third of the way
// up the pile (MOSS_STAND), not on the ground mesh under it.
//
// Head: within 5 m the birds watch the visitor: bill-on, or more often side-on with one eye, the head tilted so the eye
// looks up at you, in short quick steps, within what a neck can do. The head turns as a damped spring with a speed limit:
// quick, never a jump.
//
// A soft dark patch lies under a bird that is on, or low over, the ground or a stone, drawn out down-sun (the sun's shadow
// map is too coarse to show a bird's shadow).
//
// ?birdtest=1  all birds in a row at x = 1.6..3.4, z = 8.5 in fixed poses (try &cam=2.5,0.45,9.7,2.5,0.22,8.5)
// ?birdtest=2  all of them flying from perch to perch without rest      ?birdtest=3  normal behaviour, four times as restless
// ?birdmarks   small marks where the CPU says each ankle and foot is (they should sit on the drawn ones; use &wind=0 in trees)
//
// Returns { update, list, perches, patches, mesh, shadows, scare(x, y, z, radius), pick(ray), debug }.
import * as THREE from 'three/webgpu';
import { float, int, vec3, attribute, uniformArray, instanceIndex, positionGeometry, normalGeometry, transformNormalToView, mix, min, max, abs, sign, step, sin, cos, sqrt, clamp as tclamp, select, cross, normalize,
  smoothstep, dot, length, varying } from 'three/tsl';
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
const FLAT = 50;                                                     // the "radius" of flat ground under a foot (metres)
const TOES = [[0, 0.0105], [0.45, 0.009], [-0.45, 0.009], [Math.PI, 0.0078]];      // the toes as garden_birds.py makes them: angle from straight ahead, length (model units)
/** A place for a foot: the point its sole rests on, the surface's normal there, which way the toes go, how the surface curves under them (k = 1 / radius),
 *  and, on a branch, the wood it is on as the wind knows it (ww: 1 on swaying wood; wd: the three corners of the triangle under the foot, each x, y, z at rest,
 *  wood back to the root, height in the tree, and the corner's weight at the foot). */
const spot = more => Object.assign({ x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0, yaw: 0, k: 1 / FLAT, wd: null, ww: 0 }, more);
const MOSS_PILE = 0.02, MOSS_REACH = 5.5, MOSS_STAND = 0.3;          // moss.js piles strands 2 cm high within 5.5 m of the camera; a foot settles this far up the pile

// ---------------------------------------------------------------- surfaces as they are drawn: the triangles under a foot
/** Height of the triangle whose corners are at offsets a, b, c of P, at (x, z); -1e3 outside it. */
const triY = (P, a, b, c, x, z) => {
  const ax = P[a], az = P[a + 2], bx = P[b], bz = P[b + 2], cx = P[c], cz = P[c + 2], den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz); if (Math.abs(den) < 1e-13) return -1e3;
  const w1 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den, w2 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den, w3 = 1 - w1 - w2;
  return w1 < -1e-4 || w2 < -1e-4 || w3 < -1e-4 ? -1e3 : w1 * P[a + 1] + w2 * P[b + 1] + w3 * P[c + 1];
};
/** A mesh's triangles (positions P, indices idx) sorted into a grid over x and z. at(x, z, yMax) is the highest point of the mesh at (x, z) that is not above yMax, or -1e3. */
function triGrid(P, idx, x0, z0, x1, z1, cell) {
  const w = Math.max(1, Math.ceil((x1 - x0) / cell)), h = Math.max(1, Math.ceil((z1 - z0) / cell)), start = new Uint32Array(w * h + 1), nt = Math.floor(idx.length / 3);
  const each = (t, fn) => { const a = idx[3 * t] * 3, b = idx[3 * t + 1] * 3, c = idx[3 * t + 2] * 3;
    const xa = Math.min(P[a], P[b], P[c]), xb = Math.max(P[a], P[b], P[c]), za = Math.min(P[a + 2], P[b + 2], P[c + 2]), zb = Math.max(P[a + 2], P[b + 2], P[c + 2]);
    if (xb < x0 || xa > x1 || zb < z0 || za > z1) return;
    const i0 = Math.max(0, Math.floor((xa - x0) / cell)), i1 = Math.min(w - 1, Math.floor((xb - x0) / cell)), j0 = Math.max(0, Math.floor((za - z0) / cell)), j1 = Math.min(h - 1, Math.floor((zb - z0) / cell));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) fn(j * w + i, t); };
  for (let t = 0; t < nt; t++) each(t, k => { start[k + 1]++; });
  for (let k = 0; k < w * h; k++) start[k + 1] += start[k];
  const list = new Uint32Array(start[w * h]), fill = start.slice(0, w * h);
  for (let t = 0; t < nt; t++) each(t, (k, tt) => { list[fill[k]++] = tt; });
  const cellOf = (x, z) => { const i = Math.floor((x - x0) / cell), j = Math.floor((z - z0) / cell); return i < 0 || j < 0 || i >= w || j >= h ? -1 : j * w + i; };
  return { P, idx, start, list, cellOf,
    at(x, z, yMax = 1e9) { const k = cellOf(x, z); if (k < 0) return -1e3; let best = -1e3;
      for (let q = start[k]; q < start[k + 1]; q++) { const t = 3 * list[q], y = triY(P, idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3, x, z); if (y > best && y <= yMax) best = y; }
      return best; } };
}
/** The same for a short list of triangles (nine numbers each), as a perch keeps of what is under it. */
const soupY = (T, x, z, yMax) => { let best = -1e3; for (let o = 0; o < T.length; o += 9) { const y = triY(T, o, o + 3, o + 6, x, z); if (y > best && y <= yMax) best = y; } return best; };
/** Which of those triangles that is (its offset in T, or -1), and the weights of its three corners at (x, z) in w. */
const soupTri = (T, x, z, yMax, w) => { let best = -1e3, bo = -1; for (let o = 0; o < T.length; o += 9) { const y = triY(T, o, o + 3, o + 6, x, z); if (y > best && y <= yMax) { best = y; bo = o; } }
  if (bo < 0) return -1;
  const ax = T[bo], az = T[bo + 2], bx = T[bo + 3], bz = T[bo + 5], cx = T[bo + 6], cz = T[bo + 8], den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
  w[0] = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den; w[1] = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den; w[2] = 1 - w[0] - w[1]; return bo; };

export async function makeBirds(scene, url, ctx = {}) {
  const { layout: L, meta, packs, heightAt, shoreAt, waterY = 0, water } = ctx;
  if (!L || !heightAt || !shoreAt) return null;
  const T0 = performance.now(), QS = new URLSearchParams(location.search), TEST = parseInt(QS.get('birdtest') || '0', 10) || 0, HASTE = TEST === 3 ? 4 : 1;
  let gltf; try { gltf = await new GLTFLoader().loadAsync(url); } catch { return null; }
  let src = null; gltf.scene.traverse(o => { if (o.isMesh && !src) src = o; });
  const ga = n => src?.geometry.attributes[n.toLowerCase()] ?? src?.geometry.attributes[n];
  const NEED = ['_FOLD', '_FOLDN', '_WING', '_HEAD', '_TAIL', '_LEG', '_FLUFF', '_COLA', '_COLB'];
  if (!src || NEED.some(n => !ga(n)) || !Array.isArray(src.userData.leg_root)) { console.warn('birds: birds.glb lacks the attributes the shader needs (rebuild it: tools/bl pipeline/blender/garden_birds.py)'); return null; }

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
  // aXf x, y, z, heading | aPose size, pitch, roll, crouch | aWing stroke at the root, extra at the tip, fold, (unused)
  // aHead un-pitch, yaw, nod, tilt | aTail pitch, fan, fluff (m), species | aPerch wood to the root, height in the tree, tree height, how much it rides the branch
  // and where the feet are, in a uniform array: seven vec4 per foot, the left (+x) foot then the right, in the bird's own frame (heading turned out, size divided out, relative to aXf.xyz):
  //   sole's point x, y, z, radius the surface curves with under the toes | normal x, normal z, toes' yaw, how much it is on swaying wood |
  //   then the wood under a foot on a branch, as the wind knows it (world, at rest): three corners x, y, z, wood back to the root | their heights in the tree | their weights at the foot
  const FS = 7, FU = 2 * FS, feetU = uniformArray(Array.from({ length: COUNT * FU }, (_, k) => new THREE.Vector4(0, 0, 0, k % FS === 0 ? FLAT : 0)));
  const U = src.userData, pivot = (k, d) => vec3(...(Array.isArray(U[k]) && U[k].length === 3 ? U[k] : d));
  const HIP = pivot('hip', [0, 0.026, -0.004]), SH = Array.isArray(U.shoulder) ? U.shoulder : [0.009, 0.0505, 0.013], NECK = pivot('neck', [0, 0.0455, 0.025]),
    TAILB = pivot('tail_base', [0, 0.0418, -0.029]), BILL = pivot('bill_base', [0, 0.0465, 0.0476]), CEN = pivot('centre', [0, 0.04, 0]);
  const num3 = (k, d) => (Array.isArray(U[k]) && U[k].length === 3 ? U[k] : d);
  const HIPc = num3('hip', [0, 0.026, -0.004]), CENc = num3('centre', [0, 0.04, 0]), ROOT = num3('leg_root', [0.0072, 0.033, -0.0035]), POLE = num3('leg_pole', [0, 0.2, -1]), STANCE = num3('stance', [0.0082, 0, 0.001]),
    TUCK = num3('tuck', [0.0075, 0.0205, 0.0015]), TUCKN = num3('tuck_n', [0, 0.94, 0.35]), TUCKR = U.tuck_r ?? 0.0035, FOOT_H = U.foot_h ?? 0.0009;
  const L1 = U.leg_len?.[0] ?? 0.0145, L2 = U.leg_len?.[1] ?? 0.016, DMIN = Math.abs(L1 - L2) + 0.0006, DMAX = (L1 + L2) * 0.985;      // the leg is never quite straight, never folded flat
  const X = attribute('aXf', 'vec4'), Po = attribute('aPose', 'vec4'), W = attribute('aWing', 'vec4'), H = attribute('aHead', 'vec4'), T = attribute('aTail', 'vec4'), Pe = attribute('aPerch', 'vec4');
  const fold = attribute('aFold', 'vec3'), foldN = attribute('aFoldN', 'vec3'), rig = attribute('aRig', 'vec4'), cA = attribute('aColA', 'vec4'), cB = attribute('aColB', 'vec3');
  const rx = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x, v.y.mul(c).add(v.z.mul(s)), v.z.mul(c).sub(v.y.mul(s))); };     // nose up for a positive angle
  const ry = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s))); };
  const rz = (v, a) => { const c = cos(a), s = sin(a); return vec3(v.x.mul(c).sub(v.y.mul(s)), v.x.mul(s).add(v.y.mul(c)), v.z); };
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.75, metalness: 0 });
  {
    const side = sign(rig.x), span = abs(rig.x), isWing = step(0.001, span), hw = min(rig.y, 1.0), isBill = step(1.5, rig.y), tl = rig.z, sp = T.w, fluff = T.z;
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
    const swayB = typeof foliage.sway === 'function' ? foliage.sway(X.xyz, Pe.x, Pe.y, Pe.z) : null;      // how the wind moves the branch it is on
    // body: tip about the hips, sink onto the legs, roll
    const body = v => CEN.add(rz(HIP.add(rx(v.sub(HIP), Po.y)).sub(vec3(0, Po.w, 0)).sub(CEN), Po.z));
    let q = body(p); n = rz(rx(n, Po.y), Po.z);
    { // legs: two bones from the knee (which went with the body) to where the foot stands; the ankle bends backward
      const ls = sign(rig.w), part = abs(rig.w), isLeg = part.greaterThan(0.5), isTarsus = step(1.5, part), isToe = part.greaterThan(2.5), right = step(ls, -0.5);
      const i0 = int(instanceIndex).mul(FU).add(int(right).mul(FS)), el = k => feetU.element(i0.add(k)), fa = el(0), fb = el(1);
      const up = vec3(fb.x, sqrt(max(float(1).sub(fb.x.mul(fb.x)).sub(fb.y.mul(fb.y)), 0.0)), fb.y), rho = fa.w;
      // On a branch the wood under each foot does not move quite as the wood under the bird does (it is a centimetre along the limb): the foot goes with ITS wood,
      // which the wood's own shader moves corner by corner; so the same sway at the three corners of the triangle under the foot, weighted as the foot lies between them.
      let sole = fa.xyz;
      if (swayB) { const c0 = el(2), c1 = el(3), c2 = el(4), ch = el(5), cw = el(6);
        const own = foliage.sway(c0.xyz, c0.w, ch.x, Pe.z).mul(cw.x).add(foliage.sway(c1.xyz, c1.w, ch.y, Pe.z).mul(cw.y)).add(foliage.sway(c2.xyz, c2.w, ch.z, Pe.z).mul(cw.z));
        sole = sole.add(ry(own.sub(swayB).mul(Pe.w.mul(fb.w)), X.w.negate()).div(max(Po.x, 1e-4))); }
      const R = body(vec3(ls.mul(ROOT[0]), ROOT[1], ROOT[2])), v = sole.add(up.mul(FOOT_H)).sub(R), dist = max(length(v), 1e-6), u = v.div(dist), d = tclamp(dist, DMIN, DMAX);
      const a = d.mul(d).add(L1 * L1 - L2 * L2).div(d.mul(2.0)), h = sqrt(max(float(L1 * L1).sub(a.mul(a)), 0.0));
      const pole0 = vec3(ls.mul(POLE[0]), POLE[1], POLE[2]), pole = normalize(pole0.sub(u.mul(dot(pole0, u))));
      const K = R.add(u.mul(a)).add(pole.mul(h)), J = R.add(u.mul(d));                                  // ankle, foot joint (out of reach, the foot comes only as far as the leg goes)
      const A0 = mix(R, K, isTarsus), A1 = mix(K, J, isTarsus), e = normalize(A1.sub(A0)), s1 = normalize(cross(e, vec3(1, 0, 0))), s2 = cross(e, s1);
      const bone = A0.add(A1.sub(A0).mul(fold.z)).add(s1.mul(fold.x)).add(s2.mul(fold.y)), boneN = s1.mul(foldN.x).add(s2.mul(foldN.y)).add(e.mul(foldN.z));
      // the foot: flat on the surface, or bent round it (radius rho) as the toes run forward and back
      const f0 = vec3(sin(fb.z), 0, cos(fb.z)), ff = normalize(f0.sub(up.mul(dot(f0, up)))), fx = cross(up, ff), th = fold.z.div(rho), ct = cos(th), st = sin(th), sh = sin(th.mul(0.5));
      const toe = J.sub(up.mul(FOOT_H)).add(fx.mul(fold.x)).add(up.mul(fold.y.mul(ct).sub(rho.mul(2.0).mul(sh).mul(sh)))).add(ff.mul(rho.add(fold.y).mul(st)));
      const toeN = fx.mul(foldN.x).add(up.mul(ct).add(ff.mul(st)).mul(foldN.y)).add(ff.mul(ct).sub(up.mul(st)).mul(foldN.z));
      q = select(isLeg, select(isToe, toe, bone), q); n = select(isLeg, select(isToe, toeN, boneN), n);
    }
    let world = ry(q.mul(Po.x), X.w).add(X.xyz);
    if (swayB) world = world.add(swayB.mul(Pe.w));                      // the same sway as the wood under it
    mat.positionNode = world;
    mat.normalNode = varying(transformNormalToView(ry(n, X.w).normalize())).normalize();      // worked out per vertex (per pixel it would need every attribute above as a varying: more than WebGPU allows)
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
  // ---- the surfaces as they are drawn. The ground mesh has a vertex every third height sample (every sample along the stream), so
  //      between vertices it is not the height field; the stones are their own mesh. A foot has to meet those triangles, so both are
  //      sorted into grids. (garden.js could pass `terrain` and `masks` in ctx; until it does the ground mesh is found in the scene
  //      and the masks are fetched again, which the browser answers from its cache.)
  const tGrid = performance.now();
  const groundMesh = ctx.terrain?.mesh ?? scene.children.find(o => { const gg = o.geometry, bb = gg?.boundingBox, pp = gg?.attributes?.position;
    if (!o.isMesh || o.isInstancedMesh || !gg?.index || !bb || !pp || pp.count < 20000 || bb.max.x - bb.min.x < 20 || bb.max.z - bb.min.z < 20) return false;
    for (let k = 0; k < 5; k++) { const i = Math.floor(pp.count * (k + 0.5) / 5); if (Math.abs(pp.getY(i) - heightAt(pp.getX(i), pp.getZ(i))) > 2e-3) return false; }      // its vertices lie on the height field
    return true; });
  const groundGrid = groundMesh ? triGrid(groundMesh.geometry.attributes.position.array, groundMesh.geometry.index.array, G.xmin - 1.5, G.zmin - 1.5, G.xmax + 1.5, G.zmax + 1.5, 0.12) : null;
  const stoneGrid = st?.P && st.idx ? triGrid(st.P, st.idx, G.xmin - 1.5, G.zmin - 1.5, G.xmax + 1.5, G.zmax + 1.5, 0.08) : null;
  if (!groundGrid) console.warn('birds: the ground mesh was not found; feet follow the height field instead');
  const gridMs = performance.now() - tGrid;
  const groundAt = (x, z) => { const y = groundGrid ? groundGrid.at(x, z) : -1e3; return y > -900 ? y : heightAt(x, z); };
  const stoneAt = (x, z, yMax = 1e9) => (stoneGrid ? stoneGrid.at(x, z, yMax) : topAt(x, z));
  // moss: near the camera moss.js stands strands up to 2 cm high on the ground where it is moss (not gravel, pebbles, path or water).
  // A bird's feet settle part of the way up that pile; the same arithmetic as the moss's own shader.
  let masks = ctx.masks ?? ctx.terrain?.maskTex?.image?.data ?? null; const MR = meta?.terrain?.mask_res ?? meta?.terrain?.res ?? 512, TW = meta?.terrain?.size ?? 40;
  if (!masks && !(QS.get('off') || '').split(',').includes('moss')) try { const r = await fetch(url.replace(/[^/]*$/, 'masks.bin')); if (r.ok) masks = new Uint8Array(await r.arrayBuffer()); } catch { /* no moss allowance */ }
  if (masks && masks.length !== MR * MR * 4) masks = null;
  if ((QS.get('off') || '').split(',').includes('moss')) masks = null;
  const mossCover = (x, z) => { if (!masks) return 0;
    const fx = clamp((x / TW + 0.5) * MR - 0.5, 0, MR - 1.001), fz = clamp((z / TW + 0.5) * MR - 0.5, 0, MR - 1.001), i0 = fx | 0, j0 = fz | 0, tx = fx - i0, tz = fz - j0, o = 4 * (j0 * MR + i0), r = 4 * MR;
    const at = c => ((masks[o + c] * (1 - tx) + masks[o + 4 + c] * tx) * (1 - tz) + (masks[o + r + c] * (1 - tx) + masks[o + r + 4 + c] * tx) * tz) / 255;
    return (1 - at(0)) * (1 - at(1)) * (1 - at(2)) * sstep(0.2, 0.6, (at(3) - 0.5) * 8); };
  const mossAt = (x, z) => (masks ? MOSS_PILE * MOSS_STAND * mossCover(x, z) * (1 - sstep(MOSS_REACH * 0.55, MOSS_REACH * 0.95, Math.hypot(x - camNow.x, z - camNow.z))) * (1 - season.snow.value) : 0);
  /** What a foot stands on at (x, z), away from the perches: the ground mesh (and the moss on it) or a stone. */
  const standAt = (x, z) => Math.max(groundAt(x, z) + mossAt(x, z), stoneAt(x, z));
  const surfaceAt = standAt;
  const camNow = new THREE.Vector3(0, -99, 0);
  const block = (x, z, r) => { for (let dz = -r; dz <= r + 1e-6; dz += CELL) for (let dx = -r; dx <= r + 1e-6; dx += CELL) if (dx * dx + dz * dz <= r * r + 1e-6) { const k = cellOf(x + dx, z + dz); if (k >= 0) occ[k] = 1; } };
  for (let k = 0; k < top.length; k++) if (top[k] > -900) { const x = gx0 + (k % gw + 0.5) * CELL, z = gz0 + (Math.floor(k / gw) + 0.5) * CELL; if (top[k] - heightAt(x, z) > 0.14) occ[k] = 1; }   // tall stones
  for (const s of L.azaleas ?? []) block(s[0], s[1], s[2] + 0.12);
  for (const k of ['lantern', 'basin', 'deer_scarer']) if (L[k]) block(L[k].x, L[k].z, 0.5);
  if (L.bridge) for (let u = -0.1; u <= 1.1; u += 0.05) block(L.bridge.a[0] + (L.bridge.b[0] - L.bridge.a[0]) * u, L.bridge.a[1] + (L.bridge.b[1] - L.bridge.a[1]) * u, 0.55);
  for (const s of L.stream ?? []) block(s[0], s[2], 0.6);

  const mk = (x, y, z, kind, more) => Object.assign({ p: new THREE.Vector3(x, y, z), kind, face: null, sway: null, shelter: false, tree: null, taken: -1, low: kind === 'rock' || kind === 'step' || kind === 'shore' || kind === 'bridge',
    soup: [], wv: [], ground: kind === 'shore', ridge: false, flat: false, rad: 0, cx: x, cz: z, ax: 1, az: 0, top: y + 0.012 }, more);
  const perches = [], trunks = [];                                      // trunks: x, y, z points up each trunk, for flights to keep clear of
  const NEAR = 0.055;                                                   // a perch keeps the triangles within this of it (it may be moved 3 cm to find a footing; the feet and toes reach 2.5 cm more)
  const takeTri = (pe, ax, ay, az, bx, by, bz, cx, cy, cz) => { const q = pe.p;
    if (Math.min(ax, bx, cx) > q.x + NEAR || Math.max(ax, bx, cx) < q.x - NEAR || Math.min(az, bz, cz) > q.z + NEAR || Math.max(az, bz, cz) < q.z - NEAR || Math.min(ay, by, cy) > q.y + 0.08 || Math.max(ay, by, cy) < q.y - 0.08) return false;
    pe.soup.push(ax, ay, az, bx, by, bz, cx, cy, cz); return true; };
  /** The triangles of a placed thing (a mesh, a group, or instanced meshes) near the perches given. */
  const takeFrom = (obj, list) => { if (!obj || !list.length) return; obj.updateMatrixWorld(true); const m4 = new THREE.Matrix4(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
    obj.traverse(o => { if (!o.isMesh || !o.geometry?.attributes?.position) return; const Pp = o.geometry.attributes.position, ix = o.geometry.index, n = ix ? ix.count : Pp.count;
      for (let k = 0; k < (o.isInstancedMesh ? o.count : 1); k++) {
        if (o.isInstancedMesh) { o.getMatrixAt(k, m4); m4.premultiply(o.matrixWorld); } else m4.copy(o.matrixWorld);
        if (o.isInstancedMesh && !list.some(pe => Math.hypot(pe.p.x - m4.elements[12], pe.p.z - m4.elements[14]) < 2.6)) continue;
        for (let t = 0; t + 2 < n; t += 3) { a.fromBufferAttribute(Pp, ix ? ix.getX(t) : t).applyMatrix4(m4); b.fromBufferAttribute(Pp, ix ? ix.getX(t + 1) : t + 1).applyMatrix4(m4); c.fromBufferAttribute(Pp, ix ? ix.getX(t + 2) : t + 2).applyMatrix4(m4);
          for (const pe of list) takeTri(pe, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z); } } }); };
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
      perches.push(mk(x, y, z, 'branch', { face: Math.atan2(dx, dz) + Math.PI / 2, sway: [path, h, treeH], tree: name, shelter: h < 0.62 * treeH, height: h, leaves: Math.floor(hidden.get(i)), rad: ws >= 4 ? wd[ws * i + 3] : 0.006 }));
    }
    // the wood under each of this tree's perches, for the feet
    const mine = perches.filter(o => o.tree === name), ix = wood.idx;
    if (ix) for (let t = 0; t + 2 < ix.length; t += 3) { const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      for (const pe of mine) if (takeTri(pe, P[a], P[a + 1], P[a + 2], P[b], P[b + 1], P[b + 2], P[c], P[c + 1], P[c + 2])) pe.wv.push(wd[ws * ix[t]], wd[ws * ix[t] + 1], wd[ws * ix[t + 1]], wd[ws * ix[t + 1] + 1], wd[ws * ix[t + 2]], wd[ws * ix[t + 2] + 1]); }      // and how the wind takes each of its corners: wood back to the root, height in the tree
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
    const h = 0.06; if (Math.abs(surfaceAt(x + h, z) - surfaceAt(x - h, z)) > 0.045 || Math.abs(surfaceAt(x, z + h) - surfaceAt(x, z - h)) > 0.045) return false;
    const y = standAt(x, z); for (let a = 0; a < 6.2; a += 0.7854) if (Math.abs(standAt(x + Math.cos(a) * 0.011, z + Math.sin(a) * 0.011) - y) > 0.006) return false;      // both feet find a footing, whichever way it faces
    return true;
  };
  const patches = [];
  for (const [x, z, r] of [[2.3, 8.3, 1.3], [-1.9, 6.9, 1.2], [4.0, 6.9, 1.0], [-6.3, 7.9, 1.3], [-5.9, 2.6, 1.0], [2.2, -4.6, 1.2], [-5.6, -3.6, 1.2], [8.3, 4.6, 1.1], [-9.6, 5.0, 1.0]]) {
    let ok = 0; for (let k = 0; k < 40; k++) { const a = rnd() * 6.283, d = Math.sqrt(rnd()) * r; if (groundOK(x + Math.cos(a) * d, z + Math.sin(a) * d)) ok++; }
    if (ok >= 22) patches.push({ x, z, r, n: 0, show: 1 + 1.6 * sstep(-3, 8, z) });                // the ones in front of the veranda are liked best
  }
  // ---- the pond's edge: places to stand with the bill over water (not among the pebbles, which lie a hand deep on the beach)
  const pebbly = (x, z) => { const I = packs?.pebbles?.inst; if (I) for (let i = 0; i < I.length; i += 13) if ((I[i] - x) ** 2 + (I[i + 2] - z) ** 2 < 0.09) return true; return false; };
  if (water?.bounds) { const B = water.bounds, spots = [];
    for (let z = B.z0 - 0.4; z < Math.min(B.z1 + 0.4, VZ - 1); z += 0.1) for (let x = B.x0 - 0.4; x < B.x1 + 0.4; x += 0.1) {
      const y = heightAt(x, z); if (y < waterY + 0.006 || y > waterY + 0.05 || groundAt(x, z) < waterY + 0.004) continue;
      const k = cellOf(x, z); if (k < 0 || occ[k] || topAt(x, z) > y + 0.02 || pebbly(x, z)) continue;
      const gx = heightAt(x + 0.08, z) - heightAt(x - 0.08, z), gz = heightAt(x, z + 0.08) - heightAt(x, z - 0.08), gl = Math.hypot(gx, gz); if (gl < 1e-4) continue;
      const dx = -gx / gl, dz = -gz / gl, wx = x + dx * 0.075, wz = z + dz * 0.075;
      if (!inPond(wx, wz) || heightAt(wx, wz) > waterY - 0.006 || !inPond(x + dx * 0.3, z + dz * 0.3)) continue;
      spots.push([x, groundAt(x, z), z, Math.atan2(dx, dz), wx, wz, rnd()]);
    }
    spots.sort((a, b) => a[6] - b[6]); let kept = 0;
    for (const s of spots) { if (kept >= 6) break; if (perches.some(o => o.kind === 'shore' && Math.hypot(o.p.x - s[0], o.p.z - s[2]) < 2.2)) continue;
      perches.push(mk(s[0], s[1], s[2], 'shore', { face: s[3], drink: true, wx: s[4], wz: s[5] })); kept++; }
  }
  // ---- footing: what is under each perch, to the triangle, and where exactly a bird there stands
  const tFoot = performance.now();
  if (stoneGrid) for (const pe of perches) { if (pe.kind !== 'rock' && pe.kind !== 'step') continue; const seen = new Set(), SP = stoneGrid.P, si = stoneGrid.idx;
    for (let dz = -NEAR; dz <= NEAR + 0.08; dz += 0.08) for (let dx = -NEAR; dx <= NEAR + 0.08; dx += 0.08) { const k = stoneGrid.cellOf(pe.p.x + Math.min(dx, NEAR), pe.p.z + Math.min(dz, NEAR)); if (k < 0) continue;
      for (let q = stoneGrid.start[k]; q < stoneGrid.start[k + 1]; q++) { const t = stoneGrid.list[q]; if (seen.has(t)) continue; seen.add(t); const a = si[3 * t] * 3, b = si[3 * t + 1] * 3, c = si[3 * t + 2] * 3;
        takeTri(pe, SP[a], SP[a + 1], SP[a + 2], SP[b], SP[b + 1], SP[b + 2], SP[c], SP[c + 1], SP[c + 2]); } } }
  for (const name of ['lantern', 'basin', 'bridge']) takeFrom(scene.getObjectByName(name), perches.filter(o => o.kind === name));
  { const nRuns = Math.ceil((G.xmax - G.xmin - 0.01) / 1.8) + 2 * Math.ceil((G.zmax - G.zmin - 0.01) / 1.8);      // the fence: makeFence's group of panels, one instanced mesh per part
    const fence = ctx.fence ?? scene.children.find(o => o.isGroup && o.children.length > 0 && o.children.every(m => m.isInstancedMesh && Math.abs(m.count - nRuns) <= 2));
    takeFrom(fence, perches.filter(o => o.kind === 'fence')); }
  const o3 = { x: 0, y: 0, z: 0 }, o4 = { x: 0, y: 0, z: 0 }, w3 = [0, 0, 0];
  /** The crest of a limb or a rail at s metres along it from the perch: the highest point across it there. */
  function ridgeAt(pe, s, o) {
    const W = pe.rad ? Math.min(0.012, pe.rad + 0.003) : 0.012, cx = pe.cx + pe.ax * s, cz = pe.cz + pe.az * s; let best = -1e3, bt = 0;
    for (let t = -W; t <= W + 1e-9; t += 0.0005) { const y = soupY(pe.soup, cx - pe.az * t, cz + pe.ax * t, pe.top); if (y > best + 1e-4 || (y > best - 1e-4 && Math.abs(t) < Math.abs(bt))) { best = Math.max(best, y); bt = t; } }
    if (best < -900) return false; o.x = cx - pe.az * bt; o.z = cz + pe.ax * bt; o.y = soupY(pe.soup, o.x, o.z, pe.top); return true;
  }
  const surf = (pe, x, z, top) => (!pe ? standAt(x, z) : pe.flat ? pe.p.y : soupY(pe.soup, x, z, top));
  /** Where a foot can stand at (x, z): o gets the point of the surface there (x, y, z), the surface's normal over the foot's length (nx, ny, nz), which way the
   *  toes go (yaw) and how the surface curves under them (k = 1 / radius). pe: the perch the bird is on (null: the ground). False if there is nothing to stand on. */
  function footing(pe, x, z, yaw, size, yRef, o) {
    const top = yRef + 0.02; let y; o.wd = null; o.ww = 0;
    if (pe?.ridge) {                                                    // a limb or a rail: the foot goes on its crest, toes across it
      let s = (x - pe.cx) * pe.ax + (z - pe.cz) * pe.az;
      if (!ridgeAt(pe, s, o) && !ridgeAt(pe, s *= 0.5, o) && !ridgeAt(pe, s = 0, o)) return false;
      x = o.x; y = o.y; z = o.z; yaw = Math.abs(wrap(yaw - pe.face)) < Math.PI / 2 ? pe.face : pe.face + Math.PI;
      if (pe.rad) {                                                     // a limb: round, of a known thickness, and it may climb
        const uy = ridgeAt(pe, s + 0.004, o3) && ridgeAt(pe, s - 0.004, o4) ? clamp((o3.y - o4.y) / 0.008, -1, 1) : 0, nl = Math.hypot(pe.ax * uy, 1, pe.az * uy);
        o.x = x; o.y = y; o.z = z; o.nx = -pe.ax * uy / nl; o.ny = 1 / nl; o.nz = -pe.az * uy / nl; o.yaw = yaw; o.k = 1 / clamp(0.85 * pe.rad, 0.003, 0.05);
        // the wood right there, for the wind: the triangle the foot is on (the shader sways the foot with its three corners)
        const to = soupTri(pe.soup, x, z, pe.top, w3), wv = pe.wv, j = to / 9 * 6;
        if (to >= 0 && j + 5 < wv.length) { const T = pe.soup, a = new Float32Array(18); for (let c = 0; c < 3; c++) { a[6 * c] = T[to + 3 * c]; a[6 * c + 1] = T[to + 3 * c + 1]; a[6 * c + 2] = T[to + 3 * c + 2]; a[6 * c + 3] = wv[j + 2 * c]; a[6 * c + 4] = wv[j + 2 * c + 1]; a[6 * c + 5] = w3[c]; }
          o.wd = a; o.ww = 1; }
        return true;
      }
    } else {
      y = surf(pe, x, z, top);
      if (pe && y < yRef - 0.009) {                                     // nothing to stand on out there: stand closer in
        let f = 0.6; for (; f >= 0; f -= 0.3) { const px = pe.p.x + (x - pe.p.x) * f, pz = pe.p.z + (z - pe.p.z) * f; y = surf(pe, px, pz, top); if (y >= yRef - 0.009) { x = px; z = pz; break; } }
        if (y < yRef - 0.009) return false;
      }
    }
    // the lie of the surface over the foot's length: its slope along and across the toes, and how it curves away under them
    const d = 0.008 * size, lim = 0.006 * size, fx = Math.sin(yaw), fz = Math.cos(yaw), lx = fz, lz = -fx;
    const hf = clamp(surf(pe, x + fx * d, z + fz * d, top), y - lim, y + lim), hb = clamp(surf(pe, x - fx * d, z - fz * d, top), y - lim, y + lim);
    const hl = clamp(surf(pe, x + lx * d, z + lz * d, top), y - lim, y + lim), hr = clamp(surf(pe, x - lx * d, z - lz * d, top), y - lim, y + lim);
    const sf = (hf - hb) / (2 * d), sl = (hl - hr) / (2 * d), nx = -(sf * fx + sl * lx), nz = -(sf * fz + sl * lz), nl = Math.hypot(nx, 1, nz), c = (2 * y - hf - hb) / (d * d);
    o.x = x; o.y = y; o.z = z; o.nx = nx / nl; o.ny = 1 / nl; o.nz = nz / nl; o.yaw = yaw; o.k = c > 1 / FLAT ? Math.min(c, 1 / 0.012) : 1 / FLAT; return true;
  }
  // Each perch: put it exactly on what is drawn there, and keep it only if a bird has a footing on it whichever way it may face.
  { const SX = STANCE[0] * 1.15, SZ = STANCE[2] * 1.15, o = { x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0, yaw: 0, k: 0 };
    const stands = pe => { const hs = pe.face === null ? [0, 0.785, 1.571, 2.356, 3.142, 3.927, 4.712, 5.498] : [pe.face - 0.3, pe.face, pe.face + 0.3, pe.face + Math.PI - 0.3, pe.face + Math.PI, pe.face + Math.PI + 0.3];
      for (const hd of hs) for (const side of [1, -1]) { const c = Math.cos(hd), sn = Math.sin(hd), lx = side * SX, x = pe.p.x + lx * c + SZ * sn, z = pe.p.z + SZ * c - lx * sn;
        if (!footing(pe, x, z, hd, 1.15, pe.p.y, o) || Math.abs(o.y - pe.p.y) > 0.008 || (!pe.ridge && !toesLie(pe, o, 1.15))) return false; }
      return true; };
    // On a stone the toes must lie on it too: each toe's tip, where the shader will lay it (along the slope under the foot), within 3 mm of what is drawn under it.
    // (A pointed top with the toes in the air, or through a facet, is not a place to stand.)
    const toesLie = (pe, o, size) => { const fx0 = Math.sin(o.yaw), fz0 = Math.cos(o.yaw), dp = fx0 * o.nx + fz0 * o.nz; let qx = fx0 - o.nx * dp, qy = -o.ny * dp, qz = fz0 - o.nz * dp; const ql = Math.hypot(qx, qy, qz) || 1; qx /= ql; qy /= ql; qz /= ql;
      const ax = o.ny * qz - o.nz * qy, ay = o.nz * qx - o.nx * qz, az = o.nx * qy - o.ny * qx, rho = 1 / Math.max(o.k, 1 / FLAT) / size;
      for (const [ang, ln] of TOES) { const x = Math.sin(ang) * ln, th = Math.cos(ang) * ln / rho, a = -2 * rho * Math.sin(th / 2) ** 2, c = rho * Math.sin(th);
        const px = o.x + size * (ax * x + o.nx * a + qx * c), py = o.y + size * (ay * x + o.ny * a + qy * c), pz = o.z + size * (az * x + o.nz * a + qz * c), y = soupY(pe.soup, px, pz, pe.p.y + 0.03);
        if (y < -900 || Math.abs(py - y) > 0.003) return false; }
      return true; };
    const put = (pe, x, z) => { const y = soupY(pe.soup, x, z, pe.top); if (y < -900) return false; pe.p.set(x, y, z); return true; };
    let dropped = 0;
    for (const pe of perches) {
      if (pe.ground) continue;
      if (!pe.soup.length) { pe.flat = true; continue; }                // nothing was found under it (a prop that did not load): a level place at its height, as before
      pe.soup = new Float32Array(pe.soup); const x0 = pe.p.x, z0 = pe.p.z;
      if (pe.kind === 'branch' || pe.kind === 'fence') {                 // along a limb or the top rail
        pe.ridge = true; pe.ax = -Math.cos(pe.face); pe.az = Math.sin(pe.face); pe.cx = x0; pe.cz = z0; if (pe.kind === 'fence') { pe.top = pe.p.y + 0.07; pe.rad = 0; }
        let ok = false; for (const sh of [0, 0.006, -0.006, 0.012, -0.012]) { pe.cx = x0 + pe.ax * sh; pe.cz = z0 + pe.az * sh; if (ridgeAt(pe, 0, o) && put(pe, o.x, o.z) && stands(pe)) { ok = true; break; } }
        if (!ok) { pe.bad = true; dropped++; }
        continue;
      }
      pe.top = pe.p.y + 0.03;
      if (pe.kind === 'lantern') { let bx = x0, bz = z0, by = -1e3;      // the very top of the finial
        for (let dz = -0.014; dz <= 0.0141; dz += 0.001) for (let dx = -0.014; dx <= 0.0141; dx += 0.001) { const y = soupY(pe.soup, x0 + dx, z0 + dz, pe.top); if (y > by) { by = y; bx = x0 + dx; bz = z0 + dz; } }
        put(pe, bx, bz); pe.top = pe.p.y + 0.012; continue; }
      let ok = put(pe, x0, z0) && stands(pe);
      for (let ring = 1; ring <= 6 && !ok; ring++) for (let a = 0; a < 6.2 && !ok; a += 0.7854) ok = put(pe, x0 + Math.cos(a) * ring * 0.005, z0 + Math.sin(a) * ring * 0.005) && stands(pe);      // (a pointed stone: try a little to one side)
      if (ok) pe.top = pe.p.y + 0.012; else { pe.bad = true; dropped++; }
    }
    for (let i = perches.length - 1; i >= 0; i--) if (perches[i].bad) perches.splice(i, 1);
    if (dropped) console.info('birds: ' + dropped + ' perches dropped (no footing for both feet)');
  }
  const footMs = performance.now() - tFoot;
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
      c0: new THREE.Vector3(), c1: new THREE.Vector3(), c2: new THREE.Vector3(), c3: new THREE.Vector3(), arc: new Float32Array(65), dest: null, destPatch: null,
      // legs: the two feet (see "feet" below), how far the body has been lowered so they reach, and the sway it left the last branch with
      feet: [1, -1].map(side => spot({ side, on: 0, free: true, landed: false, stepping: false, t: 9, hasB: false, lag: 0, grip: 1, need: 0, over: 0,
        a: spot(), b: spot(), q: spot({ x: 1e9, pe: null, qx: 1e9, qz: 0, qyaw: 0, ok: false }), h: spot({ x: 1e9, pe: null, qx: 1e9, qz: 0, qyaw: 0, ok: false }),      // where it left from, where it is going; two remembered lookups
        sx: 0, sy: 0, sz: 0, jx: 0, jy: 0, jz: 0, kx: 0, ky: 0, kz: 0, rx: 0, ry: 0, rz: 0 })),                                                                          // as drawn: sole, foot joint, ankle, knee
      sink: 0, sinkGoal: 0, swOut: 0, feetNew: true, freeFor: 0, scare: false, threat: null,
      // head: turned by a spring; watching the visitor
      hYawV: 0, hNodV: 0, hTiltV: 0, watch: false, tSacc: 0, tEye: 0, eye: 0, jitY: 0, jitN: 0, glance: 0, hSlow: 0 });
  }
  const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), v3 = new THREE.Vector3(), tc1 = new THREE.Vector3(), tc2 = new THREE.Vector3();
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
    if (instant) { b.heading = want; b.fPhase = 2; b.fT = 0; b.state = 'fly'; leaveGround(b); b.swOut = 0; for (const f of b.feet) { f.free = true; f.landed = false; f.hasB = false; f.t = 9; f.on = 0; } b.feetNew = true; }
    else { b.fY0 = b.heading; b.fDy = wrap(want - b.heading); b.fTurn = Math.abs(b.fDy) < 0.12 ? 0 : Math.max(0.16, Math.abs(b.fDy) * (alarm ? 0.16 : 0.21)); b.fPhase = b.fTurn > 0 ? 0 : 1; b.fT = 0; b.state = 'takeoff'; b.baseY = b.p.y; }
    b.turning = false; b.preen = 0; b.sips = 0;
    return true;
  }
  function leaveGround(b) { if (b.perch) { if (b.perch.taken === b.i) b.perch.taken = -1; b.perch = null; } if (b.patch) { b.patch.n = Math.max(0, b.patch.n - 1); b.patch = null; } }
  function arrive(b) {
    b.p.copy(b.c3); b.perch = b.dest; b.patch = b.destPatch; b.dest = null; b.destPatch = null;
    if (b.swNew && b.perch?.sway) { b.sw0 = b.perch.sway[0]; b.sw1 = b.perch.sway[1]; b.sw2 = b.perch.sway[2]; b.swNew = false; }
    b.sway = b.swayT = b.perch?.sway ? 1 : 0;                           // on the wood, it moves exactly as the wood does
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
        if (d < 0.6 || dc < (alarm ? 5 : 3.4) || segDist(camNow, b.p, pe.p) < keep || (b.threat && pe.p.distanceTo(b.threat.p) < b.threat.r)) w = 0;      // never toward the visitor, nor past them, nor to what scared it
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
    let lot = rnd() * total, k = 0; for (; k < wts.length - 1; k++) { lot -= wts[k]; if (lot <= 0) break; }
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
    if (b.watch) { watching(b, dt); return; }
    b.tLook -= dt; if (b.tLook > 0) return;
    b.tLook = rr(0.35, 1.7) * slow;
    const toCam = wrap(Math.atan2(camNow.x - b.p.x, camNow.z - b.p.z) - b.heading), near = b.p.distanceTo(camNow) < 7;
    b.hYawT = near && rnd() < 0.3 && Math.abs(toCam) < 1.5 ? toCam * 0.9 : rr(-1.25, 1.25) * (rnd() < 0.3 ? 0.3 : 1);
    b.hTiltT = rnd() < 0.3 ? rr(-0.32, 0.32) : 0; b.hNodT = rr(-0.14, 0.2);
  }
  /** Within 5 m the head follows the visitor: one eye turned on them (the head tilted so that it looks up at them) or the bill, held in fixations with small quick
   *  steps between; every few fixations it changes the way it looks (the other eye, the bill, a glance away), which is a slower, larger turn. */
  function watching(b, dt) {
    const dx = camNow.x - b.p.x, dz = camNow.z - b.p.z, az = wrap(Math.atan2(dx, dz) - b.heading), el = clamp(Math.atan2(camNow.y - b.p.y - 0.05 * b.size, Math.hypot(dx, dz)), -0.7, 0.8);
    b.tSacc -= dt;
    if (b.tSacc <= 0) { b.tSacc = rr(0.35, 1.3); b.jitY = rr(-0.08, 0.08); b.jitN = rr(-0.05, 0.05);
      if (--b.tEye <= 0) { const r = rnd(), near = az >= 0 ? 1 : -1, e = r < 0.5 ? near : r < 0.62 ? -near : r < 0.9 ? 0 : 2;      // eye +1 is the +x eye; its line of sight is EYE_AX round from the bill; 2 = a glance elsewhere
        if (e !== b.eye) { b.eye = e; b.hSlow = Math.max(b.hSlow, 0.35); } b.tEye = e === 2 ? 1 : 2 + Math.floor(rnd() * 5); if (e === 2) { b.tSacc = rr(0.3, 0.7); b.glance = rr(-1.2, 1.2); } } }
    if (b.eye === 2) { b.hYawT = b.glance; b.hNodT = b.jitN; b.hTiltT = 0; return; }
    let eye = b.eye; if (Math.abs(az - eye * EYE_AX) > NECK_MAX) eye = az >= 0 ? 1 : -1;                // past what the neck can do: the eye on that side
    b.hYawT = clamp(az - eye * EYE_AX + b.jitY, -NECK_MAX, NECK_MAX);
    b.hNodT = eye === 0 ? clamp(el - 0.18 * Math.max(b.pitch, 0) + b.jitN, -0.5, 0.6) : 0.2 * el + b.jitN; b.hTiltT = eye === 0 ? 0 : clamp(eye * el * 0.85, -0.5, 0.5);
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
    if (b.act === 1) {                                                  // a hop: gather, then a short arc, turning as it goes
      b.hT += dt; if (b.hT < HOP_PRE) { b.crouchT = 0.0145; b.pitchT = 0.34; b.tailPT = 0.26; return; }
      const u = Math.min(1, (b.hT - HOP_PRE) / b.hD), k = u * u * (3 - 2 * u), y0 = standAt(b.hx0, b.hz0), y1 = standAt(b.hx1, b.hz1);
      b.p.set(b.hx0 + (b.hx1 - b.hx0) * k, y0 + (y1 - y0) * k + 4 * b.hH * u * (1 - u), b.hz0 + (b.hz1 - b.hz0) * k); b.heading = b.hY0 + b.hDy * k;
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
      for (const f of b.feet) { f.landed = false; f.hasB = false; }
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
      if (b.fT >= (b.fAlarm ? 0.07 : 0.11)) { b.fPhase = 2; b.fT = 0; b.swOut = b.sway; leaveGround(b); for (const f of b.feet) { f.landed = false; f.hasB = false; } }
      return;
    }
    if (b.fPhase === 3) {                                               // down: a last flutter, then fold and settle
      b.fT += dt; b.p.copy(b.c3); if (!b.perch || b.perch.ground) b.p.y += (standAt(b.c3.x, b.c3.z) - b.c3.y) * sstep(0, 0.3, b.fT);      // (the moss under it may have grown or shrunk since it set out)
      b.rollT = 0; b.pitchT = restPitch(b.perch); b.kPitch = 12; b.legT = 1; b.tailFT = b.fT < 0.12 ? 0.6 : 0; b.tailPT = b.fT < 0.16 ? 0.35 : 0.1;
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
    b.legT = tau > T - 0.26 ? 1 : 0; b.crouchT = tau > T - 0.1 && !b.fExit ? 0.007 : 0.002; b.tailFT = Math.max(tau < ta ? 0.5 : 0.15, flare); b.tailPT = -0.45 * flare * (1 - ease) + 0.25 * ease;
    b.state = tau < ta + 0.05 ? 'takeoff' : tau > T - td ? 'land' : 'fly';
    if (b.fExit) b.visT = tau > T - 0.7 ? 0 : 1; else b.visT = 1;
    // a branch moves in the wind: let go of the old one's sway as the feet leave it, and be moving exactly with the new one by the time they touch
    { const offT = Math.min(0.25, 0.4 * T), onT = Math.min(0.3, 0.45 * T);
      if (tau < offT) b.sway = b.swOut * (1 - sstep(0, offT, tau));
      else { if (b.swNew) { b.sw0 = b.dest.sway[0]; b.sw1 = b.dest.sway[1]; b.sw2 = b.dest.sway[2]; b.swNew = false; } b.sway = b.dest?.sway ? sstep(T - onT, T - 0.05, tau) : 0; }
      b.swayT = b.sway; }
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

  // ================================================================ feet
  // A foot's place: the point its sole rests on (x, y, z), the surface's normal there, which way its toes go (yaw) and how the surface curves under them
  // (k = 1 / radius), all in the world (for a bird on a branch: where the wood is at rest; the shader sways bird and branch alike).
  const HOP_PRE = 0.06, TOE_OUT = 0.12, STEP_V = 0.25, EYE_AX = 1.15, NECK_MAX = 1.75, SWAY_SLACK = 0.003;
  const lc = { x: 0, y: 0, z: 0 }, rt = { x: 0, y: 0, z: 0 }, sp = spot(), sp2 = spot(), tg = spot();
  /** A point of the body (model units) where the shader puts it: tipped about the hips, sunk by the crouch, rolled. */
  const bodyPt = (x, y, z, pitch, crouch, roll, o) => { const c = Math.cos(pitch), sn = Math.sin(pitch), dy = y - HIPc[1], dz = z - HIPc[2], qy = HIPc[1] + dy * c + dz * sn - crouch, qz = HIPc[2] + dz * c - dy * sn;
    const cr = Math.cos(roll), sr = Math.sin(roll), ex = x - CENc[0], ey = qy - CENc[1]; o.x = CENc[0] + ex * cr - ey * sr; o.y = CENc[1] + ex * sr + ey * cr; o.z = qz; return o; };
  const toWorld = (b, l, o) => { const c = Math.cos(b.heading), sn = Math.sin(b.heading), k = b.size, x = l.x, z = l.z; o.x = b.p.x + k * (x * c + z * sn); o.y = b.p.y + k * l.y; o.z = b.p.z + k * (z * c - x * sn); return o; };
  const toLocal = (b, x, y, z, o) => { const c = Math.cos(b.heading), sn = Math.sin(b.heading), dx = (x - b.p.x) / b.size, dz = (z - b.p.z) / b.size; o.x = dx * c - dz * sn; o.y = (y - b.p.y) / b.size; o.z = dz * c + dx * sn; return o; };
  const copySpot = (o, a) => { o.x = a.x; o.y = a.y; o.z = a.z; o.nx = a.nx; o.ny = a.ny; o.nz = a.nz; o.yaw = a.yaw; o.k = a.k; o.wd = a.wd; o.ww = a.ww; return o; };
  const mixSpot = (o, a, c, u) => { const nx = a.nx + (c.nx - a.nx) * u, ny = a.ny + (c.ny - a.ny) * u, nz = a.nz + (c.nz - a.nz) * u, nl = Math.hypot(nx, ny, nz) || 1, yaw = a.yaw + wrap(c.yaw - a.yaw) * u, k = a.k + (c.k - a.k) * u;
    const wd = c.wd && (c.ww > 0 || !a.wd) ? c.wd : a.wd, ww = wd ? a.ww + (c.ww - a.ww) * u : 0;      // (leaving or reaching for a branch, the foot takes up or lets go of the wood's sway by degrees)
    o.x = a.x + (c.x - a.x) * u; o.y = a.y + (c.y - a.y) * u; o.z = a.z + (c.z - a.z) * u; o.nx = nx / nl; o.ny = ny / nl; o.nz = nz / nl; o.yaw = yaw; o.k = k; o.wd = wd; o.ww = ww; return o; };
  const stanceXZ = (b, side, x, z, hd, o) => { const c = Math.cos(hd), sn = Math.sin(hd), lx = side * STANCE[0] * b.size, lz = STANCE[2] * b.size; o.x = x + lx * c + lz * sn; o.z = z + lz * c - lx * sn; return o; };
  /** footing(), remembered for a foot that has not moved (a perched bird's feet are looked up once, not every frame). */
  function spotAt(pe, x, z, yaw, b, yRef, o, memo) {
    if (pe && memo && memo.pe === pe && Math.abs(memo.qx - x) < 1e-6 && Math.abs(memo.qz - z) < 1e-6 && Math.abs(memo.qyaw - yaw) < 1e-6) { copySpot(o, memo); return memo.ok; }
    const ok = footing(pe, x, z, yaw, b.size, yRef, o);
    if (!ok) { o.x = x; o.y = yRef; o.z = z; o.nx = 0; o.ny = 1; o.nz = 0; o.yaw = yaw; o.k = 1 / FLAT; o.wd = null; o.ww = 0; }      // (nothing under it: level with the bird)
    if (pe && memo) { memo.pe = pe; memo.qx = x; memo.qz = z; memo.qyaw = yaw; memo.ok = ok; copySpot(memo, o); }
    return ok;
  }
  /** Where foot f is when it is drawn up under the belly: a place like any other, carried by the body. */
  function tuckOf(b, f, o) {
    const c = Math.cos(b.pitch), sn = Math.sin(b.pitch), cr = Math.cos(b.roll), sr = Math.sin(b.roll), ch = Math.cos(b.heading), sh = Math.sin(b.heading);
    const py = TUCKN[1] * c + TUCKN[2] * sn, nz = TUCKN[2] * c - TUCKN[1] * sn, nx = TUCKN[0] * cr - py * sr, ny = TUCKN[0] * sr + py * cr;
    bodyPt(f.side * TUCK[0], TUCK[1], TUCK[2], b.pitch, b.crouch + b.sink, b.roll, lc); lc.x -= nx * FOOT_H; lc.y -= ny * FOOT_H; lc.z -= nz * FOOT_H; toWorld(b, lc, o);
    o.nx = nx * ch + nz * sh; o.ny = ny; o.nz = nz * ch - nx * sh; o.yaw = b.heading; o.k = 1 / TUCKR; o.wd = null; o.ww = 0; return o;
  }
  /** The leg of foot f as the shader draws it (the same two-bone solve), the body lowered by `sink`. Fills, in the world: f.rx.. the knee, f.kx.. the ankle, f.jx.. the foot joint,
   *  f.sx.. the sole's point as drawn; f.over = how far the foot's place is beyond the leg's reach (model units; 0 = it reaches), f.need = how much lower the body must be to reach it. */
  function legOf(b, f, sink) {
    const ch = Math.cos(b.heading), sh = Math.sin(b.heading), nx = f.nx * ch - f.nz * sh, ny = f.ny, nz = f.nz * ch + f.nx * sh;
    bodyPt(f.side * ROOT[0], ROOT[1], ROOT[2], b.pitch, b.crouch + sink, b.roll, rt); toLocal(b, f.x, f.y, f.z, lc);
    const jx = lc.x + nx * FOOT_H, jy = lc.y + ny * FOOT_H, jz = lc.z + nz * FOOT_H; let vx = jx - rt.x, vy = jy - rt.y, vz = jz - rt.z;
    const dist = Math.max(Math.hypot(vx, vy, vz), 1e-6), d = clamp(dist, DMIN, DMAX); vx /= dist; vy /= dist; vz /= dist;
    const a = (L1 * L1 - L2 * L2 + d * d) / (2 * d), h = Math.sqrt(Math.max(L1 * L1 - a * a, 0));
    let px = f.side * POLE[0], py = POLE[1], pz = POLE[2]; const pd = px * vx + py * vy + pz * vz; px -= vx * pd; py -= vy * pd; pz -= vz * pd; const pl = Math.hypot(px, py, pz) || 1;
    const hor2 = (jx - rt.x) ** 2 + (jz - rt.z) ** 2, dy = rt.y - jy;
    const reach = DMAX - (f.wd ? SWAY_SLACK * f.ww * b.sway / b.size : 0);                         // (on swaying wood the foot's place moves a little against the body: keep that much in hand)
    f.over = Math.max(0, dist - reach); f.need = dist > reach ? Math.max(0, hor2 < reach * reach ? dy - Math.sqrt(reach * reach - hor2) : dy) : 0;
    const X = rt.x, Y = rt.y, Z = rt.z;
    lc.x = X; lc.y = Y; lc.z = Z; toWorld(b, lc, sp); f.rx = sp.x; f.ry = sp.y; f.rz = sp.z;
    lc.x = X + vx * a + px / pl * h; lc.y = Y + vy * a + py / pl * h; lc.z = Z + vz * a + pz / pl * h; toWorld(b, lc, sp); f.kx = sp.x; f.ky = sp.y; f.kz = sp.z;
    lc.x = X + vx * d; lc.y = Y + vy * d; lc.z = Z + vz * d; toWorld(b, lc, sp); f.jx = sp.x; f.jy = sp.y; f.jz = sp.z;
    lc.x -= nx * FOOT_H; lc.y -= ny * FOOT_H; lc.z -= nz * FOOT_H; toWorld(b, lc, sp); f.sx = sp.x; f.sy = sp.y; f.sz = sp.z;
  }
  const setFoot = (f, o, lift) => { copySpot(f, o); f.y += lift; };
  const drawnSpot = (f, o) => { copySpot(o, f); o.x = f.sx; o.y = f.sy; o.z = f.sz; return o; };
  /** Standing (perched, on the ground, turning on the spot, crouched to spring, just landed): each foot is on the surface under its place in the stance. A foot within a few
   *  millimetres of its place stays where it is; further off it steps there; in a hop-turn both leave the surface with the body and come down in the new stance. */
  function feetStand(b, dt) {
    const pe = b.perch && !b.perch.ground ? b.perch : null, base = pe ? pe.p.y : standAt(b.p.x, b.p.z), settled = b.state === 'look' || b.state === 'peck' || b.state === 'perch' || b.state === 'drink' || b.state === 'preen';
    if (!pe && settled && !b.turning) b.p.y = base;                    // (the moss under a bird on the ground grows as the visitor comes near)
    const moving = b.turning || (b.state === 'takeoff' && b.fPhase === 0), lift = moving ? Math.max(0, b.p.y - b.baseY) : 0; let anyFree = false;      // (only a hop-turn takes the feet off the surface)
    for (const f of b.feet) {
      stanceXZ(b, f.side, b.p.x, b.p.z, b.heading, tg); const yaw = b.heading + f.side * TOE_OUT;
      f.landed = false; if (b.feetNew) { f.free = false; f.hasB = false; f.stepping = false; f.grip = 1; f.x = 1e9; }
      if (f.free) {                                                     // still coming down from a hop or a flight: it touches when the leg can reach its place
        spotAt(pe, f.hasB ? f.b.x : tg.x, f.hasB ? f.b.z : tg.z, yaw, b, base, tg, null); setFoot(f, tg, lift); legOf(b, f, b.sink);
        if (f.over > 0 && b.freeFor < 0.25) { f.on = 0; f.grip = 0; anyFree = true; continue; }
        f.free = false; f.hasB = false; f.stepping = false;
      } else {
        spotAt(pe, tg.x, tg.z, yaw, b, base, tg, f.q);                  // its place in the stance
        const dx = tg.x - f.x, dz = tg.z - f.z; let lag = Math.hypot(dx, dz);
        if (lag > 0.03 * b.size) lag = 0;                               // (put down somewhere new)
        else if (lag > 1e-5 && (moving || f.stepping || lag > 0.0025 * b.size)) { const st = Math.min(lag, STEP_V * dt); f.stepping = !moving; lag -= st; if (lag > 1e-5) { tg.x -= dx / (lag + st) * lag; tg.z -= dz / (lag + st) * lag; } }
        else if (lag > 1e-5) { tg.x = f.x; tg.z = f.z; lag = 0; f.stepping = false; }                   // near enough: it stays where it stands
        if (lag <= 1e-5) f.stepping = false;
        if (Math.abs(tg.x - f.q.x) > 1e-7 || Math.abs(tg.z - f.q.z) > 1e-7) spotAt(pe, tg.x, tg.z, yaw, b, base, tg, f.h);      // (not at its stance place: look up what is under where it is)
        setFoot(f, tg, lift + (lag > 1e-5 ? Math.min(0.004 * b.size, lag * 0.6) : 0)); f.lag = lag;
      }
      f.grip = Math.min(1, f.grip + dt / 0.12); f.on = f.y - tg.y < 3e-4 ? 1 : 0;
    }
    b.freeFor = anyFree ? b.freeFor + dt : 0; b.feetNew = false;
  }
  /** A hop: the feet stay where they stand while the legs straighten (push-off) and leave when a leg is at full stretch; they are drawn up with the body, then
   *  put out to where they will land, and touch when the leg can reach. The crouch that follows (onGround's bump) bends the legs: they take the landing. */
  function feetHop(b, dt) {
    const u = clamp((b.hT - HOP_PRE) / b.hD, 0, 1), hdF = b.hY0 + b.hDy;
    for (const f of b.feet) {
      if (f.landed) { spotAt(null, f.x, f.z, f.yaw, b, 0, tg, null); setFoot(f, tg, 0); f.on = 1; continue; }
      if (!f.free) {
        spotAt(null, f.x, f.z, f.yaw, b, 0, tg, null); setFoot(f, tg, 0); f.on = 1; legOf(b, f, b.sink);
        if (!(u > 0 && (f.over > 0 || u > 0.45))) continue;
        f.free = true; f.grip = 0; f.t = 0; drawnSpot(f, f.a); stanceXZ(b, f.side, b.hx1, b.hz1, hdF, f.b); f.hasB = true;
      }
      // off the ground the leg folds at once (the foot comes up under the body, toes hanging), and from the top of the hop it is put out to where it will land
      f.t += dt; const s = sstep(0.5, 0.88, u), ch = Math.cos(b.heading), sh = Math.sin(b.heading);
      lc.x = f.side * STANCE[0]; lc.y = 0.011; lc.z = STANCE[2] - 0.004; toWorld(b, lc, tg); tg.nx = 0.48 * sh; tg.ny = 0.877; tg.nz = 0.48 * ch; tg.yaw = b.heading; tg.k = 1 / 0.006; tg.wd = null; tg.ww = 0;
      if (f.t < 0.075) mixSpot(tg, f.a, tg, sstep(0, 0.075, f.t));
      spotAt(null, f.b.x, f.b.z, hdF + f.side * TOE_OUT, b, 0, f.b, null); if (s > 0) mixSpot(tg, tg, f.b, s);
      setFoot(f, tg, 0); f.on = 0;
      if (s >= 1) { legOf(b, f, 0); if (f.over <= 0) { f.free = false; f.landed = true; f.hasB = false; f.on = 1; f.grip = 1; } }
    }
  }
  /** A flight: the feet push off and leave when a leg is at full stretch, are drawn up under the belly, and in the last third of a second reach for where they will stand. */
  function feetFly(b, dt) {
    const T = b.fDur, tau = Math.min(b.fT, T), reachT = Math.min(0.3, 0.5 * T), w = b.fExit ? 0 : sstep(T - reachT, T - reachT * 0.25, tau), pe = b.dest && !b.dest.ground ? b.dest : null; let settle = 0;
    for (const f of b.feet) {
      if (f.landed) { setFoot(f, f.b, 0); f.on = 1; continue; }
      if (!f.free) {
        legOf(b, f, b.sink); if (!(f.over > 0 || tau > 0.12)) { f.on = 1; continue; }
        f.free = true; f.grip = 0; f.t = 0; f.hasB = false; drawnSpot(f, f.a);
      }
      f.t += dt; tuckOf(b, f, tg); if (f.t < 0.16) mixSpot(tg, f.a, tg, sstep(0, 0.16, f.t));
      if (w > 0) {
        if (!f.hasB) { const tx = b.c3.x - b.c2.x, tz = b.c3.z - b.c2.z, hdF = tx * tx + tz * tz > 1e-4 ? Math.atan2(tx, tz) : b.heading;      // the way it will be facing as it comes in
          stanceXZ(b, f.side, b.c3.x, b.c3.z, hdF, f.b); spotAt(pe, f.b.x, f.b.z, hdF + f.side * TOE_OUT, b, b.c3.y, f.b, null); f.hasB = true; }
        else if (!pe) spotAt(null, f.b.x, f.b.z, f.b.yaw, b, 0, f.b, null);
        mixSpot(tg, tg, f.b, w);
      }
      setFoot(f, tg, 0); f.on = 0;
      if (f.hasB && w > 0.5) {                                          // how far the body will have to settle for this leg to reach its place (a limb that climbs puts one foot lower than the other)
        const px = b.p.x, py = b.p.y, pz = b.p.z; b.p.copy(b.c3); copySpot(sp2, f); copySpot(f, f.b); legOf(b, f, 0); settle = Math.max(settle, f.need); copySpot(f, sp2); b.p.set(px, py, pz); }
      if (w >= 1) { legOf(b, f, b.sink); if (f.over <= 0) { f.free = false; f.landed = true; f.on = 1; f.grip = 1; } }
    }
    b.sinkGoal = settle * sstep(T - 0.14, T - 0.03, tau);               // it comes down that much lower, so both feet touch as it arrives
  }
  /** After the feet have their places: lower the body until the ones it stands on are within reach, then tell the shader. */
  function sendFeet(b, dt, standing) {
    let need = 0, held = false;
    for (const f of b.feet) if (!f.free && (standing || !f.landed)) { held = true; if (standing) { legOf(b, f, 0); need = Math.max(need, f.need * f.grip); } }
    if (standing && held) b.sink = need; else if (!held || b.sinkGoal > 0) b.sink = Math.max(b.sinkGoal, b.sink - 0.1 * dt, 0);       // (in the air it is let go gently)
    const ch = Math.cos(b.heading), sh = Math.sin(b.heading);
    for (let k = 0; k < 2; k++) { const f = b.feet[k], U = feetU.array, o = b.i * FU + k * FS, w = f.wd;
      legOf(b, f, b.sink); if (f.on && f.over > 1e-5) f.on = 0;
      toLocal(b, f.x, f.y, f.z, lc); U[o].set(lc.x, lc.y, lc.z, 1 / Math.max(f.k, 1 / FLAT) / b.size);      // (the radius, like the rest, in the model's own units) U[o + 1].set(f.nx * ch - f.nz * sh, f.nz * ch + f.nx * sh, wrap(f.yaw - b.heading), w ? f.ww : 0);
      if (w) { U[o + 2].set(w[0], w[1], w[2], w[3]); U[o + 3].set(w[6], w[7], w[8], w[9]); U[o + 4].set(w[12], w[13], w[14], w[15]); U[o + 5].set(w[4], w[10], w[16], 0); U[o + 6].set(w[5], w[11], w[17], 0); }
      else U[o + 6].set(0, 0, 0, 0); }
  }
  function feetOf(b, dt) {
    const air = (b.state === 'takeoff' || b.state === 'fly' || b.state === 'land') && b.fPhase === 2; b.sinkGoal = 0;
    if (b.state === 'away') { for (const f of b.feet) { tuckOf(b, f, tg); setFoot(f, tg, 0); f.free = true; f.landed = false; f.hasB = false; f.t = 9; f.on = 0; } }
    else if (air) feetFly(b, dt); else if (b.state === 'hop') feetHop(b, dt); else feetStand(b, dt);
    sendFeet(b, dt, !air && b.state !== 'hop' && b.state !== 'away');
  }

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
      b.sp = f.sp; b.size = f.sp ? 1.12 : 0.94; b.p.set(f.x, y, z); b.heading = f.yaw; b.vis = 1; b.pitch = pitch; b.crouch = f.crouch ?? 0; b.roll = 0; b.perch = null; b.turning = false; b.sink = 0;
      b.state = f.leg ? 'test' : 'away'; b.feetNew = true; feetOf(b, 0); b.state = 'test';
      inst.set([f.x, y, z, f.yaw, b.size, pitch, 0, b.crouch + b.sink, f.flapA ?? 0, f.flapB ?? 0, f.fold ?? 0, f.leg ?? 0,
        -pitch * (pitch > 0 ? 0.82 : 0.25), f.hYaw ?? 0, f.hNod ?? 0, f.hTilt ?? 0, f.tailP ?? 0, f.tailF ?? 0, f.fluff ?? 0, f.sp, 0, 0, 4, 0], o); shade(b); });
    instBuf.needsUpdate = true; blobBuf.needsUpdate = true; mark();
  }

  const chase = (cur, goal, rate, dt) => cur + (goal - cur) * (1 - Math.exp(-rate * dt));
  /** The head turns as a critically damped spring with a top speed: quick as a bird's, and never a jump (rate 1/s, vmax rad/s). */
  const turnHead = (b, key, vel, goal, rate, vmax, dt) => { const x0 = b[key], c1 = x0 - goal, c2 = b[vel] + rate * c1, e = Math.exp(-rate * dt); let x = goal + (c1 + c2 * dt) * e, v = (c2 - rate * (c1 + c2 * dt)) * e;
    if (Math.abs(x - x0) > vmax * dt) { x = x0 + Math.sign(x - x0) * vmax * dt; v = Math.sign(x - x0) * vmax; } b[key] = x; b[vel] = v; };
  /** dt, t seconds; wind 0..1.5; cam: the camera's position (they keep their distance) */
  function update(dt, t, wind = 0, cam = null) {
    if (cam) camNow.copy(cam); windNow = wind;
    if (TEST === 1) { writeFixed(); return; }
    if (!(dt > 0)) return;
    for (let i = 0; i < COUNT; i++) {
      const b = birds[i], here = present(b), still = b.state === 'perch' || b.state === 'look' || b.state === 'preen' || b.state === 'drink' || b.state === 'peck';
      if (b.state === 'away') {
        if (here) { b.waitGo += dt; if (b.waitGo > 1.5 + b.i * 1.3) { b.vis = 0; b.fold = 0; b.leg = 0; b.amp = 1; b.pitch = 0.1; b.sway = 0; if (decideFrom(b)) b.waitGo = 0; else b.waitGo -= 1; } } else b.waitGo = 0;
      } else if (!here && still && !b.turning) { b.waitGo += dt; if (b.waitGo > 0.4 + ((b.i * 5) % COUNT) * 0.9) { if (launch(b, b.exit, null, null, { exit: true })) b.waitGo = 0; else b.waitGo -= 0.5; } }
      else if (here) b.waitGo = 0;
      // the visitor too close, a neighbour gone up in alarm, or scare()
      if (still && here && b.alarmIn < 0 && b.p.distanceTo(camNow) < (b.sp ? 2.2 : 2.4)) b.alarmIn = 0;
      if (b.scare) {
        if (still) { if (b.turning) { b.turning = false; b.p.y = b.baseY; }
          if (decide(b, true) || decide(b, false) || launch(b, b.exit, null, null, { exit: true, alarm: true })) { b.alarmIn = -1; startle(b); } b.scare = false; b.threat = null; }
        else if (b.state !== 'hop' && !(b.state === 'land' && b.fPhase === 3)) { b.scare = false; b.threat = null; }      // already in the air (a hop or a landing is over in a moment: then it goes)
      }
      if (b.alarmIn >= 0) { b.alarmIn -= dt; if (b.alarmIn < 0 && still && !b.turning) { if (decide(b, true) || decide(b, false)) startle(b); else b.alarmIn = 0.3; } else if (b.alarmIn < 0 && !still) b.alarmIn = -1; }
      // within about 5 m they watch the visitor (looking() does the watching, whenever the head is free)
      { const w = b.state !== 'away' && b.p.distanceTo(camNow) < (b.watch ? 5.6 : 5.0); if (w !== b.watch) { b.watch = w; b.hSlow = 0.6; b.tSacc = 0; b.tEye = 0; b.tLook = Math.min(b.tLook, 0.05); } }      // (it takes up, and leaves off, with an unhurried turn)

      switch (b.state) {
        case 'perch': case 'preen': case 'drink': perched(b, dt, t, wind); if (b.state === 'perch' && b.tLeft <= 0 && !b.turning && here) { if (!decide(b)) b.tLeft = rr(1, 3); } break;
        case 'look': case 'hop': case 'peck': onGround(b, dt, t); if (b.state === 'look' && b.act === 0 && b.groundFor <= 0 && !b.turning && here) { if (!decide(b)) b.groundFor = rr(2, 5); } break;
        case 'takeoff': case 'fly': case 'land': flying(b, dt, t); break;
      }
      // every pose value follows its target; nothing is set outright
      b.pitch = chase(b.pitch, b.pitchT, b.kPitch, dt); b.roll = chase(b.roll, b.rollT, 9, dt); b.crouch = chase(b.crouch, b.crouchT, 26, dt);
      b.fold = chase(b.fold, b.foldT, 30, dt); b.leg = chase(b.leg, b.legT, 14, dt); b.fluff = chase(b.fluff, b.fluffT, 6, dt);
      b.tailP = chase(b.tailP, b.tailPT, 24, dt); b.tailF = chase(b.tailF, b.tailFT, 12, dt); b.amp = chase(b.amp, b.ampT, 26, dt);
      { const slow = b.hSlow > 0; b.hSlow = Math.max(0, b.hSlow - dt);  // quick steps (as birds make them); a slower turn when it starts or stops watching, or changes eye
        turnHead(b, 'hYaw', 'hYawV', b.hYawT, slow ? 11 : 30, slow ? 4.5 : 9, dt); turnHead(b, 'hNod', 'hNodV', b.hNodT, slow ? 11 : 24, slow ? 3 : 6, dt); turnHead(b, 'hTilt', 'hTiltV', b.hTiltT, slow ? 11 : 22, slow ? 3 : 6, dt); }
      b.sway = chase(b.sway, b.swayT, 10, dt); b.vis = chase(b.vis, b.state === 'away' ? 0 : b.visT, 5, dt);
      b.phase += dt * 6.2832 * b.freq * b.beat; if (b.phase > 6283.2) b.phase -= 6283.2;
      feetOf(b, dt);                                                     // the feet, and with them how far the body is lowered onto them
      const sw = Math.sin(b.phase), up = Math.max(0, Math.cos(b.phase)), o = i * STRIDE;
      inst[o] = b.p.x; inst[o + 1] = b.p.y; inst[o + 2] = b.p.z; inst[o + 3] = b.heading;
      inst[o + 4] = b.size * b.vis; inst[o + 5] = b.pitch; inst[o + 6] = b.roll; inst[o + 7] = b.crouch + b.sink;
      inst[o + 8] = b.amp * (0.14 + 0.98 * sw); inst[o + 9] = b.amp * 0.5 * Math.sin(b.phase - 1.1); inst[o + 10] = b.fold + (1 - b.fold) * 0.3 * up * b.amp; inst[o + 11] = b.leg;
      inst[o + 12] = -b.pitch * (b.pitch > 0 ? 0.82 : 0.25); inst[o + 13] = b.hYaw; inst[o + 14] = b.hNod; inst[o + 15] = b.hTilt;
      inst[o + 16] = b.tailP; inst[o + 17] = b.tailF; inst[o + 18] = b.fluff; inst[o + 19] = b.sp;
      inst[o + 20] = b.sw0; inst[o + 21] = b.sw1; inst[o + 22] = b.sw2; inst[o + 23] = b.sway;
      shade(b);
    }
    instBuf.needsUpdate = true; blobBuf.needsUpdate = true; mark();
  }
  /** The dark patch under bird b: darkest under the body, drawn out down-sun, softer and larger as the bird rises; none on a branch, a rail or over water. */
  function shade(b) {
    const o = b.i * 8; blob[o + 6] = 0;
    if (b.vis < 0.02 || (b.perch && !b.perch.low) || heightAt(b.p.x, b.p.z) < waterY) return;
    const h = Math.max(0, b.p.y - surfaceAt(b.p.x, b.p.z)); if (h > 0.45) return;
    const sun = look.sunDir.value, hl = Math.max(Math.hypot(sun.x, sun.z), 1e-3), slant = 1 / Math.max(sun.y / hl, 0.28), rain = season.rain.value, grow = 1 + 2.5 * h;
    const half = (0.05 + 0.022 * Math.min(slant, 1.7) * (1 - rain)) * b.size * grow, wide = 0.042 * b.size * grow, far = 0.55 * half + h * Math.min(slant, 2.5);
    const x = b.p.x - sun.x / hl * far, z = b.p.z - sun.z / hl * far, e = 0.04, f = 1 - h / 0.45;
    // it lies on what the bird stands on (the moss's pile included), a hair above it
    blob[o] = x; blob[o + 1] = standAt(x, z) + 0.004 + (MOSS_PILE * (1 - MOSS_STAND) * 0.5 / (MOSS_PILE * MOSS_STAND)) * mossAt(x, z); blob[o + 2] = z; blob[o + 3] = wide; blob[o + 7] = half / wide;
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

  // ---- for the rest of the garden
  /** Something startling at (x, y, z): every bird within `radius` of it takes off now, away from it. Returns how many went. */
  function scare(x, y, z, radius) {
    let n = 0; const at = new THREE.Vector3(x, y, z);
    for (const b of birds) { if (b.state === 'away' || b.vis < 0.5 || b.p.distanceTo(at) > radius) continue;
      const down = b.state === 'perch' || b.state === 'look' || b.state === 'preen' || b.state === 'drink' || b.state === 'peck' || b.state === 'hop' || (b.state === 'land' && b.fPhase === 3) || (b.state === 'takeoff' && b.fPhase < 2);
      if (!down) continue; n++; if (b.state !== 'takeoff') { b.scare = true; b.threat = { p: at, r: Math.max(radius, 1.5) }; } }
    return n;
  }
  /** Which bird a ray meets first (a THREE.Ray, or anything with origin and a unit direction): { index, distance } or null. Each bird is a sphere round its body. */
  function pick(ray) {
    const o = ray.origin, d = ray.direction; let best = null;
    for (const b of birds) { if (b.state === 'away' || b.vis < 0.5) continue;
      const r = (b.fold < 0.5 ? 0.1 : 0.075) * b.size + 0.05 * b.sway * Math.min(windNow, 1.5), cx = b.p.x - o.x, cy = b.p.y + 0.04 * b.size - o.y, cz = b.p.z - o.z;      // (a bird on a branch moves with it: a little slack in the wind)
      const tca = cx * d.x + cy * d.y + cz * d.z, d2 = cx * cx + cy * cy + cz * cz - tca * tca; if (d2 > r * r) continue;
      const thc = Math.sqrt(r * r - d2); if (tca + thc < 0) continue; const dist = Math.max(0, tca - thc);
      if (!best || dist < best.distance) best = { index: b.i, distance: dist }; }
    return best;
  }
  // ---- ?birdmarks: small marks where this file says each ankle (yellow) and foot joint (red) is; they should sit on the drawn ones
  let marks = null, windNow = 0;
  if (QS.has('birdmarks')) { const mg = new THREE.SphereGeometry(0.0011, 8, 6), mm = new THREE.MeshBasicNodeMaterial(); marks = new THREE.InstancedMesh(mg, mm, COUNT * 4);
    for (let k = 0; k < COUNT * 4; k++) marks.setColorAt(k, new THREE.Color(k & 1 ? 0xff2020 : 0xffe020)); marks.frustumCulled = false; marks.layers.set(1); marks.name = 'bird_marks'; scene.add(marks); }
  const mark = () => { if (!marks) return; const m4 = new THREE.Matrix4();
    for (const b of birds) for (let k = 0; k < 2; k++) { const f = b.feet[k], on = b.vis > 0.5 ? 1 : 0; m4.makeScale(on, on, on).setPosition(f.kx, f.ky, f.kz); marks.setMatrixAt(b.i * 4 + k * 2, m4); m4.setPosition(f.jx, f.jy, f.jz); marks.setMatrixAt(b.i * 4 + k * 2 + 1, m4); }
    marks.instanceMatrix.needsUpdate = true; };
  /** For the checks: the legs as drawn (CPU copy of the shader's solve) and the surfaces the feet use. */
  const debug = { setupMs: 0, gridMs, footMs, L1, L2, DMAX, FOOT_H, standAt, groundAt, stoneAt, mossAt, footing, feetU, hasGroundMesh: !!groundGrid, hasMasks: !!masks,
    legs: i => birds[i].feet.map(f => ({ side: f.side, on: f.on, free: f.free, over: f.over, place: [f.x, f.y, f.z], normal: [f.nx, f.ny, f.nz], knee: [f.rx, f.ry, f.rz], ankle: [f.kx, f.ky, f.kz], joint: [f.jx, f.jy, f.jz], sole: [f.sx, f.sy, f.sz], k: f.k, yaw: f.yaw,
      wood: f.wd ? Array.from(f.wd) : null, onWood: f.wd ? f.ww : 0 })) };

  if (TEST === 1) writeFixed(); else { for (const b of birds) if (b.state !== 'away') { b.vis = 1; } update(1e-4, 0, 0, null); }
  debug.setupMs = performance.now() - T0;                               // (loading birds.glb and the masks included)
  return { update, list: birds, perches, patches, mesh, shadows: blobs, scare, pick, debug };
}
