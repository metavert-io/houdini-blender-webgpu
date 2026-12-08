// growth — a vein tree grown in Houdini over a form sculpted in Blender; time is draggable.
// Everything on screen is a pure function of clock.t (growth, bloom, turntable), so seek(t) is repeatable.
import { createApp, loadBin, loadJSON, params } from './common.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import {
  uniform, attribute, float, vec2, vec3, vec4, color, mix, smoothstep, clamp, exp, pow, abs, sin, max, min, length, dot, normalize,
  Fn, cross, positionGeometry, positionLocal, normalLocal, normalView, positionView, positionWorld, screenUV, instancedBufferAttribute, mx_noise_float, mx_fractal_noise_float,
} from 'three/tsl';

const D = './data/growth/';
const Q = k => (params.get(k) !== null ? parseFloat(params.get(k)) : null);

const app = await createApp({
  title: 'Growth',
  subtitle: 'A vein network grown in Houdini: shortest paths from thousands of tips merge toward three roots, over a form sculpted in Blender. Drag time.',
  background: 0x050506,
  bloom: false,
  camera: { fov: 26, pos: [0.4, 1.35, 5.4], target: [0, 1.0, 0], near: 0.1, far: 60 },
});
const { THREE, renderer, scene, camera, controls, post, scenePass, clock, panel, state } = app;

// ------------------------------------------------------------------------------------------------ data
const meta = await loadJSON(D + 'meta.json');
const [hostPos, hostNrm, hostIdx, hostArr, hostVd, hostAO, vPos, vNrm, vBirth, vWidth, vDepth, cIdx, cCount, cDepth,
  bPos, bNrm, bBirth, bRand, bSize, sPos, sNrm, sBirth, sRand, sSize, setGltf] = await Promise.all([
  loadBin(D + 'host_pos.bin'), loadBin(D + 'host_nrm.bin', Int16Array), loadBin(D + 'host_idx.bin', Uint32Array),
  loadBin(D + 'host_arrival.bin', Uint16Array), loadBin(D + 'host_veindist.bin', Uint16Array), loadBin(D + 'host_ao.bin', Uint8Array),
  loadBin(D + 'vein_pos.bin'), loadBin(D + 'vein_nrm.bin', Int16Array), loadBin(D + 'vein_birth.bin', Uint16Array),
  loadBin(D + 'vein_width.bin', Uint16Array), loadBin(D + 'vein_depth.bin', Uint8Array),
  loadBin(D + 'vein_curve_idx.bin', Uint32Array), loadBin(D + 'vein_curve_count.bin', Uint16Array), loadBin(D + 'vein_curve_depth.bin', Uint8Array),
  loadBin(D + 'blossom_pos.bin'), loadBin(D + 'blossom_nrm.bin', Int16Array), loadBin(D + 'blossom_birth.bin', Uint16Array),
  loadBin(D + 'blossom_rand.bin', Uint16Array), loadBin(D + 'blossom_size.bin', Uint16Array),
  loadBin(D + 'spore_pos.bin'), loadBin(D + 'spore_nrm.bin', Int16Array), loadBin(D + 'spore_birth.bin', Uint16Array),
  loadBin(D + 'spore_rand.bin', Uint16Array), loadBin(D + 'spore_size.bin', Uint16Array),
  new GLTFLoader().loadAsync(D + 'set.glb'),
]);
const S = meta.scale;
const f32 = (a, k) => { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] * k; return o; };
const G_MAX = S.arrivalMax * 1.03;          // growth is measured in scene units of path length from the roots

// ------------------------------------------------------------------------------------------------ uniforms
const G = uniform(0);                        // growth distance reached
const uTime = uniform(0);
const AMBER = color(1.0, 0.44, 0.10);
const HOT = color(1.0, 0.78, 0.42);

// ------------------------------------------------------------------------------------------------ stage
const turntable = new THREE.Group();
scene.add(turntable);

scene.backgroundNode = (() => {
  const p = screenUV.sub(vec2(0.5, 0.47));
  const r = length(p.mul(vec2(1.15, 1.0)));
  return mix(color(0.070, 0.062, 0.058), color(0.004, 0.004, 0.006), smoothstep(0.0, 0.62, r));
})();

// studio environment: a few soft boxes, prefiltered
{
  const env = new THREE.Scene();
  env.background = new THREE.Color(0x020203);
  const box = (w, h, col, i, pos) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(col).multiplyScalar(i), side: THREE.DoubleSide }));
    m.position.set(...pos); m.lookAt(0, 1, 0); env.add(m);
  };
  box(7, 5, 0xfff1e0, 7, [-6, 7, 5]);          // big warm key, high left
  box(2.2, 9, 0xcfe0ff, 10, [8, 3, -5]);       // cool rim strip, back right
  box(1.6, 8, 0xffe2c4, 5, [-8, 2.5, -4]);     // warm rim strip, back left
  box(12, 3, 0x9aa6c0, 0.6, [0, -3, 7]);       // faint low fill
  box(5, 5, 0xffffff, 2.0, [0, 11, 0]);        // top
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(env, 0.02).texture;
  scene.environmentIntensity = 0.9;
}
const key = new THREE.DirectionalLight(0xfff0e0, 1.5);
key.position.set(-3.2, 5.5, 3.6); key.target.position.set(0, 0.9, 0);
key.castShadow = true; key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -2, right: 2, top: 2.4, bottom: -1.6, near: 1, far: 14 });
key.shadow.bias = -0.0004; key.shadow.normalBias = 0.012; key.shadow.radius = 5;
const rim = new THREE.DirectionalLight(0xbcd0ff, 1.1); rim.position.set(4.5, 2.5, -4.5);
scene.add(key, key.target, rim);

// ------------------------------------------------------------------------------------------------ host
const hostArrF = f32(hostArr, S.arrivalMax / 65535), hostVdF = f32(hostVd, S.veinDistMax / 65535);
{
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(hostPos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(f32(hostNrm, 1 / 32767), 3));
  g.setAttribute('arrival', new THREE.BufferAttribute(hostArrF, 1));
  g.setAttribute('veindist', new THREE.BufferAttribute(hostVdF, 1));
  g.setAttribute('occ', new THREE.BufferAttribute(f32(hostAO, 1 / 255), 1));
  g.setIndex(new THREE.BufferAttribute(hostIdx, 1));
  const arr = attribute('arrival', 'float'), vd = attribute('veindist', 'float'), occ = attribute('occ', 'float');
  const age = G.sub(arr);
  const grain = mx_fractal_noise_float(positionLocal.mul(46.0), 3, 2.0, 0.5).mul(0.5).add(0.5);
  const cloud = mx_noise_float(positionLocal.mul(3.2)).mul(0.5).add(0.5);
  const wash = smoothstep(0.0, 0.09, age.add(grain.sub(0.5).mul(0.07)));     // glaze creeping out from the veins, ragged edge
  const m = new THREE.MeshPhysicalNodeMaterial();
  const raw = mix(color(0.030, 0.030, 0.032), color(0.050, 0.048, 0.047), grain.mul(cloud));     // dry, unglazed
  const glazed = mix(color(0.012, 0.013, 0.016), color(0.030, 0.022, 0.016), cloud);              // wet black glaze
  const contact = mix(float(1), smoothstep(0.0, 0.022, vd).mul(0.65).add(0.35), smoothstep(-0.01, 0.05, age));
  m.colorNode = mix(raw, glazed, wash).mul(contact).mul(occ.mul(0.6).add(0.4));
  m.roughnessNode = mix(float(0.82).sub(grain.mul(0.12)), float(0.30).add(grain.mul(0.10)), wash);
  m.clearcoatNode = wash.mul(0.5);
  m.clearcoatRoughnessNode = float(0.22);
  m.aoNode = occ;
  // light spilled on the surface by the growth front
  const veinAge = age.add(vd.mul(meta.spread));                              // age of the nearest vein point
  const front = exp(max(veinAge, 0).negate().div(0.06)).mul(exp(min(veinAge, 0).div(0.03)));   // falls off behind and ahead of the tip
  const spill = exp(vd.negate().div(0.016)).mul(front);
  const facing = clamp(dot(normalView, positionView.normalize().negate()), 0, 1);   // no hot rim where the glow is seen edge-on
  m.emissiveNode = color(1.0, 0.40, 0.08).mul(spill.mul(1.3)).mul(facing.mul(facing));
  const mesh = new THREE.Mesh(g, m);
  mesh.castShadow = mesh.receiveShadow = true;
  turntable.add(mesh);
}

// ------------------------------------------------------------------------------------------------ veins: real tubes
const vBirthF = f32(vBirth, S.birthMax / 65535), vWidthF = f32(vWidth, S.widthMax / 65535);
const R_TIP = Q('rtip') ?? 0.00115;          // radius of a hair-thin tip; trunks are widthMax times this
let veinTris = 0;
{
  const SIDES = 7, nC = cCount.length;
  let nV = 0, nI = 0;
  for (let c = 0; c < nC; c++) { nV += cCount[c] * SIDES + 1; nI += (cCount[c] - 1) * SIDES * 6 + SIDES * 3; }
  const pos = new Float32Array(nV * 3), dir = new Float32Array(nV * 3), rad = new Float32Array(nV), birth = new Float32Array(nV), along = new Float32Array(nV);
  const idx = new Uint32Array(nI);
  const P = i => new THREE.Vector3(vPos[i * 3], vPos[i * 3 + 1], vPos[i * 3 + 2]);
  const t = new THREE.Vector3(), n = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  let v = 0, ii = 0, o = 0;
  for (let c = 0; c < nC; c++) {
    const cnt = cCount[c], first = c === 0 ? 0 : o;
    const base = v;
    for (let k = 0; k < cnt; k++) {
      const i = cIdx[o + k], ia = cIdx[o + Math.max(k - 1, 0)], ib = cIdx[o + Math.min(k + 1, cnt - 1)];
      const p = P(i);
      t.copy(P(ib)).sub(P(ia)).normalize();
      n.set(vNrm[i * 3], vNrm[i * 3 + 1], vNrm[i * 3 + 2]).normalize();
      b.crossVectors(t, n).normalize(); n.crossVectors(b, t).normalize();
      // a side branch starts inside its parent: begin at its own width, not the trunk's
      let w = vWidthF[i];
      if (k === 0 && cDepth[c] > 0) w = vWidthF[cIdx[o + 1]];
      const r = R_TIP * w * (k === cnt - 1 ? 0.45 : 1);
      p.addScaledVector(n, r * 0.55);                                // sit on the surface, slightly embedded
      for (let s = 0; s < SIDES; s++) {
        const a = (s / SIDES) * Math.PI * 2;
        d.copy(n).multiplyScalar(Math.cos(a)).addScaledVector(b, Math.sin(a));
        pos.set([p.x, p.y, p.z], v * 3); dir.set([d.x, d.y, d.z], v * 3);
        rad[v] = r; birth[v] = vBirthF[i]; along[v] = cDepth[c]; v++;
      }
      if (k < cnt - 1) for (let s = 0; s < SIDES; s++) {
        const a0 = base + k * SIDES + s, a1 = base + k * SIDES + (s + 1) % SIDES, b0 = a0 + SIDES, b1 = a1 + SIDES;
        idx.set([a0, a1, b0, a1, b1, b0], ii); ii += 6;
      }
    }
    // end cap
    const iL = cIdx[o + cnt - 1], pL = P(iL), iP = cIdx[o + cnt - 2];
    t.copy(pL).sub(P(iP)).normalize();
    pos.set([pL.x, pL.y, pL.z], v * 3); dir.set([t.x, t.y, t.z], v * 3); rad[v] = R_TIP * vWidthF[iL] * 0.5; birth[v] = vBirthF[iL]; along[v] = cDepth[c];
    for (let s = 0; s < SIDES; s++) { idx.set([base + (cnt - 1) * SIDES + s, base + (cnt - 1) * SIDES + (s + 1) % SIDES, v], ii); ii += 3; }
    v++; o += cnt;
  }
  veinTris = nI / 3;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(dir, 3));
  g.setAttribute('radius', new THREE.BufferAttribute(rad, 1));
  g.setAttribute('birth', new THREE.BufferAttribute(birth, 1));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 2);
  const age = G.sub(attribute('birth', 'float')), rad0 = attribute('radius', 'float');
  // the front tapers to a point, then the vessel keeps thickening for a while behind it
  const grow = smoothstep(0.0, 0.07, age).mul(mix(float(0.62), float(1.0), smoothstep(0.0, 0.9, age)));
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 1.0 });
  m.positionNode = positionLocal.add(normalLocal.mul(rad0.mul(grow)));
  m.colorNode = mix(color(1.0, 0.70, 0.30), color(0.92, 0.56, 0.22), smoothstep(0.001, 0.006, rad0));
  m.roughnessNode = float(0.26);
  const frontGlow = exp(max(age, 0).negate().div(0.05));
  const ember = exp(max(age, 0).negate().div(0.45)).mul(0.06);
  // once grown, slow pulses of light travel from the roots out to the tips
  const birthA = attribute('birth', 'float');
  const pulse = pow(sin(birthA.mul(7.0).sub(uTime.mul(1.15))).mul(0.5).add(0.5), 24.0).mul(smoothstep(0.25, 0.8, age)).mul(0.9);
  m.emissiveNode = mix(AMBER, HOT, frontGlow.mul(frontGlow)).mul(frontGlow.mul(6.5).add(ember).add(pulse));
  const mesh = new THREE.Mesh(g, m);
  mesh.castShadow = false; mesh.receiveShadow = true; mesh.frustumCulled = false;
  turntable.add(mesh);
}

// ------------------------------------------------------------------------------------------------ instancing helper
// Instance transforms are applied in the material (position + quaternion + scale attributes) so each instance can be
// deformed in its own local space before it is placed (InstancedMesh applies its matrix before positionNode).
const up = new THREE.Vector3(0, 1, 0);
const qrot = (v, q) => v.add(cross(q.xyz, cross(q.xyz, v).add(v.mul(q.w))).mul(2.0));
function instanced(baseGeo, material, posA, nrmA, n, pick, scaleOf, lift, extra) {
  const ids = []; for (let i = 0; i < n; i++) if (pick(i)) ids.push(i);
  const N = ids.length, iPos = new Float32Array(N * 3), iQuat = new Float32Array(N * 4), iScale = new Float32Array(N);
  const q = new THREE.Quaternion(), q2 = new THREE.Quaternion(), nn = new THREE.Vector3();
  ids.forEach((i, k) => {
    nn.set(nrmA[i * 3], nrmA[i * 3 + 1], nrmA[i * 3 + 2]).normalize();
    q.setFromUnitVectors(up, nn); q2.setFromAxisAngle(up, (i * 2.399963) % (Math.PI * 2)); q.multiply(q2);
    const sc = scaleOf(i);
    iPos.set([posA[i * 3] + nn.x * lift * sc, posA[i * 3 + 1] + nn.y * lift * sc, posA[i * 3 + 2] + nn.z * lift * sc], k * 3);
    iQuat.set([q.x, q.y, q.z, q.w], k * 4); iScale[k] = sc;
  });
  const g = new THREE.InstancedBufferGeometry();
  g.index = baseGeo.index; for (const k of Object.keys(baseGeo.attributes)) g.setAttribute(k, baseGeo.attributes[k]);
  g.instanceCount = N;
  g.setAttribute('iPos', new THREE.InstancedBufferAttribute(iPos, 3));
  g.setAttribute('iQuat', new THREE.InstancedBufferAttribute(iQuat, 4));
  g.setAttribute('iScale', new THREE.InstancedBufferAttribute(iScale, 1));
  for (const [name, fn] of Object.entries(extra)) {
    const a = new Float32Array(N); ids.forEach((i, k) => { a[k] = fn(i); }); g.setAttribute(name, new THREE.InstancedBufferAttribute(a, 1));
  }
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 2.5);
  const mesh = new THREE.Mesh(g, material); mesh.frustumCulled = false; mesh.count = N;
  return mesh;
}
// place(localPosition) -> positionNode; also rotates the normal
const place = local => Fn(() => {
  const q = attribute('iQuat', 'vec4');
  normalLocal.assign(qrot(normalLocal, q));
  return qrot(local.mul(attribute('iScale', 'float')), q).add(attribute('iPos', 'vec3'));
})();

// ------------------------------------------------------------------------------------------------ blossoms (mesh from Blender)
let nBlossoms = 0;
{
  const parts = {};
  setGltf.scene.traverse(o => { if (o.isMesh) parts[o.name] = o; });
  const prep = (o, part) => {
    const g = o.geometry.clone(); for (const k of Object.keys(g.attributes)) if (k !== 'position' && k !== 'normal') g.deleteAttribute(k);
    g.setAttribute('part', new THREE.BufferAttribute(new Float32Array(g.attributes.position.count).fill(part), 1)); return g;
  };
  const base = mergeGeometries([prep(parts.Blossom, 0), prep(parts.Stamen, 1)]);
  const DENS = Q('blossoms') ?? 0.2, SIZE = Q('bsize') ?? 0.030;
  const m = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide });
  const mesh = instanced(base, m, bPos, bNrm, bRand.length, i => bRand[i] / 65535 < DENS, i => SIZE * (0.3 + 0.7 * (bSize[i] / 65535 - 0.45) / 0.55), 0.06, {
    iBirth: i => bBirth[i] * S.arrivalMax / 65535, iRnd: i => bRand[i] / 65535 / DENS });
  nBlossoms = mesh.count;
  const iBirth = attribute('iBirth', 'float'), iRnd = attribute('iRnd', 'float'), part = attribute('part', 'float');
  const x = clamp(G.sub(iBirth).div(0.42), 0, 1);
  const c1 = 1.70158, c3 = c1 + 1;
  const xm = x.sub(1);
  const pop = float(1).add(xm.mul(xm).mul(xm).mul(c3)).add(xm.mul(xm).mul(c1));          // easeOutBack
  const open = smoothstep(0.15, 1.0, x).mul(mix(float(0.78), float(1.0), iRnd));          // some stay a little closed
  const p = positionGeometry;
  const closed = vec3(p.x.mul(0.30), p.y.mul(1.9).add(length(p.xz).mul(0.9)), p.z.mul(0.30));
  m.positionNode = place(mix(closed, p, mix(open, float(1), part)).mul(pop));
  const rr = length(positionGeometry.xz);
  const petal = mix(color(0.72, 0.36, 0.20), color(0.62, 0.56, 0.50), smoothstep(0.05, 0.8, rr));
  m.colorNode = mix(petal, color(1.0, 0.62, 0.16), part);
  m.roughnessNode = mix(float(0.48), float(0.35), part);
  m.sheen = 0.6; m.sheenRoughness = 0.5; m.sheenColor = new THREE.Color(1.0, 0.85, 0.7);
  const flash = exp(G.sub(iBirth).max(0).negate().div(0.30));
  m.emissiveNode = mix(color(0.95, 0.50, 0.22).mul(smoothstep(0.7, 0.0, rr).mul(0.30)), AMBER.mul(2.2), part).add(HOT.mul(flash.mul(0.8)));
  mesh.castShadow = true; mesh.receiveShadow = true;
  turntable.add(mesh);
}

// ------------------------------------------------------------------------------------------------ spores: tiny beads along the veins
{
  const SP = Q('spore') ?? 0.0036;
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 1.0 });
  const mesh = instanced(new THREE.IcosahedronGeometry(1, 1), m, sPos, sNrm, sRand.length, () => true, i => SP * (0.18 + 0.82 * sSize[i] / 65535), 0.5, {
    iBirth: i => sBirth[i] * S.arrivalMax / 65535, iRnd: i => sRand[i] / 65535 });
  const iBirth = attribute('iBirth', 'float'), iRnd = attribute('iRnd', 'float');
  const age = G.sub(iBirth);
  m.positionNode = place(positionGeometry.mul(smoothstep(0.0, 0.16, age)));
  m.colorNode = mix(color(1.0, 0.72, 0.34), color(0.95, 0.86, 0.72), iRnd);
  m.roughnessNode = float(0.3);
  const twinkle = pow(sin(uTime.mul(mix(float(0.7), float(1.9), iRnd)).add(iRnd.mul(40.0))).mul(0.5).add(0.5), 6.0);
  m.emissiveNode = AMBER.mul(exp(max(age, 0).negate().div(0.25)).mul(3.0).add(twinkle.mul(0.35)).add(0.03));
  mesh.receiveShadow = true;
  turntable.add(mesh);
}

// ------------------------------------------------------------------------------------------------ plinth + floor
{
  let plinth; setGltf.scene.traverse(o => { if (o.name === 'Plinth') plinth = o; });
  const m = new THREE.MeshPhysicalNodeMaterial();
  const n = mx_fractal_noise_float(positionLocal.mul(vec3(30, 90, 30)), 3, 2.0, 0.5).mul(0.5).add(0.5);
  m.colorNode = mix(color(0.030, 0.029, 0.029), color(0.048, 0.046, 0.044), n);
  m.roughnessNode = float(0.42).add(n.mul(0.12));
  let fx = 0, fz = 0, fn = 0;
  for (let i = 0; i < hostPos.length; i += 3) if (hostPos[i + 1] < 0.1) { fx += hostPos[i]; fz += hostPos[i + 2]; fn++; }
  const foot = vec2(fx / fn / 0.74, -fz / fn / 0.74);                        // plinth is modelled Z-up then exported Y-up
  const contactAO = smoothstep(0.05, 0.85, length(positionLocal.xz.sub(vec2(fx / fn / 0.74, fz / fn / 0.74)).mul(vec2(0.8, 1.3)))).mul(0.85).add(0.15);
  m.colorNode = m.colorNode.mul(mix(float(1), contactAO, smoothstep(-0.02, 0.0, positionLocal.y)));
  const mesh = new THREE.Mesh(plinth.geometry, m);
  mesh.scale.setScalar(0.74); mesh.position.y = 0.06; mesh.receiveShadow = true; mesh.castShadow = true;
  turntable.add(mesh);
  const fm = new THREE.MeshStandardNodeMaterial({ color: 0x040404, roughness: 0.5, transparent: true });
  fm.opacityNode = smoothstep(5.5, 1.5, length(positionLocal.xy));
  const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 96), fm);
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.42 * 0.74 + 0.06; floor.receiveShadow = true;
  scene.add(floor);
}

// ------------------------------------------------------------------------------------------------ post: depth of field -> bloom -> grade
const uFocus = uniform(5.0), uRange = uniform(2.0);
{
  const col = scenePass.getTextureNode('output');
  const viewZ = scenePass.getViewZNode();
  const useDof = params.get('dof') !== '0';
  const sharp = useDof ? dof(col, viewZ, uFocus, uRange, float(Q('bokeh') ?? 2.0)) : col;
  const glow = bloom(sharp, Q('bloom') ?? 0.45, 0.5, 0.95);
  const uv = screenUV.sub(0.5);
  const vig = smoothstep(0.95, 0.25, length(uv.mul(vec2(1.0, 0.85))));
  post.outputNode = vec4(sharp.add(glow).rgb.mul(mix(float(0.55), float(1.0), vig)), 1);
}

// ------------------------------------------------------------------------------------------------ time
const GROW = 17, HOLD = 5, FADE = 3, PERIOD = GROW + HOLD + FADE;
const ease = x => x * x * (3 - 2 * x);
function growthAt(t) {
  const u = ((t % PERIOD) + PERIOD) % PERIOD;
  if (u < GROW) { const x = u / GROW; return G_MAX * (0.86 * x + 0.14 * ease(x)); }       // near-constant creep
  if (u < GROW + HOLD) return G_MAX;
  return G_MAX * (1 - ease((u - GROW - HOLD) / FADE));                                     // draws back to the roots
}
const wrap = document.createElement('div');
wrap.style.cssText = 'display:flex;gap:12px;align-items:center;pointer-events:auto';
wrap.innerHTML = `<button style="all:unset;cursor:pointer;width:30px;height:30px;border:1px solid #e9ecf166;border-radius:50%;text-align:center;line-height:30px;font-size:11px">❚❚</button>
  <span style="letter-spacing:.08em;text-transform:uppercase;font-size:10px;opacity:.85">time</span>
  <input type="range" min="0" max="${PERIOD}" step="0.01" value="0" style="width:340px;accent-color:#ffb066">`;
panel.appendChild(wrap);
const btn = wrap.querySelector('button'), range = wrap.querySelector('input');
let dragging = false, wasPlaying = true;
range.addEventListener('pointerdown', () => { dragging = true; wasPlaying = clock.playing; });
range.addEventListener('input', () => { state.seek(Math.floor(clock.t / PERIOD) * PERIOD + parseFloat(range.value)); });
addEventListener('pointerup', () => { if (dragging && wasPlaying) clock.playing = true; dragging = false; });
btn.addEventListener('click', () => { clock.playing = !clock.playing; });

window.__growth = { turntable, scene, camera, controls };
Object.assign(state, { period: PERIOD, growthMax: G_MAX, counts: { ...meta.counts, blossomsShown: nBlossoms, veinTris }, growthAt });
controls.minDistance = 1.2; controls.maxDistance = 12; controls.maxPolarAngle = Math.PI * 0.56;
const tmp = new THREE.Vector3();
// Camera: a slow push-in while it grows, easing back out as it withdraws. Any user orbit takes over.
let userCam = false;
controls.addEventListener('start', () => { userCam = true; });
const CAMS = {   // [distance, height, target height, target x]
  wide: [[6.9, 1.45, 0.90, 0], [5.5, 1.22, 0.97, 0]],
  macro: [[1.75, 1.22, 1.12, 0.1], [1.75, 1.22, 1.12, 0.1]],
  mid: [[3.0, 1.2, 1.05, 0], [3.0, 1.2, 1.05, 0]],
};
const camPath = CAMS[params.get('cam') ?? 'wide'] ?? CAMS.wide;
const ROT0 = Q('rot') ?? -1.25, ROTV = Q('rotv') ?? 0.085;
function autoCamera(t) {
  const u = ((t % PERIOD) + PERIOD) % PERIOD;
  const k = u < GROW + HOLD ? ease(Math.min(u / (GROW + HOLD * 0.6), 1)) : 1 - ease((u - GROW - HOLD) / FADE);
  const [a, b] = camPath, L = i => a[i] + (b[i] - a[i]) * k;
  const az = Q('az') ?? 0.10;
  controls.target.set(L(3), L(2), 0);
  camera.position.set(L(3) + Math.sin(az) * L(0), L(1), Math.cos(az) * L(0));
  camera.lookAt(controls.target);
}
app.start(c => {
  G.value = growthAt(c.t);
  uTime.value = c.t;
  turntable.rotation.y = ROT0 + c.t * ROTV;
  if (!userCam) autoCamera(c.t);
  const camDist = tmp.copy(camera.position).sub(controls.target).length();
  uFocus.value = Math.max(0.4, camDist - (Q('focusoff') ?? 0.36));
  uRange.value = camDist * (Q('dofrange') ?? 0.6);
  state.growth = G.value / G_MAX;
  if (!dragging) range.value = (((c.t % PERIOD) + PERIOD) % PERIOD).toFixed(2);
  btn.textContent = c.playing ? '❚❚' : '▶';
});
