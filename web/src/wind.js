// wind — Houdini Pyro velocity field (24 looping 3D slices) + sculpture SDF, advecting ~1.5 M particles in a WebGPU compute pass.
import { createApp, slider, loadBin, loadJSON, params } from './common.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import {
  Fn, If, float, int, uint, vec2, vec3, vec4, uniform, instancedArray, instanceIndex, texture3DLevel, texture3D, hash, mix, select, max, min,
  smoothstep, clamp, floor, fract, sign, abs, dot, normalize, length, exp, positionGeometry, positionWorld, cameraProjectionMatrix, cameraViewMatrix,
  screenSize, varying, vertexColor, uv,
} from 'three/tsl';

const app = await createApp({
  title: 'Baked wind, live particles',
  subtitle: 'A Houdini Pyro wind-tunnel solve around a Blender sculpture, baked to a 3D texture. A WebGPU compute shader carries the smoke.',
  background: 0x020305, bloom: false,
  camera: { fov: 30, pos: [-2.5, 1.5, 7.9], target: [0.95, 1.3, 0], near: 0.1, far: 200 },
});
const { THREE, renderer, scene, camera, controls, clock, state, post, scenePass } = app;
const DATA = './data/wind/';
const meta = await loadJSON(DATA + 'meta.json');
const [velData, sdfData, gltf] = await Promise.all([
  loadBin(DATA + 'velocity.bin', Uint8Array), loadBin(DATA + 'sdf.bin', Uint8Array), new GLTFLoader().loadAsync(DATA + 'sculpture.glb')]);

// ---------------------------------------------------------------- baked textures
function tex3d(data, w, h, d) {
  const t = new THREE.Data3DTexture(data, w, h, d);
  t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping; t.colorSpace = THREE.NoColorSpace; t.unpackAlignment = 1; t.needsUpdate = true;
  return t;
}
const [RX, RY, RZ] = meta.res, NS = meta.slices;
const velTex = tex3d(velData, RX, RY, RZ * NS);
const sdfTex = tex3d(sdfData, ...meta.sdf.res);
const bmin = vec3(...meta.bmin), bsize = vec3(...meta.bmax.map((v, i) => v - meta.bmin[i]));
const smin = vec3(...meta.sdf.bmin), ssize = vec3(...meta.sdf.bmax.map((v, i) => v - meta.sdf.bmin[i]));
const U = meta.U;

// ---------------------------------------------------------------- uniforms
const N = Math.round(parseFloat(params.get('n') ?? 1.5) * 1e6);
const NY = +(params.get('ny') ?? 56), NZ = +(params.get('nz') ?? 5), NF = NY * NZ;                  // smoke-wire lattice: NZ vertical wires, NY smoke points on each
const uDt = uniform(0), uPhase = uniform(0), uWind = uniform(1), uSpread = uniform(0), uOffset = uniform(0), uSeed = uniform(0),
  uInit = uniform(1), uGain = uniform(1), uSlices = uniform(0), uQuality = uniform(1);

// field sample: two neighbouring time slices, each shifted along the stream by how far the wake convects in between
const fieldAt = Fn(([p]) => {
  const s0 = floor(uPhase), f = fract(uPhase), s1 = s0.add(1).mod(NS);
  const conv = smoothstep(0.4, 1.6, p.x).mul(0.72 * U * meta.sliceDt);
  const lo = vec3(0.5 / RX, 0.5 / RY, 0.5 / RZ), hi = vec3(1).sub(lo);
  const tap = (slice, dx) => {
    const u = clamp(p.sub(vec3(dx, 0, 0)).sub(bmin).div(bsize), lo, hi);
    const c = texture3DLevel(velTex, vec3(u.xy, u.z.add(slice).div(NS)), 0);
    const e = c.xyz.mul(2).sub(1);
    return vec4(e.mul(abs(e)).mul(meta.velRange), c.w.mul(c.w).mul(meta.vortRange));
  };
  const a = tap(s0, conv.mul(f)), b = tap(s1, conv.mul(f.sub(1)));
  const r = mix(a, b, f);
  return vec4(r.xyz.add(vec3(U, 0, 0)), r.w);
});

// ---------------------------------------------------------------- particles
const P = instancedArray(N, 'vec4');   // xyz, age
const V = instancedArray(N, 'vec4');   // velocity, heat (how much vorticity the particle has been through)
const S = instancedArray(N, 'float');  // which smoke thread the particle belongs to

// A particle picks a new thread every time it is released, so threads that run through the wake are fed as evenly as the others.
const seedOf = Fn(([i, salt, fil]) => {
  const iy = fil.mod(uint(NY)), iz = fil.div(uint(NY));
  const r1 = hash(i.add(salt)), r2 = hash(i.add(salt).add(uint(7919))), r3 = hash(i.add(salt).add(uint(104729)));
  const stagger = float(iz).div(NZ).mul(smoothstep(0.0, 0.05, uSpread));   // spread sheets interleave their threads
  const y = float(iy).add(stagger).add(0.5).div(NY).mul(3.5).add(0.1);
  const z = float(iz).sub((NZ - 1) / 2).mul(uSpread).add(uOffset);
  const ang = r1.mul(6.2832), rad = r2.mul(r2).mul(0.007);          // each thread has a little body
  return vec4(0, y.add(ang.sin().mul(rad)), z.add(ang.cos().mul(rad)), r3);
});

const step = Fn(() => {
  const i = instanceIndex, p = P.element(i), v = V.element(i);
  const pos = p.xyz.toVar(), age = p.w.toVar(), heat = v.w.toVar();
  const salt = uint(uSeed);
  const pick = uint(hash(i.add(salt).add(uint(15485863))).mul(NF)).min(uint(NF - 1));
  If(uInit.greaterThan(0.5), () => {
    const s = seedOf(i, salt, pick); S.element(i).assign(float(pick));
    pos.assign(vec3(s.w.mul(bsize.x).add(bmin.x), s.y, s.z)); age.assign(s.w.mul(4)); heat.assign(0);
  });
  const fld = fieldAt(pos), vel = fld.xyz.toVar();
  // collide with the sculpture: slide along it
  const su = pos.sub(smin).div(ssize);
  If(su.x.greaterThan(0).and(su.x.lessThan(1)).and(su.y.greaterThan(0)).and(su.y.lessThan(1)).and(su.z.greaterThan(0)).and(su.z.lessThan(1)), () => {
    const c = texture3DLevel(sdfTex, su, 0), n = normalize(c.xyz.mul(2).sub(1)), d = c.w.mul(2).sub(1).mul(meta.sdf.range);
    const skin = float(0.012);
    If(d.lessThan(skin), () => {
      pos.addAssign(n.mul(skin.sub(d)));
      vel.subAssign(n.mul(min(dot(vel, n), 0)));
    });
  });
  const dt = uDt.mul(uWind);
  pos.addAssign(vel.mul(dt)); age.addAssign(dt);
  heat.assign(mix(heat, clamp(fld.w.div(9), 0, 1), clamp(dt.mul(5), 0, 1)));
  const out = pos.x.greaterThan(bmin.x.add(bsize.x).sub(0.04)).or(pos.y.greaterThan(3.96)).or(abs(pos.z).greaterThan(1.97)).or(pos.y.lessThan(0.004)).or(age.greaterThan(14));
  If(out.and(uInit.lessThan(0.5)), () => {
    const s = seedOf(i, salt, pick); S.element(i).assign(float(pick));
    pos.assign(vec3(bmin.x.add(0.03).add(s.w.mul(U).mul(dt)), s.y, s.z)); age.assign(0); heat.assign(0);
    vel.assign(vec3(U, 0, 0));
  });
  p.assign(vec4(pos, age)); v.assign(vec4(vel, heat));
})().compute(N);

// streak quads, expanded in clip space
const quad = new THREE.BufferGeometry();
quad.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
quad.setIndex([0, 1, 2, 0, 2, 3]);
const uStreak = uniform(0.03), uWidth = uniform(+(params.get('w') ?? 1.3) * renderer.getPixelRatio());
function smokeMaterial(mirror) {
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  const p = P.toAttribute(), v = V.toAttribute();
  const flip = vec3(1, mirror ? -1 : 1, 1);
  const vp = cameraProjectionMatrix.mul(cameraViewMatrix);
  const ca = vp.mul(vec4(p.xyz.mul(flip), 1)), cb = vp.mul(vec4(p.xyz.sub(v.xyz.mul(uStreak.mul(uWind))).mul(flip), 1));
  const end = positionGeometry.x, side = positionGeometry.y;
  const na = ca.xy.div(ca.w), nb = cb.xy.div(cb.w);
  const d = nb.sub(na).mul(screenSize).mul(0.5), len = max(length(d), 1e-4), dir = d.div(len), perp = vec2(dir.y.negate(), dir.x);
  const c = mix(ca, cb, end);
  const off = perp.mul(side).add(dir.mul(end.mul(2).sub(1))).mul(uWidth).mul(mirror ? 2.4 : 1).div(screenSize).mul(2);
  m.vertexNode = vec4(c.xy.add(off.mul(c.w)), c.z, c.w);

  const speed = length(v.xyz).div(U), heat = v.w;
  const fid = uint(S.toAttribute()), r = hash(fid.add(uint(31)));
  const fade = smoothstep(0.03, 0.3, speed).mul(smoothstep(0, 0.1, p.w)).mul(smoothstep(bmin.x, bmin.x.add(1.5), p.x)).mul(smoothstep(4.95, 3.3, p.x)).mul(smoothstep(14, 10, p.w));
  const cool = vec3(0.40, 0.66, 1.25), pale = vec3(1.0, 1.08, 1.2), warm = vec3(1.0, 0.50, 0.17), gold = vec3(1.0, 0.80, 0.52);
  const hot = mix(warm, gold, smoothstep(0.55, 1.0, heat));
  const col = mix(mix(cool, pale, smoothstep(0.8, 1.35, speed)), hot, smoothstep(0.10, 0.6, heat));
  const plane = abs(float(fid.div(uint(NY))).sub((NZ - 1) / 2)).div(Math.max(1, (NZ - 1) / 2));
  const bright = mix(0.5, 1.0, r).mul(mix(1.0, 0.3, plane.mul(smoothstep(0.0, 0.05, uSpread)))).mul(mix(1.0, 1.7, smoothstep(0.1, 0.8, heat)));
  // a streak that is foreshortened covers fewer pixels: keep its energy roughly constant
  const energy = clamp(float(9).div(len.add(3)), 0.4, 2.0);
  const ground = mirror ? exp(p.y.mul(-1.1)).mul(0.9) : float(1);
  const vCol = varying(vec4(col.mul(bright).mul(fade).mul(energy).mul(ground), 1));
  const vSide = varying(vec2(end, side));
  const s2 = float(1).sub(vSide.y.mul(vSide.y));
  m.colorNode = vCol.xyz.mul(s2.mul(s2)).mul(mix(1.0, 0.3, vSide.x)).mul(uGain).mul(uQuality.reciprocal()).mul(GAIN * 1.5e6 / N * (mirror ? MIRROR_STEP / 2.4 : 1));
  return m;
}
const GAIN = +(params.get('gain') ?? 0.0055), MIRROR_STEP = 4;
const streaks = new THREE.Mesh(quad, smokeMaterial(false)); streaks.count = N; streaks.frustumCulled = false; streaks.renderOrder = 3;
const mirrored = new THREE.Mesh(quad, smokeMaterial(true)); mirrored.count = Math.floor(N / MIRROR_STEP); mirrored.frustumCulled = false; mirrored.renderOrder = 1;
if (!params.get('nodraw')) scene.add(streaks); if (!params.get('nomirror')) scene.add(mirrored);

// ---------------------------------------------------------------- field slices (toggle): vorticity on the mid-span plane and a horizontal plane
const sliceMat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
{
  const f = fieldAt(positionWorld), w = clamp(f.w.div(24), 0, 1), sp = length(f.xyz).div(U);
  const edge = smoothstep(0.0, 0.06, min(uv().x, min(uv().y, min(float(1).sub(uv().x), float(1).sub(uv().y)))));
  const base = vec3(0.004, 0.008, 0.020).mul(smoothstep(0.0, 1.3, sp).add(0.25));
  const ink = mix(vec3(0.10, 0.32, 1.0), vec3(1.0, 0.56, 0.20), smoothstep(0.25, 0.8, w)).mul(w.pow(1.6)).mul(0.6);
  sliceMat.colorNode = base.add(ink).mul(edge).mul(uSlices);
}
const sliceV = new THREE.Mesh(new THREE.PlaneGeometry(7.9, 3.9), sliceMat); sliceV.position.set(1, 2.02, 0);
const sliceH = new THREE.Mesh(new THREE.PlaneGeometry(7.9, 3.9), sliceMat); sliceH.rotation.x = -Math.PI / 2; sliceH.position.set(1, 1.55, 0);
const slices = new THREE.Group(); slices.add(sliceV, sliceH); slices.visible = false; slices.traverse(o => { o.renderOrder = 2.5; }); scene.add(slices);

// ---------------------------------------------------------------- sculpture, plinth, floor, light
const envScene = new THREE.Scene();
const panel = (w, h, pos, color, k) => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(k), side: THREE.DoubleSide }));
  m.position.set(...pos); m.lookAt(0, 1.2, 0); envScene.add(m);
};
envScene.background = new THREE.Color(0x000000);
panel(9, 1.2, [3, 9, 1], 0xcfe0ff, 5);          // long overhead strip
panel(2.5, 7, [8, 2.5, -5], 0xffb070, 9);       // warm rim from behind, downstream
panel(2, 7, [-8, 3, -4], 0x7fa8ff, 7);          // cool rim from behind, upstream
panel(6, 4, [-3, 2, 9], 0x8ea0c0, 0.9);         // faint front fill
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(envScene, 0.02).texture;

const lacquer = new THREE.MeshPhysicalNodeMaterial({ color: 0x050608, roughness: 0.2, metalness: 0.0, clearcoat: 1, clearcoatRoughness: 0.06 });
lacquer.aoNode = vertexColor().r.mul(vertexColor().r);
const stone = new THREE.MeshPhysicalNodeMaterial({ color: 0x020203, roughness: 0.72, metalness: 0.0, specularIntensity: 0.6 });
stone.aoNode = vertexColor().r;
gltf.scene.traverse(o => { if (o.isMesh) o.material = /Plinth|Cylinder/.test(o.name + o.parent?.name) ? stone : lacquer; });
scene.add(gltf.scene);
// polished floor: a mirrored copy of sculpture and smoke under a mostly opaque dark sheet
const reflection = gltf.scene.clone(); reflection.scale.y = -1; scene.add(reflection);
const floorMat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
{
  const r = length(positionWorld.xz.sub(vec2(0.8, 0)));
  floorMat.colorNode = mix(vec3(0.0012, 0.0016, 0.0024), vec3(0.008, 0.011, 0.017), smoothstep(8, 0, r));
  floorMat.opacityNode = mix(0.99, 0.86, smoothstep(9, 1, r));
}
const ground = new THREE.Mesh(new THREE.CircleGeometry(40, 96), floorMat); ground.rotation.x = -Math.PI / 2; ground.renderOrder = 2; scene.add(ground);
const key = new THREE.DirectionalLight(0xbfd4ff, 1.6); key.position.set(-3, 6, -6); scene.add(key);
const rim = new THREE.DirectionalLight(0xffa25e, 2.2); rim.position.set(6, 2.5, -5); scene.add(rim);

// ---------------------------------------------------------------- post: bloom on the smoke
if (params.get('msaa')) scenePass.options.samples = +params.get('msaa');
const color = scenePass.getTextureNode('output');
const glow = bloom(color, 0.38, 0.5, 0.2);
post.outputNode = color.add(glow);

// ---------------------------------------------------------------- controls
for (const [k, u] of [['wind', uWind], ['spread', uSpread], ['shift', uOffset]]) if (params.get(k)) u.value = parseFloat(params.get(k));
slider(app.panel, 'wind speed', 0.25, 2.0, uWind.value, v => setWind(v));
slider(app.panel, 'smoke sheets · spacing', 0.0, 0.3, uSpread.value, v => { uSpread.value = v; });
slider(app.panel, 'smoke sheets · shift', -1.2, 1.2, uOffset.value, v => { uOffset.value = v; sliceV.position.z = v; });
sliceV.position.z = uOffset.value;
const tgl = document.createElement('label');
tgl.style.cssText = 'display:flex;gap:10px;align-items:center;opacity:.85;letter-spacing:.08em;text-transform:uppercase;font-size:10px;pointer-events:auto;cursor:pointer';
tgl.innerHTML = '<span>show the baked field</span><input type="checkbox" style="accent-color:#e9ecf1">';
const setSlices = on => { slices.visible = on; uSlices.value = on ? 1 : 0; uGain.value = on ? 0.3 : 1; tgl.querySelector('input').checked = on; };
tgl.querySelector('input').addEventListener('change', e => setSlices(e.target.checked)); app.panel.appendChild(tgl);
if (params.get('slices')) setSlices(true);
if (params.get('cam')) { const c = params.get('cam').split(',').map(Number); camera.position.set(c[0], c[1], c[2]); if (c.length > 5) controls.target.set(c[3], c[4], c[5]); controls.update(); }

// ---------------------------------------------------------------- run
// field time = clock.t * wind + offset, so seek(t) lands on the same field; the offset absorbs wind-slider changes so it never jumps
let fieldOff = 0, fieldT = clock.t * uWind.value;
const setWind = v => { fieldOff += clock.t * (uWind.value - v); uWind.value = v; };
const advance = (dt, t) => { fieldT = t; uPhase.value = ((fieldT / meta.sliceDt) % NS + NS) % NS; uDt.value = dt; uSeed.value = (uSeed.value + 1) % 65536; renderer.compute(step); };
// pre-roll so the first frame already has a developed wake
uInit.value = 1; uDt.value = 0; renderer.compute(step); uInit.value = 0;
const PRE = 540;
for (let k = 0; k < PRE; k++) advance(1 / 60, fieldT - (PRE - 1 - k) / 60 * uWind.value);

// If the machine cannot hold 60 fps, draw a smaller (still unbiased) share of the particles, brighter. Never while capturing.
const adaptive = !params.shot && params.t === null && !params.get('n');
let slowFor = 0, fastFor = 0;
function setQuality(q) {
  uQuality.value = q; streaks.count = Math.floor(N * q); mirrored.count = Math.floor(N * q / MIRROR_STEP); state.quality = q;
}
let lastT = clock.t, userMoved = false;
renderer.domElement.addEventListener('pointerdown', () => { userMoved = true; });
const cam0 = camera.position.clone(), tgt0 = controls.target.clone();
const tune = { uWind, uSpread, uOffset, uGain, uStreak, uWidth };
Object.assign(state, { particles: N, slices: NS, quality: 1, setSlices, setQuality, set(k, v) { if (k === 'uWind') setWind(v); else tune[k].value = v; } });
app.start(c => {
  let dt = c.t - lastT; lastT = c.t;
  if (dt < 0 || dt > 0.1) dt = 1 / 60;       // a seek: take one ordinary step
  if (dt > 0) {                              // keep each step under about a third of a voxel
    const n = Math.min(4, Math.max(1, Math.ceil(dt * uWind.value / 0.012))), t1 = c.t * uWind.value + fieldOff;
    for (let k = 1; k <= n; k++) advance(dt / n, t1 - dt * uWind.value * (1 - k / n));
  }
  if (adaptive && c.playing && state.fps > 0) {
    slowFor = state.fps < 52 ? slowFor + 1 : 0; fastFor = state.fps > 58 ? fastFor + 1 : 0;
    if (slowFor > 120 && uQuality.value > 0.35) { setQuality(Math.max(0.35, uQuality.value * 0.8)); slowFor = 0; }
    if (fastFor > 1200 && uQuality.value < 1) { setQuality(Math.min(1, uQuality.value * 1.1)); fastFor = 0; }
  }
  if (!userMoved && !params.get('cam')) {    // slow drift until the viewer takes the camera
    const a = Math.sin(c.t * 0.11) * 0.16, r = cam0.clone().sub(tgt0);
    camera.position.set(tgt0.x + r.x * Math.cos(a) - r.z * Math.sin(a), cam0.y + Math.sin(c.t * 0.07) * 0.12, tgt0.z + r.x * Math.sin(a) + r.z * Math.cos(a));
  }
});
