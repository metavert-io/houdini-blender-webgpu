// Scrubbable destruction: a Blender-modelled Doric porch, fractured and simulated in Houdini (RBD Bullet),
// played back here by moving every piece in the vertex shader from a baked [frame][piece] transform texture.
// Time is just a number (clock.t): scrub it forwards or backwards and the same frame comes back.
import { createApp, slider, loadBin, loadJSON, params } from './common.js';
import {
  Fn, attribute, uniform, varying, textureLoad, texture, ivec2, int, float, vec2, vec3, vec4, mix, floor, fract, min, max, abs, clamp, saturate,
  smoothstep, normalize, length, cross, dot, exp, pow, sqrt, sin, select, step, uv, instanceIndex, hash, normalView, positionWorld, positionView,
  cameraPosition, cameraViewMatrix, cameraProjectionMatrix, mrt, output, convertToTexture, transformNormalToView, bumpMap, mx_noise_float, mx_fractal_noise_float, mx_noise_vec3, normalWorld,
  viewportDepthTexture, perspectiveDepthToViewZ, cameraNear, cameraFar, positionLocal, screenUV, pass,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { motionBlur } from 'three/addons/tsl/display/MotionBlur.js';
import { gaussianBlur } from 'three/addons/tsl/display/GaussianBlurNode.js';

const DATA = './data/destruction/';
const app = await createApp({
  title: 'Scrubbable destruction',
  subtitle: 'A Blender-built Doric porch, fractured and collapsed with Houdini’s RBD Bullet solver. Every stone is moved in the vertex shader from baked transforms — drag time either way.',
  credit: 'Blender → Houdini RBD → three.js WebGPU',
  background: 0x9fb4cc,
  bloom: { strength: 0.22, radius: 0.7, threshold: 0.92 },
  camera: { fov: 30, pos: [-17.0, 2.2, 24.5], target: [-1.6, 4.3, 0], near: 0.2, far: 900 },
});
const { THREE, scene, camera, renderer, controls, clock, state, panel } = app;

if (params.get('cam')) {                       // ?cam=x,y,z,tx,ty,tz[,fov] for alternative framings
  const c = params.get('cam').split(',').map(Number);
  camera.position.set(c[0], c[1], c[2]); controls.target.set(c[3], c[4], c[5]);
  if (c[6]) { camera.fov = c[6]; camera.updateProjectionMatrix(); }
  controls.update();
}
controls.maxPolarAngle = Math.PI * 0.495;      // stay above the ground
controls.minDistance = 4; controls.maxDistance = 120;
const [meta, meshPos, meshNrm, meshCol, meshPiece, meshIdx, pivots, dispRaw, quatRaw, dustRaw] = await Promise.all([
  loadJSON(DATA + 'meta.json'), loadBin(DATA + 'mesh_pos.bin', Float32Array), loadBin(DATA + 'mesh_nrm.bin', Int8Array), loadBin(DATA + 'mesh_col.bin', Uint8Array),
  loadBin(DATA + 'mesh_piece.bin', Uint16Array), loadBin(DATA + 'mesh_idx.bin', Uint32Array), loadBin(DATA + 'pivot.bin', Float32Array),
  loadBin(DATA + 'xf_disp.bin', Uint16Array), loadBin(DATA + 'xf_quat.bin', Uint16Array), loadBin(DATA + 'dust.bin', Uint16Array),
]);
const FRAMES = meta.frames, PIECES = meta.pieces, FPS = meta.fps, T_END = (FRAMES - 1) / FPS;

// ---------------------------------------------------------------------------------------------- look
const SUN_DIR = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - parseFloat(params.get('el') ?? 31)), THREE.MathUtils.degToRad(parseFloat(params.get('az') ?? -74)));
const SUN_COL = new THREE.Color(1.0, 0.80, 0.58);
const HORIZON = new THREE.Color(0.74, 0.70, 0.64);
const uSun = uniform(SUN_DIR);
const uFrame = uniform(0);         // fractional frame of the bake
const uTime = uniform(0);          // seconds on the sim timeline
const uDust = uniform(parseFloat(params.get('dustAlpha') ?? 0.26));

renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMappingExposure = 0.92;

// ---------------------------------------------------------------------------------------------- sky dome
{
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
  m.colorNode = Fn(() => {
    const d = normalize(positionLocal);
    const h = saturate(d.y);
    const zenith = vec3(0.07, 0.19, 0.46), mid = vec3(0.24, 0.43, 0.72), hor = vec3(HORIZON.r, HORIZON.g, HORIZON.b);
    const base = mix(mix(hor, mid, smoothstep(0.0, 0.26, h)), zenith, smoothstep(0.18, 0.95, h)).toVar();
    const sd = saturate(dot(d, uSun));
    base.addAssign(vec3(1.0, 0.70, 0.40).mul(pow(sd, 5).mul(0.30).add(pow(sd, 60).mul(0.8))));
    base.addAssign(vec3(1.0, 0.92, 0.8).mul(smoothstep(0.9993, 0.9998, sd).mul(40)));
    // cloud deck projected on a plane overhead: big soft cumulus shapes, lit warm towards the sun
    const p = d.xz.div(d.y.add(0.16)).mul(0.9);
    const c = mx_fractal_noise_float(vec3(p.x.add(2.3), p.y, 3.7), 5, 2.15, 0.52).mul(0.5).add(0.5);
    const c2 = mx_fractal_noise_float(vec3(p.x.mul(2.7), p.y.mul(2.7), 9.1), 3, 2.0, 0.5).mul(0.5).add(0.5);
    const cover = smoothstep(0.58, 0.82, c.add(c2.mul(0.12))).mul(smoothstep(0.015, 0.22, d.y));
    const shade = smoothstep(0.55, 0.95, c);
    const cloudLit = mix(vec3(1.0, 0.93, 0.84), vec3(1.0, 0.80, 0.58), pow(sd, 2));
    const cloudCol = mix(cloudLit, vec3(0.58, 0.62, 0.72), shade.mul(0.55));
    base.assign(mix(base, cloudCol, cover.mul(0.92)));
    // two ranges of hazy hills on the horizon
    const az = normalize(d.xz);
    const ridge1 = mx_fractal_noise_float(vec3(az.mul(2.4), 0.3), 4, 2.0, 0.5).mul(0.06).add(0.075);
    const ridge2 = mx_fractal_noise_float(vec3(az.mul(4.5), 5.3), 4, 2.1, 0.5).mul(0.03).add(0.03);
    base.assign(mix(base, vec3(0.50, 0.56, 0.66), smoothstep(0.004, -0.002, d.y.sub(ridge1)).mul(0.8)));
    base.assign(mix(base, vec3(0.44, 0.45, 0.42), smoothstep(0.003, -0.002, d.y.sub(ridge2)).mul(0.9)));
    base.assign(mix(base, hor, smoothstep(0.03, -0.01, d.y)));
    return base;
  })();
  const sky = new THREE.Mesh(new THREE.SphereGeometry(700, 64, 32), m);
  sky.frustumCulled = false; sky.renderOrder = -10;
  scene.add(sky);
}
scene.fog = new THREE.Fog(HORIZON, 60, 560);

// ---------------------------------------------------------------------------------------------- lights
const sun = new THREE.DirectionalLight(SUN_COL, 8.0);
sun.position.copy(SUN_DIR).multiplyScalar(70).add(new THREE.Vector3(-1, 0, 0));
sun.target.position.set(-1, 0, 0);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -26, right: 26, top: 22, bottom: -20, near: 10, far: 150 });
sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.035; sun.shadow.radius = 2.5;
scene.add(sun, sun.target);
scene.add(new THREE.HemisphereLight(new THREE.Color(0.52, 0.66, 0.96), new THREE.Color(0.36, 0.27, 0.18), 0.72));
const bounce = new THREE.DirectionalLight(new THREE.Color(1.0, 0.76, 0.52), 0.45);   // warm light kicked up off the ground
bounce.position.set(-SUN_DIR.x, -0.6, -SUN_DIR.z); scene.add(bounce);

// ---------------------------------------------------------------------------------------------- ground
{
  const m = new THREE.MeshStandardNodeMaterial({ roughness: 0.97, metalness: 0 });
  const p = positionWorld.xz;
  const big = mx_fractal_noise_float(vec3(p.mul(0.035), 1.3), 4, 2.0, 0.5).mul(0.5).add(0.5);
  const mid = mx_fractal_noise_float(vec3(p.mul(0.45), 7.1), 4, 2.2, 0.55).mul(0.5).add(0.5);
  const fine = mx_fractal_noise_float(vec3(p.mul(6.0), 2.2), 3, 2.3, 0.6).mul(0.5).add(0.5);
  const earth = vec3(0.17, 0.125, 0.08), pale = vec3(0.30, 0.245, 0.165), scrub = vec3(0.085, 0.10, 0.04), dustc = vec3(0.34, 0.295, 0.225);
  const grass = smoothstep(0.48, 0.72, big.mul(0.6).add(mid.mul(0.5))).mul(smoothstep(9.0, 16.0, length(p.mul(vec2(0.75, 1.0)))));
  const trodden = smoothstep(17.0, 8.0, length(p.mul(vec2(0.7, 1.0))));              // paler, packed earth around the temple
  const col = mix(mix(mix(earth, pale, smoothstep(0.35, 0.8, mid)), scrub, grass.mul(0.85)), dustc, trodden.mul(0.5)).mul(fine.mul(0.5).add(0.72));
  m.colorNode = col;
  m.normalNode = bumpMap(mid.mul(0.10).add(fine.mul(0.03)).add(grass.mul(fine).mul(0.08)), 1.0);
  const g = new THREE.Mesh(new THREE.PlaneGeometry(1800, 1800).rotateX(-Math.PI / 2), m);
  g.receiveShadow = true; scene.add(g);

  // scattered field stones
  const rockGeo = new THREE.SphereGeometry(1, 14, 10);
  const rp = rockGeo.attributes.position;
  for (let i = 0; i < rp.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(rp, i);
    const n = Math.sin(v.x * 3.1 + 1.3) * Math.sin(v.y * 2.7 + 0.7) * Math.sin(v.z * 3.4) + 0.4 * Math.sin(v.x * 7.0) * Math.sin(v.z * 8.0 + v.y * 5.0);
    v.multiplyScalar(1 + 0.22 * n); rp.setXYZ(i, v.x, v.y * 0.6, v.z);
  }
  rockGeo.computeVertexNormals();
  const rockMat = new THREE.MeshStandardNodeMaterial({ roughness: 0.92, metalness: 0 });
  rockMat.colorNode = mix(vec3(0.22, 0.19, 0.15), vec3(0.42, 0.38, 0.31), mx_fractal_noise_float(positionWorld.mul(4.0), 3, 2.0, 0.5).mul(0.5).add(0.5));
  rockMat.normalNode = bumpMap(mx_fractal_noise_float(positionWorld.mul(9.0), 3, 2.0, 0.5).mul(0.03), 1.0);
  const N_ROCK = 700, rocks = new THREE.InstancedMesh(rockGeo, rockMat, N_ROCK), d = new THREE.Object3D();
  let rs = 99; const rr = () => ((rs = (rs * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < N_ROCK; i++) {
    let x, z; do { const a = rr() * 6.283, r = 11 + Math.pow(rr(), 1.6) * 75; x = Math.cos(a) * r; z = Math.sin(a) * r * 0.9; } while (Math.abs(x) < 9.5 && Math.abs(z) < 6.5);
    const sc = 0.04 + Math.pow(rr(), 5.0) * 0.5;
    d.position.set(x, sc * 0.12, z); d.rotation.set(rr() * 0.5, rr() * 6.28, rr() * 0.5); d.scale.set(sc * (0.7 + rr() * 0.7), sc * (0.6 + rr() * 0.5), sc * (0.7 + rr() * 0.7));
    d.updateMatrix(); rocks.setMatrixAt(i, d.matrix);
  }
  rocks.castShadow = rocks.receiveShadow = true; scene.add(rocks);
}

// ---------------------------------------------------------------------------------------------- the temple
const dataTex = (raw) => {
  const t = new THREE.DataTexture(raw, PIECES, FRAMES, THREE.RGBAFormat, THREE.HalfFloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; t.needsUpdate = true; return t;
};
const dispTex = dataTex(dispRaw), quatTex = dataTex(quatRaw);

const nVerts = meshPiece.length;
const pieceF = new Float32Array(nVerts), pivotV = new Float32Array(nVerts * 3);
for (let i = 0; i < nVerts; i++) { const p = meshPiece[i]; pieceF[i] = p; pivotV.set(pivots.subarray(p * 3, p * 3 + 3), i * 3); }
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(meshPos, 3));
geo.setAttribute('normal', new THREE.BufferAttribute(meshNrm, 4, true));     // xyz normal, w = flags / 127
geo.setAttribute('weather', new THREE.BufferAttribute(meshCol, 4, true));    // ao, grime, stone tint
geo.setAttribute('piece', new THREE.BufferAttribute(pieceF, 1));
geo.setAttribute('pivot', new THREE.BufferAttribute(pivotV, 3));
geo.setIndex(new THREE.BufferAttribute(meshIdx, 1));
geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 5, 0), 200);

const qrot = (q, v) => v.add(cross(q.xyz, cross(q.xyz, v).add(v.mul(q.w))).mul(2));
const aPos = attribute('position', 'vec3'), aNrm = attribute('normal', 'vec4'), aPivot = attribute('pivot', 'vec3');
const pieceI = int(attribute('piece', 'float').add(0.5));
const f0 = int(floor(uFrame)), f1 = min(f0.add(1), int(FRAMES - 1)), fa = fract(uFrame);
const d0 = textureLoad(dispTex, ivec2(pieceI, f0)), d1 = textureLoad(dispTex, ivec2(pieceI, f1));
const q0 = textureLoad(quatTex, ivec2(pieceI, f0)), q1 = textureLoad(quatTex, ivec2(pieceI, f1));
const disp = mix(d0, d1, fa);                                  // xyz displacement from rest, w = speed
const quat = normalize(mix(q0, q1, fa));                       // nlerp; the bake keeps consecutive quats on one hemisphere
const animPos = aPivot.add(disp.xyz).add(qrot(quat, aPos));

const vRest = varying(aPivot.add(aPos), 'vRest');              // where this point sat in the intact temple (for texturing)
const vLocalN = varying(aNrm.xyz, 'vLocalN');
const vNrmW = varying(qrot(quat, aNrm.xyz.add(vec3(0, 1e-5, 0))), 'vNrmW');
const vMoved = varying(length(disp.xyz), 'vMoved');
const vFlags = varying(aNrm.w.mul(127), 'vFlags');             // bit0 inside, bits1-2 kind (1 boulder, 2 platform)
const vWeather = varying(attribute('weather', 'vec4'), 'vWeather');
const vPieceRnd = varying(hash(attribute('piece', 'float').mul(3.1).add(11.0)), 'vPieceRnd');
// screen-space velocity straight from the bake (this frame -> next), so motion blur is there even on a frozen frame
const uShutter = uniform(1 / 48);
const worldVel = aPivot.add(d1.xyz).add(qrot(normalize(q1), aPos)).sub(aPivot.add(d0.xyz).add(qrot(normalize(q0), aPos))).mul(FPS);
const viewProj = cameraProjectionMatrix.mul(cameraViewMatrix);
const clipA = viewProj.mul(vec4(animPos.add(worldVel.mul(uShutter.mul(0.5))), 1.0)), clipB = viewProj.mul(vec4(animPos.sub(worldVel.mul(uShutter.mul(0.5))), 1.0));
const vVel = varying(clipA.xy.div(clipA.w).sub(clipB.xy.div(clipB.w)).mul(vec2(0.5, -0.5)), 'vVel');

const temple = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
temple.positionNode = animPos;
{
  const inside = step(0.5, fract(vFlags.add(0.25).mul(0.5)).mul(2));          // bit0
  const kind = floor(vFlags.add(0.25).mul(0.5));                               // 0 marble, 1 boulder, 2 platform
  const isBoulder = step(0.5, kind).mul(step(kind, 1.5));
  const n = normalize(vLocalN), an = abs(n);
  const p = vRest;
  // marble: soft veining that runs through the block, plus fine crystalline grain
  const warp = mx_noise_vec3(p.mul(0.9)).mul(0.55);
  const vein = mx_fractal_noise_float(p.mul(vec3(1.1, 0.55, 1.1)).add(warp), 4, 2.1, 0.55);
  const veinLine = smoothstep(0.0, 0.11, abs(vein)).oneMinus().mul(0.55).add(smoothstep(0.25, 0.7, vein).mul(0.25));
  const grain = mx_noise_float(p.mul(34.0)).mul(0.5).add(0.5);
  const blot = mx_fractal_noise_float(p.mul(2.6).add(17.0), 3, 2.0, 0.5).mul(0.5).add(0.5);
  const tint = vWeather.z;
  const clean = mix(vec3(0.76, 0.70, 0.59), vec3(0.66, 0.56, 0.41), tint.mul(0.45).add(blot.mul(0.55)));       // honey patina
  const veined = mix(clean, vec3(0.42, 0.38, 0.33), veinLine.mul(0.38));
  // weathering from Blender: grime in sheltered places, streaks running down vertical faces, lichen-ish blotches
  const streak = mx_fractal_noise_float(vec3(p.x.mul(5.0).add(p.z.mul(5.0)), p.y.mul(0.35), p.x.sub(p.z).mul(1.5)), 3, 2.0, 0.5).mul(0.5).add(0.5);
  const vertical = saturate(an.y.oneMinus().mul(1.4));
  const grime = saturate(vWeather.y.add(streak.sub(0.5).mul(0.8).mul(vertical)).add(blot.sub(0.5).mul(0.5)));
  const weathered = mix(veined, vec3(0.36, 0.28, 0.19), smoothstep(0.38, 1.0, grime).mul(0.72)).mul(grain.mul(0.12).add(0.94));
  // fresh break: clean, bright, sugary stone
  const sugar = mx_noise_float(p.mul(60.0)).mul(0.5).add(0.5);
  const cloudy = mx_fractal_noise_float(p.mul(1.7).add(31.0), 3, 2.0, 0.5).mul(0.5).add(0.5);
  const fresh = mix(mix(vec3(0.63, 0.62, 0.60), vec3(0.47, 0.47, 0.49), cloudy), vec3(0.30, 0.30, 0.32), veinLine.mul(0.75)).mul(sugar.mul(0.4).add(0.70));
  const marble = mix(weathered, fresh, inside);
  const basalt = vec3(0.075, 0.07, 0.068).mul(grain.mul(0.6).add(0.7));
  // baked AO belongs to the intact building: let it go as a piece moves away
  const ao = mix(vWeather.x, 1.0, smoothstep(0.03, 0.7, vMoved).mul(0.85).add(inside.mul(0.15)).min(1.0));
  const aoCurve = ao.mul(ao).mul(0.75).add(0.25).mul(ao.mul(0.4).add(0.6));
  temple.colorNode = mix(marble, basalt, isBoulder).mul(aoCurve);
  temple.aoNode = ao.mul(0.6).add(0.4);
  temple.roughnessNode = mix(mix(float(0.58), float(0.78), grime), float(0.9), inside).add(isBoulder.mul(0.1));
  // relief: fine pitting everywhere, rough conchoidal faces on fresh breaks
  const pit = mx_noise_float(p.mul(22.0)).mul(0.004).add(mx_noise_float(p.mul(5.0)).mul(0.006));
  const rough = mx_fractal_noise_float(p.mul(5.0), 4, 2.2, 0.6).mul(0.07).add(mx_noise_float(p.mul(40.0)).mul(0.008));
  const height = mix(pit, rough, inside).add(isBoulder.mul(mx_fractal_noise_float(p.mul(3.0), 3, 2.0, 0.5).mul(0.05)));
  // (sliver triangles in the chamfered joints can give a degenerate bump: fall back to the plain normal there)
  const baseN = transformNormalToView(normalize(vNrmW)), bumped = bumpMap(height, 1.0, baseN);
  temple.normalNode = select(dot(bumped, bumped).greaterThan(0.25), bumped, baseN);
}
const useBlur = params.get('mb') !== '0';
if (useBlur) temple.mrtNode = mrt({ velocity: vec4(vVel, 0.0, 1.0) });
const mesh = new THREE.Mesh(geo, temple);
mesh.castShadow = mesh.receiveShadow = true; mesh.frustumCulled = false;
scene.add(mesh);

// ---------------------------------------------------------------------------------------------- dust
// Houdini bakes emitters (pos, t0, vel, size): fresh faces separating (Debris Source) and hard impacts (solver impact records).
// Motion is a closed-form function of (t - t0), so dust scrubs with everything else.
const half = (() => { const f = new Float32Array(1), u = new Uint32Array(f.buffer); return h => {            // float16 -> float32
  const s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) { if (m === 0) { u[0] = s; return f[0]; } let ee = 1, mm = m; while (!(mm & 1024)) { mm <<= 1; ee--; } u[0] = s | ((ee + 112) << 23) | ((mm & 1023) << 13); return f[0]; }
  u[0] = e === 31 ? s | 0x7f800000 | (m << 13) : s | ((e + 112) << 23) | (m << 13); return f[0]; }; })();
const NE = meta.dust, E = new Float32Array(NE * 8);
for (let i = 0; i < NE * 8; i++) E[i] = half(dustRaw[i]);
let seed = 12345; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);

function emitterAttributes(count, pick) {
  const a = new Float32Array(count * 4), b = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) { const e = pick(i) * 8; a.set(E.subarray(e, e + 4), i * 4); b.set(E.subarray(e + 4, e + 8), i * 4); }
  return [new THREE.InstancedBufferAttribute(a, 4), new THREE.InstancedBufferAttribute(b, 4)];
}
const softFade = (dist) => {
  const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
  return saturate(positionView.z.sub(sceneZ).div(dist));
};

// a wispy smoke-puff alpha texture (fbm, radial falloff), generated once
const puffTex = (() => {
  const S = 256, data = new Uint8Array(S * S * 4);
  const G = 16, grid = (o) => { const g = new Float32Array((G << o) * (G << o)); for (let i = 0; i < g.length; i++) g[i] = rnd(); return g; };
  const octs = [0, 1, 2, 3].map(grid);
  const sample = (g, n, x, y) => { const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const at = (i, j) => g[((j % n) + n) % n * n + ((i % n) + n) % n];
    return (at(xi, yi) * (1 - sx) + at(xi + 1, yi) * sx) * (1 - sy) + (at(xi, yi + 1) * (1 - sx) + at(xi + 1, yi + 1) * sx) * sy; };
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const u = x / S, v = y / S; let n = 0, amp = 0.5;
    for (let o = 0; o < 4; o++) { const nn = G << o; n += amp * sample(octs[o], nn, u * nn * 0.5, v * nn * 0.5); amp *= 0.5; }
    const dx = u * 2 - 1, dy = v * 2 - 1, r = Math.sqrt(dx * dx + dy * dy);
    const fall = Math.max(0, 1 - r); const a = Math.max(0, Math.min(1, (fall * 1.25 - (1 - n) * 0.55) * 1.9)) * Math.min(1, fall * 4);
    const i = (y * S + x) * 4; data[i] = data[i + 1] = data[i + 2] = Math.round(255 * n); data[i + 3] = Math.round(255 * a);
  }
  const t = new THREE.DataTexture(data, S, S, THREE.RGBAFormat); t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t;
})();

// soft billowing puffs
const N_PUFF = Math.min(NE, 3400);
const puffMat = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false });
{
  // prefer the bigger emitters (hard impacts) so the dust gathers where the stone lands
  const picks = []; let acc = 0; const cdf = new Float32Array(NE);
  for (let i = 0; i < NE; i++) { acc += Math.pow(E[i * 8 + 7], 1.3); cdf[i] = acc; }
  for (let i = 0; i < N_PUFF; i++) { const x = (i + rnd()) / N_PUFF * acc; let lo = 0, hi = NE - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (cdf[m] < x) lo = m + 1; else hi = m; } picks.push(lo); }
  const [aA, aB] = emitterAttributes(N_PUFF, i => picks[i]);
  const geoA = attribute('emitA', 'vec4'), geoB = attribute('emitB', 'vec4');
  const r1 = hash(instanceIndex.add(17)), r2 = hash(instanceIndex.add(531)), r3 = hash(instanceIndex.add(9001));
  const age = uTime.sub(geoA.w).sub(r1.mul(0.15));
  const alive = step(0.0, age);
  const a = max(age, 0.0);
  const k = float(2.0);
  const travel = geoB.xyz.mul(exp(k.mul(a).negate()).oneMinus().div(k));
  const p0 = geoA.xyz;
  const turb = mx_noise_vec3(p0.mul(0.3).add(vec3(0, a.mul(0.2), r2.mul(10)))).mul(a.min(5.0).mul(0.45));
  const wind = vec3(-0.45, 0.0, -0.15).add(vec3(r1.sub(0.5), 0, r2.sub(0.5)).mul(0.9)).mul(a).add(vec3(0, a.mul(0.16).mul(r3.add(0.15)), 0));
  const size = geoB.w.mul(mix(0.7, 1.5, r2)).mul(exp(a.mul(-0.8)).oneMinus().mul(1.5).add(0.35));
  const pp = p0.add(travel).add(turb).add(wind);
  puffMat.positionNode = vec3(pp.x, max(pp.y, size.mul(0.3)), pp.z);
  puffMat.scaleNode = size.mul(alive).mul(2.0);
  puffMat.rotationNode = r3.mul(6.28).add(a.mul(r1.sub(0.5)).mul(0.35));
  const c = uv().sub(0.5).mul(2.0), rr = dot(c, c);
  const tex = texture(puffTex, uv());
  const life = smoothstep(0.0, 0.25, a).mul(exp(a.mul(-0.55)));
  const vLife = varying(life.mul(alive), 'vPuffLife');
  // fake volume lighting: treat the sprite as a soft sphere lit by the sun
  const nz = sqrt(max(float(1.0).sub(rr), 0.0));
  const sunV = cameraViewMatrix.transformDirection(uSun);
  const lit = saturate(dot(normalize(vec3(c.x, c.y, nz.mul(0.8))), sunV).mul(0.6).add(0.45));
  const colLit = vec3(0.95, 0.80, 0.60).mul(1.1), colShade = vec3(0.30, 0.30, 0.34);
  puffMat.colorNode = mix(colShade, colLit, lit.mul(lit)).mul(mix(0.75, 1.05, tex.r));
  puffMat.opacityNode = tex.a.mul(vLife).mul(uDust).mul(softFade(1.2)).mul(smoothstep(0.8, 3.0, positionView.z.negate()));
  const s = new THREE.Sprite(puffMat); s.visible = params.get('dust') !== '0'; s.count = N_PUFF; s.frustumCulled = false; s.renderOrder = 5;
  s.geometry = s.geometry.clone(); s.geometry.setAttribute('emitA', aA); s.geometry.setAttribute('emitB', aB);
  scene.add(s);
}

// grit: small chips thrown on ballistic arcs that come to rest where they land
const N_GRIT = 60000;
{
  const gritMat = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false });
  const [aA, aB] = emitterAttributes(N_GRIT, () => Math.floor(rnd() * NE));
  const geoA = attribute('emitA', 'vec4'), geoB = attribute('emitB', 'vec4');
  const r1 = hash(instanceIndex.add(3)), r2 = hash(instanceIndex.add(77)), r3 = hash(instanceIndex.add(1234)), r4 = hash(instanceIndex.add(4242));
  const age = uTime.sub(geoA.w).sub(r4.mul(0.08));
  const v = geoB.xyz.mul(1.3).add(vec3(r1.sub(0.5), r2.mul(0.9), r3.sub(0.5)).mul(5.0));
  const y0 = geoA.y.max(0.03);
  const tLand = v.y.add(sqrt(v.y.mul(v.y).add(y0.mul(19.6)))).div(9.8);
  const t = clamp(age, 0.0, tLand);
  const pp = geoA.xyz.add(v.mul(t)).add(vec3(0, t.mul(t).mul(-4.9), 0));
  gritMat.positionNode = vec3(pp.x, max(pp.y, 0.015), pp.z);
  gritMat.scaleNode = step(0.0, age).mul(mix(0.012, 0.05, pow(r4, 4.0)));
  const c = uv().sub(0.5).mul(2.0);
  gritMat.colorNode = mix(vec3(0.20, 0.185, 0.16), vec3(0.50, 0.46, 0.39), r1.mul(r1)).mul(mix(0.5, 1.0, r2));
  gritMat.rotationNode = r3.mul(6.28);
  gritMat.opacityNode = step(abs(c.x).add(abs(c.y).mul(mix(0.8, 1.6, r2))), 1.0);
  const s = new THREE.Sprite(gritMat); s.visible = params.get('dust') !== '0'; s.count = N_GRIT; s.frustumCulled = false; s.renderOrder = 4;
  s.geometry = s.geometry.clone(); s.geometry.setAttribute('emitA', aA); s.geometry.setAttribute('emitB', aB);
  scene.add(s);
}

// ---------------------------------------------------------------------------------------------- grade
{
  if (useBlur) app.scenePass.setMRT(mrt({ output, velocity: vec4(0, 0, 0, 1) }));
  const color = min(vec3(8.0), max(vec3(0.0), app.scenePass.getTextureNode('output').rgb));     // also drops any NaN
  let lit = color;
  if (params.get('ao') !== '0') {                       // screen-space AO for the contact shadows inside the rubble
    const aoPass = ao(app.scenePass.getTextureNode('depth'), null, camera);
    aoPass.resolutionScale = 0.5; aoPass.radius.value = 0.8; aoPass.thickness.value = 1.2; aoPass.distanceFallOff.value = 0.9; aoPass.samples.value = 12;
    const occ = gaussianBlur(aoPass.getTextureNode(), 1.5, 3).r;
    lit = color.mul(mix(vec3(0.30, 0.30, 0.38), vec3(1.0), occ.mul(occ)));
  }
  if (useBlur) {                                        // per-piece motion blur along the baked velocity
    const vel = gaussianBlur(app.scenePass.getTextureNode('velocity'), 1.0, 4).xy;     // soften so silhouettes smear a little too
    const len = length(vel).max(1e-6);
    lit = motionBlur(convertToTexture(lit), vel.mul(min(len, 0.05).div(len)), int(14));
  }
  const b = bloom(lit, 0.2, 0.7, 0.95);
  const vig = smoothstep(1.3, 0.35, length(screenUV.sub(0.5).mul(vec2(1.0, 0.72)).mul(2.0)));
  app.post.outputNode = lit.add(b).mul(mix(0.70, 1.0, vig));
}

// ---------------------------------------------------------------------------------------------- time
const PRE = 0.6, HOLD = 1.6;                    // a beat of the intact temple before the loop restarts
if (params.t === null) clock.t = -PRE;
clock.speed = 1;
const btn = document.createElement('button');
btn.style.cssText = 'pointer-events:auto;background:#0006;color:#e9ecf1;border:1px solid #fff4;border-radius:4px;padding:5px 14px;font:inherit;letter-spacing:.12em;text-transform:uppercase;font-size:10px;cursor:pointer';
const label = () => { btn.textContent = clock.playing ? 'Pause' : 'Play'; };
btn.onclick = () => { clock.playing = !clock.playing; label(); };
panel.style.pointerEvents = 'auto';
panel.appendChild(btn);
const timeSlider = slider(panel, 'time', 0, T_END, 0, v => { state.seek(v); label(); }, 1 / 240);
const speedSlider = slider(panel, 'speed', -1, 1, 1, v => { clock.speed = Math.abs(v) < 0.03 ? 0 : v; }, 0.01);
label();
addEventListener('keydown', e => { if (e.code === 'Space') { btn.onclick(); e.preventDefault(); } });

Object.assign(state, { duration: T_END, pieces: PIECES, frames: FRAMES, tris: meta.tris, dustEmitters: NE, simTime: 0 });

app.start(c => {
  if (c.playing) {
    if (c.t > T_END + HOLD) c.t = -PRE;
    if (c.t < -PRE) c.t = T_END + HOLD;
  }
  const t = Math.min(Math.max(c.t, 0), T_END);
  uTime.value = t; uFrame.value = t * FPS; state.simTime = t;
  uShutter.value = (1 / 48) * (c.playing ? Math.min(1, Math.max(0.2, Math.abs(c.speed))) : 1);   // slow motion = a faster camera
  if (document.activeElement !== timeSlider) timeSlider.value = t;
});
