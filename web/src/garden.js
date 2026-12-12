// Japanese garden: grown and scattered in Houdini, dressed and baked in Blender, alive in three.js on WebGPU.
import * as THREE from 'three/webgpu';
import { pass, vec2, vec3, vec4, float, Fn, screenUV, mix, smoothstep, length, max, texture, positionWorld, mx_noise_float, transformNormalToView, uniform } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { gaussianBlur } from 'three/addons/tsl/display/GaussianBlurNode.js';
import { godrays } from 'three/addons/tsl/display/GodraysNode.js';
import { loadBin, loadJSON, params } from './common.js';
import { look, makeSky, setTimeOfDay, season, setSeason, paletteOf } from './garden/env.js';
import { makeTerrain } from './garden/terrain.js';
import { makeWater, caustics } from './garden/water.js';
import { makeStream } from './garden/stream.js';
import { loadPacks } from './garden/pack.js';
import { loadTextures } from './garden/materials.js';
import { makeWood, makeSprays } from './garden/foliage.js';
import { makeStones, makePebbles } from './garden/stones.js';
import { makeMesh, makeBlades, makeLeafLitter, makeLilyPads } from './garden/ground.js';
import { makeFallingLeaves } from './garden/leaves.js';
import { makeWeather } from './garden/weather.js';
import { makeBackdrop } from './garden/backdrop.js';
import { makeKoi } from './garden/koi.js';
import { loadProps, place, makeFence } from './garden/props.js';
import { makeWalker } from './garden/walk.js';
import { makeUI } from './garden/ui.js';
import { makeAudio } from './garden/audio.js';
import { makeFireflies } from './garden/fireflies.js';
import { makeMoss } from './garden/moss.js';
import { makeLife } from './garden/life.js';
import { makeBirds } from './garden/birds.js';
import { makeHeron } from './garden/heron.js';
import { makeCollider } from './garden/collide.js';
import { gatherSolids } from './garden/solids.js';
import { makePlay } from './garden/play.js';
import { makeTour } from './garden/tour.js';

const D = './data/garden/';
const OFF = new Set((params.get('off') || '').split(','));          // ?off=mirror,shadow,bloom,msaa,ao,rays,env,moss,life,birds — for measuring what costs what
const meta = await loadJSON(D + 'garden.json');
const LAY = meta.layout, WATER = meta.terrain.water;
const [h16, masks, packs, tex] = await Promise.all([loadBin(D + 'height.bin', Uint16Array), loadBin(D + 'masks.bin', Uint8Array),
  loadPacks(D, meta, Object.keys(meta.packs || {})), loadTextures(D + 'tex/')]);
const M = tex.mat, AT = tex.atlas;
const props = await loadProps(D + 'props.glb', M);
const aoBin = meta.ground_ao ? await loadBin(D + meta.ground_ao.file, Uint8Array) : null;
const flowBin = meta.flow ? await loadBin(D + meta.flow.file, Uint8Array) : null;
const streamBin = meta.stream?.map ? await loadBin(D + meta.stream.map.file, Uint8Array) : null;
const contactBin = meta.contact ? await loadBin(D + meta.contact.file, Uint8Array) : null;

// ---------------------------------------------------------------- renderer, scene, camera
const renderer = new THREE.WebGPURenderer({ antialias: !OFF.has('msaa') });
await renderer.init();
// Resolution follows the frame rate: start at the display's own (capped), step down when frames run slow, creep back up when there is room.
const PR_MAX = params.shot ? 1 : Math.min(devicePixelRatio, 1.5), PR_MIN = Math.min(0.6, PR_MAX);
let pixelRatio = params.get('pr') ? parseFloat(params.get('pr')) : PR_MAX, prCeiling = PR_MAX, slowFor = 0, fastFor = 0;
renderer.setPixelRatio(pixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = !OFF.has('shadow'); renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.style.cssText = 'margin:0;overflow:hidden;background:#0b0f0c;font-family:Inter,ui-sans-serif,system-ui,-apple-system,sans-serif';
document.body.appendChild(renderer.domElement); renderer.domElement.style.touchAction = 'none';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(48, innerWidth / innerHeight, 0.08, 900);
const VIEWS = [
  { name: 'Veranda', pos: [3.6, 1.5, 12.9], target: [-0.2, 0.8, 0.0] },
  { name: 'Pond’s edge', pos: [-2.3, 1.3, 5.1], target: [-3.7, 0.0, 0.2] },
  { name: 'Under the maple', pos: [4.1, 1.45, 6.7], target: [0.6, 0.7, 0.0] },
  { name: 'Waterfall', pos: [6.3, 1.5, -2.2], target: [9.2, 1.35, -8.2] },
  { name: 'Pine hill', pos: [-4.6, 1.6, -2.6], target: [-8.2, 2.3, -7.1] },
  { name: 'Stone court', pos: [-7.2, 1.45, 12.0], target: [-8.6, 0.25, 7.6] },
  { name: 'From above', pos: [0.5, 15, 17], target: [0, 0, -1] },
];

const sun = new THREE.DirectionalLight(0xffffff, 3); sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -19, right: 19, top: 19, bottom: -19, near: 5, far: 90 });
sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.03; sun.shadow.radius = 2.2;
sun.shadow.autoUpdate = false; sun.shadow.needsUpdate = true;
sun.target.position.set(0, 0, -0.5); scene.add(sun, sun.target);
const hemi = new THREE.HemisphereLight(0xffffff, 0x334422, 1); scene.add(hemi);
const SEASON_NAMES = ['spring', 'summer', 'autumn', 'winter'];
const seasonParam = Math.max(0, SEASON_NAMES.indexOf(params.get('season') || 'autumn'));
const state = (window.__demo = { ready: false, fps: 0, webgpu: !!renderer.backend.isWebGPUBackend, hour: parseFloat(params.get('hour') || '16.3'),
  wind: parseFloat(params.get('wind') || '0.45'), leaves: parseFloat(params.get('leaves') || '0.35'), season: seasonParam, rain: params.get('rain') !== null });
let seasonNow = state.season, hourGoal = null, lightDirty = true;
setSeason(seasonNow); season.rain.value = state.rain ? 1 : 0; season.wet.value = state.rain ? 1 : 0;
setTimeOfDay(state.hour, sun, hemi); look.wind.value = state.wind;

makeSky(scene, camera);
makeBackdrop(scene, packs, { atlas: AT.cedar ?? AT.pine, bark: M.bark_pine });
const aoTex = aoBin ? (() => { const s = meta.ground_ao.res, t = new THREE.DataTexture(aoBin, s, s, THREE.RedFormat, THREE.UnsignedByteType);
  t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true; return t; })() : null;
// how wet the stream makes the ground: (depth of water / its maximum, dampness) at a world position
let streamWet = null;
if (streamBin) {
  const m = meta.stream.map, t = new THREE.DataTexture(streamBin, m.w, m.h, THREE.RGFormat, THREE.UnsignedByteType); t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  streamWet = wp => { const u = wp.xz.sub(vec2(m.x0, m.z0)).div(vec2(m.w * m.cell, m.h * m.cell)), d = u.sub(0.5).abs();
    return texture(t, u).rg.mul(smoothstep(0.5, 0.49, max(d.x, d.y))); };
}
// the shade each pebble casts on the ground at its own foot (baked by the rocks stage), 0..1 at a world position
let contact = null;
if (contactBin) {
  const m = meta.contact, t = new THREE.DataTexture(contactBin, m.w, m.h, THREE.RedFormat, THREE.UnsignedByteType); t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  contact = wp => texture(t, wp.xz.sub(vec2(m.x0, m.z0)).div(vec2(m.w * m.cell, m.h * m.cell))).r;       // the map has an empty margin, so clamping at its edge reads no shade
}
const fine = meta.stream?.map ? (m => [m.x0, m.z0, m.x0 + m.w * m.cell, m.z0 + m.h * m.cell])(meta.stream.map) : null;      // the ground is meshed finely where the stream runs
const terrain = makeTerrain(scene, meta.terrain, h16, masks, { mat: M, caustics, layout: LAY, aoTex, streamWet, fine, contact });
const water = makeWater(scene, renderer, meta, terrain, packs, { mirror: !OFF.has('mirror'), flow: flowBin });
const stream = makeStream(scene, packs, meta.stream ?? {});

// ---------------------------------------------------------------- stones
if (packs.stones) makeStones(scene, packs.stones, { granite: M.granite, caustics, ao: packs.stones_ao?.ao });
// small things near the ground do not need to be in the mirror or the shadow map: layer 1 is seen by the main camera only
const small = o => { o?.traverse(c => { c.layers.set(1); c.castShadow = false; }); return o; };
camera.layers.enable(1);
if (packs.pebbles) small(makePebbles(scene, packs.pebbles, { stone_dark: M.stone_dark, caustics, streamWet }));

// ---------------------------------------------------------------- trees, shrubs and ground cover
const PAL = { pine: t => mix(vec3(0.028, 0.085, 0.035), vec3(0.085, 0.19, 0.06), t), azalea: t => mix(vec3(0.035, 0.11, 0.03), vec3(0.10, 0.23, 0.05), t) };
const bloomRow = uniform(0), azaleaBloom = uniform(0);               // cherry: which row of its atlas (0 blossom, -0.5 leaf); azalea: flower atlas or leaf atlas
const SPRAY = {
  maple_a: { atlas: AT.maple, bare: AT.maple_bare, palette: paletteOf('mapleA'), presence: season.leaf.mapleA, wood: vec3(0.135, 0.085, 0.07), hullBlend: 0.5, translucency: 1.9 },
  maple_b: { atlas: AT.maple, bare: AT.maple_bare, palette: paletteOf('mapleB'), presence: season.leaf.mapleB, wood: vec3(0.13, 0.10, 0.07), hullBlend: 0.5, translucency: 1.9 },
  cherry: { atlas: AT.cherry, bare: AT.cherry_bare, palette: paletteOf('cherry'), petal: paletteOf('cherryPetal'), presence: season.leaf.cherry, rowShift: bloomRow, wood: vec3(0.10, 0.06, 0.05),
    hullBlend: 0.45, translucency: 1.7, glow: vec3(1.1, 1.0, 0.9), gloss: 0.7 },
  pine: { atlas: AT.pine, palette: PAL.pine, wood: vec3(0.20, 0.15, 0.10), bend: 0, fold: 0, hullBlend: 0.7, translucency: 0.5, flutter: 0.35, gloss: 0.45, glow: vec3(0.9, 1.1, 0.5), snow: true },
  bamboo: { atlas: AT.bamboo, palette: paletteOf('bamboo'), wood: vec3(0.22, 0.26, 0.08), bend: 0.25, fold: 0.05, hullBlend: 0.35, translucency: 1.5, flutter: 1.6, gloss: 0.45, glow: vec3(1.0, 1.15, 0.45), snow: 0.7 },
};
// bark: the tile's colour times a tint; this year's thin twigs have a colour of their own (maple twigs are red, cherry twigs dark and glossy)
const BARK = { maple_a: { tint: vec3(0.60, 0.54, 0.50), twig: vec3(0.15, 0.062, 0.05) }, maple_b: { tint: vec3(0.64, 0.58, 0.50), twig: vec3(0.14, 0.095, 0.05) },
  cherry: { tint: vec3(0.80, 0.62, 0.62), twig: vec3(0.11, 0.065, 0.06) }, pine: { twig: vec3(0.14, 0.10, 0.07) } };
const WOOD = { maple_a: M.bark_maple, maple_b: M.bark_maple, cherry: M.bark_maple, pine: M.bark_pine, bamboo: M.bamboo };
const noMirror = m => { m.layers.set(1); m.userData.depthMesh?.layers.set(1); return m; };
const trees = {};
for (const name of ['maple_a', 'maple_b', 'cherry', 'pine', 'bamboo']) {
  const wood = packs[name + '_wood'], sprays = packs[name + '_sprays']; if (!wood || !sprays) continue;
  const treeH = sprays.meta.height, o = SPRAY[name];
  const aoPack = packs[name + '_wood_ao']?.ao, aoOk = aoPack && aoPack.length === wood.P.length / 3 ? aoPack : null;      // (a bake older than the tree is ignored)
  trees[name] = { wood: makeWood(scene, wood, { treeH, mat: WOOD[name], bamboo: name === 'bamboo', ao: aoOk, tint: BARK[name]?.tint ?? null, twig: BARK[name]?.twig ?? null }),
    sprays: makeSprays(scene, sprays, { treeH, ...o, atlas: o.atlas ?? { cols: 2, rows: 2 } }) };
}
if (packs.azalea_body) makeMesh(scene, packs.azalea_body, mix(vec3(0.012, 0.03, 0.012), vec3(0.03, 0.06, 0.02), mx_noise_float(positionWorld.mul(30.0)).mul(0.5).add(0.5)));
if (packs.azalea_sprays) makeSprays(scene, packs.azalea_sprays, { treeH: 1.0, seg: 2, atlas: AT.azalea ?? { cols: 2, rows: 2 }, atlasAlt: AT.azalea_flower, altMix: azaleaBloom,
  petal: AT.azalea_flower ? paletteOf('azaleaPetal') : null, bend: 0, fold: 0, hullBlend: 0.65, depth0: 0.2, depthRange: 0.3, palette: PAL.azalea, translucency: 0.5, flutter: 0.3,
  gloss: 0.62, shine: 0.22, glow: vec3(0.9, 1.1, 0.4), snow: true }).castShadow = false;                 // the dome under the leaves casts the shadow
for (const name of ['fern_sprays']) if (packs[name]) noMirror(makeSprays(scene, packs[name], { treeH: 1.0, seg: 4, atlas: AT.fern ?? { cols: 4, rows: 1 }, aspect: 0.27, bend: 0.55, fold: 0.03,
  hullBlend: 0.3, palette: paletteOf('fern'), presence: season.leaf.fern, translucency: 1.4, flutter: 0.8, glow: vec3(1.0, 1.15, 0.45), snow: true }));
if (packs.sasa_sprays) noMirror(makeSprays(scene, packs.sasa_sprays, { treeH: 1.0, atlas: AT.bamboo ?? { cols: 2, rows: 2 }, bend: 0.3, fold: 0.06, hullBlend: 0.4,
  palette: t => paletteOf('bamboo')(t).mul(0.8), wood: vec3(0.20, 0.24, 0.08), translucency: 1.3, flutter: 1.2, gloss: 0.5, glow: vec3(1.0, 1.15, 0.45), snow: true })).castShadow = false;
if (packs.blades) makeBlades(scene, packs.blades).castShadow = false;
if (packs.fallen_leaves) small(makeLeafLitter(scene, packs.fallen_leaves, { atlas: AT.maple_leaf?.a, palettes: [paletteOf('mapleA'), paletteOf('mapleB')] }));
if (packs.fallen_petals) small(makeLeafLitter(scene, packs.fallen_petals, { atlas: AT.petal?.a, palettes: [paletteOf('cherryPetal'), paletteOf('cherryPetal')], presence: season.leaf.petalLitter }));

// ---------------------------------------------------------------- the made things
const placed = {}, lilyFlowers = [];
if (props) {
  const P = props.byName, stones = meta.stones?.rocks ?? [];
  const lr = stones.find(r => Math.abs(r.x - LAY.lantern.x) < 0.05 && Math.abs(r.z - LAY.lantern.z) < 0.05);
  placed.lantern = place(scene, P.lantern, LAY.lantern.x, (lr ? lr.top : terrain.heightAt(LAY.lantern.x, LAY.lantern.z)) - 0.02, LAY.lantern.z, LAY.lantern.yaw);
  const a = LAY.bridge.a, b = LAY.bridge.b;
  placed.bridge = place(scene, P.bridge, (a[0] + b[0]) / 2, LAY.bridge.top, (a[1] + b[1]) / 2, Math.atan2(b[0] - a[0], b[1] - a[1]) * 180 / Math.PI + 180);
  placed.basin = place(scene, P.basin, LAY.basin.x, terrain.heightAt(LAY.basin.x, LAY.basin.z) - 0.02, LAY.basin.z, LAY.basin.yaw);
  placed.scarer = place(scene, P.deer_scarer, LAY.deer_scarer.x, terrain.heightAt(LAY.deer_scarer.x, LAY.deer_scarer.z) - 0.02, LAY.deer_scarer.z, LAY.deer_scarer.yaw);
  placed.veranda = place(scene, P.veranda, 0, terrain.heightAt(0, LAY.veranda.z) - 0.02, LAY.veranda.z, 0);
  placed.fence = makeFence(scene, P.fence_panel, LAY.garden, terrain.heightAt); placed.posts = [];
  if (P.stone_post) for (const [x, z] of [[LAY.court.xmax + 0.25, LAY.court.zmin - 0.2], [LAY.court.xmax + 0.3, LAY.court.zmax - 0.4]]) placed.posts.push(place(scene, P.stone_post, x, terrain.heightAt(x, z) - 0.03, z, x * 37));
  if (packs.lily_pads) {                                               // water-lilies open in summer; a few last into autumn
    const li = packs.lily_pads.inst;
    for (let i = 0; i < li.length / 6; i++) { const f = place(scene, P.lily_flower, li[6 * i] + 0.02, WATER + 0.012, li[6 * i + 2] - 0.02, li[6 * i + 4], 0.95 * li[6 * i + 3]);
      if (f) { f.userData.rank = li[6 * i + 5] > 0.5 ? 0.1 : 0.3 + ((i * 0.618) % 1) * 0.7; f.userData.size = 0.95 * li[6 * i + 3]; lilyFlowers.push(f); } }
  }
}
if (packs.lily_pads) small(makeLilyPads(scene, packs.lily_pads, { waterY: WATER, padGeometry: props?.firstGeometry('lily_pad') ?? null }));
// still water in the basin, and the thin threads of water from the two bamboo spouts
const thread = (from, drop, radius = 0.006) => {
  const g = new THREE.CylinderGeometry(radius * 0.7, radius, drop, 6, 6, true); g.translate(0, -drop / 2, 0);
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  m.colorNode = Fn(() => { const n = mx_noise_float(vec3(positionWorld.x.mul(40.0), positionWorld.y.mul(26.0).add(look.t.mul(7.0)), 1.0)).mul(0.5).add(0.5);
    return vec4(look.ambSky.mul(look.ambI).add(look.sunCol.mul(look.sunI).mul(0.12)).mul(0.6), n.mul(0.4).add(0.22)); })();
  const o = new THREE.Mesh(g, m); o.position.copy(from); o.renderOrder = 6; scene.add(o); return o;
};
const wp3 = new THREE.Vector3();
if (placed.basin) {
  placed.basin.updateMatrixWorld(true);
  const bw = placed.basin.getObjectByName('basin_water'), tip = placed.basin.getObjectByName('basin_spout_tip');
  if (bw) {
    bw.getWorldPosition(wp3);
    const m = new THREE.MeshStandardNodeMaterial({ roughness: 0.05, metalness: 0, transparent: true, opacity: 0.82 });
    m.colorNode = vec3(0.03, 0.06, 0.05);
    m.normalNode = Fn(() => { const d = length(positionWorld.xz.sub(vec3(wp3.x, 0, wp3.z).xz)); const w = d.mul(70.0).sub(look.t.mul(5.0)).sin().mul(0.12).mul(smoothstep(0.14, 0.0, d));
      return transformNormalToView(vec3(w, 1, w).normalize()); })();
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.145, 28).rotateX(-Math.PI / 2), m); disc.position.copy(wp3); disc.receiveShadow = true; scene.add(disc);
    if (tip) { const tp = tip.getWorldPosition(new THREE.Vector3()); thread(tp, tp.y - wp3.y); }
  }
}
if (placed.scarer) {
  placed.scarer.updateMatrixWorld(true);
  const ft = placed.scarer.getObjectByName('deer_scarer_feed_tip');
  if (ft) thread(ft.getWorldPosition(new THREE.Vector3()), 0.13, 0.004);
}
// stones standing in the pond, as discs at the waterline: the koi swim round them
const pondStones = [];
if (packs.stones && meta.stones?.rocks) {
  const P = packs.stones.P, R = meta.stones.rocks, acc = R.map(() => ({ x: 0, z: 0, n: 0, pts: [] }));
  for (let i = 0; i < P.length; i += 3) {
    const x = P[i], y = P[i + 1], z = P[i + 2]; if (y > WATER + 0.02 || y < WATER - 0.5 || terrain.heightAt(x, z) > WATER - 0.06) continue;
    let best = -1, bd = 2.2; for (let k = 0; k < R.length; k++) { const d = (R[k].x - x) ** 2 + (R[k].z - z) ** 2; if (d < bd) { bd = d; best = k; } }
    if (best >= 0) { const a = acc[best]; a.x += x; a.z += z; a.n++; a.pts.push(x, z); }
  }
  for (const a of acc) if (a.n >= 6) { const cx = a.x / a.n, cz = a.z / a.n; let r = 0; for (let i = 0; i < a.pts.length; i += 2) r = Math.max(r, Math.hypot(a.pts[i] - cx, a.pts[i + 1] - cz)); pondStones.push({ x: cx, z: cz, r }); }
}
// The pond's bed as the koi meet it: the ground, or the top of whatever pebbles lie on it (they pile a hand high in places).
const pebbleTop = (() => {
  const I = packs.pebbles?.inst, B = water.bounds, C = 0.05, w = Math.ceil((B.x1 - B.x0) / C), h = Math.ceil((B.z1 - B.z0) / C), top = new Float32Array(w * h).fill(-9);
  if (I) for (let i = 0; i < I.length; i += 13) {
    const x = I[i], y = I[i + 1], z = I[i + 2], r = Math.max(I[i + 7], I[i + 9]) + 0.015, t = y + Math.max(I[i + 8], 0.6 * Math.min(I[i + 7], I[i + 9]));      // a tilted pebble stands taller than it is thick
    if (y > WATER + 0.05 || x < B.x0 || x > B.x1 || z < B.z0 || z > B.z1) continue;
    for (let b = Math.max(0, Math.floor((z - r - B.z0) / C)); b <= Math.min(h - 1, Math.floor((z + r - B.z0) / C)); b++)
      for (let a = Math.max(0, Math.floor((x - r - B.x0) / C)); a <= Math.min(w - 1, Math.floor((x + r - B.x0) / C)); a++) if (top[b * w + a] < t) top[b * w + a] = t;
  }
  return (x, z) => { const a = Math.floor((x - B.x0) / C), b = Math.floor((z - B.z0) / C); return a < 0 || b < 0 || a >= w || b >= h ? -9 : top[b * w + a]; };
})();
const pondBedAt = (x, z) => Math.max(terrain.heightAt(x, z), pebbleTop(x, z));
// The same for every pebble in the garden, finer: each one as the dome it is, for rays and for pebbles that are thrown.
const bedAt = (() => {
  const I = packs.pebbles?.inst; if (!I) return terrain.heightAt;
  let x0 = 1e9, z0 = 1e9, x1 = -1e9, z1 = -1e9; for (let i = 0; i < I.length; i += 13) { x0 = Math.min(x0, I[i]); x1 = Math.max(x1, I[i]); z0 = Math.min(z0, I[i + 2]); z1 = Math.max(z1, I[i + 2]); }
  x0 -= 0.2; z0 -= 0.2; const C = 0.02, w = Math.ceil((x1 + 0.2 - x0) / C), h = Math.ceil((z1 + 0.2 - z0) / C), top = new Float32Array(w * h).fill(-9), K = 0.72;      // K: how far a pebble shape reaches, in its own units
  for (let i = 0; i < I.length; i += 13) {
    const x = I[i], y = I[i + 1], z = I[i + 2], rx = Math.max(I[i + 7], I[i + 9]) * K, hy = Math.max(I[i + 8], 0.6 * Math.min(I[i + 7], I[i + 9])) * K;
    for (let b = Math.max(0, Math.floor((z - rx - z0) / C)); b <= Math.min(h - 1, Math.floor((z + rx - z0) / C)); b++)
      for (let a = Math.max(0, Math.floor((x - rx - x0) / C)); a <= Math.min(w - 1, Math.floor((x + rx - x0) / C)); a++) {
        const dx = (x0 + (a + 0.5) * C - x) / rx, dz = (z0 + (b + 0.5) * C - z) / rx, q = 1 - dx * dx - dz * dz; if (q <= 0) continue;
        const t = y + hy * Math.sqrt(q); if (top[b * w + a] < t) top[b * w + a] = t;
      }
  }
  return (x, z) => { const a = Math.floor((x - x0) / C), b = Math.floor((z - z0) / C), g = terrain.heightAt(x, z); return a < 0 || b < 0 || a >= w || b >= h ? g : Math.max(g, top[b * w + a]); };
})();
const koi = makeKoi(scene, props?.firstGeometry('koi') ?? null, { heightAt: pondBedAt, groundAt: terrain.heightAt, water, waterY: WATER, caustics, obstacles: pondStones });
const falling = makeFallingLeaves(scene, {
  sources: { leaf: [packs.maple_a_sprays && { sprays: packs.maple_a_sprays, tree: 0 }, packs.maple_b_sprays && { sprays: packs.maple_b_sprays, tree: 1 }].filter(Boolean),
    petal: [packs.cherry_sprays && { sprays: packs.cherry_sprays }].filter(Boolean) },
  atlases: { leaf: AT.maple_leaf?.a, petal: AT.petal?.a }, palettes: [paletteOf('mapleA'), paletteOf('mapleB'), paletteOf('cherryPetal')],
  heightAt: terrain.heightAt, water, waterY: WATER });
const weather = makeWeather(scene);
const mossFuzz = OFF.has('moss') ? null : makeMoss(scene, terrain, M);
water.mirrorSkipsSmall(camera);
makeFireflies(scene);
const life = OFF.has('life') ? null : await makeLife(scene, D + 'life.glb', { layout: LAY, heightAt: terrain.heightAt, shoreAt: terrain.shoreAt, waterY: WATER, shrubs: meta.layout.azaleas ?? [] });
let birds = null;
if (!OFF.has('birds')) try { birds = await makeBirds(scene, D + 'birds.glb', { layout: LAY, meta, packs, heightAt: terrain.heightAt, shoreAt: terrain.shoreAt, waterY: WATER, water, camera, terrain, masks, fence: placed.fence }); } catch (e) { console.warn('birds', e); }
// heron: the grey heron that wades the shallows (heron.js); ?off=heron leaves it out, ?herontest=1|2|3 are its test modes
let heron = null;
if (!OFF.has('heron')) try { heron = await makeHeron(scene, D + 'heron.glb', { layout: LAY, meta, packs, bedAt: pondBedAt, heightAt: terrain.heightAt, shoreAt: terrain.shoreAt, waterY: WATER, water, koi, stones: pondStones }); } catch (e) { console.warn('heron', e); }
state.heron = heron;
// the lantern's flame: a warm pool of light on the stones and water after dusk
const lamp =new THREE.PointLight(0xffa858, 0, 11, 1.7); lamp.position.set(LAY.lantern.x, (placed.lantern ? placed.lantern.position.y : 0.3) + 0.52, LAY.lantern.z); scene.add(lamp);
let scarerArm = null; placed.scarer?.traverse(o => { if (o.name === 'deer_scarer_arm') scarerArm = o; });
const scarerRest = scarerArm ? scarerArm.rotation.x : 0;

// ---------------------------------------------------------------- post
const post = new THREE.RenderPipeline(renderer);
const scenePass = pass(scene, camera);
const color = scenePass.getTextureNode('output');
const depthTex = scenePass.getTextureNode('depth');
let lit = color;
// light shafts: the sun's beams made visible where they pass between trunks and through the canopy
const raysCol = uniform(new THREE.Color(0, 0, 0));
if (!OFF.has('rays') && !OFF.has('shadow')) {
  const rays = godrays(depthTex, camera, sun); rays.raymarchSteps.value = 26; rays.density.value = 0.55; rays.maxDensity.value = 0.42; rays.distanceAttenuation.value = 1.6; rays.resolutionScale = 0.4;
  lit = color.add(gaussianBlur(rays.getTextureNode(), 1.5, 3).r.mul(raysCol));           // added light, never a veil: strongest when the sun is low
}
// contact shadows: where things meet (stones in moss, leaves on leaves, fence on ground) the ambient light is shut out
if (!OFF.has('ao')) {
  const aoPass = ao(depthTex, null, camera); aoPass.resolutionScale = 0.5; aoPass.radius.value = 0.4; aoPass.thickness.value = 1.0; aoPass.samples.value = 10;
  const occ = gaussianBlur(aoPass.getTextureNode(), 1.5, 3).r;
  lit = lit.mul(mix(vec3(0.40, 0.42, 0.50), vec3(1.0), occ));
}
const glow = OFF.has('bloom') ? null : bloom(lit, 0.20, 0.7, 0.95);
post.outputNode = Fn(() => {
  const c = (glow ? lit.add(glow) : lit).toVar();
  const v = smoothstep(0.5, 1.1, length(screenUV.sub(0.5).mul(vec3(1.0, 0.85, 0).xy)));
  return vec4(c.rgb.mul(mix(1.0, 0.74, v)), 1.0);
})();

// ---------------------------------------------------------------- moving about, touching things
const audio = makeAudio();
const FOOT = meta.stream?.foot ?? LAY.fall.foot, MID = LAY.stream_sound ?? LAY.stream[Math.floor(LAY.stream.length / 2)];      // where the fall lands, and the middle of the stream: the two voices of the water
const el = renderer.domElement;
// everything solid, as triangles in a bounding-volume tree built off the main thread (walking, clicks and thrown pebbles all ask it)
const collider = makeCollider();
if (!OFF.has('collide')) { gatherSolids(collider, { packs, placed, heightAt: terrain.heightAt }); collider.build().then(s => { state.collider = s; }).catch(e => console.warn('collider', e)); }
const walker = makeWalker(camera, el, { heightAt: terrain.heightAt, shoreAt: terrain.shoreAt, layout: LAY, waterY: WATER, stones: meta.stones?.rocks ?? [], collider, onInput: () => tour?.stop() });
{ const c = params.get('cam') ? params.get('cam').split(',').map(Number) : [...VIEWS[0].pos, ...VIEWS[0].target];
  walker.set(new THREE.Vector3(c[0], c[1], c[2]), new THREE.Vector3(c[3], c[4], c[5])); }
walker.setDrift(!params.shot && params.get('drift') !== '0');
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), hit = new THREE.Vector3(), waterPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -WATER);
let lastPoke = null, gustAmt = 0, downAt = null, tour = null, throwing = false, jolt = null;
const setNdc = e => { ndc.set(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); ray.setFromCamera(ndc, camera); };
function pointerOnWater(e) { setNdc(e); return ray.ray.intersectPlane(waterPlane, hit) && water.inPond(hit.x, hit.z) ? hit : null; }
/** Where the pointer's ray first meets the ground (a short march over the height field). */
function pointerOnGround() {
  const o = ray.ray.origin, d = ray.ray.direction; let t = 0.3;
  for (let i = 0; i < 110; i++) { const x = o.x + d.x * t, y = o.y + d.y * t, z = o.z + d.z * t; if (y < walker.groundAt(x, z) + 0.02) return hit.set(x, walker.groundAt(x, z), z); t += 0.1 + t * 0.03; }
  return null;
}
el.addEventListener('pointermove', e => {
  const p = pointerOnWater(e);
  if (p) { if (!lastPoke || lastPoke.distanceTo(p) > 0.06) { water.poke(p.x, p.z, 0.0022, 0.07); lastPoke = (lastPoke || new THREE.Vector3()).copy(p); koi.lureTo(p.x, p.z, clock.t); } } else lastPoke = null;
  // the plants stir where the pointer passes
  const gp = pointerOnGround(); const far = gp ? gp.distanceTo(camera.position) : 9, reach = Math.min(far, 9) * 0.82;
  look.gust.value.set(ray.ray.origin.x + ray.ray.direction.x * reach, Math.max(ray.ray.origin.y + ray.ray.direction.y * reach, 0.3), ray.ray.origin.z + ray.ray.direction.z * reach, look.gust.value.w);
  gustAmt = Math.min(1, gustAmt + Math.hypot(e.movementX, e.movementY) * 0.012);
  play.probe(ray.ray.origin, ray.ray.direction);
});
// Clicks are rays against the real geometry (play.js): what they hit answers. The tour is the camera on a spline (tour.js).
const hasLeaves = n => { n = n.replace(/^(tree|twig):/, ''); return n === 'maple_a' ? season.leaf.mapleA.value > 0.05 : n === 'maple_b' ? season.leaf.mapleB.value > 0.05 : n === 'cherry' ? season.leaf.cherry.value > 0.05 || season.blossom.value > 0.5 : true; };
const play = makePlay({ scene, camera, collider, heightAt: terrain.heightAt, bedAt, water, waterY: WATER, koi, audio, falling, season, params, state, birds, heron, bell: life?.bell ?? null, hasLeaves,
  sprays: { maple_a: packs.maple_a_sprays, maple_b: packs.maple_b_sprays, cherry: packs.cherry_sprays, pine: packs.pine_sprays, bamboo: packs.bamboo_sprays },
  stir: (x, y, z, k) => { jolt = { x, y, z, k, t: 0 }; },
  ringBell: () => { life?.ring(1); audio.ring(0.9); },
  tipScarer: () => { scarerT = Math.floor(scarerT / 22) * 22 + 22 - 1.6; },
  heronNear: (x, z, r) => { const h = heron?.position; if (h && Math.hypot(h.x - x, h.z - z) < r) heron.scare(); } });
tour = makeTour({ walker, onChange: on => { ui?.markTour(on); if (on) ui?.say('The tour: touch anything to take over'); } });
const throwFrom = () => play.throwPebble(ray.ray.origin, ray.ray.direction);
el.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
el.addEventListener('pointerup', e => {                                // a click (not a drag): throw, or let whatever the ray hits answer
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  setNdc(e); if (throwing) throwFrom(); else play.act(play.pick(ray.ray.origin, ray.ray.direction));
});
el.addEventListener('dblclick', e => { if (throwing) return; setNdc(e); const gp = pointerOnGround(); if (gp) walker.walkToward(gp.x, gp.z); });
addEventListener('keydown', e => {
  if (e.target?.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'KeyT') throwFrom();
  else if (e.code === 'KeyK') ui?.say(`View ${tour.addKey()} added to your path${tour.keys.length > 1 ? ' (P plays it)' : ''}`);
  else if (e.code === 'Backspace' && tour.keys.length) ui?.say(`Last view removed: ${tour.dropKey()} left`);
  else if (e.code === 'KeyP') { if (tour.playing) tour.stop(); else if (!tour.playMine()) ui?.say('Add at least two views with K first'); }
});
if (params.get('tour') && params.get('tour') !== '1') tour.load(params.get('tour'));

// ---------------------------------------------------------------- hour, season, weather
function setHour(h) { state.hour = h; hourGoal = null; lightDirty = true; }
function applySeason() {
  setSeason(seasonNow); lightDirty = true;
  bloomRow.value = season.blossom.value > 0.5 ? 0 : -0.5; azaleaBloom.value = season.blossom.value > 0.5 ? 1 : 0;
  for (const f of lilyFlowers) { const on = season.leaf.lilyFlower.value > f.userData.rank; f.visible = on; }
  for (const [name, key] of [['maple_a', 'mapleA'], ['maple_b', 'mapleB'], ['cherry', 'cherry']]) {          // a bare tree with no pictures of its twigs draws no cards at all
    const m = trees[name]?.sprays, on = season.leaf[key].value > 0.002 || !!SPRAY[name].bare; if (m) { m.visible = on; if (m.userData.depthMesh) m.userData.depthMesh.visible = on; } }
}
applySeason();
const ui = params.shot ? null : makeUI({
  views: VIEWS, hour: state.hour, wind: state.wind, leaves: state.leaves, season: state.season, rain: state.rain, hidden: params.get('ui') === '0',
  sound: params.get('sound') === '1',      // the sound is synthesised and still experimental: ?sound=1 shows its button
  onView: i => walker.goTo(new THREE.Vector3(...VIEWS[i].pos), new THREE.Vector3(...VIEWS[i].target)),
  onHour: setHour, onTime: h => { hourGoal = h; },
  onWind: w => { state.wind = w; look.wind.value = w; },
  onLeaves: v => { state.leaves = v; },
  onSeason: i => { state.season = i; },
  onRain: on => { state.rain = on; },
  onSound: on => audio.setOn(on),
  onDrift: on => walker.setDrift(on),
  onTour: on => { if (on) tour.playRound(); else tour.stop(); },
  onThrow: on => { throwing = on; if (on) ui?.say('Click to throw a pebble (T throws at any time)'); },
});
const setPixel = () => { look.pixel.value = 2 * Math.tan(camera.fov * Math.PI / 360) / (innerHeight * renderer.getPixelRatio()); };
setPixel();
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); setPixel(); });

// ---------------------------------------------------------------- sky light: the whole sky (and the ground's bounce) as the ambient light source
const useEnv = !OFF.has('env'); let envRT = null, envAt = 0, envDirty = true;
const pmrem = useEnv ? new THREE.PMREMGenerator(renderer) : null, skyOnly = new THREE.Scene(); if (useEnv) makeSky(skyOnly);
function captureSky() {
  look.sunDisc.value = 0;                                               // the sun itself is the directional light; here only its glow
  const rt = pmrem.fromScene(skyOnly, 0.04, 0.1, 500); look.sunDisc.value = 1;
  scene.environment = rt.texture; scene.environmentIntensity = 0.7; envRT?.dispose(); envRT = rt;
}

// ---------------------------------------------------------------- loop
const clock = { t: params.t ?? 0, dt: 0, playing: params.t === null };
state.scene = scene; state.koi = koi; state.birds = birds; state.pebbles = packs.pebbles?.inst ?? null; state.walker = walker; state.collide = collider; state.rays = play; state.tour = tour;
Object.assign(state, { clock, camera, walker, renderer, seek(t) { clock.t = t; clock.playing = false; }, play() { clock.playing = true; },
  setHour, setSeason(i) { state.season = i; }, setRain(on) { state.rain = on; }, poke: (x, z, a, r) => water.poke(x, z, a, r), feed: (x, z) => koi.feed(x, z),
  view: i => walker.goTo(new THREE.Vector3(...VIEWS[i].pos), new THREE.Vector3(...VIEWS[i].target), 0.01) });
const ease = x => x * x * (3 - 2 * x), tmp = new THREE.Vector3(), fwd = new THREE.Vector3(), right = new THREE.Vector3();
let last = performance.now(), frames = 0, acc = 0, scarerT = 6, knocked = false, tick = 0;
renderer.setAnimationLoop(() => {
  const now = performance.now(), real = Math.min((now - last) / 1000, 0.1); last = now;
  clock.dt = clock.playing ? real : 0; clock.t += clock.dt; look.t.value = clock.t;
  const dt = clock.dt, t = clock.t;

  tour.update(real);                                                    // on a tour the spline places the camera; otherwise this does nothing
  walker.update(real);
  mossFuzz?.update(camera);

  // the hour glides to a chosen time of day; the season turns through the ones in between; rain comes on and dries off
  if (hourGoal !== null) { const d = hourGoal - state.hour, stepH = Math.sign(d) * Math.min(Math.abs(d), real * Math.max(2.2, Math.abs(d) * 1.1)); state.hour += stepH; lightDirty = true; ui?.showHour(state.hour); if (Math.abs(hourGoal - state.hour) < 1e-3) hourGoal = null; }
  if (Math.abs(seasonNow - state.season) > 1e-3) { let d = (state.season - seasonNow + 4) % 4; if (params.shot) seasonNow = state.season; else seasonNow = (seasonNow + Math.min(d, real * 0.45)) % 4; if (Math.abs(((state.season - seasonNow + 4) % 4)) < 0.004) seasonNow = state.season; applySeason(); }
  const rainGoal = state.rain && season.snow.value < 0.5 ? 1 : 0;                 // in winter the same switch thickens the snowfall instead
  if (season.rain.value !== rainGoal) { season.rain.value += Math.sign(rainGoal - season.rain.value) * Math.min(Math.abs(rainGoal - season.rain.value), real / 4); lightDirty = true; }
  const wetGoal = season.rain.value > 0.3 ? 1 : 0; season.wet.value += (wetGoal - season.wet.value) * (1 - Math.exp(-real / (wetGoal ? 9 : 45)));
  if (lightDirty) {
    setTimeOfDay(state.hour, sun, hemi); lightDirty = false; envDirty = true;
    if (useEnv) hemi.intensity *= 0.45;                                // the captured sky does most of the ambient lighting
    const low = 1 - Math.min(1, Math.max(0, (look.sunDir.value.y - 0.2) / 0.6));          // 1 at sunrise and sunset, 0 with the sun high
    raysCol.value.copy(look.sunCol.value).multiplyScalar(look.sunI.value * (0.05 + 0.22 * low) * (1 - look.night.value) * (1 - 0.8 * season.rain.value));
  }
  if (useEnv && envDirty && now - envAt > 350) { captureSky(); envAt = now; envDirty = false; }
  weather.setSnow(season.snow.value > 0.5 ? Math.min(1, (0.12 + 0.88 * state.leaves) * (state.rain ? 1.8 : 1)) * season.snow.value : 0); weather.update();

  lamp.intensity = look.night.value * 9 * (1 + 0.06 * Math.sin(t * 7.3) + 0.04 * Math.sin(t * 12.7));
  gustAmt *= Math.exp(-real * 2.2); look.gust.value.w = gustAmt;       // the brush of the pointer fades
  if (jolt) { jolt.t += real; const u = jolt.t / 1.3;                  // a shaken branch: a sharp gust at that spot that rings down
    if (u >= 1) jolt = null; else look.gust.value.set(jolt.x, jolt.y, jolt.z, Math.max(gustAmt, jolt.k * (1 - u) * (0.65 + 0.35 * Math.cos(jolt.t * 26)))); }

  if (clock.playing) {
    water.update();
    koi.update(dt, t);
    play.update(dt, t);
    life?.update(dt, t, state.wind, camera.position);
    birds?.update(dt, t, state.wind, camera.position);
    heron?.update(dt, t, camera.position);
    const wx = look.windDir.value.x * state.wind, wz = look.windDir.value.y * state.wind;
    const kind = season.blossom.value > 0.5 ? 'petal' : (season.t.value > 1.5 && season.t.value < 2.75 ? 'leaf' : null);
    falling.update(dt, t, { x: wx, z: wz }, state.leaves * (kind === 'petal' ? 4.5 : 1.6) * (0.35 + state.wind), kind);
    // the deer scarer: fills, tips, knocks, swings back
    if (scarerArm) {
      scarerT += dt; const cycle = 22, ph = scarerT % cycle;
      let ang = 0;                                                       // rest: open end up. Full of water it tips down, empties, and swings back
      if (ph > cycle - 1.6) {
        const u = (ph - (cycle - 1.6)) / 1.6;
        ang = u < 0.4 ? -1.08 * ease(u / 0.4) : u < 0.62 ? -1.08 : -1.08 * (1 - ease((u - 0.62) / 0.3));
        if (u >= 0.92) { ang = 0.05 * Math.sin((u - 0.92) / 0.08 * Math.PI) * 0.6;          // the knock, and a small bounce
          if (!knocked) { knocked = true; const d = camera.position.distanceTo(scarerArm.getWorldPosition(tmp)); audio.knock(1 / (1 + d * d / 30), 0); } }
      } else knocked = false;
      scarerArm.rotation.x = scarerRest + Math.min(ang, 0.03);
    }
  }
  // sound follows where you stand
  if (audio.on) {
    camera.getWorldDirection(fwd); right.crossVectors(fwd, camera.up).normalize();
    const pan = (x, z) => { tmp.set(x - camera.position.x, 0, z - camera.position.z); const d = tmp.length(); return [d, Math.max(-1, Math.min(1, tmp.dot(right) / (d + 0.5)))]; };
    const [fd, fp] = pan(FOOT[0], FOOT[2]), [sd, sp] = pan(MID[0], MID[2]);
    audio.update({ fallDist: fd, fallPan: fp, streamDist: sd, streamPan: sp, rain: season.rain.value, season: season.t.value, night: look.night.value, walking: walker.speed, underRoof: camera.position.z > LAY.veranda.z - 0.9 },
      state.wind, 0.5 + 0.5 * Math.sin(t * 0.31) * Math.sin(t * 0.17));
  }
  sun.shadow.needsUpdate = (++tick & 1) === 0 || !clock.playing;         // the shadow map is redrawn every other frame
  post.render();
  frames++; acc += real;
  if (acc > 1) {
    state.fps = frames / acc; frames = 0; acc = 0;
    if (!params.shot && !params.get('pr') && document.visibilityState === 'visible') {
      slowFor = state.fps < 52 ? slowFor + 1 : 0; fastFor = state.fps > 57 ? fastFor + 1 : 0;
      if (slowFor >= 2 && pixelRatio > PR_MIN) { prCeiling = pixelRatio; pixelRatio = Math.max(PR_MIN, pixelRatio * 0.85); renderer.setPixelRatio(pixelRatio); setPixel(); slowFor = 0; fastFor = -6; }
      else if (fastFor >= 8 && pixelRatio < prCeiling * 0.97) { pixelRatio = Math.min(prCeiling * 0.97, pixelRatio * 1.08); renderer.setPixelRatio(pixelRatio); setPixel(); fastFor = 0; }
      else if (fastFor >= 40) { prCeiling = PR_MAX; fastFor = 0; }        // after a long smooth spell, allow full sharpness again
      state.pixelRatio = +pixelRatio.toFixed(2);
    }
  }
  if (!state.ready && params.get('tour') === '1') tour.playRound();    // ?tour=1: the garden's own tour starts with the first frame
  state.ready = true;
});
