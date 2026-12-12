// Japanese garden — things that let go and fall: maple leaves in autumn, cherry petals in spring. They flutter down, settle on
// the moss or land on the pond and drift there. (Snow and rain are in weather.js.)
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, attribute, mix, smoothstep, length, cos, uv, texture, varying, floor } from 'three/tsl';
import { withWet } from './env.js';

const MAX = 140;

/** sources: { leaf: [{ sprays: pack, tree: 0|1 }], petal: [{ sprays: pack }] } — things start from random sprays.
 *  atlases: { leaf, petal } textures (2 x 2 cells each); palettes: [red(t), gold(t), petal(t)] */
export function makeFallingLeaves(scene, { sources, atlases, palettes, heightAt, water, waterY }) {
  const g = new THREE.PlaneGeometry(1, 1, 1, 1); g.rotateX(-Math.PI / 2);
  const data = new Float32Array(MAX * 4);                               // variant, tint, kind (0 red leaf, 1 gold leaf, 2 petal), fade
  const attr = new THREE.InstancedBufferAttribute(data, 4); attr.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aLeaf', attr);
  const mat = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.7, metalness: 0 });
  mat.alphaToCoverage = true;
  const vV = varying(attribute('aLeaf', 'vec4'));
  const cell = Fn(() => uv().add(vec2(vV.x.mod(2.0), floor(vV.x.div(2.0)))).mul(0.5));
  const isPetal = smoothstep(1.5, 1.6, vV.z);
  const tl = atlases.leaf ? texture(atlases.leaf, cell()) : null, tp = atlases.petal ? texture(atlases.petal, cell()) : null;
  const round = Fn(() => smoothstep(0.02, -0.02, length(uv().sub(0.5).mul(2.0)).sub(0.8)));
  const leafShape = Fn(() => { const q = uv().sub(0.5).mul(2.0); return smoothstep(0.02, -0.02, length(q).sub(cos(q.y.atan(q.x).mul(7.0)).mul(0.25).add(0.7))); });
  const aLeaf = tl ? tl.a : leafShape(), aPetal = tp ? tp.a : round();
  mat.colorNode = Fn(() => {
    const leaf = mix(palettes[0](vV.y), palettes[1](vV.y), smoothstep(0.5, 0.6, vV.z)).mul(tl ? tl.r.mul(1.35) : 1.0);
    const petal = palettes[2](vV.y).mul(tp ? tp.r.mul(1.3) : 1.0);
    return mix(withWet(mix(leaf, petal, isPetal)), vec3(0.9, 0.93, 0.98), smoothstep(2.5, 2.6, vV.z));      // kind 3: a clot of snow knocked off a branch
  })();
  mat.opacityNode = mix(aLeaf, aPetal, isPetal).mul(vV.w); mat.alphaTestNode = float(0.5);
  const mesh = new THREE.InstancedMesh(g, mat, MAX); mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false; mesh.castShadow = false; mesh.receiveShadow = true; mesh.layers.set(1); scene.add(mesh);

  const L = Array.from({ length: MAX }, () => ({ alive: false, p: new THREE.Vector3(), v: new THREE.Vector3(), q: new THREE.Quaternion(), w: new THREE.Vector3(), state: 0, age: 0, life: 0, size: 0.07, ph: 0, petal: false }));
  const m4 = new THREE.Matrix4(), s3 = new THREE.Vector3(), dq = new THREE.Quaternion(), ax = new THREE.Vector3(), flat = new THREE.Quaternion(), e = new THREE.Euler();
  const zero = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < MAX; i++) mesh.setMatrixAt(i, zero);
  let acc = 0, seed = 7;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);

  function spawn(kind) {
    const i = L.findIndex(l => !l.alive); if (i < 0) return;
    const list = kind === 'petal' ? sources.petal : sources.leaf; if (!list?.length) return;
    const src = list[kind === 'petal' ? (rnd() * list.length) | 0 : (rnd() < 0.68 ? 0 : list.length - 1)];
    const n = src.sprays.P.length / 3, k = (rnd() * n) | 0, l = L[i];
    l.p.set(src.sprays.P[3 * k] + (rnd() - 0.5) * 0.2, src.sprays.P[3 * k + 1] - 0.05, src.sprays.P[3 * k + 2] + (rnd() - 0.5) * 0.2);
    l.v.set(0, -0.2, 0); l.w.set(rnd() * 6 - 3, rnd() * 4 - 2, rnd() * 6 - 3);
    e.set(rnd() * 6.28, rnd() * 6.28, rnd() * 6.28); l.q.setFromEuler(e);
    l.petal = kind === 'petal'; l.state = 0; l.age = 0; l.life = 30 + rnd() * 30; l.size = l.petal ? 0.02 + rnd() * 0.01 : 0.055 + rnd() * 0.03; l.ph = rnd() * 6.28; l.alive = true;
    data.set([(rnd() * 4) | 0, rnd(), l.petal ? 2 : src.tree, 1], 4 * i);
  }

  /** A shaken branch: n things let go at once from around (x, y, z). kind: 'leaf' (tree 0 red, 1 gold), 'petal' or 'snow'. */
  function burst(x, y, z, n, kind, tree = 0, spread = 0.45) {
    for (let k = 0; k < n; k++) {
      const i = L.findIndex(l => !l.alive); if (i < 0) return;
      const l = L[i], a = rnd() * 6.283, r = Math.sqrt(rnd()) * spread;
      l.p.set(x + Math.cos(a) * r, y + (rnd() - 0.5) * spread, z + Math.sin(a) * r);
      l.v.set((rnd() - 0.5) * 0.8, -0.1 - rnd() * 0.5, (rnd() - 0.5) * 0.8); l.w.set(rnd() * 8 - 4, rnd() * 6 - 3, rnd() * 8 - 4);
      e.set(rnd() * 6.28, rnd() * 6.28, rnd() * 6.28); l.q.setFromEuler(e);
      l.petal = kind !== 'leaf'; l.state = 0; l.age = rnd() * 0.3; l.life = kind === 'snow' ? 6 + rnd() * 6 : 30 + rnd() * 30; l.ph = rnd() * 6.28; l.alive = true;
      l.size = kind === 'snow' ? 0.03 + rnd() * 0.035 : kind === 'petal' ? 0.02 + rnd() * 0.01 : 0.055 + rnd() * 0.03;
      data.set([(rnd() * 4) | 0, rnd(), kind === 'snow' ? 3 : kind === 'petal' ? 2 : tree, 1], 4 * i);
    }
  }

  /** dt seconds; wind: {x, z}; rate: things per second; kind: 'leaf' | 'petal' | null (nothing falls) */
  function update(dt, t, wind, rate, kind) {
    if (dt <= 0) return;
    if (kind) { acc += dt * rate; while (acc > 1) { acc -= 1; spawn(kind); } }
    for (let i = 0; i < MAX; i++) {
      const l = L[i]; if (!l.alive) continue;
      l.age += dt;
      if (l.state === 0) {                                              // falling: side-slip and tumble (petals fall slower and wander more)
        const slow = l.petal ? 0.6 : 1, wob = l.petal ? 0.8 : 0.55;
        const sway = Math.sin(t * 2.3 + l.ph) * wob, sway2 = Math.cos(t * 1.7 + l.ph * 1.7) * wob * 0.8;
        l.v.x += ((wind.x * 0.9 + sway) - l.v.x) * dt * 2.2; l.v.z += ((wind.z * 0.9 + sway2) - l.v.z) * dt * 2.2;
        l.v.y += ((-0.55 * slow - 0.25 * Math.abs(Math.sin(t * 3.1 + l.ph))) - l.v.y) * dt * 3;
        l.p.addScaledVector(l.v, dt);
        const ang = l.w.length() * dt; ax.copy(l.w).normalize(); dq.setFromAxisAngle(ax, ang); l.q.premultiply(dq);
        const gy = heightAt(l.p.x, l.p.z);
        if (water.inPond(l.p.x, l.p.z) && l.p.y <= waterY + 0.006) { l.state = 2; l.p.y = waterY + 0.006; l.age = 0; water.poke(l.p.x, l.p.z, l.petal ? 0.0012 : 0.0035, 0.05); }
        else if (l.p.y <= gy + 0.012) { l.state = 1; l.p.y = gy + 0.012; l.age = 0; }
      } else {                                                         // at rest: lie flat; on water, go with the pond's slow current
        e.set(0, l.ph, 0); flat.setFromEuler(e); l.q.slerp(flat, Math.min(1, dt * 5));
        if (l.state === 2) {
          const f = water.flowAt ? water.flowAt(l.p.x, l.p.z) : null;
          const fx = (f ? f[0] : 0) + wind.x * 0.03, fz = (f ? f[1] : 0) + wind.z * 0.03;
          const nx = l.p.x + (fx + Math.sin(t * 0.21 + l.ph) * 0.008) * dt, nz = l.p.z + (fz + Math.cos(t * 0.17 + l.ph) * 0.008) * dt;
          if (water.inPond(nx, nz)) { l.p.x = nx; l.p.z = nz; }
          l.ph += dt * 0.08;
        }
        if (l.age > l.life) l.alive = false;
      }
      const fade = l.state === 0 ? Math.min(1, l.age * 4) : Math.min(1, (l.life - l.age) / 3);
      data[4 * i + 3] = l.alive ? Math.max(fade, 0) : 0;
      if (l.alive) { s3.setScalar(l.size * (0.6 + 0.4 * Math.min(1, fade))); mesh.setMatrixAt(i, m4.compose(l.p, l.q, s3)); } else mesh.setMatrixAt(i, zero);
    }
    mesh.instanceMatrix.needsUpdate = true; attr.needsUpdate = true;
  }
  return { mesh, update, burst };
}
