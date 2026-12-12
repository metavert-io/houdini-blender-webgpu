// Japanese garden — standing stones, stepping stones and pebbles from Houdini.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, attribute, positionWorld, normalWorld, mix, smoothstep, clamp, dot, normalize, max, pow, abs, texture,
  mx_noise_float, mx_fractal_noise_float, varying, positionGeometry, normalGeometry,
} from 'three/tsl';
import { look, season, withSnow, withWet, wetRough } from './env.js';

// Projected from three sides so the grain never stretches, whatever the stone's shape.
export const triplanar = (tex, scale, p = positionWorld, n = normalWorld) => {
  const w = pow(abs(n), vec3(4.0)); const ws = w.div(w.x.add(w.y).add(w.z));
  const s = p.mul(scale);
  return texture(tex, s.zy).mul(ws.x).add(texture(tex, s.xz).mul(ws.y)).add(texture(tex, s.xy).mul(ws.z));
};

/** pack: { P, N (int8 x4), aux (moss, height up the stone), idx } */
export function makeStones(scene, pack, tex = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pack.P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(pack.N, 4, true));
  g.setAttribute('aAux', new THREE.BufferAttribute(pack.aux, 2));
  if (tex.ao) g.setAttribute('aAO', new THREE.BufferAttribute(Float32Array.from(tex.ao, v => v / 255), 1));
  g.setIndex(new THREE.BufferAttribute(pack.idx, 1)); g.computeBoundingSphere();
  const mat = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const aux = attribute('aAux', 'vec2');
  const wet = smoothstep(0.10, 0.0, positionWorld.y).mul(0.85);                // the waterline: darker and shinier
  mat.colorNode = Fn(() => {
    const p = positionWorld;
    const base = tex.granite ? triplanar(tex.granite.c, 1 / tex.granite.tile).rgb.mul(0.95)
      : mix(vec3(0.20, 0.20, 0.205), vec3(0.42, 0.41, 0.39), mx_fractal_noise_float(p.mul(7.0), 3, 2.0, 0.5).mul(0.5).add(0.5));
    const streak = mx_noise_float(vec3(p.x.mul(3.0), p.y.mul(0.6), p.z.mul(3.0))).mul(0.12).add(0.94);
    const mossN = mx_noise_float(p.mul(11.0)).mul(0.25);
    const m = smoothstep(0.25, 0.6, aux.x.add(mossN));
    const moss = mix(vec3(0.07, 0.15, 0.03), vec3(0.17, 0.27, 0.06), mx_noise_float(p.mul(23.0)).mul(0.5).add(0.5));
    const c = withWet(mix(base.mul(streak), moss, m).mul(mix(1.0, 0.45, wet))).toVar();
    if (tex.caustics) c.mulAssign(tex.caustics(p));
    return withSnow(c, normalWorld.y.add(mx_noise_float(p.mul(5.0)).mul(0.15)), smoothstep(0.02, 0.12, p.y));          // caps of snow on the stones' shoulders
  })();
  mat.roughnessNode = wetRough(mix(float(0.9), 0.25, wet));
  if (tex.ao) { const occ = varying(attribute('aAO', 'float')); mat.aoNode = occ; const base = mat.colorNode; mat.colorNode = base.mul(mix(0.55, 1.0, occ)); }
  const mesh = new THREE.Mesh(g, mat); mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);
  return mesh;
}

/** pack: { P, N, idx, inst (13 floats per pebble) }, meta.ranges = [[start, count] per shape] */
export function makePebbles(scene, pack, tex = {}) {
  const ranges = pack.meta.ranges, inst = pack.inst, n = inst.length / 13;
  const byVar = ranges.map(() => []);
  for (let i = 0; i < n; i++) byVar[inst[13 * i + 10] | 0].push(i);
  const mat = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const tint = varying(attribute('aTint', 'float'));
  const foot = varying(attribute('aFoot', 'vec2'));                     // per pebble: the height of its lowest point, and 1 / its thickness
  // wet where the pond or the stream reaches them
  const pondWet = smoothstep(0.035, -0.01, positionWorld.y), wet = (tex.streamWet ? max(pondWet, tex.streamWet(positionWorld).y) : pondWet).mul(0.85);
  mat.colorNode = Fn(() => {
    const p = positionWorld;
    // the stone's own grain, from its local shape so it does not swim; tinted per pebble from blue-grey to pale to the odd warm one
    const grain = tex.stone_dark ? mix(vec3(1.0), triplanar(tex.stone_dark.c, 6.0, positionGeometry, normalGeometry).rgb.mul(5.0), 0.45) : vec3(mx_noise_float(p.mul(60.0)).mul(0.08).add(1.0));
    const a = mix(vec3(0.17, 0.175, 0.185), vec3(0.46, 0.45, 0.42), smoothstep(0.05, 0.9, tint));
    const c = mix(a, vec3(0.46, 0.37, 0.27), smoothstep(0.86, 0.98, tint));
    const up = p.y.sub(foot.x).mul(foot.y);                               // 0 at the pebble's lowest point, 1 at its top; the ground meets it about a third of the way up
    const cc = c.mul(grain).mul(mix(1.0, 0.5, wet)).mul(mix(0.34, 1.0, smoothstep(0.12, 0.72, up))).toVar();
    if (tex.caustics) cc.mulAssign(tex.caustics(p));
    return withSnow(withWet(cc), normalWorld.y.add(0.25), smoothstep(0.03, 0.1, p.y).mul(tex.streamWet ? float(1).sub(smoothstep(0.25, 0.7, tex.streamWet(p).y)) : 1.0));
  })();
  mat.roughnessNode = wetRough(mix(float(0.62), 0.18, wet));
  const group = new THREE.Group(); const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  ranges.forEach(([start, count], v) => {
    const list = byVar[v]; if (!list.length) return;
    // re-index this shape's triangles into its own small geometry
    const src = pack.idx.subarray(start, start + count), map = new Map(), pos = [], nrm = [], idx = new Uint16Array(count);
    for (let k = 0; k < count; k++) {
      let j = map.get(src[k]);
      if (j === undefined) { j = map.size; map.set(src[k], j); pos.push(pack.P[3 * src[k]], pack.P[3 * src[k] + 1], pack.P[3 * src[k] + 2]); nrm.push(pack.N[4 * src[k]] / 127, pack.N[4 * src[k] + 1] / 127, pack.N[4 * src[k] + 2] / 127); }
      idx[k] = j;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const tints = new Float32Array(list.length), feet = new Float32Array(list.length * 2), v3 = new THREE.Vector3();
    const mesh = new THREE.InstancedMesh(g, mat, list.length);
    list.forEach((i, k) => {
      const o = 13 * i;
      p.set(inst[o], inst[o + 1], inst[o + 2]); q.set(inst[o + 3], inst[o + 4], inst[o + 5], inst[o + 6]); s.set(inst[o + 7], inst[o + 8], inst[o + 9]);
      mesh.setMatrixAt(k, m4.compose(p, q, s)); tints[k] = inst[o + 11];
      let lo = 1e9, hi = -1e9;                                             // this pebble's lowest and highest points as it lies
      for (let j = 0; j < pos.length; j += 3) { const y = v3.set(pos[j], pos[j + 1], pos[j + 2]).applyMatrix4(m4).y; if (y < lo) lo = y; if (y > hi) hi = y; }
      feet[2 * k] = lo; feet[2 * k + 1] = 1 / Math.max(hi - lo, 1e-4);
    });
    g.setAttribute('aTint', new THREE.InstancedBufferAttribute(tints, 1)); g.setAttribute('aFoot', new THREE.InstancedBufferAttribute(feet, 2));
    mesh.instanceMatrix.needsUpdate = true; mesh.castShadow = true; mesh.receiveShadow = true; mesh.frustumCulled = false;
    group.add(mesh);
  });
  scene.add(group);
  return group;
}
