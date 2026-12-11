// Japanese garden — ground cover: blades (iris, hakone and mondo grass), fallen leaves, lily pads, plain meshes.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, vec4, attribute, positionLocal, positionWorld, mix, smoothstep, clamp, dot, normalize, max, pow, abs, sin, cos,
  length, uv, texture, varying, fract, floor, mx_noise_float, select, If,
} from 'three/tsl';
import { look, season, paletteOf, withSnow, withWet } from './env.js';
import { sway } from './foliage.js';

/** A plain lit mesh from a pack { P, N (int8 x4), idx } with a colour node. */
export function makeMesh(scene, pack, colorNode, { roughness = 0.9, castShadow = true } = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pack.P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(pack.N, 4, true));
  g.setIndex(new THREE.BufferAttribute(pack.idx, 1)); g.computeBoundingSphere();
  const mat = new THREE.MeshStandardNodeMaterial({ roughness, metalness: 0 });
  mat.colorNode = colorNode;
  const mesh = new THREE.Mesh(g, mat); mesh.castShadow = castShadow; mesh.receiveShadow = true; scene.add(mesh);
  return mesh;
}

/** pack: { P, N, uv, aux (path, height, tint, kind), idx } */
export function makeBlades(scene, pack) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pack.P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(pack.N, 4, true));
  g.setAttribute('uv', new THREE.BufferAttribute(pack.uv, 2));
  g.setAttribute('aAux', new THREE.BufferAttribute(pack.aux, 4));
  g.setIndex(new THREE.BufferAttribute(pack.idx, 1)); g.computeBoundingSphere();
  const mat = new THREE.MeshSSSNodeMaterial({ side: THREE.DoubleSide, roughness: 0.55, metalness: 0 });
  const aux = attribute('aAux', 'vec4');
  mat.positionNode = Fn(() => positionLocal.add(sway(positionLocal, aux.x, aux.y, float(1.0)).mul(1.6)))();
  const kind = varying(aux.w), tint = varying(aux.z);
  const col = Fn(() => {
    const v = uv().y, u = uv().x;
    const iris = paletteOf('iris')(tint), hakone = paletteOf('hakone')(tint);          // both follow the season (hakone grass turns gold in autumn, straw in winter)
    const mondo = mix(vec3(0.015, 0.05, 0.02), vec3(0.05, 0.12, 0.04), tint);
    const c = mix(iris, mix(hakone, mondo, smoothstep(1.5, 1.6, kind)), smoothstep(0.5, 0.6, kind)).toVar();
    c.mulAssign(mix(0.45, 1.1, smoothstep(0.0, 0.7, v)));                               // dark at the crown of the tuft
    c.mulAssign(mix(1.0, 0.8, smoothstep(0.25, 0.0, abs(u.sub(0.5)))));                 // a midrib
    return withSnow(withWet(c), v.mul(0.9), 0.75);                                        // snow bows the tips
  });
  mat.colorNode = col();
  mat.thicknessColorNode = col().mul(vec3(1.2, 1.1, 0.5));
  mat.thicknessDistortionNode = float(0.3); mat.thicknessAttenuationNode = float(0.8); mat.thicknessPowerNode = float(3.0); mat.thicknessScaleNode = float(1.3);
  mat.thicknessAmbientNode = float(0.0);
  const mesh = new THREE.Mesh(g, mat); mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);
  return mesh;
}

/** Fallen maple leaves lying on the ground. pack.inst rows: x, y, z, quaternion xyzw, size, variant, tint, tree, on water */
export function makeLeafLitter(scene, pack, opt) {
  const { atlas, palettes } = opt;
  const inst = pack.inst, STR = 12, all = inst.length / STR;
  const rows = []; for (let i = 0; i < all; i++) if (inst[STR * i + 11] < 0.5) rows.push(i);
  const g = new THREE.PlaneGeometry(1, 1, 1, 1); g.rotateX(-Math.PI / 2);
  const data = new Float32Array(rows.length * 4);
  const mat = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.75, metalness: 0 });
  mat.alphaToCoverage = true;
  const a = attribute('aLeaf', 'vec4');                              // variant, tint, tree, random
  const vV = varying(a);
  const cell = Fn(() => { const v = vV.x; return uv().add(vec2(v.mod(2.0), floor(v.div(2.0)))).mul(0.5); });
  const tx = atlas ? texture(atlas, cell()) : null;
  const mask = Fn(() => {
    const q = uv().sub(0.5).mul(2.0);
    const lobes = cos(q.y.atan(q.x).mul(7.0)).mul(0.25).add(0.7);
    return smoothstep(0.02, -0.02, length(q).sub(lobes));
  });
  mat.colorNode = Fn(() => {
    const c = mix(palettes[0](vV.y), palettes[1](vV.y), vV.z).mul(0.8).toVar();      // fallen leaves are a little duller
    if (tx) c.mulAssign(tx.r.mul(1.35));
    return withSnow(withWet(c), float(0.7), 0.85);
  })();
  const there = vV.w.lessThan(opt.presence ?? season.leaf.litter).select(1.0, 0.0);
  mat.opacityNode = (tx ? tx.a : mask()).mul(there); mat.alphaTestNode = float(0.5);
  const mesh = new THREE.InstancedMesh(g, mat, rows.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  rows.forEach((i, k) => {
    const o = STR * i;
    p.set(inst[o], inst[o + 1], inst[o + 2]); q.set(inst[o + 3], inst[o + 4], inst[o + 5], inst[o + 6]); s.setScalar(inst[o + 7]);
    mesh.setMatrixAt(k, m4.compose(p, q, s));
    data.set([inst[o + 8], inst[o + 9], inst[o + 10], (k * 0.618) % 1], 4 * k);
  });
  g.setAttribute('aLeaf', new THREE.InstancedBufferAttribute(data, 4));
  mesh.instanceMatrix.needsUpdate = true; mesh.receiveShadow = true; mesh.frustumCulled = false; scene.add(mesh);
  return mesh;
}

/** Lily pads on the water. pack.inst rows: x, y, z, scale, yaw degrees, flower. Uses Blender's pad when given. */
export function makeLilyPads(scene, pack, { padGeometry = null, flowerGeometry = null, waterY = 0 } = {}) {
  const inst = pack.inst, n = inst.length / 6;
  let g = padGeometry;
  if (!g) {                                                          // placeholder: a notched disc
    const shape = new THREE.Shape(); const R = 0.11;
    for (let i = 0; i <= 44; i++) { const a = 0.14 + (i / 44) * (Math.PI * 2 - 0.28); const x = Math.cos(a) * R, y = Math.sin(a) * R; i ? shape.lineTo(x, y) : shape.moveTo(x, y); }
    shape.lineTo(0, 0);
    g = new THREE.ShapeGeometry(shape); g.rotateX(-Math.PI / 2);
  }
  const mat = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.35, metalness: 0 });
  const rnd = attribute('aRnd', 'float');
  mat.colorNode = Fn(() => {
    const p = positionLocal.xz; const r = length(p).div(0.11);
    const veins = sin(p.y.atan(p.x).mul(18.0)).mul(0.5).add(0.5);
    const c = mix(vec3(0.05, 0.16, 0.04), vec3(0.14, 0.30, 0.07), rnd).mul(mix(0.85, 1.1, veins.mul(smoothstep(0.1, 0.9, r))));
    return mix(c, vec3(0.20, 0.17, 0.05), smoothstep(0.82, 1.0, r).mul(rnd).mul(0.6));           // browning rims in autumn
  })();
  // pads ride the ripples a little
  // (positionLocal already carries the pad's own placement, so it shrinks about its own centre, passed in as an attribute)
  const centre = attribute('aCentre', 'vec3');
  mat.positionNode = Fn(() => centre.add(positionLocal.sub(centre).mul(smoothstep(rnd.mul(0.6), rnd.mul(0.6).add(0.4), season.leaf.lily))).add(vec3(0, sin(look.t.mul(1.1).add(rnd.mul(40.0))).mul(0.0025), 0)))();
  const mesh = new THREE.InstancedMesh(g, mat, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  const rv = new Float32Array(n), cen = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = 6 * i; p.set(inst[o], waterY + 0.004 + (i % 7) * 0.0004, inst[o + 2]); q.setFromAxisAngle(up, inst[o + 4] * Math.PI / 180); s.setScalar(inst[o + 3]);
    mesh.setMatrixAt(i, m4.compose(p, q, s)); rv[i] = (i * 0.618) % 1; cen.set([p.x, p.y, p.z], 3 * i);
  }
  g.setAttribute('aRnd', new THREE.InstancedBufferAttribute(rv, 1)); g.setAttribute('aCentre', new THREE.InstancedBufferAttribute(cen, 3));
  mesh.instanceMatrix.needsUpdate = true; mesh.receiveShadow = true; mesh.castShadow = false; mesh.frustumCulled = false; scene.add(mesh);
  return mesh;
}
