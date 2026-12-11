// Japanese garden — moss you could touch. Near the camera the ground wears a few thin "shell" layers: each layer keeps only
// the strands tall enough to reach it, so up close the moss has a soft, piled surface instead of a painted one. The patch
// follows the camera and thins out to nothing a few metres away, where the flat texture takes over.
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, texture, positionLocal, positionWorld, instanceIndex, uniform, mix, smoothstep, fract, floor, length, hash, cameraPosition, varying, max } from 'three/tsl';
import { season, snowTint } from './env.js';

export function makeMoss(scene, terrain, tex, { shells = 6, reach = 5.5, height = 0.02 } = {}) {
  const { heightTex, maskTex, wuv } = terrain;
  const CELL = 0.045, N = Math.round(reach * 2 / CELL);
  const g = new THREE.PlaneGeometry(N * CELL, N * CELL, N, N); g.rotateX(-Math.PI / 2);
  const centre = uniform(new THREE.Vector3());
  const mat = new THREE.MeshLambertNodeMaterial();
  const layer = float(instanceIndex).add(1).div(shells);                               // 0..1 up through the pile
  mat.positionNode = Fn(() => {
    const p = positionLocal.add(vec3(centre.x, 0, centre.z));
    const h = texture(heightTex, wuv(p)).r;
    return vec3(p.x, h.add(layer.mul(height)), p.z);
  })();
  const lay = varying(layer);
  const moss = Fn(() => {
    const wp = positionWorld, m = texture(maskTex, wuv(wp));
    const cover = float(1).sub(m.r).mul(float(1).sub(m.g)).mul(float(1).sub(m.b)).mul(smoothstep(0.2, 0.6, m.a.sub(0.5).mul(8.0)));      // moss only: no gravel, pebbles, path or water
    // strands on a lattice turned off the axes and nudged cell by cell, so no rows or moire show
    const q = vec2(wp.x.mul(0.891).sub(wp.z.mul(0.454)), wp.x.mul(0.454).add(wp.z.mul(0.891))).mul(235.0);
    const cellId = floor(q), tall = hash(cellId.x.mul(57.0).add(cellId.y.mul(131.0)));
    const f = fract(q).sub(0.5).sub(vec2(hash(cellId.x.mul(13.0).add(cellId.y.mul(71.0))), hash(cellId.x.mul(91.0).add(cellId.y.mul(29.0)))).sub(0.5).mul(0.55));                                                                         // each strand's own height
    const fade = smoothstep(reach * 0.55, reach * 0.95, length(wp.xz.sub(cameraPosition.xz)));
    const alive = tall.mul(cover).mul(float(1).sub(fade)).mul(float(1).sub(season.snow));
    // a strand narrows toward its tip: keep the fragment if this layer is below the strand's top and inside its width there
    return smoothstep(0.0, 0.04, alive.sub(lay)).mul(smoothstep(0.5, 0.2, length(f).mul(mix(0.9, 2.0, lay))));
  });
  mat.colorNode = Fn(() => {
    const wp = positionWorld;
    const base = tex?.moss ? texture(tex.moss.c, wp.xz.div(tex.moss.tile * 0.62)).rgb.mul(vec3(1.2, 1.25, 0.8)) : vec3(0.12, 0.22, 0.05);
    return base.mul(season.moss).mul(mix(0.55, 1.45, lay));                             // dark down in the pile, light at the tips
  })();
  mat.opacityNode = moss(); mat.alphaTestNode = float(0.5);
  const mesh = new THREE.InstancedMesh(g, mat, shells);
  const I = new THREE.Matrix4(); for (let i = 0; i < shells; i++) mesh.setMatrixAt(i, I);
  mesh.frustumCulled = false; mesh.castShadow = false; mesh.receiveShadow = true; mesh.layers.set(1); mesh.renderOrder = 1; scene.add(mesh);
  return { mesh, update(camera) { centre.value.set(Math.round(camera.position.x / CELL) * CELL, 0, Math.round(camera.position.z / CELL) * CELL); } };
}
