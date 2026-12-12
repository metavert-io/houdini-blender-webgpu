// Japanese garden — small life: red dragonflies that hover and dart over the pond, butterflies that wander between the
// shrubs, and a glass wind bell under the eave whose paper strip catches the wind. Models are from Blender (life.glb).
import * as THREE from 'three/webgpu';
import { Fn, float, vec3, attribute, positionGeometry, normalGeometry, transformNormalToView, mix, abs, sin, cos, smoothstep, varying } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { look, season } from './env.js';

export async function makeLife(scene, url, { layout, heightAt, shoreAt, waterY, shrubs = [] }) {
  let gltf; try { gltf = await new GLTFLoader().loadAsync(url); } catch { return null; }
  const find = n => { let m = null; gltf.scene.traverse(o => { if (o.name === n) m = o; }); return m; };
  let seed = 5; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);

  function swarm(name, count, { wingAlpha, colour, size }) {
    const src = find(name); if (!src?.isMesh) return null;
    const g = src.geometry.clone(); const wingAttr = g.attributes._wing ? '_wing' : '_WING';
    const data = new Float32Array(count * 4), attr = new THREE.InstancedBufferAttribute(data, 4); attr.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aLife', attr);   // wing angle, tint, size, -
    const xf = new Float32Array(count * 4), xfA = new THREE.InstancedBufferAttribute(xf, 4); xfA.setUsage(THREE.DynamicDrawUsage); g.setAttribute('aXf', xfA);       // x, y, z, heading (the matrices stay identity: see koi.js)
    const X = attribute('aXf', 'vec4'), turn = v => { const c = cos(X.w), s = sin(X.w); return vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s))); };
    const mat = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.5, transparent: wingAlpha < 1 });
    const w = attribute(wingAttr, 'float'), a = attribute('aLife', 'vec4'), isWing = abs(w);
    mat.positionNode = Fn(() => { const p = positionGeometry; return turn(vec3(p.x.mul(mix(1.0, cos(a.x), isWing)), p.y.add(abs(p.x).mul(sin(a.x)).mul(isWing)), p.z).mul(a.z)).add(X.xyz); })();
    mat.normalNode = transformNormalToView(turn(normalGeometry));
    const wv = varying(isWing), tint = varying(a.y);
    mat.colorNode = colour(wv, tint); mat.opacityNode = mix(float(1), wingAlpha, wv);
    const mesh = new THREE.InstancedMesh(g, mat, count); { const I = new THREE.Matrix4(); for (let i = 0; i < count; i++) mesh.setMatrixAt(i, I); }
    mesh.frustumCulled = false; mesh.castShadow = false; mesh.layers.set(1); mesh.renderOrder = 7; scene.add(mesh);
    return { mesh, data, attr, xf, xfA, size };
  }
  const dfly = swarm('dragonfly', 7, { wingAlpha: 0.38, size: 1.5, colour: (wv, t) => mix(mix(vec3(0.62, 0.07, 0.03), vec3(0.85, 0.22, 0.05), t), vec3(0.8, 0.86, 0.9), wv) });
  const bfly = swarm('butterfly', 6, { wingAlpha: 1, size: 1.25, colour: (wv, t) => mix(vec3(0.05, 0.04, 0.03),
    mix(mix(vec3(0.95, 0.93, 0.86), vec3(0.98, 0.84, 0.25), smoothstep(0.3, 0.4, t)), vec3(0.45, 0.62, 0.92), smoothstep(0.75, 0.85, t)), wv) });

  // where they like to be: dragonflies over the shallows and the irises; butterflies round the shrubs and ferns
  const overWater = () => { for (let k = 0; k < 40; k++) { const x = -8 + rnd() * 15, z = -5 + rnd() * 9, s = shoreAt(x, z); if (s > -1.6 && s < 0.9) return new THREE.Vector3(x, Math.max(waterY, heightAt(x, z)) + 0.35 + rnd() * 0.9, z); } return new THREE.Vector3(-3, 1, 0); };
  const nearShrub = () => { const s = shrubs[(rnd() * shrubs.length) | 0] ?? [0, 0, 1, 0.6]; const a = rnd() * 6.283, r = s[2] + 0.2 + rnd() * 0.9; const x = s[0] + Math.cos(a) * r, z = s[1] + Math.sin(a) * r; return new THREE.Vector3(x, heightAt(x, z) + 0.4 + rnd() * 0.9, z); };
  const mk = (n, pick) => Array.from({ length: n }, (_, i) => ({ p: pick(), v: new THREE.Vector3(), goal: pick(), wait: rnd() * 3, yaw: rnd() * 6.28, phase: rnd() * 6.28, tint: rnd(), s1: rnd() * 100 }));
  const D = dfly ? mk(7, overWater) : [], B = bfly ? mk(6, nearShrub) : [];
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(), s3 = new THREE.Vector3(), tmp = new THREE.Vector3(), zero = new THREE.Matrix4().makeScale(0, 0, 0);

  // ---- the wind bell under the eave
  let bell = null, paper = null, rung = 0;
  const furin = find('furin');
  if (furin) {
    bell = furin.clone(true); bell.traverse(o => { if (o.name === 'furin_paper') paper = o;
      if (o.isMesh) { const glass = o.material.name === 'glass'; const m = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide, roughness: glass ? 0.04 : 0.8, transparent: glass, opacity: glass ? 0.42 : 1 });
        m.colorNode = glass ? vec3(0.72, 0.9, 0.95) : vec3(0.92, 0.88, 0.76); o.material = m; o.castShadow = !glass; } });
    const V = layout.veranda; bell.position.set(5.4, heightAt(0, V.z) - 0.02 + 2.5 - 0.085, V.z - 0.42); bell.scale.setScalar(1.25); scene.add(bell);
  }

  const shy = (f, cam) => { if (!cam) return; tmp.subVectors(f.p, cam); const d = tmp.length(); if (d < 1.6) { f.v.addScaledVector(tmp, (1.6 - d) * 6 / (d + 0.05) * 0.016); if (f.goal.distanceTo(cam) < 1.8) f.wait = -1; } };
  /** dt, t seconds; wind 0..1.5; cam: the camera's position (they keep out of your face) */
  function update(dt, t, wind, cam) {
    const day = (1 - Math.min(1, look.night.value * 3)) * (1 - season.rain.value), sv = season.t.value;
    const w4 = (a, b, c, d) => { const i = Math.floor(sv) % 4, k = sv - Math.floor(sv), v = [a, b, c, d]; return v[i] + (v[(i + 1) % 4] - v[i]) * k; };
    const nD = Math.round(D.length * w4(0.25, 0.7, 1, 0) * day), nB = Math.round(B.length * w4(1, 0.85, 0.2, 0) * day);
    D.forEach((f, i) => {                                               // hover, then dart
      f.wait -= dt; if (f.wait < 0 && (f.wait < -6 || f.p.distanceTo(f.goal) < 0.25)) { f.goal = overWater(); f.wait = 1.5 + rnd() * 4; }
      tmp.subVectors(f.goal, f.p); const d = tmp.length();
      f.v.addScaledVector(tmp, dt * 9).multiplyScalar(Math.exp(-dt * 4.2)); if (d < 0.25) f.v.multiplyScalar(Math.exp(-dt * 6));
      shy(f, cam); f.p.addScaledVector(f.v, dt); f.p.y += Math.sin(t * 7 + f.s1) * 0.0015;
      if (f.v.length() > 0.25) { let dy = Math.atan2(f.v.x, f.v.z) - f.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); f.yaw += dy * Math.min(1, dt * 8); }
      f.phase += dt * 170; dfly.data[4 * i] = Math.sin(f.phase) * 0.55; dfly.data[4 * i + 1] = f.tint;
      dfly.xf.set([f.p.x, f.p.y, f.p.z, f.yaw], 4 * i); dfly.data[4 * i + 2] = i < nD ? dfly.size : 0;
    });
    B.forEach((f, i) => {                                               // a tumbling, wandering flight; wings clap slowly
      f.wait -= dt; if (f.wait < 0 || f.p.distanceTo(f.goal) < 0.2) { f.goal = nearShrub(); f.wait = 4 + rnd() * 6; }
      tmp.subVectors(f.goal, f.p).normalize().multiplyScalar(0.55 + 0.25 * Math.sin(t * 0.7 + f.s1));
      tmp.x += Math.sin(t * 1.7 + f.s1) * 0.35 + look.windDir.value.x * wind * 0.25; tmp.z += Math.cos(t * 1.3 + f.s1 * 1.7) * 0.35 + look.windDir.value.y * wind * 0.25; tmp.y += Math.sin(t * 2.6 + f.s1) * 0.3;
      f.v.lerp(tmp, Math.min(1, dt * 2.5)); shy(f, cam); f.p.addScaledVector(f.v, dt); f.p.y = Math.max(f.p.y, heightAt(f.p.x, f.p.z) + 0.2);
      let dy = Math.atan2(f.v.x, f.v.z) - f.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); f.yaw += dy * Math.min(1, dt * 4);
      f.phase += dt * (22 + 6 * Math.sin(t * 0.9 + f.s1)); bfly.data[4 * i] = 0.25 + Math.abs(Math.sin(f.phase)) * 1.05; bfly.data[4 * i + 1] = f.tint;
      f.p.y += Math.cos(f.phase) * 0.0025;
      bfly.xf.set([f.p.x, f.p.y, f.p.z, f.yaw], 4 * i); bfly.data[4 * i + 2] = i < nB ? bfly.size : 0;
    });
    if (dfly) { dfly.xfA.needsUpdate = true; dfly.attr.needsUpdate = true; }
    if (bfly) { bfly.xfA.needsUpdate = true; bfly.attr.needsUpdate = true; }
    if (bell) { const g = 0.5 + 0.5 * Math.sin(t * 0.31) * Math.sin(t * 0.17), k = wind * (0.35 + 0.65 * g) + rung * 6;
      rung *= Math.exp(-dt * 1.1);                                       // a touch sets it swinging; it settles in a few seconds
      bell.rotation.z = Math.sin(t * 2.1) * 0.05 * k; bell.rotation.x = Math.cos(t * 1.7) * 0.04 * k;
      if (paper) { paper.rotation.z = Math.sin(t * 3.1) * 0.5 * k + 0.15 * k; paper.rotation.y = Math.sin(t * 1.3) * 1.2 * k; } }
  }
  return { update, bell, ring(strength = 1) { rung = Math.min(1.5, rung + strength); } };
}
