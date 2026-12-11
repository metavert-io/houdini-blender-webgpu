// Japanese garden — rain and snow in the air: thousands of small sprites in a box that travels with you. Each drop or flake
// keeps its place in the world (the box wraps round the camera), so walking through them feels right.
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, vec4, instanceIndex, hash, sin, cos, mix, smoothstep, uv, length, max, cameraPosition, uniform, fract } from 'three/tsl';
import { look, season } from './env.js';

export function makeWeather(scene) {
  const snowAmt = uniform(0);                                         // 0..1: how hard it snows
  const box = vec3(26, 12, 26);
  const cell = (id, vel, sway) => {
    const h = vec3(hash(id.add(0.37)), hash(id.add(5.91)), hash(id.add(11.3)));
    const p = h.mul(box).add(vel.mul(look.t)).add(sway);
    return fract(p.sub(cameraPosition).div(box)).sub(0.5).mul(box).add(cameraPosition).add(vec3(0, 3.5, 0));
  };
  // ---- snow: soft flakes that sway as they sink
  const N1 = 5000, id1 = float(instanceIndex), r1 = hash(id1.add(2.2));
  const sm = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false });
  const windV = vec3(look.windDir.x, 0, look.windDir.y).mul(look.wind.mul(1.6));
  sm.positionNode = cell(id1, vec3(0, mix(-0.75, -1.25, r1), 0).add(windV), vec3(sin(look.t.mul(mix(0.6, 1.2, r1)).add(id1)).mul(0.25), 0, cos(look.t.mul(mix(0.5, 1.1, r1)).add(id1.mul(1.3))).mul(0.25)));
  sm.scaleNode = mix(0.012, 0.03, r1.mul(r1)).mul(id1.div(N1).lessThan(snowAmt).select(1.0, 0.0));
  sm.colorNode = Fn(() => { const d = length(uv().sub(0.5)).mul(2.0);
    return vec4(look.ambSky.mul(look.ambI).mul(1.6).add(look.sunCol.mul(look.sunI).mul(0.22)).add(0.25), smoothstep(1.0, 0.25, d).mul(0.9)); })();
  const snow = new THREE.Sprite(sm); snow.count = N1; snow.frustumCulled = false; snow.renderOrder = 8; snow.layers.set(1); scene.add(snow);
  // ---- rain: thin fast streaks, leaning with the wind
  const N2 = 3500, id2 = float(instanceIndex), r2 = hash(id2.add(8.8));
  const rm = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false });
  rm.positionNode = cell(id2, vec3(0, mix(-8.5, -11.0, r2), 0).add(windV.mul(1.5)), vec3(0));
  rm.scaleNode = vec2(0.006, mix(0.22, 0.42, r2)).mul(id2.div(N2).lessThan(season.rain).select(1.0, 0.0));
  rm.rotationNode = look.windDir.x.mul(look.wind).mul(-0.14);
  rm.colorNode = Fn(() => { const u = uv();
    return vec4(look.ambSky.mul(look.ambI).mul(1.3).add(0.12), smoothstep(0.5, 0.1, u.x.sub(0.5).abs()).mul(smoothstep(0.0, 0.3, u.y)).mul(smoothstep(1.0, 0.6, u.y)).mul(0.32)); })();
  const rain = new THREE.Sprite(rm); rain.count = N2; rain.frustumCulled = false; rain.renderOrder = 8; rain.layers.set(1); scene.add(rain);
  return { snow, rain, setSnow(v) { snowAmt.value = v; snow.visible = v > 0.001; }, update() { rain.visible = season.rain.value > 0.001; } };
}
