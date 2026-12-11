// Japanese garden — fireflies after dusk: a few dozen slow lights over the moss and the water's edge, each with its own blink.
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, vec4, instanceIndex, hash, sin, cos, mix, smoothstep, uv, length, max, pow } from 'three/tsl';
import { look, season } from './env.js';

export function makeFireflies(scene, count = 70) {
  const mat = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const id = float(instanceIndex), h1 = hash(id.add(1.3)), h2 = hash(id.add(7.7)), h3 = hash(id.add(13.1)), h4 = hash(id.add(23.9));
  const t = look.t;
  // home: scattered round the pond and under the trees; each wanders on its own slow loops
  const home = vec3(mix(-11.0, 11.0, h1), mix(0.35, 1.9, h2.mul(h2)), mix(-9.0, 8.5, h3));
  const wander = vec3(sin(t.mul(mix(0.17, 0.33, h4)).add(h1.mul(40.0))).mul(1.3).add(sin(t.mul(0.71).add(h2.mul(30.0))).mul(0.25)),
    sin(t.mul(mix(0.23, 0.41, h1)).add(h3.mul(50.0))).mul(0.35), cos(t.mul(mix(0.15, 0.29, h2)).add(h4.mul(40.0))).mul(1.3).add(cos(t.mul(0.63).add(h1.mul(20.0))).mul(0.25)));
  mat.positionNode = home.add(wander);
  const blink = pow(max(sin(t.mul(mix(0.9, 1.7, h3)).add(h4.mul(60.0))), 0.0), 3.0);            // slow pulses, never in step
  // mostly a summer sight: a few in late spring and early autumn, none over snow or in rain
  const warm = float(1).sub(season.t.sub(1.0).abs().mul(0.75)).clamp(0.12, 1).mul(float(1).sub(season.snow)).mul(float(1).sub(season.rain));
  const on = smoothstep(0.25, 0.75, look.night).mul(hash(id.add(31.7)).lessThan(warm).select(1.0, 0.0));
  mat.scaleNode = mix(0.05, 0.085, h2).mul(blink.mul(0.6).add(0.4));
  mat.colorNode = Fn(() => {
    const d = length(uv().sub(0.5)).mul(2.0);
    const core = smoothstep(1.0, 0.0, d);
    return vec4(vec3(0.75, 1.0, 0.25).mul(core.mul(core).mul(3.5)).add(vec3(1.0, 1.0, 0.8).mul(smoothstep(0.25, 0.0, d).mul(4.0))), 1.0).mul(blink.mul(on));
  })();
  const s = new THREE.Sprite(mat); s.count = count; s.frustumCulled = false; s.renderOrder = 9; scene.add(s);
  return s;
}
