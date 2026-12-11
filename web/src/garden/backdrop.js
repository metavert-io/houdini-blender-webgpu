// Japanese garden — what lies beyond the fence (the borrowed scenery): a wood of cedars grown in Houdini and the hills
// behind it, a Houdini height field. Both follow the seasons: autumn colour and spring blossom fleck the far slopes, snow whitens them.
import * as THREE from 'three/webgpu';
import { Fn, float, vec2, vec3, positionWorld, normalWorld, mix, smoothstep, max, dot, normalize, mx_noise_float, mx_fractal_noise_float, length, cameraPosition } from 'three/tsl';
import { look, atmosphere, season, withSnow } from './env.js';
import { makeWood, makeSprays } from './foliage.js';

export function makeBackdrop(scene, packs, { atlas, bark } = {}) {
  const out = {};
  if (packs.hills) {
    const p = packs.hills, g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p.P, 3)); g.setAttribute('normal', new THREE.BufferAttribute(p.N, 4, true));
    g.setIndex(new THREE.BufferAttribute(p.idx, 1)); g.computeBoundingSphere();
    const mat = new THREE.MeshBasicNodeMaterial();
    mat.colorNode = Fn(() => {
      const wp = positionWorld, n = normalize(normalWorld), d = length(wp.xz);
      // wooded slopes: dark conifer green broken by broadleaf patches that turn with the year
      const patch = mx_fractal_noise_float(vec3(wp.xz.mul(0.035), 1.0), 3, 2.0, 0.5), fine = mx_noise_float(vec3(wp.xz.mul(0.6), 3.0)).mul(0.5).add(0.5);
      const conifer = vec3(0.028, 0.07, 0.04), broad = mix(mix(vec3(0.10, 0.20, 0.05), vec3(0.05, 0.13, 0.04), smoothstep(0.5, 1.5, season.t)),
        mix(vec3(0.46, 0.20, 0.04), vec3(0.16, 0.12, 0.08), smoothstep(2.4, 3.0, season.t)), smoothstep(1.5, 2.2, season.t));
      const blossom = smoothstep(0.55, 0.75, mx_noise_float(vec3(wp.xz.mul(0.11), 9.0))).mul(season.blossom).mul(0.55);
      const c = mix(conifer, broad, smoothstep(-0.05, 0.35, patch)).mul(fine.mul(0.5).add(0.75)).toVar();
      c.assign(mix(c, vec3(0.80, 0.55, 0.60), blossom));
      c.assign(mix(c, vec3(0.05, 0.11, 0.04), smoothstep(40.0, 22.0, d)));             // the level ground under the cedars: shaded moss and litter
      c.assign(withSnow(c, n.y.add(fine.mul(0.5)).sub(smoothstep(60.0, 300.0, d).mul(0.25)), mix(0.75, 1.0, fine)));
      const lit = look.ambSky.mul(look.ambI).mul(0.9).add(look.sunCol.mul(look.sunI).mul(max(dot(n, look.sunDir), 0.0)).mul(0.9));
      const far = length(wp.sub(cameraPosition));                                       // plain distance haze: the low mist belongs to the garden
      return mix(c.mul(lit), look.fogCol, float(1).sub(far.mul(look.fogDensity).mul(0.55).add(far.mul(0.0012)).negate().exp()).clamp(0, 0.92));
    })();
    out.hills = new THREE.Mesh(g, mat); out.hills.frustumCulled = false; scene.add(out.hills);
    look.skyHills.value = 0;
  }
  if (packs.cedar_wood && packs.cedar_sprays) {
    out.trunks = makeWood(scene, packs.cedar_wood, { treeH: 14, mat: bark, tint: vec3(0.75, 0.55, 0.45) }); out.trunks.castShadow = false;
    out.plumes = makeSprays(scene, packs.cedar_sprays, { treeH: 14, seg: 2, atlas: atlas ?? { cols: 2, rows: 2 }, bend: 0, fold: 0, hullBlend: 0.6, depth0: 0.2, depthRange: 0.32,
      palette: t => mix(vec3(0.018, 0.055, 0.028), vec3(0.06, 0.14, 0.05), t), wood: vec3(0.14, 0.09, 0.06), translucency: 0.35, flutter: 0.25, gloss: 0.6, shine: 0.2,
      glow: vec3(0.9, 1.1, 0.5), snow: 0.6 });
    out.plumes.castShadow = false;
  }
  return out;
}
