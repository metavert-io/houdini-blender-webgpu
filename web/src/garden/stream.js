// Japanese garden — the stream and the waterfall. Their shape is not drawn by hand: Houdini solves a steady flow over the
// real bed (ground, stones, every settled pebble) and hands over the water surface with its depth, velocity and foam at
// each point, plus the sheet of the fall as the curves gravity draws from the lip. Here that surface is made to move:
// ripples and foam are carried along the solved velocity, the bed shows through by the solved depth, and the fall's
// threads run down its curves at the speed water falls.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, vec4, attribute, positionWorld, positionView, cameraPosition, normalWorld, mix, smoothstep, clamp, dot, normalize, max, min, pow, exp, abs, sin,
  reflect, length, mx_noise_float, uv, varying, screenUV, viewportSharedTexture, viewportDepthTexture, perspectiveDepthToViewZ, cameraNear, cameraFar, select, hash,
  instanceIndex, fract,
} from 'three/tsl';
import { look, skyColor, atmosphere, season } from './env.js';

/** packs.stream: { P, aux: depth, vx, vz, foam, idx }; packs.waterfall: { P, aux: seconds since the lip, place across, share of flow, depth, idx }.
 *  info: meta.stream (lip, foot, pool_level ...). */
export function makeStream(scene, packs, info = {}) {
  const out = { surface: null, fall: [], foot: info.foot ?? null };
  const lightNow = () => look.ambSky.mul(look.ambI).mul(0.8).add(look.sunCol.mul(look.sunI).mul(0.32).mul(float(1).sub(season.rain.mul(0.5))));

  // ---------------------------------------------------------------- the running water
  const sp = packs.stream;
  if (sp) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(sp.P, 3)); g.setAttribute('aAux', new THREE.BufferAttribute(sp.aux, 4));
    g.setIndex(new THREE.BufferAttribute(sp.idx, 1)); g.computeVertexNormals(); g.computeBoundingSphere();
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const aux = attribute('aAux', 'vec4');
    const depthV = varying(aux.x), velV = varying(aux.yz), foamV = varying(aux.w), nrmV = varying(attribute('normal', 'vec3'));
    m.colorNode = Fn(() => {
      const wp = positionWorld, t = look.t, q = wp.xz;
      const view = normalize(wp.sub(cameraPosition)), dist = length(wp.sub(cameraPosition));
      const speed = length(velV);
      // Whatever rides on the water is carried at the water's own velocity. Two copies of each pattern, half a cycle apart,
      // each sliding downstream and fading out as the other fades in, so nothing ever stretches or jumps back. (The fastest
      // water is carried no further than the eye could follow it: past that the pattern would only smear.)
      const cyc = 0.62, ph = t.div(cyc), a = fract(ph), b = fract(ph.add(0.5)), wA = float(1).sub(a.mul(2).sub(1).abs()), wB = float(1).sub(wA);
      const adv = velV.mul(min(float(1.0), float(1.3).div(max(speed, 0.001))));
      const pA = q.sub(adv.mul(a.sub(0.5)).mul(cyc)), pB = q.sub(adv.mul(b.sub(0.5)).mul(cyc)).add(3.7);
      const rip = p => vec2(mx_noise_float(vec3(p.mul(21.0), 1.0)), mx_noise_float(vec3(p.mul(21.0), 9.0))).add(vec2(mx_noise_float(vec3(p.mul(7.0), 4.0)), mx_noise_float(vec3(p.mul(7.0), 6.0))).mul(0.6));
      const r2 = rip(pA).mul(wA).add(rip(pB).mul(wB));
      const lively = smoothstep(0.05, 0.9, speed);
      // still pools only shiver; fast water is all facets
      const still = vec2(mx_noise_float(vec3(q.mul(9.0), t.mul(0.6))), mx_noise_float(vec3(q.mul(9.0).add(17.0), t.mul(0.6)))).mul(0.035);
      const bump = r2.mul(mix(0.03, 0.26, lively)).add(still);
      const n = normalize(normalize(nrmV).add(vec3(bump.x, 0, bump.y)));
      const fres = pow(float(1).sub(max(dot(view.negate(), n), 0.0)), 5.0).mul(0.94).add(0.04);
      const rr = reflect(view, n).toVar(); rr.y.assign(abs(rr.y));
      const refl = skyColor(rr);
      // the bed, seen through the water: bent by the ripples, tinted and dimmed by the water it passes
      const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(screenUV).r, cameraNear, cameraFar);
      const thick0 = sceneZ.negate().sub(positionView.z.negate()).mul(dist.div(positionView.z.negate()));
      const off = n.xz.mul(0.035).mul(clamp(thick0.mul(8.0), 0.0, 1.0)).div(dist.mul(0.25).add(1.0));
      const sceneZ2 = perspectiveDepthToViewZ(viewportDepthTexture(screenUV.add(off)).r, cameraNear, cameraFar);
      const ok = sceneZ2.negate().greaterThan(positionView.z.negate());
      const rUV = select(ok, screenUV.add(off), screenUV);
      const thick = max(select(ok, sceneZ2, sceneZ).negate().sub(positionView.z.negate()).mul(dist.div(positionView.z.negate())), 0.0);
      const below = viewportSharedTexture(rUV).rgb;
      const trans = exp(thick.mul(vec3(1.5, 0.9, 1.15)).negate());
      const lit = lightNow();
      const under = below.mul(mix(0.82, 1.0, trans)).mul(trans).add(vec3(0.03, 0.055, 0.04).mul(lit).mul(float(1).sub(trans)));     // wet stones are darker
      // foam: Houdini says how much there is here; the carried pattern breaks it into streaks and patches
      const lace = k => mx_noise_float(vec3(k.mul(15.0), 5.0)).mul(0.55).add(mx_noise_float(vec3(k.mul(38.0), 3.0)).mul(0.45)).mul(0.5).add(0.5);
      const pat = lace(pA).mul(wA).add(lace(pB).mul(wB));
      const amount = foamV.mul(1.15);
      const foam = smoothstep(float(1.02).sub(amount), float(1.34).sub(amount), pat).mul(smoothstep(0.02, 0.12, foamV)).mul(pat.mul(0.35).add(0.65));
      const glint = pow(max(dot(reflect(view, n), look.sunDir), 0.0), 700.0).mul(7.0).mul(look.sunI).mul(float(1).sub(look.night)).mul(lively.mul(0.8).add(0.2));
      const col = mix(mix(under, refl, fres), vec3(0.92, 0.95, 0.96).mul(lit).mul(0.6), foam).add(look.sunCol.mul(glint));        // (foam is white, not a lamp)
      // the water's edge: where the surface meets a bank or a stone it thins to nothing
      const edge = smoothstep(0.0, 0.010, thick).mul(smoothstep(0.0, 0.006, depthV.add(foam.mul(0.01))));
      return vec4(mix(below, atmosphere(col, wp), edge), 1.0);
    })();
    // (layer 1: the main camera only. The pond's mirror must not draw this: it looks through the surface at what is already on screen.)
    const mesh = new THREE.Mesh(g, m); mesh.renderOrder = 6; mesh.frustumCulled = false; mesh.layers.set(1); scene.add(mesh); out.surface = mesh;
  }

  // ---------------------------------------------------------------- the fall
  const fp = packs.waterfall;
  if (fp) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(fp.P, 3)); g.setAttribute('aAux', new THREE.BufferAttribute(fp.aux, 4));
    g.setIndex(new THREE.BufferAttribute(fp.idx, 1)); g.computeVertexNormals(); g.computeBoundingSphere();
    let tMax = 0, c0 = 1e9, c1 = -1e9; for (let i = 0; i < fp.aux.length; i += 4) { tMax = Math.max(tMax, fp.aux[i]); c0 = Math.min(c0, fp.aux[i + 1]); c1 = Math.max(c1, fp.aux[i + 1]); }
    // two sheets a finger apart with different threads: the fall has depth, and gaps in the front one show water behind
    for (const layer of [0, 1]) {
      const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
      const aux = attribute('aAux', 'vec4'), nrm = attribute('normal', 'vec3');
      const tauV = varying(aux.x), crossV = varying(aux.y), shareV = varying(aux.z), nrmV = varying(nrm);
      if (layer) m.positionNode = attribute('position', 'vec3').sub(nrm.mul(0.022)).add(vec3(0, -0.012, 0));
      m.colorNode = Fn(() => {
        const wp = positionWorld, t = look.t, seed = layer * 13.7;
        const fallen = tauV.div(tMax);                               // 0 at the lip, 1 at the pool
        // Every drop follows the same curve, only later: a pattern in (place across, time since it left the lip) falls exactly as water does.
        const born = tauV.sub(t);
        const threads = mx_noise_float(vec3(crossV.mul(34.0).add(seed), born.mul(2.2), 1.0 + seed)).mul(0.5).add(0.5);
        const fine = mx_noise_float(vec3(crossV.mul(95.0).add(seed), born.mul(7.0), 4.0)).mul(0.5).add(0.5);
        const surge = mx_noise_float(vec3(crossV.mul(5.0), born.mul(1.1), 8.0 + seed)).mul(0.5).add(0.5);          // the flow is never quite even
        const body = threads.mul(0.62).add(fine.mul(0.38));
        // glassy as it rounds the lip, then drawn out into white threads, then torn open near the bottom
        const white = smoothstep(0.03, 0.5, fallen).mul(smoothstep(0.25, 0.72, body.add(surge.mul(0.25)))).add(smoothstep(0.75, 1.0, fallen).mul(0.3)).clamp(0, 1);
        const torn = smoothstep(mix(-0.3, 0.44, fallen), mix(-0.1, 0.62, fallen), body.add(surge.sub(0.5).mul(0.3)));
        const sides = smoothstep(0.0, 0.035, crossV.sub(c0)).mul(smoothstep(0.0, 0.035, float(c1).sub(crossV)));
        const view = normalize(wp.sub(cameraPosition)), n0 = normalize(nrmV);
        const n = normalize(n0.add(vec3(threads.sub(0.5).mul(0.9), 0, fine.sub(0.5).mul(0.5))));
        const r = reflect(view, n).toVar(); r.y.assign(abs(r.y));
        const fres = pow(float(1).sub(abs(dot(view, n))), 4.0).mul(0.85).add(0.06);
        const lit = lightNow();
        const clear = mix(vec3(0.04, 0.07, 0.06).mul(lit), skyColor(r), fres);
        const col = mix(clear, vec3(0.93, 0.96, 0.97).mul(lit).mul(mix(0.5, 0.66, body)), white);
        const alpha = mix(mix(0.22, 0.8, fres), 0.9, white).mul(torn).mul(sides).mul(smoothstep(0.05, 0.5, shareV)).mul(layer ? 0.75 : 0.92);
        return vec4(atmosphere(col, wp), alpha);
      })();
      const mesh = new THREE.Mesh(g, m); mesh.renderOrder = 7 - layer * 0.5; mesh.frustumCulled = false; scene.add(mesh); out.fall.push(mesh);
    }
  }

  // ---------------------------------------------------------------- spray where the fall lands: soft puffs that rise, drift and fade
  const foot = info.foot;
  if (foot && fp) {
    const sm = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false });
    const id = float(instanceIndex), h1 = hash(id.add(3.1)), h2 = hash(id.add(9.7)), wide = Math.max(0.2, (info.fall_width ?? 0.5) * 0.9);
    const life = look.t.mul(mix(0.5, 0.85, h1)).add(h2.mul(7.0)).fract();
    sm.positionNode = vec3(foot[0], foot[1], foot[2]).add(vec3(h1.sub(0.5).mul(wide), life.mul(0.42).add(0.02), h2.sub(0.5).mul(wide)))
      .add(vec3(look.windDir.x, 0, look.windDir.y).mul(life.mul(look.wind).mul(0.3)));
    sm.scaleNode = mix(0.12, 0.42, life);
    sm.colorNode = Fn(() => {
      const d = length(uv().sub(0.5)).mul(2.0);
      return vec4(lightNow().mul(0.6), smoothstep(1.0, 0.1, d).mul(sin(life.mul(3.14159))).mul(0.16));
    })();
    const s = new THREE.Sprite(sm); s.count = 16; s.frustumCulled = false; s.renderOrder = 8; scene.add(s); out.spray = s;
  }
  return out;
}
