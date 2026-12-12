// Japanese garden — the ground, from Houdini's height field and masks, dressed with Blender's moss, gravel and earth.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, vec4, texture, positionWorld, mix, smoothstep, clamp, dot, normalize, max, min, pow, exp, abs, sin, cos, length,
  transformNormalToView, mx_noise_float, mx_fractal_noise_float, cameraPosition, uniform,
} from 'three/tsl';
import { look, season, snowTint, withWet, wetRough } from './env.js';

export function dataTex(data, w, h, format, type, { mip = false, filter = THREE.LinearFilter, repeat = false, srgb = false } = {}) {
  const t = new THREE.DataTexture(data, w, h, format, type);
  t.magFilter = filter; t.minFilter = mip ? THREE.LinearMipmapLinearFilter : filter; t.generateMipmaps = mip;
  t.wrapS = t.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.anisotropy = mip ? 8 : 1;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true; return t;
}

/** Height field -> { heightAt(x, z), shoreAt(x, z), textures } and the ground mesh.
 *  opt: { mat: Blender textures by name, caustics: fn(worldPos), layout, aoTex: baked ground occlusion (optional) } */
export function makeTerrain(scene, meta, h16, masks, opt = {}) {
  const N = meta.res, MR = meta.mask_res ?? meta.res, W = meta.size, hS = (meta.hmax - meta.hmin) / 65535, h0 = meta.hmin;
  const H = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) H[i] = h16[i] * hS + h0;
  const cell = W / N;
  const bil = (get, x, z, n = N) => {
    const fx = Math.min(Math.max((x / W + 0.5) * n - 0.5, 0), n - 1.001), fz = Math.min(Math.max((z / W + 0.5) * n - 0.5, 0), n - 1.001);
    const x0 = fx | 0, z0 = fz | 0, tx = fx - x0, tz = fz - z0, i = z0 * n + x0;
    return (get(i) * (1 - tx) + get(i + 1) * tx) * (1 - tz) + (get(i + n) * (1 - tx) + get(i + n + 1) * tx) * tz;
  };
  const heightAt = (x, z) => bil(i => H[i], x, z);
  const shoreAt = (x, z) => bil(i => (masks[4 * i + 3] / 255 - 0.5) * 8, x, z, MR);    // metres to the pond's edge, negative in the water

  const toHalf = THREE.DataUtils.toHalfFloat, hHalf = new Uint16Array(N * N), nrm = new Uint8Array(N * N * 4);
  for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) {
    const i = z * N + x; hHalf[i] = toHalf(H[i]);
    const xl = x > 0 ? i - 1 : i, xr = x < N - 1 ? i + 1 : i, zu = z > 0 ? i - N : i, zd = z < N - 1 ? i + N : i;
    const gx = (H[xr] - H[xl]) / ((xr - xl) * cell), gz = (H[zd] - H[zu]) / (((zd - zu) / N) * cell);
    const l = 1 / Math.hypot(gx, 1, gz);
    nrm[4 * i] = (-gx * l * 0.5 + 0.5) * 255; nrm[4 * i + 1] = (l * 0.5 + 0.5) * 255; nrm[4 * i + 2] = (-gz * l * 0.5 + 0.5) * 255; nrm[4 * i + 3] = 255;
  }
  const heightTex = dataTex(hHalf, N, N, THREE.RedFormat, THREE.HalfFloatType);
  const normalTex = dataTex(nrm, N, N, THREE.RGBAFormat, THREE.UnsignedByteType, { mip: true });
  const maskTex = dataTex(masks, MR, MR, THREE.RGBAFormat, THREE.UnsignedByteType, { mip: true });
  const wuv = p => p.xz.div(W).add(0.5);

  // mesh: one vertex every third height sample over the part of the field you can see (inside the fence, plus the veranda)
  const X0 = -15, X1 = 15, Z0 = -14, Z1 = 16.5, step = cell * 3;      // 12 cm quads; the fine relief comes from the normal map
  const nx = Math.round((X1 - X0) / step) + 1, nz = Math.round((Z1 - Z0) / step) + 1;
  const pos = new Float32Array(nx * nz * 3);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const x = X0 + i * step, z = Z0 + j * step, o = 3 * (j * nx + i);
    pos[o] = x; pos[o + 1] = heightAt(x, z); pos[o + 2] = z;
  }
  // Where the stream runs (opt.fine: x0, z0, x1, z1) the water has to meet its banks and its stones to the centimetre, so that
  // part is meshed at every height sample; the coarse mesh leaves a hole there and the two overlap by one cell.
  const F = opt.fine ? [Math.max(opt.fine[0], X0 + step), Math.max(opt.fine[1], Z0 + step), Math.min(opt.fine[2], X1 - step), Math.min(opt.fine[3], Z1 - step)] : null;
  const inFine = (i, j) => F && X0 + i * step > F[0] + step && X0 + (i + 1) * step < F[2] - step && Z0 + j * step > F[1] + step && Z0 + (j + 1) * step < F[3] - step;
  const fnx = F ? Math.round((F[2] - F[0]) / cell) + 1 : 0, fnz = F ? Math.round((F[3] - F[1]) / cell) + 1 : 0;
  const idx = new Uint32Array((nx - 1) * (nz - 1) * 6 + Math.max(0, (fnx - 1) * (fnz - 1) * 6)); let k = 0;
  for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) {
    if (inFine(i, j)) continue;
    const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
    if ((i + j) & 1) { idx[k++] = a; idx[k++] = c; idx[k++] = b; idx[k++] = b; idx[k++] = c; idx[k++] = d; }
    else { idx[k++] = a; idx[k++] = c; idx[k++] = d; idx[k++] = a; idx[k++] = d; idx[k++] = b; }
  }
  let posAll = pos;
  if (F) {
    const base = nx * nz; posAll = new Float32Array(pos.length + fnx * fnz * 3); posAll.set(pos);
    for (let j = 0; j < fnz; j++) for (let i = 0; i < fnx; i++) {
      const x = F[0] + i * cell, z = F[1] + j * cell, o = 3 * (base + j * fnx + i);
      posAll[o] = x; posAll[o + 1] = heightAt(x, z); posAll[o + 2] = z;
    }
    for (let j = 0; j < fnz - 1; j++) for (let i = 0; i < fnx - 1; i++) {
      const a = base + j * fnx + i, b = a + 1, c = a + fnx, d = c + 1;
      if ((i + j) & 1) { idx[k++] = a; idx[k++] = c; idx[k++] = b; idx[k++] = b; idx[k++] = c; idx[k++] = d; }
      else { idx[k++] = a; idx[k++] = c; idx[k++] = d; idx[k++] = a; idx[k++] = d; idx[k++] = b; }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(posAll, 3)); g.setIndex(new THREE.BufferAttribute(idx.slice(0, k), 1));
  g.computeBoundingSphere(); g.computeBoundingBox();

  const M = opt.mat || {}, lay = opt.layout;
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 1, metalness: 0 });
  const tx = (name, p, scale = 1) => texture(M[name].c, p.xz.div(M[name].tile * scale));
  const tn = (name, p, scale = 1) => texture(M[name].n, p.xz.div(M[name].tile * scale));

  // raked gravel: straight furrows across the court, rings round each island
  const rake = Fn(([p]) => {
    const dmin = float(10).toVar(), dir = vec2(0, 1).toVar();
    for (const [ix, iz, r] of (lay?.court_islands ?? [])) {
      const v = p.xz.sub(vec2(ix, iz)), d = length(v).sub(r + 0.1);
      const closer = d.lessThan(dmin);
      dir.assign(mix(dir, v.div(length(v).add(1e-4)), closer.select(1.0, 0.0))); dmin.assign(min(dmin, d));
    }
    const ringW = smoothstep(0.62, 0.48, dmin);                                    // 1 inside the ring zone
    const f = mix(p.z.add(mx_noise_float(vec3(p.xz.mul(0.6), 1.0)).mul(0.03)), dmin, ringW);
    const ph = f.mul(6.2832 / 0.085);
    const d2 = normalize(mix(vec2(0, 1), dir, ringW));
    return vec4(d2.mul(sin(ph)), cos(ph), ringW);                                  // xy: slope direction * slope, z: height (-1..1)
  });

  const blend = Fn(() => {
    const wp = positionWorld, uvw = wuv(wp);
    const m = texture(maskTex, uvw);
    return vec4(m.r, m.g, m.b, m.a.sub(0.5).mul(8.0));                              // court, beach, path, shore (m)
  });
  const useTex = M.moss && M.gravel && M.earth && M.pond_bed;
  mat.colorNode = Fn(() => {
    const wp = positionWorld, b = blend();
    const court = b.x, beach = b.y, path = b.z, shore = b.w;
    const n1 = mx_fractal_noise_float(vec3(wp.xz.mul(0.7), 1.3), 3, 2.0, 0.5), n2 = mx_noise_float(vec3(wp.xz.mul(9.0), 4.0)), n3 = mx_noise_float(vec3(wp.xz.mul(0.21), 9.0));
    const moss = vec3(0).toVar(), gravel = vec3(0).toVar(), earth = vec3(0).toVar(), bed = vec3(0).toVar();
    if (useTex) {
      // two sizes of the same tile, so the repeat never shows; then slow drifts of colour: sunnier yellow-green, damp deep green
      const mo = tx('moss', wp, 0.62).rgb.mul(0.6).add(tx('moss', wp, 2.9).rgb.mul(0.4));       // finer than the tile was painted: moss, not clover
      moss.assign(mo.mul(mix(vec3(0.85, 1.0, 0.7), vec3(1.55, 1.45, 0.85), smoothstep(-0.45, 0.55, n1))).mul(mix(0.85, 1.2, smoothstep(-0.6, 0.6, n3))).mul(season.moss));
      gravel.assign(tx('gravel', wp).rgb.mul(1.02));
      earth.assign(tx('earth', wp).rgb);
      bed.assign(tx('pond_bed', wp).rgb);
    } else {
      moss.assign(mix(vec3(0.075, 0.16, 0.03), vec3(0.16, 0.26, 0.05), smoothstep(-0.5, 0.6, n1)).mul(n2.mul(0.12).add(1.0)));
      gravel.assign(vec3(0.62, 0.60, 0.55).mul(n2.mul(0.08).add(1.0))); earth.assign(vec3(0.21, 0.16, 0.11)); bed.assign(vec3(0.12, 0.12, 0.08));
    }
    const pebbleBase = mix(earth.mul(0.8), gravel.mul(0.45), 0.5);
    const c = mix(moss, earth, path).toVar();
    c.assign(mix(c, pebbleBase, beach));
    const rk = rake(wp);
    c.assign(mix(c, gravel.mul(rk.z.mul(0.07).add(0.96)), court));
    // under water: silt, darker with depth; the banks go damp just above the water
    const under = smoothstep(0.03, -0.12, shore);
    c.assign(mix(c, mix(bed, pebbleBase, beach.mul(0.7)).mul(mix(0.9, 0.72, smoothstep(0.0, 2.2, shore.negate()))), under));      // silt: darker toward the middle
    c.mulAssign(mix(0.6, 1.0, smoothstep(-0.02, 0.45, shore).add(court)).clamp(0, 1));
    if (opt.streamWet) c.mulAssign(mix(1.0, 0.6, opt.streamWet(wp).y.mul(smoothstep(-0.2, 0.0, shore))));      // the stream's bed and its damp margins
    c.assign(withWet(c));
    // snow: everywhere open to the sky, thinner under the evergreens and the eaves (the baked sky visibility), none under water
    const open = opt.aoTex ? smoothstep(0.35, 0.8, texture(opt.aoTex, wuv(wp)).r) : float(1);
    const drift = mx_noise_float(vec3(wp.xz.mul(1.3), 5.0)).mul(0.25).add(0.85);
    c.assign(mix(c, snowTint.mul(mix(0.92, 1.0, n2.mul(0.5).add(0.5))), season.snow.mul(open).mul(drift).mul(smoothstep(-0.02, 0.06, shore)).mul(opt.streamWet ? float(1).sub(smoothstep(0.25, 0.7, opt.streamWet(wp).y)) : 1.0).clamp(0, 1)));      // none under the pond or the stream
    if (opt.aoTex) c.mulAssign(mix(1.0, texture(opt.aoTex, wuv(wp)).r, 0.35));           // a touch of the baked shade in the colour itself
    if (opt.contact) c.mulAssign(mix(1.0, 0.36, opt.contact(wp)));                        // the ground is dark and damp where a pebble is pressed into it
    if (opt.caustics) c.mulAssign(opt.caustics(wp));
    return c;
  })();
  mat.normalNode = Fn(() => {
    const wp = positionWorld, b = blend();
    const n = texture(normalTex, wuv(wp)).xyz.mul(2).sub(1).toVar();
    if (useTex) {
      const near = smoothstep(26.0, 5.0, length(wp.sub(cameraPosition)));
      const dm = tn('moss', wp, 0.62).rg.mul(2).sub(1).mul(0.85), dg = tn('gravel', wp).rg.mul(2).sub(1).mul(1.0), de = tn('earth', wp).rg.mul(2).sub(1).mul(0.8);
      const dry = smoothstep(-0.14, 0.02, b.w);                                       // the pond bed is silt: soft, none of the moss's relief
      const d = mix(mix(dm.mul(dry.mul(0.85).add(0.15)), de, max(b.z, b.y)), dg, b.x).mul(near);
      n.addAssign(vec3(d.x, 0, d.y.negate()).mul(float(1).sub(season.snow.mul(0.8))));
    }
    const rk = rake(wp);
    n.addAssign(vec3(rk.x, 0, rk.y).mul(-0.5).mul(b.x).mul(float(1).sub(season.snow.mul(0.6))));
    return transformNormalToView(normalize(n));
  })();
  if (useTex) mat.roughnessNode = Fn(() => {
    const wp = positionWorld, b = blend();
    const r = mix(mix(tn('moss', wp).b, tn('earth', wp).b, b.z), tn('gravel', wp).b, b.x);
    // wet and shining in a band at the water's edge (and everywhere in rain); under the water nothing glints
    const band = smoothstep(0.12, -0.01, b.w).mul(smoothstep(-0.10, -0.03, b.w));
    return mix(wetRough(mix(r, 0.35, band.mul(float(1).sub(b.x)))), 1.0, smoothstep(-0.03, -0.10, b.w));
  })();
  if (opt.aoTex) mat.aoNode = opt.contact ? texture(opt.aoTex, wuv(positionWorld)).r.mul(float(1).sub(opt.contact(positionWorld).mul(0.6))) : texture(opt.aoTex, wuv(positionWorld)).r;   // Cycles' sky visibility dims the ambient light only; so does a pebble's foot
  const mesh = new THREE.Mesh(g, mat); mesh.receiveShadow = true; mesh.castShadow = true; scene.add(mesh);
  return { mesh, heightAt, shoreAt, heightTex, normalTex, maskTex, wuv, W, N };
}
