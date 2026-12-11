// Japanese garden — trees: bark tubes and leaf sprays grown in Houdini, textured from Blender's atlases, moved by one wind.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, vec4, attribute, positionLocal, positionWorld, normalLocal, cameraPosition, mix, smoothstep, clamp, dot, normalize,
  max, min, pow, exp, abs, sin, cos, length, cross, uv, texture, transformNormalToView, mx_noise_float, varying, select, fract, sqrt, normalMap, normalWorld,
} from 'three/tsl';
import { look, season, withSnow, withWet, wetRough } from './env.js';

// ---------------------------------------------------------------- wind
// One displacement for wood and leaves alike, so sprays stay on their twigs. p: rest position (world), path: metres of
// wood back to the root (how far out on the tree), h: height above the base, treeH: height of the tree.
export const gustAt = p => mx_noise_float(vec3(p.xz.mul(0.13).sub(look.windDir.mul(look.t.mul(0.35))), look.t.mul(0.11))).mul(0.5).add(0.5);
export const sway = Fn(([p, path, h, treeH]) => {
  const t = look.t, w = look.wind;
  const dir = vec3(look.windDir.x, 0, look.windDir.y);
  const gust = w.mul(gustAt(p).mul(0.9).add(0.25));                   // gusts roll through the garden on the wind
  // whole tree leans and rocks: grows with the square of the height
  const hh = clamp(h.div(treeH), 0, 1);
  const trunk = dir.mul(hh.mul(hh).mul(gust).mul(0.06).mul(sin(t.mul(0.9).add(p.x.mul(0.2))).mul(0.5).add(1.0)));
  // limbs: the further out along the wood, the more they move; neighbours move together
  const flex = smoothstep(0.6, 5.0, path); const f2 = flex.mul(flex);
  const ph = p.x.mul(0.9).add(p.z.mul(1.1)).add(p.y.mul(0.6));
  const a = sin(t.mul(1.7).add(ph)).add(sin(t.mul(2.9).add(ph.mul(1.7))).mul(0.5));
  const b = sin(t.mul(1.3).add(ph.mul(1.3)).add(1.7)).add(sin(t.mul(3.3).add(ph.mul(0.7))).mul(0.4));
  const limb = dir.mul(a.mul(0.035)).add(vec3(0, b.mul(0.028), 0)).add(vec3(dir.z.negate(), 0, dir.x).mul(b.mul(0.016))).mul(f2.mul(gust));
  // the pointer brushing past pushes the plants aside for a moment
  const d = p.sub(look.gust.xyz), r = length(d);
  const brush = d.div(r.add(0.05)).mul(exp(r.mul(r).mul(-1.4))).mul(look.gust.w).mul(flex.mul(0.6).add(0.1));
  return trunk.add(limb).add(vec3(brush.x, brush.y.mul(0.3), brush.z));
});

/** Tangent-space normal from a packed texture sample (rg = xy, b = roughness, a = height). */
export const packedNormal = (s, strength = 1) => { const xy = s.rg.mul(2).sub(1).mul(strength); return vec3(xy, sqrt(max(float(1).sub(dot(xy, xy)), 0.05))); };

/** Bark mesh. pack: { P, N (int8 x4), uv, wind (path, height, order | ring, radius), idx }.
 *  opt: { treeH, mat: {c, n}, bamboo, ao, tint: bark colour multiplier, twig: colour of the young thin wood } */
export function makeWood(scene, pack, { treeH, mat: tx = null, bamboo = false, ao = null, tint = null, twig = null }) {
  const g = new THREE.BufferGeometry(), W = pack.wind.itemSize ?? 3;
  g.setAttribute('position', new THREE.BufferAttribute(pack.P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(pack.N, 4, true));
  g.setAttribute('uv', new THREE.BufferAttribute(pack.uv, 2));
  g.setAttribute('aWind', new THREE.BufferAttribute(pack.wind, W));
  if (ao) g.setAttribute('aAO', new THREE.BufferAttribute(Float32Array.from(ao, v => v / 255), 1));       // (WebGPU has no single-byte vertex format)
  g.setIndex(new THREE.BufferAttribute(pack.idx, 1));
  g.computeBoundingSphere(); g.boundingSphere.radius += 0.5;
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.92, metalness: 0 });
  const wnd = attribute('aWind', W === 4 ? 'vec4' : 'vec3');      // path, height, branch order (bamboo: 1 on the node rings), radius
  const swayed = Fn(() => positionLocal.add(sway(positionLocal, wnd.x, wnd.y, float(treeH))))();
  const extra = varying(wnd.z), hgt = varying(wnd.y);
  let thin = float(0);
  if (W === 4) {
    // Twigs a millimetre or two thick would shrink to less than a pixel a few steps away and crawl as you move. Instead no
    // twig is ever drawn thinner than about a pixel: beyond that distance it is widened to a pixel and faded by the same factor.
    const rad = wnd.w, need = length(cameraPosition.sub(positionLocal)).mul(look.pixel).mul(0.6);
    mat.positionNode = swayed.add(normalLocal.mul(max(need.sub(rad), 0.0)));
    mat.castShadowPositionNode = swayed;                           // the shadow keeps the twig's true width
    mat.alphaToCoverage = true; mat.opacityNode = varying(clamp(rad.div(max(need, 1e-5)), 0.0, 1.0)); mat.alphaTestNode = float(0.04);
    thin = varying(smoothstep(0.011, 0.0035, rad));                // 1 on this year's twigs, 0 on old wood
  } else mat.positionNode = swayed;
  if (tx?.c) {
    const s = texture(tx.n, uv());
    mat.colorNode = Fn(() => {
      const c = texture(tx.c, uv()).rgb.toVar();
      if (tint) c.mulAssign(tint);                                       // another species wearing the same bark tile
      if (twig) c.assign(mix(c, twig.mul(dot(c, vec3(0.3, 0.5, 0.2)).mul(4.0).clamp(0.6, 1.5)), thin));      // young wood has its own colour
      if (bamboo) {
        c.mulAssign(mix(vec3(1.0), vec3(0.55, 0.5, 0.42), smoothstep(0.35, 0.9, extra)));     // the ring at each node is darker, a little dry
        c.mulAssign(mix(vec3(0.8, 0.85, 0.7), vec3(1.05, 1.1, 1.0), smoothstep(0.5, 6.0, hgt)));   // older and duller near the foot
      } else {
        const moss = smoothstep(0.55, 0.0, hgt).mul(smoothstep(-0.1, 0.5, mx_noise_float(positionWorld.mul(9.0))));   // a green foot on the trunk
        c.assign(mix(c, vec3(0.09, 0.15, 0.04), moss.mul(0.55)));
      }
      return withSnow(withWet(c), normalWorld.y, 0.9);                    // snow lies along the tops of the limbs
    })();
    mat.normalNode = normalMap(vec3(s.rg, 1.0), vec2(bamboo ? 0.6 : 1.4));
    mat.roughnessNode = wetRough(s.b);
  } else {
    mat.colorNode = Fn(() => {
      const u = uv();
      const ridge = mx_noise_float(vec3(u.x.mul(9.0), u.y.mul(2.2), 0.0)).mul(0.5).add(0.5);
      return mix(vec3(0.10, 0.085, 0.07), vec3(0.30, 0.26, 0.22), ridge);
    })();
  }
  if (ao) { const occ = varying(attribute('aAO', 'float')); mat.aoNode = occ; const base = mat.colorNode; mat.colorNode = base.mul(mix(0.6, 1.0, occ)); }   // Cycles' occlusion, baked per vertex
  const mesh = new THREE.Mesh(g, mat); mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);
  return mesh;
}

/** Leaf sprays: one record per spray, expanded here into small bent cards.
 *  pack: { P, axis, N, hull (int8 x4), misc: size, variant, path, height, depth, tint }.
 *  opt: { treeH, atlas: {a, b, cols, rows}, bare: {a, b} (the same sprays without leaves), presence, aspect, palette(t) -> vec3 node,
 *         wood: vec3 node, seg, bend, fold, hullBlend, gloss } */
export function makeSprays(scene, pack, opt) {
  const n = pack.P.length / 3, S = opt.seg ?? 3, VPC = S * S;     // S x S vertices per card (3 = cupped, 2 = flat quad)
  const pos = new Float32Array(n * VPC * 3), nrm = new Int8Array(n * VPC * 4), hull = new Int8Array(n * VPC * 4), axs = new Int8Array(n * VPC * 4);
  const uvs = new Float32Array(n * VPC * 2), base = new Float32Array(n * VPC * 3), wind = new Float32Array(n * VPC * 4), shade = new Float32Array(n * VPC * 2);
  const idx = new Uint32Array(n * (S - 1) * (S - 1) * 6);
  const cols = opt.atlas?.cols ?? 2, rows = opt.atlas?.rows ?? 2, aspect = opt.aspect ?? 1.0, bend = opt.bend ?? 0.12, fold = opt.fold ?? 0.10;
  const A = new THREE.Vector3(), N = new THREE.Vector3(), Sd = new THREE.Vector3(), B = new THREE.Vector3(), Q = new THREE.Vector3();
  const i8 = v => Math.max(-127, Math.min(127, Math.round(v * 127)));
  let v = 0, k = 0;
  for (let i = 0; i < n; i++) {
    B.fromArray(pack.P, 3 * i);
    A.set(pack.axis[4 * i], pack.axis[4 * i + 1], pack.axis[4 * i + 2]).normalize();
    N.set(pack.N[4 * i], pack.N[4 * i + 1], pack.N[4 * i + 2]).normalize();
    Sd.crossVectors(A, N).normalize(); N.crossVectors(Sd, A).normalize();
    const size = pack.misc[6 * i], variant = Math.round(pack.misc[6 * i + 1]), path = pack.misc[6 * i + 2], h = pack.misc[6 * i + 3], depth = pack.misc[6 * i + 4], tint = pack.misc[6 * i + 5];
    const cu = variant % cols, cv = Math.floor(variant / cols) % rows, phase = (i * 0.61803398875) % 1;
    for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) {
      const s = a / (S - 1) - 0.5, t = b / (S - 1);               // across (-0.5..0.5), along (0..1)
      const lift = -bend * t * t + fold * (4 * s * s) * (0.3 + 0.7 * t);       // cupped and drooping
      Q.copy(B).addScaledVector(A, t * size).addScaledVector(Sd, s * size * aspect).addScaledVector(N, lift * size);
      pos.set([Q.x, Q.y, Q.z], 3 * v);
      Q.copy(N).addScaledVector(Sd, -fold * 8 * s * (0.3 + 0.7 * t)).addScaledVector(A, 2 * bend * t).normalize();
      nrm.set([i8(Q.x), i8(Q.y), i8(Q.z), 0], 4 * v);
      Q.copy(A).addScaledVector(N, -2 * bend * t).normalize();
      axs.set([i8(Q.x), i8(Q.y), i8(Q.z), 0], 4 * v);
      hull.set([pack.hull[4 * i], pack.hull[4 * i + 1], pack.hull[4 * i + 2], 0], 4 * v);
      const m = 0.012;                                            // stay off the cell's edge so mip-maps do not bleed
      uvs.set([(cu + m + (s + 0.5) * (1 - 2 * m)) / cols, 1 - (cv + 1 - m - t * (1 - 2 * m)) / rows], 2 * v);
      base.set([B.x, B.y, B.z], 3 * v);
      wind.set([path, h, phase, t], 4 * v);
      shade.set([depth, tint], 2 * v);
      v++;
    }
    const o = i * VPC;
    for (let b = 0; b < S - 1; b++) for (let a = 0; a < S - 1; a++) {
      const p0 = o + b * S + a, p1 = p0 + 1, p2 = p0 + S, p3 = p2 + 1;
      idx.set([p0, p1, p3, p0, p3, p2], k); k += 6;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nrm, 4, true));
  g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2)); g.setAttribute('aHull', new THREE.BufferAttribute(hull, 4, true));
  g.setAttribute('aAxis', new THREE.BufferAttribute(axs, 4, true));
  g.setAttribute('aBase', new THREE.BufferAttribute(base, 3)); g.setAttribute('aWind', new THREE.BufferAttribute(wind, 4));
  g.setAttribute('aShade', new THREE.BufferAttribute(shade, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeBoundingSphere(); g.boundingSphere.radius += 0.6;

  const mat = new THREE.MeshSSSNodeMaterial({ side: THREE.DoubleSide, roughness: opt.gloss ?? 0.6, metalness: 0 });
  mat.alphaToCoverage = true; mat.specularIntensity = opt.shine ?? 0.35;       // leaves glint, they do not mirror the sun
  const aW = attribute('aWind', 'vec4'), aB = attribute('aBase', 'vec3'), aS = attribute('aShade', 'vec2');
  const treeH = float(opt.treeH), flutterAmt = opt.flutter ?? 1.0;
  // wind: the spray rides its twig, then flutters about its own stem
  mat.positionNode = Fn(() => {
    const d = sway(aB, aW.x, aW.y, treeH);
    const t = look.t, ph = aW.z.mul(6.283), tip = aW.w;
    const rel = positionLocal.sub(aB);
    const fl = sin(t.mul(5.3).add(ph)).mul(0.6).add(sin(t.mul(9.1).add(ph.mul(2.3))).mul(0.4));
    const amt = look.wind.mul(gustAt(aB).mul(0.9).add(0.2)).mul(tip.mul(tip)).mul(0.045 * flutterAmt);
    const flutter = vec3(0, fl.mul(amt), 0).add(vec3(look.windDir.x, 0, look.windDir.y).mul(fl.mul(amt).mul(0.5)));
    const bd = aB.sub(look.gust.xyz), br = length(bd);                 // the brush of the pointer shakes the leaves too
    const shake = sin(t.mul(22.0).add(ph)).mul(exp(br.mul(br).mul(-1.4))).mul(look.gust.w).mul(tip).mul(0.03);
    return aB.add(rel).add(d).add(flutter).add(vec3(0, shake, 0));
  })();

  const depthV = varying(clamp(aS.x.sub(opt.depth0 ?? 0.2).div(opt.depthRange ?? 0.32), 0, 1));     // 0 at the crown's surface, 1 deep inside
  const tintV = varying(aS.y);
  // the atlas cell can change with the season: another row of the same atlas (cherry: blossom / leaf), or another atlas (azalea in flower)
  const UV = opt.rowShift ? uv().add(vec2(0, opt.rowShift)) : uv();
  const pick = (main, alt) => !main ? null : (alt && opt.altMix ? mix(texture(main, UV), texture(alt, UV), opt.altMix) : texture(main, UV));
  let A_ = pick(opt.atlas?.a, opt.atlasAlt?.a), B_ = pick(opt.atlas?.b, opt.atlasAlt?.b);
  // leaves come and go with the season, spray by spray. A spray that has lost its leaves either disappears or, where the tree
  // has pictures of its bare twigs (opt.bare), shows those: the leaves fall and the twigs they grew on are left standing.
  const has = opt.presence ? varying(aW.z.lessThan(opt.presence).select(1.0, 0.0)) : float(1);
  const bare = !!(opt.bare?.a && opt.presence), lost = float(1).sub(has);
  if (bare) { A_ = mix(A_, texture(opt.bare.a, UV).bias(-1.0), lost); if (B_ && opt.bare.b) B_ = mix(B_, texture(opt.bare.b, UV), lost); }      // (a sharper copy: hairlines blur away otherwise)
  const keep = bare ? float(1) : has;
  const palette = opt.palette ?? (t => mix(vec3(0.55, 0.05, 0.02), vec3(0.95, 0.32, 0.04), t));
  const woodCol = opt.wood ?? vec3(0.16, 0.115, 0.08);
  const placeholderMask = Fn(() => {
    const q = fract(uv().mul(vec2(cols, rows))).sub(0.5).mul(2.0);
    return smoothstep(0.02, -0.02, length(q).sub(cos(q.y.atan(q.x).mul(7.0)).mul(0.22).add(0.72).mul(0.95)));
  });
  // each leaf in the picture carries its own random value (g): mix it with the spray's tint so no two leaves match
  const leafT = A_ ? clamp(mix(tintV, A_.g, 0.55).add(tintV.sub(0.5).mul(0.35)), 0, 1) : tintV;
  const leafCol = Fn(() => {
    const c = palette(leafT).toVar();
    if (A_) {
      // b: 0 leaf, 0.5 petal (only in atlases that have flowers), 1 wood
      if (opt.petal) c.assign(mix(c, opt.petal(leafT), smoothstep(0.3, 0.42, A_.b).mul(float(1).sub(smoothstep(0.62, 0.75, A_.b)))));
      c.assign(mix(c.mul(A_.r.mul(1.38)), woodCol.mul(A_.r.mul(1.38)), opt.petal ? smoothstep(0.72, 0.88, A_.b) : smoothstep(0.35, 0.65, A_.b)));
    }
    return c;
  });
  const hullUp = varying(normalize(attribute('aHull', 'vec4').xyz).y);
  mat.colorNode = Fn(() => {
    const c = leafCol().mul(mix(1.0, 0.62, depthV));
    if (!opt.snow) return withWet(c);
    const lump = mx_noise_float(positionWorld.mul(7.0)).mul(0.5).add(0.5);                    // snow sits in pillows on top of the foliage
    return withSnow(c, hullUp.mul(0.7).add(lump.mul(0.5)), float(1).sub(depthV.mul(0.8)).mul(opt.snow === true ? 1.0 : opt.snow));      // opt.snow: how much of it holds snow
  })();
  const dist = length(positionWorld.sub(cameraPosition));
  const alphaAll = (A_ ? A_.a : placeholderMask()).mul(keep);
  mat.opacityNode = alphaAll;
  const cut = mix(float(0.42), 0.2, smoothstep(5.0, 28.0, dist));                  // thin shapes keep their coverage far away
  mat.alphaTestNode = bare ? mix(cut, 0.17, lost) : cut;                           // bare twigs are hairlines: a lower bar keeps them whole instead of breaking into dots
  mat.maskShadowNode = alphaAll.greaterThan(0.4);
  // normals: the leaf's own relief up close, blended into the crown's outward direction so the tree shades as soft masses
  const hullW = varying(normalize(attribute('aHull', 'vec4').xyz)), cardW = varying(normalLocal), axisW = varying(normalize(attribute('aAxis', 'vec4').xyz));
  mat.normalNode = Fn(() => {
    const view = normalize(cameraPosition.sub(positionWorld));
    const nc = normalize(cardW).toVar();
    if (B_) {
      const ax = normalize(axisW), sd = normalize(cross(ax, nc)), tn = packedNormal(B_, opt.relief ?? 1.0);
      nc.assign(normalize(sd.mul(tn.x).add(ax.mul(tn.y)).add(nc.mul(tn.z))));
    }
    const nf = select(dot(nc, view).lessThan(0.0), nc.negate(), nc);
    const hn = normalize(hullW.add(vec3(0, 0.35, 0)));
    return transformNormalToView(normalize(mix(nf, hn, opt.hullBlend ?? 0.6)));
  })();
  // light through the leaves: strongest where the blade is thin and not overlapped
  const thin = B_ ? B_.b : float(1.0);
  mat.thicknessColorNode = Fn(() => leafCol().mul(opt.glow ?? vec3(1.25, 1.0, 0.55)).mul(mix(1.0, 0.3, depthV)).mul(thin))();
  mat.thicknessDistortionNode = float(0.35); mat.thicknessAmbientNode = float(0.0); mat.thicknessAttenuationNode = float(0.9);
  mat.thicknessPowerNode = float(3.0); mat.thicknessScaleNode = float(opt.translucency ?? 1.6);
  mat.aoNode = mix(1.0, 0.45, depthV);
  // Leaves overlap many layers deep. A first, cheap pass lays down only their depth (texture look-up and cut-out);
  // the real shading then runs with depth writing off, so the GPU throws hidden layers away before shading them.
  const pre = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, colorWrite: false });
  pre.alphaToCoverage = true; pre.positionNode = mat.positionNode; pre.opacityNode = mat.opacityNode; pre.alphaTestNode = mat.alphaTestNode;
  pre.polygonOffset = true; pre.polygonOffsetFactor = 1; pre.polygonOffsetUnits = 2;
  const depthMesh = new THREE.Mesh(g, pre); depthMesh.renderOrder = -2; depthMesh.castShadow = false; depthMesh.receiveShadow = false; scene.add(depthMesh);
  mat.depthWrite = false;
  const mesh = new THREE.Mesh(g, mat); mesh.renderOrder = -1; mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);
  mesh.userData.depthMesh = depthMesh;
  return mesh;
}
