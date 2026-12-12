// Japanese garden — collision against the real geometry.
// Every solid thing in the garden (stones, stepping stones, trunks and branches, bamboo, shrubs, the lantern, bridge,
// basin, fence and veranda) is gathered here as plain triangles in world space. A worker sorts them into a
// bounding-volume tree (collide.worker.js); after that three questions are cheap to answer exactly:
//   raycast   what does this ray hit first, where, and facing which way?          (clicks, thrown pebbles, the tour's path)
//   down      what would I be standing on here?                                   (walking onto stepping stones and boulders)
//   capsule   is an upright capsule (a walker) touching anything, and which way out?
// The ground itself is a height field and the pond is a plane: garden.js adds those to a ray's answer.
import * as THREE from 'three/webgpu';

export function makeCollider() {
  const parts = [], names = [''];                                      // tag 0 = nothing
  let tris = null, tags = null, bounds = null, links = null, soft = null, stand = null, ready = false, total = 0, timing = false;
  const stats = { triangles: 0, nodes: 0, depth: 0, buildMs: 0, rays: 0, rayMs: 0 };       // rayMs is only counted while timing is on (the debug overlay)
  const v = new THREE.Vector3();
  const tagOf = name => { let i = names.indexOf(name); if (i < 0) { i = names.length; names.push(name); } return i; };

  /** Triangles from raw arrays: positions (3 per vertex), indices (or null for a plain triangle list), an optional matrix. */
  function addTriangles(P, idx, name, matrix = null) {
    const n = idx ? idx.length / 3 : P.length / 9, out = new Float32Array(n * 9), e = matrix ? matrix.elements : null;
    for (let k = 0; k < n * 3; k++) {
      const s = 3 * (idx ? idx[k] : k), x = P[s], y = P[s + 1], z = P[s + 2];
      if (e) { out[3 * k] = e[0] * x + e[4] * y + e[8] * z + e[12]; out[3 * k + 1] = e[1] * x + e[5] * y + e[9] * z + e[13]; out[3 * k + 2] = e[2] * x + e[6] * y + e[10] * z + e[14]; }
      else { out[3 * k] = x; out[3 * k + 1] = y; out[3 * k + 2] = z; }
    }
    parts.push({ tris: out, tag: tagOf(name) }); total += n;
  }
  /** Every mesh under a placed object (instanced meshes included), where it stands now. */
  function addObject(obj, name) {
    if (!obj) return;
    obj.updateMatrixWorld(true);
    const m = new THREE.Matrix4(), im = new THREE.Matrix4();
    obj.traverse(o => {
      if (!o.isMesh || !o.geometry?.attributes?.position) return;
      const P = o.geometry.attributes.position.array, idx = o.geometry.index ? o.geometry.index.array : null;
      if (o.isInstancedMesh) for (let i = 0; i < o.count; i++) { o.getMatrixAt(i, im); addTriangles(P, idx, name, m.multiplyMatrices(o.matrixWorld, im)); }
      else addTriangles(P, idx, name, o.matrixWorld);
    });
  }
  /** Sort everything added so far into the tree. Resolves when rays can be cast; until then every query answers "nothing". */
  function build() {
    const all = new Float32Array(total * 9), tagIn = new Uint16Array(total); let at = 0;
    for (const p of parts) { all.set(p.tris, at * 9); tagIn.fill(p.tag, at, at + p.tris.length / 9); at += p.tris.length / 9; }
    parts.length = 0;
    return new Promise((resolve, reject) => {
      const w = new Worker(new URL('./collide.worker.js', import.meta.url), { type: 'module' });
      w.onerror = err => { w.terminate(); reject(err); };
      w.onmessage = e => {
        const d = e.data; tris = d.tris; bounds = d.bounds; links = d.links;
        tags = new Uint16Array(total); for (let k = 0; k < total; k++) tags[k] = tagIn[d.order[k]];
        soft = Uint8Array.from(names, nm => nm.startsWith('twig') ? 1 : 0);          // twigs and thin branches: a ray can hit them, a body or a thrown pebble passes through
        stand = Uint8Array.from(names, nm => nm === 'stone' || nm === 'bridge' || nm === 'veranda' ? 1 : 0);      // what a walker may step up onto; a trunk or a shrub is never a step
        stats.triangles = total; stats.nodes = d.nodes; stats.depth = d.depth; stats.buildMs = d.ms; ready = true; w.terminate(); resolve(stats);
      };
      w.postMessage({ tris: all }, [all.buffer]);
    });
  }

  // ---- ray: nearest hit. Fills `out` { t, tri, tag, name, x, y, z, nx, ny, nz } and returns true, or returns false.
  const stack = new Int32Array(96);
  function raycast(ox, oy, oz, dx, dy, dz, tMax, out, only = 0) {         // only: 0 everything, 1 leave out twigs, 2 only what can be stood on
    if (!ready) return false;
    const t0 = timing ? performance.now() : 0;
    const ix = 1 / (dx || 1e-12), iy = 1 / (dy || 1e-12), iz = 1 / (dz || 1e-12);
    let best = tMax, hitTri = -1, sp = 0; stack[sp++] = 0;
    while (sp) {
      const node = stack[--sp], b = 6 * node;
      let a = (bounds[b] - ox) * ix, c = (bounds[b + 3] - ox) * ix, lo = a < c ? a : c, hi = a < c ? c : a;
      a = (bounds[b + 1] - oy) * iy; c = (bounds[b + 4] - oy) * iy; if (a > c) { const t = a; a = c; c = t; } if (a > lo) lo = a; if (c < hi) hi = c;
      a = (bounds[b + 2] - oz) * iz; c = (bounds[b + 5] - oz) * iz; if (a > c) { const t = a; a = c; c = t; } if (a > lo) lo = a; if (c < hi) hi = c;
      if (hi < 0 || lo > hi || lo > best) continue;
      const l = links[2 * node];
      if (l >= 0) { stack[sp++] = l; stack[sp++] = links[2 * node + 1]; continue; }
      for (let k = -(l + 1), end = k + links[2 * node + 1]; k < end; k++) {            // Möller–Trumbore, both faces
        if (only && (only === 1 ? soft[tags[k]] : !stand[tags[k]])) continue;
        const o = 9 * k, ax = tris[o], ay = tris[o + 1], az = tris[o + 2];
        const e1x = tris[o + 3] - ax, e1y = tris[o + 4] - ay, e1z = tris[o + 5] - az, e2x = tris[o + 6] - ax, e2y = tris[o + 7] - ay, e2z = tris[o + 8] - az;
        const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x, det = e1x * px + e1y * py + e1z * pz;
        if (det > -1e-12 && det < 1e-12) continue;
        const inv = 1 / det, tx = ox - ax, ty = oy - ay, tz = oz - az, u = (tx * px + ty * py + tz * pz) * inv; if (u < 0 || u > 1) continue;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, w = (dx * qx + dy * qy + dz * qz) * inv; if (w < 0 || u + w > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * inv; if (t > 1e-5 && t < best) { best = t; hitTri = k; }
      }
    }
    stats.rays++; if (timing) stats.rayMs += performance.now() - t0;
    if (hitTri < 0) return false;
    if (out) {
      const o = 9 * hitTri, e1x = tris[o + 3] - tris[o], e1y = tris[o + 4] - tris[o + 1], e1z = tris[o + 5] - tris[o + 2], e2x = tris[o + 6] - tris[o], e2y = tris[o + 7] - tris[o + 1], e2z = tris[o + 8] - tris[o + 2];
      let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x; const l = Math.hypot(nx, ny, nz) || 1, s = (nx * dx + ny * dy + nz * dz) > 0 ? -1 / l : 1 / l;     // facing the ray
      out.t = best; out.tri = hitTri; out.tag = tags[hitTri]; out.name = names[tags[hitTri]]; out.x = ox + dx * best; out.y = oy + dy * best; out.z = oz + dz * best; out.nx = nx * s; out.ny = ny * s; out.nz = nz * s;
    }
    return true;
  }
  const dh = {};
  /** The highest surface a walker could stand on under (x, z) between yTop and yBottom, or -Infinity. */
  function down(x, z, yTop, yBottom) { return raycast(x, yTop, z, 0, -1, 0, yTop - yBottom, dh, 2) ? dh.y : -Infinity; }

  // ---- closest point on triangle (k) to point p (Ericson, Real-Time Collision Detection 5.1.5); result in cq
  const cq = [0, 0, 0];
  function closestOnTri(k, px, py, pz) {
    const o = 9 * k, ax = tris[o], ay = tris[o + 1], az = tris[o + 2], bx = tris[o + 3], by = tris[o + 4], bz = tris[o + 5], cx = tris[o + 6], cy = tris[o + 7], cz = tris[o + 8];
    const abx = bx - ax, aby = by - ay, abz = bz - az, acx = cx - ax, acy = cy - ay, acz = cz - az, apx = px - ax, apy = py - ay, apz = pz - az;
    const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0 && d2 <= 0) { cq[0] = ax; cq[1] = ay; cq[2] = az; return; }
    const bpx = px - bx, bpy = py - by, bpz = pz - bz, d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) { cq[0] = bx; cq[1] = by; cq[2] = bz; return; }
    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const t = d1 / (d1 - d3); cq[0] = ax + abx * t; cq[1] = ay + aby * t; cq[2] = az + abz * t; return; }
    const cpx = px - cx, cpy = py - cy, cpz = pz - cz, d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0 && d5 <= d6) { cq[0] = cx; cq[1] = cy; cq[2] = cz; return; }
    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const t = d2 / (d2 - d6); cq[0] = ax + acx * t; cq[1] = ay + acy * t; cq[2] = az + acz * t; return; }
    const va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); cq[0] = bx + (cx - bx) * t; cq[1] = by + (cy - by) * t; cq[2] = bz + (cz - bz) * t; return; }
    const den = 1 / (va + vb + vc), s = vb * den, t = vc * den;
    cq[0] = ax + abx * s + acx * t; cq[1] = ay + aby * s + acy * t; cq[2] = az + abz * s + acz * t;
  }
  /** An upright capsule: the segment (x, y0..y1, z) with radius r. Fills out { x, z, n, name }: the horizontal move that
   *  frees it from the surface it is deepest into, how many triangles it touches, and what the deepest one belongs to.
   *  Surfaces met mostly from above or below (what you stand on, a branch overhead) are left to `down`. Of the things
   *  that can be stood on, nothing below yStep counts (a walker steps up onto those); of the rest, nothing below yLow. */
  function capsule(x, y0, y1, z, r, out, yStep = -Infinity, yLow = -Infinity) {
    out.x = 0; out.z = 0; out.n = 0; out.name = '';
    if (!ready) return 0;
    let deep = 0, sp = 0; stack[sp++] = 0;
    while (sp) {
      const node = stack[--sp], b = 6 * node;
      if (bounds[b] > x + r || bounds[b + 3] < x - r || bounds[b + 2] > z + r || bounds[b + 5] < z - r || bounds[b + 1] > y1 + r || bounds[b + 4] < y0 - r) continue;
      const l = links[2 * node];
      if (l >= 0) { stack[sp++] = l; stack[sp++] = links[2 * node + 1]; continue; }
      for (let k = -(l + 1), end = k + links[2 * node + 1]; k < end; k++) {
        if (soft[tags[k]]) continue;
        let s = Math.min(y1, Math.max(y0, (tris[9 * k + 1] + tris[9 * k + 4] + tris[9 * k + 7]) / 3));
        closestOnTri(k, x, s, z); s = Math.min(y1, Math.max(y0, cq[1])); closestOnTri(k, x, s, z); s = Math.min(y1, Math.max(y0, cq[1])); closestOnTri(k, x, s, z);   // segment and triangle are both convex: taking turns converges on the closest pair
        if (cq[1] < (stand[tags[k]] ? yStep : yLow)) continue;
        const hx = x - cq[0], hy = s - cq[1], hz = z - cq[2], d = Math.hypot(hx, hy, hz); if (d >= r) continue;
        const hl = Math.hypot(hx, hz); out.n++;
        let px, pz, depth = r - d;
        if (d < 1e-6) {                                                // the axis passes through the triangle: out along its face
          const o = 9 * k, e1x = tris[o + 3] - tris[o], e1y = tris[o + 4] - tris[o + 1], e1z = tris[o + 5] - tris[o + 2], e2x = tris[o + 6] - tris[o], e2y = tris[o + 7] - tris[o + 1], e2z = tris[o + 8] - tris[o + 2];
          const nx = e1y * e2z - e1z * e2y, nz = e1x * e2y - e1y * e2x, nl = Math.hypot(nx, nz); if (nl < 1e-9) continue; px = nx / nl; pz = nz / nl; depth = r;
        } else { if (hl < 0.35 * d) continue; px = hx / hl; pz = hz / hl; }
        if (depth > deep) { deep = depth; out.x = px * depth; out.z = pz * depth; out.name = names[tags[k]]; }
      }
    }
    return out.n;
  }
  return { addTriangles, addObject, build, raycast, down, capsule, stats, names, get ready() { return ready; }, set timing(v) { timing = v; } };
}
