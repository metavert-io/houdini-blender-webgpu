// Japanese garden — everything solid, handed to the collider (collide.js) as triangles.
// Names say what a ray hit: 'stone', 'tree:maple_a', 'twig:maple_a' (branches thinner than a thumb: rays hit them, bodies
// and thrown pebbles pass), 'shrub', 'lantern', 'bridge', 'basin', 'deer scarer', 'veranda', 'fence', 'post'.
const TREES = ['maple_a', 'maple_b', 'cherry', 'pine'];

export function gatherSolids(collider, { packs, placed, heightAt }) {
  if (packs.stones) collider.addTriangles(packs.stones.P, packs.stones.idx, 'stone');
  if (packs.azalea_body) collider.addTriangles(packs.azalea_body.P, packs.azalea_body.idx, 'shrub');
  for (const name of TREES) {
    const w = packs[name + '_wood']; if (!w) continue;
    const thick = [], thin = [], R = w.wind?.itemSize === 4 ? w.wind : null;          // wind = path, height, order, radius (m)
    for (let k = 0; k < w.idx.length; k += 3) (!R || Math.max(R[4 * w.idx[k] + 3], R[4 * w.idx[k + 1] + 3], R[4 * w.idx[k + 2] + 3]) >= 0.02 ? thick : thin).push(w.idx[k], w.idx[k + 1], w.idx[k + 2]);
    collider.addTriangles(w.P, thick, 'tree:' + name); collider.addTriangles(w.P, thin, 'twig:' + name);
  }
  // Bamboo: the pack does not say which triangle is culm and which is branch, so for bodies each culm is a slim prism from
  // the ground to above head height, found from the wood itself (its rings of points a hand above the ground and again at
  // 1.8 m); the real triangles are added as well, for rays.
  const b = packs.bamboo_wood;
  if (b) {
    collider.addTriangles(b.P, b.idx, 'twig:bamboo');
    const ring = (lo, hi) => {                                           // clusters of points whose height above the ground is in [lo, hi]
      const cells = new Map();
      for (let i = 0; i < b.P.length; i += 3) {
        const x = b.P[i], y = b.P[i + 1], z = b.P[i + 2], h = y - heightAt(x, z); if (h < lo || h > hi) continue;
        const key = Math.round(x / 0.06) + ',' + Math.round(z / 0.06); let c = cells.get(key); if (!c) cells.set(key, c = { x: 0, y: 0, z: 0, n: 0, pts: [] });
        c.x += x; c.y += y; c.z += z; c.n++; c.pts.push(x, z);
      }
      const out = [];
      for (const c of cells.values()) { if (c.n < 4) continue; const cx = c.x / c.n, cz = c.z / c.n; let r = 0; for (let i = 0; i < c.pts.length; i += 2) r = Math.max(r, Math.hypot(c.pts[i] - cx, c.pts[i + 1] - cz));
        const near = out.find(o => Math.hypot(o.x - cx, o.z - cz) < 0.05); if (near) { near.r = Math.max(near.r, r); continue; } out.push({ x: cx, y: c.y / c.n, z: cz, r: Math.min(0.06, Math.max(0.012, r)) }); }
      return out;
    };
    const feet = ring(0.12, 0.4), heads = ring(1.6, 2.0), P = [], SIDES = 6;
    for (const f of feet) {
      let top = null, bd = 0.3; for (const h of heads) { const d = Math.hypot(h.x - f.x, h.z - f.z); if (d < bd) { bd = d; top = h; } }
      const g = heightAt(f.x, f.z), tx = top ? top.x : f.x, tz = top ? top.z : f.z, ty = top ? top.y : g + 1.8, k = (ty - g) / Math.max(ty - f.y, 0.2);      // carry the lean down to the ground
      const bx = tx + (f.x - tx) * k, bz = tz + (f.z - tz) * k;
      for (let s = 0; s < SIDES; s++) {
        const a0 = s / SIDES * 6.2832, a1 = (s + 1) / SIDES * 6.2832, c0 = Math.cos(a0) * f.r, s0 = Math.sin(a0) * f.r, c1 = Math.cos(a1) * f.r, s1 = Math.sin(a1) * f.r;
        P.push(bx + c0, g - 0.05, bz + s0, bx + c1, g - 0.05, bz + s1, tx + c1, ty, tz + s1, bx + c0, g - 0.05, bz + s0, tx + c1, ty, tz + s1, tx + c0, ty, tz + s0);
      }
    }
    if (P.length) collider.addTriangles(P, null, 'tree:bamboo');
  }
  const PROPS = { lantern: 'lantern', bridge: 'bridge', basin: 'basin', scarer: 'deer scarer', veranda: 'veranda', fence: 'fence' };
  for (const [key, name] of Object.entries(PROPS)) collider.addObject(placed[key], name);
  for (const p of placed.posts ?? []) collider.addObject(p, 'post');
}
