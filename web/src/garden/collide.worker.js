// Japanese garden — builds the bounding-volume tree over the garden's solid triangles, off the main thread.
//   in:  { tris: Float32Array, 9 numbers per triangle }
//   out: { tris (reordered, so every leaf is a run of neighbours), order: Uint32Array (new index -> old index),
//          bounds: Float32Array (min x y z, max x y z per node), links: Int32Array (2 per node), nodes, depth, ms }
// A node is a leaf when links[2 * i] < 0: it holds `links[2 * i + 1]` triangles starting at -(links[2 * i] + 1).
// Otherwise links holds its two children. Splits are at the middle of the longest side of the triangles' centres
// (the median when that leaves one side empty): quick to build and good enough for rays a few metres long.
self.onmessage = e => {
  const t0 = performance.now(), src = e.data.tris, n = src.length / 9, LEAF = 4;
  const cen = new Float32Array(n * 3), box = new Float32Array(n * 6), order = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const o = 9 * i; order[i] = i;
    for (let a = 0; a < 3; a++) {
      const p = src[o + a], q = src[o + 3 + a], r = src[o + 6 + a];
      box[6 * i + a] = Math.min(p, q, r); box[6 * i + 3 + a] = Math.max(p, q, r); cen[3 * i + a] = (p + q + r) / 3;
    }
  }
  const bounds = new Float32Array(Math.max(2 * n, 2) * 6), links = new Int32Array(Math.max(2 * n, 2) * 2);
  let nodes = 1, depth = 0;
  const stack = [0, 0, n, 1];                                          // node, first, end, level
  while (stack.length) {
    const lvl = stack.pop(), end = stack.pop(), first = stack.pop(), node = stack.pop(); if (lvl > depth) depth = lvl;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
    for (let k = first; k < end; k++) {
      const i = order[k], b = 6 * i, c = 3 * i;
      if (box[b] < x0) x0 = box[b]; if (box[b + 1] < y0) y0 = box[b + 1]; if (box[b + 2] < z0) z0 = box[b + 2];
      if (box[b + 3] > x1) x1 = box[b + 3]; if (box[b + 4] > y1) y1 = box[b + 4]; if (box[b + 5] > z1) z1 = box[b + 5];
      if (cen[c] < cx0) cx0 = cen[c]; if (cen[c] > cx1) cx1 = cen[c]; if (cen[c + 1] < cy0) cy0 = cen[c + 1]; if (cen[c + 1] > cy1) cy1 = cen[c + 1];
      if (cen[c + 2] < cz0) cz0 = cen[c + 2]; if (cen[c + 2] > cz1) cz1 = cen[c + 2];
    }
    const nb = 6 * node; bounds[nb] = x0; bounds[nb + 1] = y0; bounds[nb + 2] = z0; bounds[nb + 3] = x1; bounds[nb + 4] = y1; bounds[nb + 5] = z1;
    if (end - first <= LEAF) { links[2 * node] = -(first + 1); links[2 * node + 1] = end - first; continue; }
    const ex = cx1 - cx0, ey = cy1 - cy0, ez = cz1 - cz0, axis = ex >= ey && ex >= ez ? 0 : (ey >= ez ? 1 : 2);
    const mid = (axis === 0 ? cx0 + cx1 : axis === 1 ? cy0 + cy1 : cz0 + cz1) / 2;
    let i = first, j = end - 1;
    while (i <= j) { if (cen[3 * order[i] + axis] < mid) i++; else { const t = order[i]; order[i] = order[j]; order[j] = t; j--; } }
    if (i === first || i === end) {                                    // all centres on one side (coincident triangles): halve the run by sorted position
      const part = Array.from(order.subarray(first, end)).sort((a, b) => cen[3 * a + axis] - cen[3 * b + axis]);
      order.set(part, first); i = (first + end) >> 1;
    }
    const left = nodes++, right = nodes++;
    links[2 * node] = left; links[2 * node + 1] = right;
    stack.push(left, first, i, lvl + 1, right, i, end, lvl + 1);
  }
  const tris = new Float32Array(n * 9);
  for (let k = 0; k < n; k++) tris.set(src.subarray(9 * order[k], 9 * order[k] + 9), 9 * k);
  const outB = bounds.slice(0, nodes * 6), outL = links.slice(0, nodes * 2);
  self.postMessage({ tris, order, bounds: outB, links: outL, nodes, depth, ms: performance.now() - t0 }, [tris.buffer, order.buffer, outB.buffer, outL.buffer]);
};
