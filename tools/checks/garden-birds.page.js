// Runs in the page. An independent check of the birds: the surfaces are read from the scene's own geometry buffers (the ground mesh, the stones, the trees' wood, the
// placed props, the fence), not from birds.js; the legs are birds.debug.legs (birds.js's CPU copy of the vertex shader's solve). Controller: window.__bt
(async () => {
  const d = window.__demo, B = d.birds, scene = d.scene, dbg = B.debug;
  const { look } = await import('/src/garden/env.js');
  const tris = [], winds = [];                                          // world triangles (9 floats); for wood, how the wind takes each corner (path, height) x 3
  const push = (o, m4, near) => { const P = o.geometry.attributes.position, Wd = o.geometry.attributes.aWind, ix = o.geometry.index, n = ix ? ix.count : P.count, e = m4.elements;
    const X = i => { const x = P.getX(i), y = P.getY(i), z = P.getZ(i); return [e[0] * x + e[4] * y + e[8] * z + e[12], e[1] * x + e[5] * y + e[9] * z + e[13], e[2] * x + e[6] * y + e[10] * z + e[14]]; };
    for (let t = 0; t + 2 < n; t += 3) { const ia = ix ? ix.getX(t) : t, ib = ix ? ix.getX(t + 1) : t + 1, ic = ix ? ix.getX(t + 2) : t + 2, a = X(ia), b = X(ib), c = X(ic); if (near && !near(a)) continue;
      tris.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]); if (Wd && Wd.itemSize === 4) winds.push(Wd.getX(ia), Wd.getY(ia), Wd.getX(ib), Wd.getY(ib), Wd.getX(ic), Wd.getY(ic)); else winds.push(0, 0, 0, 0, 0, 0); } };
  const src = { ground: 0, stones: 0, wood: 0, props: 0, fence: 0 }; let n0;
  scene.updateMatrixWorld(true);
  for (const o of scene.children) {
    if (!o.isMesh || o.isInstancedMesh || !o.geometry?.index) continue; const gg = o.geometry, at = gg.attributes; n0 = tris.length;
    if (gg.boundingBox && at.position.count > 20000 && gg.boundingBox.max.x - gg.boundingBox.min.x > 20 && !at.aWind && !at.aAux && !at.uv) { push(o, o.matrixWorld); src.ground += (tris.length - n0) / 9; }
    else if (at.aAux && at.position.count > 30000) { push(o, o.matrixWorld); src.stones += (tris.length - n0) / 9; }
    else if (at.aWind && at.aWind.itemSize === 4 && !at.aHull && !at.aBase) { gg.computeBoundingBox(); const bb = gg.boundingBox;      // the trees' wood (not their leaf cards, nor the ferns)
      if (B.perches.some(p => p.kind === 'branch' && p.p.x > bb.min.x - 0.1 && p.p.x < bb.max.x + 0.1 && p.p.z > bb.min.z - 0.1 && p.p.z < bb.max.z + 0.1 && p.p.y < bb.max.y + 0.1 && p.p.y > bb.min.y - 0.1)) { push(o, o.matrixWorld); src.wood += (tris.length - n0) / 9; } }
  }
  for (const name of ['lantern', 'basin', 'bridge']) { const o = scene.getObjectByName(name); if (!o) continue; n0 = tris.length; o.traverse(m => { if (m.isMesh) push(m, m.matrixWorld); }); src.props += (tris.length - n0) / 9; }
  { const fp = B.perches.filter(p => p.kind === 'fence'); n0 = tris.length; const m4 = d.camera.matrixWorld.clone();
    for (const g of scene.children) { if (!g.isGroup || !g.children.length || !g.children.every(m => m.isInstancedMesh && m.count > 30 && m.count < 60)) continue;
      for (const m of g.children) for (let k = 0; k < m.count; k++) { m.getMatrixAt(k, m4); m4.premultiply(m.matrixWorld); if (!fp.some(p => Math.hypot(p.p.x - m4.elements[12], p.p.z - m4.elements[14]) < 2.6)) continue; push(m, m4, a => fp.some(p => Math.hypot(p.p.x - a[0], p.p.z - a[2]) < 0.3)); } }
    src.fence += (tris.length - n0) / 9; }
  const T = new Float32Array(tris), TW = new Float32Array(winds), NT = T.length / 9, C = 0.1, X0 = -16, Z0 = -16, W = 330, H = 330, start = new Uint32Array(W * H + 1);
  const each = (t, fn) => { const o = 9 * t, xa = Math.min(T[o], T[o + 3], T[o + 6]), xb = Math.max(T[o], T[o + 3], T[o + 6]), za = Math.min(T[o + 2], T[o + 5], T[o + 8]), zb = Math.max(T[o + 2], T[o + 5], T[o + 8]);
    const i0 = Math.max(0, Math.floor((xa - X0) / C)), i1 = Math.min(W - 1, Math.floor((xb - X0) / C)), j0 = Math.max(0, Math.floor((za - Z0) / C)), j1 = Math.min(H - 1, Math.floor((zb - Z0) / C));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) fn(j * W + i); };
  for (let t = 0; t < NT; t++) each(t, k => { start[k + 1]++; });
  for (let k = 0; k < W * H; k++) start[k + 1] += start[k];
  const list = new Uint32Array(start[W * H]), fill = start.slice(0, W * H);
  for (let t = 0; t < NT; t++) each(t, k => { list[fill[k]++] = t; });
  /** the drawn surface nearest in height to (x, y, z): hit.y, the triangle hit.t and its corner weights hit.w; false if nothing is drawn at (x, z) */
  const hit = { y: 0, t: -1, w: [0, 0, 0] };
  const nearest = (x, y, z) => { const i = Math.floor((x - X0) / C), j = Math.floor((z - Z0) / C); if (i < 0 || j < 0 || i >= W || j >= H) return false; let bd = 1e9; hit.t = -1;
    for (let q = start[j * W + i]; q < start[j * W + i + 1]; q++) { const o = 9 * list[q], ax = T[o], az = T[o + 2], bx = T[o + 3], bz = T[o + 5], cx = T[o + 6], cz = T[o + 8], den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz); if (Math.abs(den) < 1e-14) continue;
      const w1 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den, w2 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den, w3 = 1 - w1 - w2; if (w1 < -1e-3 || w2 < -1e-3 || w3 < -1e-3) continue;
      const yy = w1 * T[o + 1] + w2 * T[o + 4] + w3 * T[o + 7], dd = Math.abs(yy - y); if (dd < bd) { bd = dd; hit.y = yy; hit.t = list[q]; hit.w[0] = w1; hit.w[1] = w2; hit.w[2] = w3; } }
    return hit.t >= 0; };

  /** distance from (x, y, z) to the nearest drawn triangle (those sorted into the point's grid cell) */
  const distTo = (x, y, z) => { const i = Math.floor((x - X0) / C), j = Math.floor((z - Z0) / C); if (i < 0 || j < 0 || i >= W || j >= H) return 9; let best = 81;
    for (let q = start[j * W + i]; q < start[j * W + i + 1]; q++) { const o = 9 * list[q], ax = T[o], ay = T[o + 1], az = T[o + 2], abx = T[o + 3] - ax, aby = T[o + 4] - ay, abz = T[o + 5] - az, acx = T[o + 6] - ax, acy = T[o + 7] - ay, acz = T[o + 8] - az, apx = x - ax, apy = y - ay, apz = z - az;
      const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz; let u = 0, v = 0;                     // (Ericson: closest point on a triangle)
      if (d1 <= 0 && d2 <= 0) { u = 0; v = 0; } else { const bpx = apx - abx, bpy = apy - aby, bpz = apz - abz, d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
        if (d3 >= 0 && d4 <= d3) { u = 1; v = 0; } else { const vc = d1 * d4 - d3 * d2;
          if (vc <= 0 && d1 >= 0 && d3 <= 0) { u = d1 / (d1 - d3); v = 0; } else { const cpx = apx - acx, cpy = apy - acy, cpz = apz - acz, d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
            if (d6 >= 0 && d5 <= d6) { u = 0; v = 1; } else { const vb = d5 * d2 - d1 * d6;
              if (vb <= 0 && d2 >= 0 && d6 <= 0) { u = 0; v = d2 / (d2 - d6); } else { const va = d3 * d6 - d5 * d4;
                if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); u = 1 - w; v = w; } else { const den = 1 / (va + vb + vc); u = vb * den; v = vc * den; } } } } } }
      const dx = apx - abx * u - acx * v, dy = apy - aby * u - acy * v, dz = apz - abz * u - acz * v, dd = dx * dx + dy * dy + dz * dz; if (dd < best) best = dd; }
    return Math.sqrt(best); };

  // ---- the wind's sway (foliage.js), ported. The gust factor (a noise) is taken at its largest, the same at points a hand apart, so differences between two points are upper bounds.
  const swayAt = (px, py, pz, path, h, treeH, gust) => { const t = look.t.value, wd = look.windDir.value, dx = wd.x, dz = wd.y, hh = Math.min(1, Math.max(0, h / treeH));
    const tr = hh * hh * gust * 0.06 * (Math.sin(t * 0.9 + px * 0.2) * 0.5 + 1), fl = Math.min(1, Math.max(0, (path - 0.6) / 4.4)), flex = fl * fl * (3 - 2 * fl), f2 = flex * flex, ph = px * 0.9 + pz * 1.1 + py * 0.6;
    const a = Math.sin(t * 1.7 + ph) + Math.sin(t * 2.9 + ph * 1.7) * 0.5, b = Math.sin(t * 1.3 + ph * 1.3 + 1.7) + Math.sin(t * 3.3 + ph * 0.7) * 0.4, k = f2 * gust;
    return [dx * tr + (dx * a * 0.035 - dz * b * 0.016) * k, b * 0.028 * k, dz * tr + (dz * a * 0.035 + dx * b * 0.016) * k]; };

  // ---- recorder
  const R = { frames: 0, updates: 0, t0: performance.now(), nan: 0, src, tris: NT, feet: {}, toes: {}, air: {}, bone: 0, overOn: 0, overOnSway: -1, swayRigid: 0, swayFoot: 0, swayN: 0, swayAmp: 0, dtMax: 0, updMs: 0, worst: [], log: [],
    head: { maxStep: 0, maxStepAt: null, maxRate: 0, engage: 0, release: 0, maxStepNearToggle: 0, maxRateNearToggle: 0, watchUpdates: 0, hist: [0, 0, 0, 0, 0, 0] },
    events: { takeoff: 0, land: 0, hop: 0 } };
  const prev = B.list.map(b => ({ yaw: b.hYaw, nod: b.hNod, tilt: b.hTilt, watch: b.watch, state: b.state, toggleAt: -9 }));
  let clockT = 0;
  const orig = B.update;
  B.update = (dt, t, wind, cam) => { const t0 = performance.now(); orig(dt, t, wind, cam); R.updMs += performance.now() - t0; R.updates++; if (!(dt > 0)) return; clockT += dt; R.dtMax = Math.max(R.dtMax, dt);
    for (const b of B.list) { const pv = prev[b.i];                    // the head, every update: how far it turned since the last one
      const sy = Math.abs(b.hYaw - pv.yaw), sn = Math.abs(b.hNod - pv.nod), st = Math.abs(b.hTilt - pv.tilt), step = Math.max(sy, sn, st);
      if (b.watch !== pv.watch) { if (b.watch) R.head.engage++; else R.head.release++; pv.toggleAt = clockT; pv.watch = b.watch; }
      if (b.state !== 'away') { if (b.watch) R.head.watchUpdates++;
        if (step > R.head.maxStep) { R.head.maxStep = step; R.head.maxStepAt = { bird: b.i, state: b.state, watch: b.watch, dt: +dt.toFixed(4), yaw: +sy.toFixed(4), nod: +sn.toFixed(4), tilt: +st.toFixed(4) }; }
        R.head.maxRate = Math.max(R.head.maxRate, step / dt); R.head.hist[Math.min(5, Math.floor(step / 0.03))]++;
        if (clockT - pv.toggleAt < 0.45) { R.head.maxStepNearToggle = Math.max(R.head.maxStepNearToggle, step); R.head.maxRateNearToggle = Math.max(R.head.maxRateNearToggle, step / dt); } }
      pv.yaw = b.hYaw; pv.nod = b.hNod; pv.tilt = b.hTilt; }
    measure(); };
  const bucket = (o, k) => (o[k] ||= { n: 0, max: 0, sum: 0, over2: 0, maxAbsRaw: 0 });
  function measure() {
    R.frames++;
    const ib = B.mesh.geometry.attributes.aXf.data.array; for (let i = 0; i < ib.length; i++) if (!Number.isFinite(ib[i])) R.nan++;
    for (const v of dbg.feetU.array) if (!Number.isFinite(v.x + v.y + v.z + v.w)) R.nan++;
    for (const b of B.list) { const pv = prev[b.i];
      if (b.state !== pv.state) { if (!['takeoff', 'fly', 'land'].includes(pv.state) && b.state === 'takeoff') R.events.takeoff++; if (pv.state === 'land' && (b.state === 'perch' || b.state === 'look')) R.events.land++; if (b.state === 'hop') R.events.hop++; pv.state = b.state; }
      if (b.state === 'away') continue;
      const legs = dbg.legs(b.i), kind = b.perch ? b.perch.kind : 'ground', hopTurn = b.turning || (b.state === 'takeoff' && b.fPhase === 0);
      const standing = ['perch', 'preen', 'drink', 'look', 'peck', 'hop'].includes(b.state) || (b.state === 'land' && b.fPhase === 3) || (b.state === 'takeoff' && b.fPhase < 2);
      for (let k = 0; k < 2; k++) { const f = legs[k];
        if (![...f.sole, ...f.ankle, ...f.knee, ...f.joint].every(Number.isFinite)) { R.nan++; continue; }
        const l1 = Math.hypot(f.knee[0] - f.ankle[0], f.knee[1] - f.ankle[1], f.knee[2] - f.ankle[2]) / b.size, l2 = Math.hypot(f.joint[0] - f.ankle[0], f.joint[1] - f.ankle[1], f.joint[2] - f.ankle[2]) / b.size;
        R.bone = Math.max(R.bone, Math.abs(l1 - dbg.L1), Math.abs(l2 - dbg.L2));
        if (Math.hypot(f.knee[0] - f.joint[0], f.knee[1] - f.joint[1], f.knee[2] - f.joint[2]) / b.size > dbg.L1 + dbg.L2 + 1e-7) R.log.push('knee to foot longer than the two bones, bird ' + b.i);
        if (!standing) { bucket(R.air, b.state).n++; continue; }
        const key = kind + (f.on ? '' : hopTurn ? ' | feet up in a hop-turn' : b.state === 'hop' ? ' | feet up in a hop' : ' | a foot stepping or touching down'), s = bucket(R.feet, key);
        if (!nearest(f.sole[0], f.sole[1], f.sole[2])) { s.n++; s.none = (s.none || 0) + 1; continue; }
        const raw = f.sole[1] - hit.y, gap = raw - (kind === 'ground' || kind === 'shore' ? dbg.mossAt(f.sole[0], f.sole[2]) : 0);
        s.n++; s.sum += Math.abs(gap); s.max = Math.max(s.max, Math.abs(gap)); s.maxAbsRaw = Math.max(s.maxAbsRaw, Math.abs(raw)); if (Math.abs(gap) > 0.002) s.over2++;
        if (!f.on) continue;
        R.overOn = Math.max(R.overOn, f.over);
        if (Math.abs(gap) > 0.002 && R.worst.length < 40) R.worst.push({ bird: b.i, state: b.state, kind, gap: +(gap * 1000).toFixed(2), raw: +(raw * 1000).toFixed(2), sole: f.sole.map(v => +v.toFixed(4)), turning: b.turning, sink: +b.sink.toFixed(4) });
        if (kind === 'branch' && b.sway > 0.99 && hit.t >= 0) {             // in the wind: the wood under this foot against the bird's own sway, and against the sway the foot is given
          const o = 9 * hit.t, q = 6 * hit.t, g = look.wind.value * 1.15, tw = [0, 0, 0];
          for (let c = 0; c < 3; c++) { const v = swayAt(T[o + 3 * c], T[o + 3 * c + 1], T[o + 3 * c + 2], TW[q + 2 * c], TW[q + 2 * c + 1], b.sw2, g); tw[0] += hit.w[c] * v[0]; tw[1] += hit.w[c] * v[1]; tw[2] += hit.w[c] * v[2]; }
          const rb = swayAt(b.p.x, b.p.y, b.p.z, b.sw0, b.sw1, b.sw2, g), ft = [0, 0, 0], w = f.onWood, wd = f.wood;      // what birds.js hands the shader for this foot: three corners and their weights
          if (wd) for (let c = 0; c < 3; c++) { const v = swayAt(wd[6 * c], wd[6 * c + 1], wd[6 * c + 2], wd[6 * c + 3], wd[6 * c + 4], b.sw2, g); ft[0] += wd[6 * c + 5] * v[0]; ft[1] += wd[6 * c + 5] * v[1]; ft[2] += wd[6 * c + 5] * v[2]; }
          if (!wd || w < 1) R.log.push('a planted branch foot without its wood, bird ' + b.i);
          const rigid = Math.hypot(tw[0] - rb[0], tw[1] - rb[1], tw[2] - rb[2]), dx = rb[0] + (ft[0] - rb[0]) * w - tw[0], dy = rb[1] + (ft[1] - rb[1]) * w - tw[1], dz = rb[2] + (ft[2] - rb[2]) * w - tw[2];
          R.swayRigid = Math.max(R.swayRigid, rigid); R.swayFoot = Math.max(R.swayFoot, Math.hypot(dx, dy, dz)); R.swayAmp = Math.max(R.swayAmp, Math.hypot(tw[0], tw[1], tw[2])); R.swayN++;
          // the leg with the foot's place moved by that much: still within the two bones?
          const jx = f.place[0] + f.normal[0] * dbg.FOOT_H * b.size + (ft[0] - rb[0]) * w - f.knee[0], jy = f.place[1] + f.normal[1] * dbg.FOOT_H * b.size + (ft[1] - rb[1]) * w - f.knee[1], jz = f.place[2] + f.normal[2] * dbg.FOOT_H * b.size + (ft[2] - rb[2]) * w - f.knee[2];
          R.overOnSway = Math.max(R.overOnSway, Math.hypot(jx, jy, jz) / b.size - dbg.DMAX);
        }
        { // the tips of the four toes, where the shader lays them (flat along the surface's slope, or bent round a limb or a rail): how far each is from what is drawn there.
          // On flat things: the height above (+) or depth inside (-) the surface under the tip. On a limb (the toes go round it): the distance to the nearest wood, either side of the bark.
          const up = f.normal, f0 = [Math.sin(f.yaw), 0, Math.cos(f.yaw)], dp = f0[0] * up[0] + f0[1] * up[1] + f0[2] * up[2], q = [f0[0] - up[0] * dp, f0[1] - up[1] * dp, f0[2] - up[2] * dp], ql = Math.hypot(q[0], q[1], q[2]), ff = [q[0] / ql, q[1] / ql, q[2] / ql];
          const fx = [up[1] * ff[2] - up[2] * ff[1], up[2] * ff[0] - up[0] * ff[2], up[0] * ff[1] - up[1] * ff[0]], rho = 1 / Math.max(f.k, 1 / 50) / b.size, tk = bucket(R.toes, kind), limb = kind === 'branch';
          if (!limb || R.frames % 4 === 0) for (const [ang, ln] of [[0, 0.0105], [0.45, 0.009], [-0.45, 0.009], [Math.PI, 0.0078]]) { const x = Math.sin(ang) * ln, y = 0.0001, z = Math.cos(ang) * ln, th = z / rho, a = y * Math.cos(th) - 2 * rho * Math.sin(th / 2) ** 2, c = (rho + y) * Math.sin(th);
            const px = f.sole[0] + b.size * (fx[0] * x + up[0] * a + ff[0] * c), py = f.sole[1] + b.size * (fx[1] * x + up[1] * a + ff[1] * c), pz = f.sole[2] + b.size * (fx[2] * x + up[2] * a + ff[2] * c); let tg;
            if (limb) { tg = distTo(px, py, pz); if (tg > 1) { tk.none = (tk.none || 0) + 1; continue; } }
            else { if (!nearest(px, py, pz)) { tk.none = (tk.none || 0) + 1; continue; } tg = py - hit.y - (kind === 'ground' || kind === 'shore' ? dbg.mossAt(px, pz) : 0); }
            tk.n++; tk.sum += Math.abs(tg); tk.max = Math.max(tk.max, tg); tk.min = Math.min(tk.min ?? 0, tg); if (Math.abs(tg) > 0.002) tk.over2++; if (Math.abs(tg) > 0.003) tk.over3 = (tk.over3 || 0) + 1; } }
      } }
  }
  window.__bt = { R, stop() { B.update = orig; const out = JSON.parse(JSON.stringify(R)); out.seconds = (performance.now() - R.t0) / 1000; out.fps = R.frames / out.seconds; out.updMsPerFrame = R.updMs / Math.max(1, R.updates);
      for (const o of [out.feet, out.toes]) for (const k in o) { o[k].mean = o[k].n ? o[k].sum / o[k].n : 0; delete o[k].sum; } return out; },
    cam(x, y, z, tx, ty, tz) { const a = d.camera.position.clone().set(x, y, z), t = a.clone().set(tx, ty, tz); d.walker.set(a, t); },
    birds() { return B.list.map(b => ({ i: b.i, state: b.state, ph: b.fPhase, kind: b.perch ? b.perch.kind : (b.patch ? 'ground' : null), p: [b.p.x, b.p.y, b.p.z], watch: b.watch, size: b.size, hYaw: b.hYaw, heading: b.heading })); } };
  return { tris: NT, src, groundMesh: dbg.hasGroundMesh, masks: dbg.hasMasks, perches: B.perches.reduce((o, p) => (o[p.kind] = (o[p.kind] || 0) + 1, o), {}) };
})()
