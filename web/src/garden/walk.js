// Japanese garden — how you move: you stand in the garden and look around from where you are.
// Drag to look, scroll (or pinch) to step forward and back, W A S D / arrow keys to walk (Shift to stride),
// double-click the ground to walk there. Eyes stay a set height above whatever you stand on; water, the fence and the
// veranda's edge are respected (the bridge and the deck count as ground). With a collider (collide.js) the walker is an
// upright capsule against the garden's real triangles: it steps up onto anything knee-high or lower (stepping stones,
// flat stones, low boulders) and slides round everything taller (stones, trunks, bamboo, shrubs, lantern, basin, posts).
import * as THREE from 'three/webgpu';

export function makeWalker(camera, dom, { heightAt, shoreAt, layout, waterY, stones = [], collider = null, onInput = () => {} }) {
  const STEP = 0.34, BODY = 0.2, push = { x: 0, z: 0, n: 0, name: '' };      // the highest step you take up; the walker's radius
  const G = layout.garden, V = layout.veranda, B = layout.bridge;
  const pos = camera.position.clone(); let yaw = 0, pitch = 0, yawT = 0, pitchT = 0, eye = 1.55, eyeT = 1.55, free = false;
  const keys = new Set(); let glide = null, walkTo = null, drift = false, idleSince = performance.now(), driftPhase = 0;
  const v3 = new THREE.Vector3(), dir = new THREE.Vector3();
  const deckY = heightAt(0, V.z) - 0.02 + V.height;
  const onDeck = (x, z) => z > V.z - 0.05 && x > V.xmin && x < V.xmax;
  const onBridge = (x, z) => {                                         // within half a slab's width of the line the bridge follows
    const ax = B.a[0], az = B.a[1], bx = B.b[0], bz = B.b[1], ex = bx - ax, ez = bz - az, L2 = ex * ex + ez * ez;
    const t = Math.min(1.06, Math.max(-0.06, ((x - ax) * ex + (z - az) * ez) / L2));
    return Math.hypot(x - ax - ex * t, z - az - ez * t) < 0.5;
  };
  const baseAt = (x, z) => onDeck(x, z) ? deckY : onBridge(x, z) ? Math.max(B.top, heightAt(x, z)) : Math.max(heightAt(x, z), waterY);
  // what you would stand on: the ground, or the top of something solid no more than a step above it (a ray down from knee
  // height: inside a taller stone it finds nothing above the ground, and the body below keeps you out of that stone)
  const groundAt = (x, z) => { const g = baseAt(x, z); if (!collider?.ready || onDeck(x, z) || onBridge(x, z)) return g; const s = collider.down(x, z, g + STEP, g - 0.05); return s > g ? s : g; };
  const body = (x, z) => { const g = groundAt(x, z); collider.capsule(x, g + 0.12, g + 1.62, z, BODY, push, g + STEP, g + 0.06); return Math.hypot(push.x, push.z); };      // how far the body is into something solid there
  const canStand = (x, z) => {
    if (x < G.xmin + 0.55 || x > G.xmax - 0.55 || z < G.zmin + 0.55 || z > V.z + V.depth - 0.4) return false;
    if (z > V.z && !(x > V.xmin + 0.3 && x < V.xmax - 0.3)) return false;
    return onDeck(x, z) || onBridge(x, z) || shoreAt(x, z) > -0.08;
  };
  // You walk round the standing stones and do not step off the rock face at the waterfall. (If you somehow stand where
  // you could not have walked, you may always walk out.)
  const solid = stones.filter(r => r.size && r.kind !== 'flat' && r.top - heightAt(r.x, r.z) > 0.3).map(r => ({ x: r.x, z: r.z, r: Math.max(0.16, r.size * (r.kind === 'tall' ? 0.3 : 0.4)) }));
  const inStone = (x, z) => collider?.ready ? body(x, z) > 0.012 : solid.some(r => (x - r.x) ** 2 + (z - r.z) ** 2 < r.r * r.r);      // before the collider is ready: the tall stones as discs
  const tooSteep = (x, z) => !onDeck(x, z) && !onBridge(x, z) && Math.hypot(heightAt(x + 0.18, z) - heightAt(x - 0.18, z), heightAt(x, z + 0.18) - heightAt(x, z - 0.18)) > 0.62;
  const canEnter = (x, z) => canStand(x, z) && (!inStone(x, z) || inStone(pos.x, pos.z)) && (!tooSteep(x, z) || tooSteep(pos.x, pos.z));
  const tryMove = (dx, dz) => {                                        // slide along whatever blocks the way
    if (collider?.ready && !free) {                                    // the body is pushed out of what it touches, which turns a walk into a wall into a walk along it
      let nx = pos.x + dx, nz = pos.z + dz;
      for (let i = 0; i < 3 && body(nx, nz) > 0; i++) { nx += push.x * 1.02; nz += push.z * 1.02; }
      if (Math.hypot(nx - pos.x, nz - pos.z) > 1e-5 && canEnter(nx, nz)) { pos.x = nx; pos.z = nz; return true; }
    }
    if (canEnter(pos.x + dx, pos.z + dz)) { pos.x += dx; pos.z += dz; return true; }
    if (canEnter(pos.x + dx, pos.z)) { pos.x += dx; return true; }
    if (canEnter(pos.x, pos.z + dz)) { pos.z += dz; return true; }
    return false;
  };
  const aim = (from, to) => { v3.subVectors(to, from); return [Math.atan2(-v3.x, -v3.z), Math.atan2(v3.y, Math.hypot(v3.x, v3.z))]; };
  function set(p, target) { pos.copy(p); [yaw, pitch] = aim(p, target); yawT = yaw; pitchT = pitch; free = !canStand(pos.x, pos.z) || p.y - groundAt(p.x, p.z) > 3; eye = eyeT = p.y - groundAt(p.x, p.z); }
  /** Glide to a viewpoint: position and where to look, over `seconds`. */
  function goTo(p, target, seconds = 2.4) {
    const [y1, p1] = aim(p, target); let dy = y1 - yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy));
    glide = { t: 0, dur: seconds, p0: pos.clone(), p1: p.clone(), y0: yaw, y1: yaw + dy, a0: pitch, a1: p1 }; walkTo = null; touch();
  }
  const touch = () => { idleSince = performance.now(); onInput(); };

  // ---- input
  let dragging = false, lx = 0, ly = 0; const pointers = new Map(); let pinch = 0;
  dom.addEventListener('pointerdown', e => { pointers.set(e.pointerId, e); dragging = true; lx = e.clientX; ly = e.clientY; dom.setPointerCapture?.(e.pointerId); touch(); });
  dom.addEventListener('pointerup', e => { pointers.delete(e.pointerId); dragging = pointers.size > 0; pinch = 0; });
  dom.addEventListener('pointercancel', e => { pointers.delete(e.pointerId); dragging = false; pinch = 0; });
  dom.addEventListener('pointermove', e => {
    if (!dragging || !pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, e);
    if (pointers.size >= 2) {                                         // pinch: step forward / back
      const [a, b] = [...pointers.values()], d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
      if (pinch) stepAlong((d - pinch) * 0.012); pinch = d; return;
    }
    const k = 0.0042 * (camera.fov / 46);
    yawT += (e.clientX - lx) * k; pitchT = Math.max(-1.25, Math.min(1.2, pitchT + (e.clientY - ly) * k)); lx = e.clientX; ly = e.clientY; touch();
  });
  const stepAlong = d => { tryMove(-Math.sin(yaw) * d, -Math.cos(yaw) * d); glide = null; walkTo = null; if (!free) eyeT = Math.max(eyeT, 1.2); touch(); };
  dom.addEventListener('wheel', e => { e.preventDefault(); stepAlong(-e.deltaY * 0.0022); }, { passive: false });
  const MOVE = { KeyW: 1, ArrowUp: 1, KeyS: 1, ArrowDown: 1, KeyA: 1, KeyD: 1, ArrowLeft: 1, ArrowRight: 1, KeyQ: 1, KeyE: 1, ShiftLeft: 1, ShiftRight: 1 };
  addEventListener('keydown', e => { if (e.target?.tagName === 'INPUT' && e.target.type !== 'range') return; if (MOVE[e.code]) { keys.add(e.code); if (e.code.startsWith('Arrow')) e.preventDefault(); touch(); } });
  addEventListener('keyup', e => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());

  /** Walk to a spot on the ground (double-click). */
  function walkToward(x, z) { if (!canStand(x, z)) return false; walkTo = { x, z }; glide = null; free = false; eyeT = 1.55; touch(); return true; }

  let speed = 0; const prev = pos.clone();
  function update(dt) {
    prev.copy(pos);
    if (glide) {
      glide.t += dt / glide.dur; const u = Math.min(1, glide.t), k = u * u * (3 - 2 * u);
      pos.lerpVectors(glide.p0, glide.p1, k); yaw = yawT = glide.y0 + (glide.y1 - glide.y0) * k; pitch = pitchT = glide.a0 + (glide.a1 - glide.a0) * k;
      if (u >= 1) { free = !canStand(pos.x, pos.z) || pos.y - groundAt(pos.x, pos.z) > 3; eye = eyeT = pos.y - groundAt(pos.x, pos.z); glide = null; }
    } else {
      // keys
      const f = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
      const s = (keys.has('KeyD') || keys.has('KeyE') ? 1 : 0) - (keys.has('KeyA') || keys.has('KeyQ') ? 1 : 0);
      const turn = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0);
      if (turn) yawT -= turn * dt * 1.3;
      if (f || s) {
        if (free) { free = false; pos.y = Math.min(pos.y, groundAt(pos.x, pos.z) + 6); }
        const sp = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 2.8 : 1.35) * dt / Math.hypot(f, s);
        tryMove((-Math.sin(yaw) * f + Math.cos(yaw) * s) * sp, (-Math.cos(yaw) * f - Math.sin(yaw) * s) * sp); walkTo = null; eyeT = 1.55; touch();
      }
      if (walkTo) {
        const dx = walkTo.x - pos.x, dz = walkTo.z - pos.z, d = Math.hypot(dx, dz), sp = Math.min(d, 2.2 * dt * Math.min(1, 0.35 + d));
        if (d < 0.05 || !tryMove(dx / d * sp, dz / d * sp)) walkTo = null;
      }
      const sm = 1 - Math.exp(-dt * 12); yaw += (yawT - yaw) * sm; pitch += (pitchT - pitch) * sm;
      if (!free) { eye += (eyeT - eye) * (1 - Math.exp(-dt * 3)); const gy = groundAt(pos.x, pos.z) + eye; pos.y += (gy - pos.y) * (1 - Math.exp(-dt * 9)); }
      // left alone, the gaze wanders slowly from side to side
      if (drift && performance.now() - idleSince > 9000) { driftPhase += dt; yawT += Math.cos(driftPhase * 0.11) * 0.035 * dt; pitchT += (Math.sin(driftPhase * 0.07) * 0.03 - 0.02 - pitchT) * dt * 0.05; } else driftPhase = 0;
    }
    const moved = Math.hypot(pos.x - prev.x, pos.z - prev.z) / Math.max(dt, 1e-3); speed += ((glide ? 0 : moved) - speed) * Math.min(1, dt * 6);      // walking pace, for footsteps
    camera.position.copy(pos);
    dir.set(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch));
    camera.lookAt(v3.copy(pos).add(dir));
  }
  return { update, set, goTo, walkToward, canStand, groundAt, baseAt, get position() { return pos; }, get yaw() { return yaw; }, get pitch() { return pitch; }, get free() { return free; },
    /** Put the camera exactly here, looking exactly there, this frame (the tour drives it). */
    pose(p, target) { pos.copy(p); [yaw, pitch] = aim(p, target); yawT = yaw; pitchT = pitch; glide = null; walkTo = null; free = true; },
    /** Hand the camera back to walking from wherever it is: down to eye height if that is ground you can stand on. */
    release() { free = !canStand(pos.x, pos.z); if (!free) { eye = Math.max(0.6, pos.y - groundAt(pos.x, pos.z)); eyeT = 1.55; } idleSince = performance.now(); }, get moving() { return !!glide || !!walkTo || keys.size > 0; }, get speed() { return speed; },
    setDrift(on) { drift = on; idleSince = performance.now(); }, lookTarget(out, dist = 4) { return out.copy(pos).addScaledVector(dir, dist); } };
}
