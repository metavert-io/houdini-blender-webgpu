// Shared shell for every demo page: WebGPU renderer, camera, orbit controls, bloom, HUD, a seekable clock.
import * as THREE from 'three/webgpu';
import { pass } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const q = new URLSearchParams(location.search);
export const params = { shot: q.has('shot'), t: q.has('t') ? parseFloat(q.get('t')) : null, get: k => q.get(k) };

export async function loadBin(url, Type = Float32Array) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status);
  return new Type(await r.arrayBuffer());
}
export const loadJSON = async url => (await fetch(url)).json();

// createApp({ title, subtitle, credit, bloom: {strength, radius, threshold} | false, background, camera: {fov, pos, target} })
export async function createApp(o = {}) {
  const renderer = new THREE.WebGPURenderer({ antialias: true });
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  document.body.style.cssText = 'margin:0;overflow:hidden;background:#000;font-family:Inter,ui-sans-serif,system-ui,-apple-system,sans-serif';
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(o.background ?? 0x05060a);
  const c = o.camera ?? {};
  const camera = new THREE.PerspectiveCamera(c.fov ?? 40, innerWidth / innerHeight, c.near ?? 0.05, c.far ?? 500);
  camera.position.set(...(c.pos ?? [0, 1.5, 6]));
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...(c.target ?? [0, 0, 0])); controls.enableDamping = true; controls.update();

  // Post: scene pass (+ bloom). Demos may replace post.outputNode; scenePass is exposed for that.
  const post = new THREE.RenderPipeline(renderer);
  const scenePass = pass(scene, camera);
  const color = scenePass.getTextureNode('output');
  const b = o.bloom === false ? null : bloom(color, o.bloom?.strength ?? 0.5, o.bloom?.radius ?? 0.6, o.bloom?.threshold ?? 0.85);
  post.outputNode = b ? color.add(b) : color;

  // HUD (hidden with ?shot)
  const hud = document.createElement('div');
  hud.style.cssText = 'position:fixed;left:28px;bottom:24px;color:#e9ecf1;pointer-events:none;text-shadow:0 1px 12px #000a;' + (params.shot ? 'display:none' : '');
  hud.innerHTML = `<div style="font-size:11px;letter-spacing:.22em;text-transform:uppercase;opacity:.6">${o.credit ?? 'Houdini → Blender → three.js WebGPU'}</div>
    <div style="font-size:28px;font-weight:600;margin-top:4px">${o.title ?? ''}</div><div style="font-size:14px;opacity:.75;margin-top:2px;max-width:520px">${o.subtitle ?? ''}</div>`;
  document.body.appendChild(hud);
  const panel = document.createElement('div');   // demos append their own controls here
  panel.style.cssText = 'position:fixed;right:24px;bottom:24px;color:#e9ecf1;font-size:12px;display:flex;flex-direction:column;gap:8px;align-items:flex-end;' + (params.shot ? 'display:none' : '');
  document.body.appendChild(panel);

  addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

  // Clock: free-running, or frozen at ?t=<seconds>; window.__demo.seek(t) sets it (for frame-accurate capture later).
  const clock = { t: params.t ?? 0, dt: 0, playing: params.t === null, speed: 1 };
  const state = (window.__demo = { ready: false, fps: 0, webgpu: !!renderer.backend.isWebGPUBackend, clock,
    seek(t) { clock.t = t; clock.playing = false; }, play() { clock.playing = true; } });
  Object.assign(state, { camera, controls, renderer });   // for scripted capture

  let last = performance.now(), frames = 0, acc = 0;
  function start(update) {
    renderer.setAnimationLoop(() => {
      const now = performance.now(), real = Math.min((now - last) / 1000, 0.1); last = now;
      clock.dt = clock.playing ? real * clock.speed : 0; clock.t += clock.dt;
      controls.update(); update?.(clock);
      post.render();
      frames++; acc += real; if (acc > 1) { state.fps = frames / acc; frames = 0; acc = 0; }
      state.ready = true;
    });
  }
  return { THREE, renderer, scene, camera, controls, post, scenePass, clock, hud, panel, state, start };
}

// Small slider helper for the panel. Returns the <input>.
export function slider(panel, label, min, max, value, oninput, step = (max - min) / 1000) {
  const w = document.createElement('label'); w.style.cssText = 'display:flex;gap:10px;align-items:center;opacity:.85;letter-spacing:.08em;text-transform:uppercase;font-size:10px';
  w.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${value}" style="width:220px;accent-color:#e9ecf1">`;
  const i = w.querySelector('input'); i.addEventListener('input', () => oninput(parseFloat(i.value))); panel.appendChild(w); return i;
}
