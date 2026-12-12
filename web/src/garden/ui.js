// Japanese garden — the controls: where to stand, the hour, the season, the weather, the sound.
const CSS = `
.jg{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#eef0ea;-webkit-font-smoothing:antialiased}
#jg-hud{position:fixed;left:28px;bottom:24px;pointer-events:none;text-shadow:0 1px 14px #000b;max-width:min(520px,calc(100vw - 420px))}
#jg-hud small{font-size:11px;letter-spacing:.22em;text-transform:uppercase;opacity:.65}
#jg-hud h1{font-size:28px;font-weight:600;margin:4px 0 2px}#jg-hud p{font-size:14px;opacity:.8;margin:0;line-height:1.45}
#jg-panel{position:fixed;right:24px;bottom:24px;width:min(330px,calc(100vw - 48px));border-radius:14px;background:#0c120dc7;
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid #ffffff1c;box-shadow:0 10px 40px #0006;font-size:12px}
#jg-panel summary{list-style:none;cursor:pointer;padding:10px 16px;font-size:11px;letter-spacing:.16em;text-transform:uppercase;opacity:.85;display:flex;justify-content:space-between;user-select:none}
#jg-panel summary::-webkit-details-marker{display:none}#jg-panel summary:after{content:"+";opacity:.6}#jg-panel[open] summary:after{content:"\\2212"}
#jg-in{padding:0 16px 14px}
#jg-panel h2{font-size:10px;letter-spacing:.14em;text-transform:uppercase;opacity:.55;font-weight:500;margin:10px 0 6px}
#jg-panel label{display:grid;grid-template-columns:96px 1fr 58px;gap:10px;align-items:center;margin:6px 0;opacity:.92}
#jg-panel label span:first-child{letter-spacing:.08em;text-transform:uppercase;font-size:10px;opacity:.8}
#jg-panel label span:last-child{text-align:right;font-variant-numeric:tabular-nums;opacity:.75;font-size:11px}
#jg-panel input[type=range]{width:100%;accent-color:#d9e2cf}
.jg-chips{display:flex;flex-wrap:wrap;gap:5px}
#jg-panel button{font:inherit;color:inherit;background:#ffffff14;border:1px solid #ffffff22;border-radius:99px;padding:4px 10px;cursor:pointer;font-size:11.5px}
#jg-panel button:hover{background:#ffffff26}#jg-panel button[aria-pressed=true]{background:#d9e2cf;color:#0c120d;border-color:#d9e2cf}
#jg-hint{opacity:.6;font-size:11px;line-height:1.45;margin-top:10px}
#jg-panel summary span{flex:1}
#jg-panel summary button{margin:-3px 12px -3px 0;padding:2px 10px;font-size:10px;letter-spacing:.12em;text-transform:uppercase}
#jg-show{position:fixed;right:24px;bottom:24px;z-index:60;display:none;font:inherit;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:#eef0ea;background:#0c120dc7;
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid #ffffff2e;border-radius:99px;padding:9px 16px;cursor:pointer;opacity:0;transition:opacity .6s ease}
#jg-show:hover,#jg-show:focus-visible{opacity:1!important;background:#18221ad9}
body.jg-clean #jg-show{display:block}body.jg-clean #jg-show.awake{opacity:.82}
body.jg-clean #jg-hud,body.jg-clean #jg-panel,body.jg-clean #hb-crumb,body.jg-clean #hb-card{display:none!important}
@media (max-width:760px){#jg-show{right:10px;bottom:10px}}
@media (max-width:760px){#jg-hud{display:none}#jg-hint{display:none}#jg-panel{right:10px;bottom:10px;width:calc(100vw - 20px);box-sizing:border-box}#jg-in{padding:0 12px 10px}#jg-panel label{margin:4px 0}}
`;

const hourLabel = h => { const hh = Math.floor(h), mm = Math.round((h - hh) * 60) % 60; return `${((hh + 11) % 12) + 1}:${String(mm).padStart(2, '0')} ${hh < 12 ? 'am' : 'pm'}`; };
export const TIMES = [['Dawn', 6.1], ['Morning', 9.0], ['Noon', 12.6], ['Golden hour', 17.5], ['Sunset', 18.4], ['Twilight', 19.15], ['Moonlight', 21.0]];
export const SEASONS = ['Spring', 'Summer', 'Autumn', 'Winter'];

/** opts: { views, hour, wind, leaves, season, rain, hidden (start with a clear screen), sound (false: no sound button), onView(i), onHour(h), onTime(h) (preset: glide there), onWind, onLeaves, onSeason(i), onRain(on), onSound(on), onDrift(on) } */
export function makeUI(opts) {
  const style = document.createElement('style'); style.textContent = CSS; document.head.appendChild(style);
  const hud = document.createElement('div'); hud.id = 'jg-hud'; hud.className = 'jg';
  hud.innerHTML = `<small>Houdini &rarr; Blender &rarr; three.js WebGPU</small><h1>Japanese garden</h1>
    <p>Trees and stones grown in Houdini, leaves and textures made in Blender; the light, wind and water are live in your browser.</p>`;
  const panel = document.createElement('details'); panel.id = 'jg-panel'; panel.className = 'jg'; panel.open = innerWidth > 760;
  panel.innerHTML = `<summary><span>Garden controls</span><button id="jg-hide" type="button" title="Hide everything on screen (press H to bring it back)">Hide</button></summary><div id="jg-in">
    <h2>Stand</h2><div class="jg-chips" id="jg-views"></div>
    <h2>Time of day</h2><div class="jg-chips" id="jg-times"></div>
    <label><span>Hour</span><input id="jg-hour" type="range" min="5.5" max="21" step="0.05"><span id="jg-hour-v"></span></label>
    <h2>Season</h2><div class="jg-chips" id="jg-seasons"></div>
    <h2>Weather</h2>
    <label><span>Wind</span><input id="jg-wind" type="range" min="0" max="1.5" step="0.01"><span id="jg-wind-v"></span></label>
    <label><span id="jg-fall-name">Falling leaves</span><input id="jg-leaves" type="range" min="0" max="1" step="0.01"><span id="jg-leaves-v"></span></label>
    <div class="jg-chips" style="margin-top:8px"><button id="jg-rain" aria-pressed="false">Rain off</button><button id="jg-sound" aria-pressed="false">Sound off</button><button id="jg-drift" aria-pressed="true">Wandering gaze on</button></div>
    <h2>Things to do</h2>
    <div class="jg-chips"><button id="jg-tour" aria-pressed="false">Take the tour</button><button id="jg-throw" aria-pressed="false">Throw pebbles off</button></div>
    <div id="jg-hint">Drag to look around. Walk with W A S D or the arrow keys (Shift to stride), scroll to step forward, or double-click the ground to go there. Click the pond to feed the koi, a branch to shake it, the wind bell to ring it, the bamboo deer scarer to tip it. T throws a pebble where you point. Press H to hide or show everything on screen.<br>Your own camera path: K adds the view you have now, P plays the path, Backspace takes the last view off; the address bar then holds it to share.</div></div>`;
  // one button clears the screen (these controls, the title, the site's own labels); a quiet button in the corner, or H, brings it all back
  const show = document.createElement('button'); show.id = 'jg-show'; show.className = 'jg'; show.type = 'button'; show.textContent = 'Show controls';
  document.body.append(hud, panel, show);
  let sleepTimer = 0;
  const wake = () => { if (!document.body.classList.contains('jg-clean')) return; show.classList.add('awake'); clearTimeout(sleepTimer); sleepTimer = setTimeout(() => show.classList.remove('awake'), 2800); };
  const setHidden = on => { document.body.classList.toggle('jg-clean', on); if (on) wake(); else { clearTimeout(sleepTimer); show.classList.remove('awake'); } opts.onHidden?.(on); };
  show.onclick = () => setHidden(false);
  addEventListener('pointermove', wake, { passive: true }); addEventListener('pointerdown', wake, { passive: true });
  addEventListener('keydown', e => { if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName ?? '')) return;
    if (e.key === 'h' || e.key === 'H') setHidden(!document.body.classList.contains('jg-clean')); else if (e.key === 'Escape') setHidden(false); });
  const $ = id => panel.querySelector('#' + id);
  $('jg-hide').onclick = e => { e.preventDefault(); e.stopPropagation(); setHidden(true); };
  if (opts.hidden) setHidden(true);
  const chips = (id, names, cb, pressed = -1) => { const box = $(id), bs = names.map((n, i) => { const b = document.createElement('button'); b.textContent = n; b.onclick = () => { cb(i); mark(i); }; box.appendChild(b); return b; });
    const mark = i => { if (pressed !== null) bs.forEach((b, k) => b.setAttribute('aria-pressed', k === i)); }; if (pressed >= 0) mark(pressed); return mark; };
  chips('jg-views', opts.views.map(v => v.name), opts.onView, null);
  const markTime = chips('jg-times', TIMES.map(t => t[0]), i => opts.onTime(TIMES[i][1]));
  const fallName = $('jg-fall-name');
  const markSeason = chips('jg-seasons', SEASONS, i => { opts.onSeason(i); fallName.textContent = ['Falling petals', 'Falling leaves', 'Falling leaves', 'Falling snow'][i]; }, opts.season);
  fallName.textContent = ['Falling petals', 'Falling leaves', 'Falling leaves', 'Falling snow'][opts.season];
  const windWord = w => w < 0.08 ? 'still' : w < 0.4 ? 'light' : w < 0.9 ? 'breezy' : 'gusty';
  const leafWord = v => v < 0.03 ? 'none' : v < 0.35 ? 'a few' : v < 0.7 ? 'steady' : 'many';
  const bind = (id, value, fmt, cb) => { const i = $(id), o = $(id + '-v'); i.value = value; o.textContent = fmt(+i.value); i.addEventListener('input', () => { o.textContent = fmt(+i.value); cb(+i.value); }); return i; };
  const hour = bind('jg-hour', opts.hour, hourLabel, h => { markTime(-1); opts.onHour(h); });
  bind('jg-wind', opts.wind, windWord, opts.onWind);
  bind('jg-leaves', opts.leaves, leafWord, opts.onLeaves);
  const toggle = (id, on, off, cb, start = false) => { const b = $(id); const setv = v => { b.setAttribute('aria-pressed', v); b.textContent = v ? on : off; }; setv(start); b.onclick = () => { const v = b.getAttribute('aria-pressed') !== 'true'; setv(v); cb(v); }; return b; };
  toggle('jg-rain', 'Rain on', 'Rain off', opts.onRain, opts.rain);
  if (opts.sound === false) $('jg-sound').remove(); else toggle('jg-sound', 'Sound on', 'Sound off', opts.onSound);
  toggle('jg-drift', 'Wandering gaze on', 'Wandering gaze off', opts.onDrift, true);
  const tourB = toggle('jg-tour', 'Stop the tour', 'Take the tour', v => opts.onTour?.(v));
  toggle('jg-throw', 'Throw pebbles on', 'Throw pebbles off', v => opts.onThrow?.(v));
  // a line of text that comes and goes at the foot of the screen (what a key just did)
  const note = document.createElement('div'); note.id = 'jg-note'; note.className = 'jg'; note.style.cssText = 'position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:12;padding:7px 14px;border-radius:999px;background:rgba(10,16,12,.74);color:#eef3ee;font:13px/1.3 system-ui,sans-serif;opacity:0;transition:opacity .35s;pointer-events:none';
  document.body.append(note); let noteTimer = 0;
  const say = text => { note.textContent = text; note.style.opacity = 1; clearTimeout(noteTimer); noteTimer = setTimeout(() => { note.style.opacity = 0; }, 2600); };
  return { hud, panel, setHidden, say, markTour(on) { tourB.setAttribute('aria-pressed', on); tourB.textContent = on ? 'Stop the tour' : 'Take the tour'; }, showHour(h) { hour.value = h; $('jg-hour-v').textContent = hourLabel(h); }, markSeason };
}
