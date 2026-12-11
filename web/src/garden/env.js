// Japanese garden — light, sky and air. One `look` object of uniforms that every material reads, driven by the time of day.
import * as THREE from 'three/webgpu';
import {
  Fn, float, vec2, vec3, uniform, positionWorld, cameraPosition, mix, smoothstep, clamp, dot, normalize, max, pow, exp, abs, length,
  mx_fractal_noise_float, select,
} from 'three/tsl';

export const look = {
  pixel: uniform(0.001),                                           // how much of the view one pixel spans: metres per pixel at one metre (set by the page)
  t: uniform(0),                                         // seconds
  sunDir: uniform(new THREE.Vector3(0.4, 0.7, 0.3).normalize()),
  sunCol: uniform(new THREE.Color(1, 0.95, 0.85)), sunI: uniform(3.0),
  skyZenith: uniform(new THREE.Color(0.10, 0.22, 0.48)), skyHorizon: uniform(new THREE.Color(0.55, 0.68, 0.82)),
  skyGlow: uniform(new THREE.Color(1.0, 0.75, 0.5)),
  ambSky: uniform(new THREE.Color(0.45, 0.55, 0.7)), ambGround: uniform(new THREE.Color(0.20, 0.22, 0.12)), ambI: uniform(1.0),
  fogCol: uniform(new THREE.Color(0.6, 0.7, 0.75)), fogDensity: uniform(0.012), mistDensity: uniform(0.03), mistHeight: uniform(0.9),
  night: uniform(0), wind: uniform(0.5), windDir: uniform(new THREE.Vector2(0.8, 0.6)),
  gust: uniform(new THREE.Vector4(0, 0, 0, 0)),          // xyz: where the pointer brushes the plants, w: strength
  exposure: uniform(1.0), sunDisc: uniform(1), skyHills: uniform(1),            // painted hills on the horizon: off when the real ones are loaded
};

// Analytic sky: zenith-to-horizon gradient, warm glow around the sun, thin high cloud.
export const skyColor = Fn(([dir]) => {
  const d = normalize(dir);
  const y = max(d.y, 0.0);
  const s = max(dot(d, look.sunDir), 0.0);
  const c = mix(look.skyHorizon, look.skyZenith, pow(y, 0.42)).toVar();
  c.addAssign(look.skyGlow.mul(pow(s, 6.0).mul(0.35).add(pow(s, 90.0).mul(0.8))).mul(float(1).sub(look.night)));
  const q = d.xz.div(max(d.y, 0.0).add(0.22));
  const w = mx_fractal_noise_float(vec3(q.x.mul(0.6).add(look.t.mul(0.004)), q.y.mul(1.5), 2.7), 4, 2.1, 0.55);
  const dens = smoothstep(0.12, 0.75, w).mul(smoothstep(0.02, 0.25, d.y)).mul(0.42);
  const cloud = mix(look.skyHorizon.mul(1.05), look.sunCol.mul(1.2), pow(s, 3.0).mul(0.6));
  c.assign(mix(c, cloud, dens));
  // borrowed scenery: two ranges of hills on the horizon, paler with distance
  const az = d.z.atan(d.x);
  const ridge1 = mx_fractal_noise_float(vec3(az.mul(1.3), 0.7, 1.0), 4, 2.0, 0.5).mul(0.045).add(0.075);
  const ridge2 = mx_fractal_noise_float(vec3(az.mul(2.1).add(4.0), 2.3, 5.0), 4, 2.0, 0.5).mul(0.035).add(0.035);
  const hillFar = mix(look.fogCol, look.skyZenith.mul(0.55).add(vec3(0.02, 0.04, 0.03)), 0.42);
  const hillNear = mix(look.fogCol, vec3(0.03, 0.07, 0.05).mul(look.ambI.add(0.3)), 0.62);
  c.assign(mix(c, hillFar, smoothstep(0.004, -0.004, d.y.sub(ridge1)).mul(look.skyHills)));
  c.assign(mix(c, hillNear, smoothstep(0.004, -0.004, d.y.sub(ridge2)).mul(look.skyHills)));
  // stars come out as the light goes; the moon is the night's "sun"
  const g = d.mul(210.0), cell = g.floor(), f = g.fract().sub(0.5);
  const hsh = cell.x.mul(127.1).add(cell.y.mul(311.7)).add(cell.z.mul(74.7)).sin().mul(43758.5453).fract();
  const star = smoothstep(0.9965, 1.0, hsh).mul(smoothstep(0.22, 0.0, length(f))).mul(hsh.mul(77.0).add(look.t.mul(1.3)).sin().mul(0.25).add(0.75));
  c.addAssign(vec3(0.85, 0.9, 1.0).mul(star.mul(2.2)).mul(smoothstep(0.35, 0.95, look.night)).mul(smoothstep(0.0, 0.2, d.y)).mul(float(1).sub(dens.mul(1.6)).clamp(0, 1)));
  c.addAssign(look.sunCol.mul(pow(s, mix(2500.0, 900.0, look.night)).mul(mix(30.0, 22.0, look.night))).mul(look.sunDisc));
  // below the horizon the dome stands in for the ground (it is only ever seen by the sky-light capture)
  return mix(c, look.ambGround.mul(look.ambI).mul(1.3), smoothstep(-0.02, -0.25, d.y));
});

// Air: thin haze plus a low mist that settles over the water and the moss.
const fogTau = (dens, hgt, camY, dirY, d) => {
  const k = dirY.div(hgt), ks = select(abs(k).lessThan(1e-4), float(1e-4), k);
  return dens.mul(exp(camY.div(hgt).negate())).mul(float(1).sub(exp(ks.mul(d).negate()))).div(ks);
};
export const atmosphere = Fn(([col, wp]) => {
  const v = wp.sub(cameraPosition), d = length(v), dir = v.div(d);
  const tau = d.mul(look.fogDensity).add(fogTau(look.mistDensity, look.mistHeight, max(cameraPosition.y, 0.0), dir.y, d));
  const f = float(1).sub(exp(tau.negate()));
  const s = max(dot(dir, look.sunDir), 0.0);
  const haze = look.fogCol.add(look.skyGlow.mul(pow(s, 5.0).mul(0.35)).mul(float(1).sub(look.night)));
  return mix(col, haze, clamp(f, 0, 1));
});

export function makeSky(scene, camera) {
  const mat = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
  mat.colorNode = Fn(() => skyColor(positionWorld.sub(cameraPosition)))();
  const sky = new THREE.Mesh(new THREE.SphereGeometry(400, 48, 24), mat);
  sky.renderOrder = -10; sky.frustumCulled = false;
  sky.onBeforeRender = (r, s, cam) => sky.position.copy(cam.position);
  scene.add(sky);
  return sky;
}

// Times of day: key frames for everything in `look`. h is the hour; values are blended linearly between neighbours.
const KEYS = [
  { h: 5.5, sunEl: -4, sunAz: 80, sun: [1.0, 0.55, 0.35], sunI: 0.0, zen: [0.05, 0.08, 0.20], hor: [0.55, 0.42, 0.42], glow: [1.0, 0.5, 0.3], ambS: [0.20, 0.24, 0.38], ambG: [0.05, 0.06, 0.05], ambI: 0.55, fog: [0.42, 0.40, 0.48], fogD: 0.020, mist: 0.16, night: 0.45 },
  { h: 7.0, sunEl: 12, sunAz: 95, sun: [1.0, 0.72, 0.48], sunI: 2.6, zen: [0.15, 0.30, 0.62], hor: [0.85, 0.70, 0.60], glow: [1.0, 0.65, 0.4], ambS: [0.42, 0.50, 0.68], ambG: [0.16, 0.17, 0.10], ambI: 0.9, fog: [0.80, 0.74, 0.70], fogD: 0.016, mist: 0.11, night: 0 },
  { h: 10.0, sunEl: 42, sunAz: 130, sun: [1.0, 0.94, 0.84], sunI: 3.4, zen: [0.13, 0.32, 0.72], hor: [0.62, 0.78, 0.94], glow: [1.0, 0.9, 0.8], ambS: [0.50, 0.62, 0.82], ambG: [0.22, 0.24, 0.13], ambI: 1.0, fog: [0.66, 0.76, 0.84], fogD: 0.006, mist: 0.02, night: 0 },
  { h: 13.0, sunEl: 62, sunAz: 185, sun: [1.0, 0.97, 0.92], sunI: 3.6, zen: [0.12, 0.30, 0.74], hor: [0.60, 0.78, 0.96], glow: [1.0, 0.95, 0.9], ambS: [0.52, 0.64, 0.84], ambG: [0.24, 0.26, 0.14], ambI: 1.05, fog: [0.66, 0.77, 0.86], fogD: 0.005, mist: 0.012, night: 0 },
  { h: 16.5, sunEl: 26, sunAz: 245, sun: [1.0, 0.86, 0.66], sunI: 3.4, zen: [0.13, 0.31, 0.72], hor: [0.70, 0.79, 0.90], glow: [1.0, 0.80, 0.55], ambS: [0.48, 0.60, 0.80], ambG: [0.22, 0.21, 0.12], ambI: 0.98, fog: [0.76, 0.81, 0.86], fogD: 0.0045, mist: 0.012, night: 0 },
  { h: 17.6, sunEl: 13, sunAz: 258, sun: [1.0, 0.68, 0.40], sunI: 3.0, zen: [0.13, 0.24, 0.54], hor: [0.96, 0.72, 0.48], glow: [1.0, 0.60, 0.30], ambS: [0.42, 0.46, 0.64], ambG: [0.20, 0.17, 0.10], ambI: 0.9, fog: [0.86, 0.70, 0.54], fogD: 0.008, mist: 0.04, night: 0 },
  { h: 18.3, sunEl: 6, sunAz: 268, sun: [1.0, 0.52, 0.26], sunI: 2.4, zen: [0.10, 0.14, 0.36], hor: [0.95, 0.55, 0.34], glow: [1.0, 0.45, 0.2], ambS: [0.36, 0.36, 0.52], ambG: [0.16, 0.12, 0.08], ambI: 0.8, fog: [0.78, 0.56, 0.46], fogD: 0.012, mist: 0.07, night: 0.1 },
  { h: 19.3, sunEl: -5, sunAz: 278, sun: [1.0, 0.4, 0.25], sunI: 0.0, zen: [0.03, 0.05, 0.16], hor: [0.40, 0.26, 0.34], glow: [0.9, 0.35, 0.25], ambS: [0.16, 0.19, 0.34], ambG: [0.04, 0.045, 0.045], ambI: 0.55, fog: [0.22, 0.20, 0.30], fogD: 0.014, mist: 0.10, night: 0.75 },
  { h: 21.0, sunEl: 34, sunAz: 205, sun: [0.55, 0.68, 1.0], sunI: 0.75, zen: [0.008, 0.016, 0.055], hor: [0.035, 0.055, 0.11], glow: [0.3, 0.4, 0.6], ambS: [0.07, 0.10, 0.19], ambG: [0.016, 0.022, 0.028], ambI: 0.7, fog: [0.035, 0.05, 0.09], fogD: 0.012, mist: 0.09, night: 1 },
];
const lerp = (a, b, t) => a + (b - a) * t;
const lerp3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];

/** Set the whole look for an hour of the day (5.5 = before dawn ... 21 = moonlit night). Returns the sun direction. */
export function setTimeOfDay(h, sunLight, hemi) {
  h = Math.min(Math.max(h, KEYS[0].h), KEYS[KEYS.length - 1].h);
  let i = 0; while (i < KEYS.length - 2 && h > KEYS[i + 1].h) i++;
  const a = KEYS[i], b = KEYS[i + 1], t = (h - a.h) / (b.h - a.h);
  let el = lerp(a.sunEl, b.sunEl, t), az = lerp(a.sunAz, b.sunAz, t);
  // the light never comes from below the horizon: after sunset it stays as a faint glow, then the moon takes over
  if (b.h === 21.0) { const m = Math.max(0, (t - 0.35) / 0.65); el = lerp(Math.max(a.sunEl, 4), b.sunEl, m); az = lerp(a.sunAz, b.sunAz, m > 0 ? 1 : 0); }
  // The veranda looks west-south-west, so the afternoon sun stands ahead and to the left and sets beyond the pond.
  if (el > 0) el *= season.sunLift;                                   // the winter sun rides low, the summer sun high
  const e = Math.max(el, 3) * Math.PI / 180, z = (az + 76) * Math.PI / 180;
  look.sunDir.value.set(Math.cos(e) * Math.sin(z), Math.sin(e), -Math.cos(e) * Math.cos(z)).normalize();
  look.sunCol.value.setRGB(...lerp3(a.sun, b.sun, t)); look.sunI.value = lerp(a.sunI, b.sunI, t);
  look.skyZenith.value.setRGB(...lerp3(a.zen, b.zen, t)); look.skyHorizon.value.setRGB(...lerp3(a.hor, b.hor, t));
  look.skyGlow.value.setRGB(...lerp3(a.glow, b.glow, t));
  look.ambSky.value.setRGB(...lerp3(a.ambS, b.ambS, t)); look.ambGround.value.setRGB(...lerp3(a.ambG, b.ambG, t)); look.ambI.value = lerp(a.ambI, b.ambI, t);
  look.fogCol.value.setRGB(...lerp3(a.fog, b.fog, t)); look.fogDensity.value = lerp(a.fogD, b.fogD, t); look.mistDensity.value = lerp(a.mist, b.mist, t);
  look.night.value = lerp(a.night, b.night, t);
  // rain: the sun is veiled, the sky greys over, the air thickens
  const rain = season.rain.value;
  if (rain > 0) {
    const grey = c => { const l = c.r * 0.3 + c.g * 0.5 + c.b * 0.2; c.lerp(new THREE.Color(l * 0.82, l * 0.86, l * 0.92), rain * 0.85); };
    look.sunI.value *= 1 - 0.8 * rain; grey(look.skyZenith.value); grey(look.skyHorizon.value); grey(look.fogCol.value); grey(look.ambSky.value);
    look.skyGlow.value.multiplyScalar(1 - 0.8 * rain); look.ambI.value *= 1 - 0.12 * rain; look.fogDensity.value += 0.012 * rain; look.mistDensity.value += 0.03 * rain;
  }
  if (season.snow.value > 0) { look.ambI.value *= 1 + 0.12 * season.snow.value; look.ambGround.value.lerp(new THREE.Color(0.55, 0.6, 0.7), 0.6 * season.snow.value); }   // snow throws light back up
  if (sunLight) {
    sunLight.color.copy(look.sunCol.value); sunLight.intensity = look.sunI.value;
    sunLight.position.copy(look.sunDir.value).multiplyScalar(40).add(sunLight.target.position);
  }
  if (hemi) { hemi.color.copy(look.ambSky.value); hemi.groundColor.copy(look.ambGround.value); hemi.intensity = look.ambI.value * 1.6; }
  return look.sunDir.value;
}


// ---------------------------------------------------------------- seasons and weather
const col = (r, g, b) => uniform(new THREE.Color(r, g, b));
const pair = () => [col(0, 0, 0), col(0, 0, 0)];
/** Everything that changes with the season, as uniforms the materials read. t: 0 spring, 1 summer, 2 autumn, 3 winter. */
export const season = {
  t: uniform(2), snow: uniform(0), blossom: uniform(0), rain: uniform(0), wet: uniform(0), sunLift: 1,
  pal: { mapleA: pair(), mapleB: pair(), cherry: pair(), cherryPetal: pair(), azaleaPetal: pair(), fern: pair(), hakone: pair(), iris: pair(), bamboo: pair() },
  moss: uniform(new THREE.Vector3(1, 1, 1)),
  leaf: { mapleA: uniform(1), mapleB: uniform(1), cherry: uniform(1), fern: uniform(1), iris: uniform(1), litter: uniform(1), petalLitter: uniform(0), lily: uniform(1), lilyFlower: uniform(0.3) },
};
/** A leaf colour ramp for one plant: t in 0..1 picks between its two seasonal colours. */
export const paletteOf = key => t => mix(season.pal[key][0], season.pal[key][1], t);
export const snowTint = vec3(0.88, 0.91, 0.97);
/** Snow settles on whatever faces the sky. up: how much the surface faces up (-1..1); shelter: 0 under cover .. 1 open. */
export const withSnow = (c, up, shelter = 1.0) => mix(c, snowTint, season.snow.mul(smoothstep(0.25, 0.7, up)).mul(shelter).clamp(0, 1));
/** Rain darkens what it soaks. */
export const withWet = c => c.mul(mix(1.0, 0.7, season.wet));
export const wetRough = r => mix(r, r.mul(0.4), season.wet);

const KEY = [
  { name: 'spring', mapleA: [[0.42, 0.10, 0.05], [0.90, 0.38, 0.16]], mapleB: [[0.20, 0.34, 0.05], [0.46, 0.60, 0.12]], cherry: [[0.10, 0.20, 0.04], [0.30, 0.36, 0.08]],
    cherryPetal: [[0.95, 0.60, 0.69], [1.0, 0.90, 0.93]], azaleaPetal: [[0.80, 0.10, 0.33], [1.0, 0.46, 0.62]], fern: [[0.10, 0.27, 0.05], [0.30, 0.48, 0.11]],
    hakone: [[0.16, 0.32, 0.05], [0.36, 0.52, 0.10]], iris: [[0.08, 0.22, 0.06], [0.22, 0.40, 0.11]], bamboo: [[0.14, 0.26, 0.035], [0.36, 0.46, 0.08]], moss: [1.08, 1.12, 0.92],
    leaf: { mapleA: 0.92, mapleB: 0.92, cherry: 1, fern: 0.85, iris: 0.8, litter: 0, petalLitter: 1, lily: 0.45, lilyFlower: 0 }, snow: 0, blossom: 1, sunLift: 0.96 },
  { name: 'summer', mapleA: [[0.045, 0.12, 0.03], [0.15, 0.27, 0.06]], mapleB: [[0.06, 0.16, 0.035], [0.17, 0.32, 0.07]], cherry: [[0.05, 0.15, 0.03], [0.15, 0.31, 0.07]],
    cherryPetal: [[0.95, 0.60, 0.69], [1.0, 0.90, 0.93]], azaleaPetal: [[0.80, 0.10, 0.33], [1.0, 0.46, 0.62]], fern: [[0.07, 0.20, 0.05], [0.22, 0.38, 0.10]],
    hakone: [[0.14, 0.30, 0.05], [0.34, 0.50, 0.10]], iris: [[0.07, 0.19, 0.06], [0.20, 0.36, 0.10]], bamboo: [[0.10, 0.23, 0.035], [0.28, 0.43, 0.08]], moss: [0.92, 1.0, 0.82],
    leaf: { mapleA: 1, mapleB: 1, cherry: 1, fern: 1, iris: 1, litter: 0, petalLitter: 0, lily: 1, lilyFlower: 1 }, snow: 0, blossom: 0, sunLift: 1.06 },
  { name: 'autumn', mapleA: [[0.42, 0.022, 0.012], [0.95, 0.24, 0.03]], mapleB: [[0.80, 0.36, 0.03], [1.0, 0.74, 0.09]], cherry: [[0.62, 0.16, 0.025], [0.95, 0.52, 0.08]],
    cherryPetal: [[0.95, 0.60, 0.69], [1.0, 0.90, 0.93]], azaleaPetal: [[0.80, 0.10, 0.33], [1.0, 0.46, 0.62]], fern: [[0.11, 0.21, 0.05], [0.32, 0.38, 0.09]],
    hakone: [[0.30, 0.36, 0.05], [0.72, 0.62, 0.13]], iris: [[0.12, 0.20, 0.05], [0.34, 0.36, 0.10]], bamboo: [[0.11, 0.24, 0.035], [0.30, 0.44, 0.08]], moss: [1.0, 1.0, 0.86],
    leaf: { mapleA: 1, mapleB: 1, cherry: 0.8, fern: 1, iris: 0.9, litter: 1, petalLitter: 0, lily: 0.9, lilyFlower: 0.25 }, snow: 0, blossom: 0, sunLift: 0.93 },
  { name: 'winter', mapleA: [[0.30, 0.05, 0.02], [0.55, 0.16, 0.05]], mapleB: [[0.50, 0.30, 0.06], [0.70, 0.52, 0.12]], cherry: [[0.40, 0.18, 0.05], [0.6, 0.36, 0.1]],
    cherryPetal: [[0.95, 0.60, 0.69], [1.0, 0.90, 0.93]], azaleaPetal: [[0.80, 0.10, 0.33], [1.0, 0.46, 0.62]], fern: [[0.16, 0.15, 0.06], [0.30, 0.26, 0.10]],
    hakone: [[0.42, 0.34, 0.16], [0.66, 0.56, 0.30]], iris: [[0.28, 0.24, 0.10], [0.46, 0.40, 0.18]], bamboo: [[0.10, 0.21, 0.04], [0.26, 0.38, 0.08]], moss: [0.85, 0.9, 0.8],
    leaf: { mapleA: 0, mapleB: 0, cherry: 0, fern: 0.35, iris: 0.45, litter: 0.25, petalLitter: 0, lily: 0, lilyFlower: 0 }, snow: 1, blossom: 0, sunLift: 0.78 },
];
/** Set the season: 0 spring, 1 summer, 2 autumn, 3 winter; fractions blend toward the next (3.5 is late winter turning to spring). */
export function setSeason(sv) {
  const x = ((sv % 4) + 4) % 4, i = Math.floor(x), a = KEY[i], b = KEY[(i + 1) % 4], t = x - i;
  for (const k of Object.keys(season.pal)) for (let j = 0; j < 2; j++) season.pal[k][j].value.setRGB(...lerp3(a[k][j], b[k][j], t));
  for (const k of Object.keys(season.leaf)) season.leaf[k].value = lerp(a.leaf[k], b.leaf[k], t);
  season.moss.value.set(...lerp3(a.moss, b.moss, t));
  season.snow.value = lerp(a.snow, b.snow, t); season.blossom.value = lerp(a.blossom, b.blossom, t); season.sunLift = lerp(a.sunLift, b.sunLift, t);
  season.t.value = x;
}
