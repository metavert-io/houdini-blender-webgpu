// Japanese garden — sound, all made here from noise and sine tones (no recordings): the waterfall and stream (placed in
// space as you walk), wind in the leaves, rain, a glass wind bell, the knock of the bamboo deer scarer, birds by day
// (more in spring and summer) and crickets on warm nights.
export function makeAudio() {
  let ctx = null, master, fallG, fallF, streamG, windG, windF, rainG, rainG2, cricketG, on = false, nextBell = 0, nextBird = 0, nextStep = 0;
  const noiseBuffer = (seconds, pink) => {
    const n = Math.floor(ctx.sampleRate * seconds), b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < n; i++) {
      const w = Math.random() * 2 - 1;
      if (pink) { b0 = 0.99765 * b0 + w * 0.0990460; b1 = 0.96300 * b1 + w * 0.2965164; b2 = 0.57000 * b2 + w * 1.0526913; d[i] = (b0 + b1 + b2 + w * 0.1848) * 0.22; }
      else d[i] = w;
    }
    return b;
  };
  const loop = (buf, filters, gain, pan = 0) => {
    const s = ctx.createBufferSource(); s.buffer = buf; s.loop = true;
    let node = s; const fs = [];
    for (const [type, f, q] of filters) { const bq = ctx.createBiquadFilter(); bq.type = type; bq.frequency.value = f; bq.Q.value = q ?? 0.7; node.connect(bq); node = bq; fs.push(bq); }
    const g = ctx.createGain(); g.gain.value = gain; const p = ctx.createStereoPanner(); p.pan.value = pan;
    node.connect(g); g.connect(p); p.connect(master); s.start();
    return { gain: g, pan: p, last: node, filters: fs };
  };
  function start() {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    master = ctx.createGain(); master.gain.value = 0; master.connect(ctx.destination);
    const pink = noiseBuffer(6, true), white = noiseBuffer(4, false);
    fallG = loop(pink, [['highpass', 260], ['lowpass', 5200]], 0.0); fallF = fallG.filters[1];
    streamG = loop(white, [['bandpass', 2300, 0.9], ['highpass', 900]], 0.0);
    const w = loop(pink, [['lowpass', 700, 0.4]], 0.0); windG = w; windF = w.last;
    rainG = loop(white, [['highpass', 1800], ['lowpass', 9000]], 0.0); rainG2 = loop(pink, [['bandpass', 420, 0.5]], 0.0);      // the hiss of drops, and the drum on roof and leaves
    // a slow wobble on the stream so it babbles
    const lfo = ctx.createOscillator(), lg = ctx.createGain(); lfo.frequency.value = 0.37; lg.gain.value = 0.012; lfo.connect(lg); lg.connect(streamG.gain.gain); lfo.start();
    // crickets: a high tone chopped into quick pulses, in short phrases
    const co = ctx.createOscillator(); co.frequency.value = 4300; const chop = ctx.createGain(); chop.gain.value = 0;
    const sq = ctx.createOscillator(); sq.type = 'square'; sq.frequency.value = 31; const sqg = ctx.createGain(); sqg.gain.value = 0.5; sq.connect(sqg); sqg.connect(chop.gain);
    const phrase = ctx.createGain(); phrase.gain.value = 0; const pl = ctx.createOscillator(); pl.frequency.value = 0.45; const plg = ctx.createGain(); plg.gain.value = 0.5; pl.connect(plg); plg.connect(phrase.gain);
    cricketG = ctx.createGain(); cricketG.gain.value = 0; const cp = ctx.createStereoPanner(); cp.pan.value = -0.4;
    co.connect(chop); chop.connect(phrase); phrase.connect(cricketG); cricketG.connect(cp); cp.connect(master); co.start(); sq.start(); pl.start();
  }
  const tone = (f0, f1, t0, dur, gain, pan, type = 'sine') => {          // one whistled note that glides from f0 to f1
    const o = ctx.createOscillator(), g = ctx.createGain(), p = ctx.createStereoPanner(); o.type = type; p.pan.value = pan;
    o.frequency.setValueAtTime(f0, t0); o.frequency.exponentialRampToValueAtTime(f1, t0 + dur);
    g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(gain, t0 + Math.min(0.02, dur * 0.3)); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    o.connect(g); g.connect(p); p.connect(master); o.start(t0); o.stop(t0 + dur + 0.03);
  };
  function bird(t0, spring) {                                           // a few simple songs, somewhere off in the trees
    const pan = Math.random() * 1.6 - 0.8, far = 0.25 + Math.random() * 0.75, g = 0.035 * far, kind = Math.random();
    if (kind < (spring ? 0.4 : 0.15)) {                                 // bush warbler: a long rising whistle, then a quick flourish
      tone(1500, 1750, t0, 0.75, g, pan); tone(2600, 3400, t0 + 0.8, 0.09, g, pan); tone(3400, 2300, t0 + 0.9, 0.08, g, pan); tone(2500, 3000, t0 + 0.99, 0.12, g, pan);
    } else if (kind < 0.7) {                                            // a tit: two notes, repeated
      const n = 2 + ((Math.random() * 3) | 0), f = 3600 + Math.random() * 900;
      for (let k = 0; k < n; k++) { tone(f, f * 0.98, t0 + k * 0.32, 0.11, g, pan); tone(f * 0.78, f * 0.76, t0 + k * 0.32 + 0.14, 0.12, g, pan); }
    } else {                                                            // sparrow chatter
      const n = 3 + ((Math.random() * 5) | 0);
      for (let k = 0; k < n; k++) { const f = 3000 + Math.random() * 1800; tone(f, f * (0.7 + Math.random() * 0.5), t0 + k * (0.09 + Math.random() * 0.06), 0.05, g * 0.8, pan); }
    }
  }
  function bell(when, strength) {
    const scale = [1568, 1760, 2093, 2349, 2637];                      // a pentatonic handful, G6..E7
    const n = 1 + (Math.random() < 0.45 ? 1 : 0) + (Math.random() < 0.2 ? 1 : 0);
    for (let k = 0; k < n; k++) {
      const f = scale[(Math.random() * scale.length) | 0], t0 = when + k * (0.12 + Math.random() * 0.25);
      for (const [mult, amp, dec] of [[1, 1, 2.6], [2.76, 0.28, 1.1], [5.4, 0.08, 0.5]]) {
        const o = ctx.createOscillator(), g = ctx.createGain(); o.frequency.value = f * mult * (1 + (Math.random() - 0.5) * 0.002);
        g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(0.05 * amp * strength, t0 + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dec);
        o.connect(g); g.connect(master); o.start(t0); o.stop(t0 + dec + 0.05);
      }
    }
  }
  /** The deer scarer's knock: a short hollow bamboo "tock". pan -1..1, gain 0..1 */
  function knock(gain = 1, pan = 0) {
    if (!on) return;
    const t0 = ctx.currentTime + 0.01, p = ctx.createStereoPanner(); p.pan.value = pan; p.connect(master);
    const s = ctx.createBufferSource(); s.buffer = noiseBuffer(0.2, false);
    const bp = ctx.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = 620; bp.Q.value = 9;
    const g = ctx.createGain(); g.gain.setValueAtTime(0.9 * gain, t0); g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.14);
    s.connect(bp); bp.connect(g); g.connect(p); s.start(t0);
    const o = ctx.createOscillator(), og = ctx.createGain(); o.frequency.setValueAtTime(310, t0); o.frequency.exponentialRampToValueAtTime(215, t0 + 0.09);
    og.gain.setValueAtTime(0.32 * gain, t0); og.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.16); o.connect(og); og.connect(p); o.start(t0); o.stop(t0 + 0.2);
  }
  function footstep(soft) {                                             // a muffled step on moss (or a crisper one on gravel and boards)
    const t0 = ctx.currentTime + 0.005, s = ctx.createBufferSource(); s.buffer = noiseBuffer(0.12, true);
    const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = soft ? 420 : 1500;
    const g = ctx.createGain(); g.gain.setValueAtTime(soft ? 0.16 : 0.1, t0); g.gain.exponentialRampToValueAtTime(0.0001, t0 + (soft ? 0.11 : 0.07));
    s.connect(f); f.connect(g); g.connect(master); s.start(t0);
  }
  function setOn(v) {
    if (v && !ctx) start();
    on = v; if (!ctx) return;
    if (v) ctx.resume();
    master.gain.cancelScheduledValues(ctx.currentTime); master.gain.linearRampToValueAtTime(v ? 0.9 : 0, ctx.currentTime + 1.2);
  }
  /** Every frame. L: {fallDist, fallPan, streamDist, streamPan, rain 0..1, night 0..1, season 0..4, walking (m/s), underRoof}; wind 0..1.5; gust 0..1 */
  function update(L, wind, gust) {
    if (!on) return;
    const t = ctx.currentTime, k = 0.15;
    const near = d => 1 / (1 + (d / 4.5) * (d / 4.5));
    fallG.gain.gain.setTargetAtTime(0.42 * near(L.fallDist) + 0.015, t, k); fallG.pan.pan.setTargetAtTime(L.fallPan, t, k);
    fallF.frequency.setTargetAtTime(1400 + 4200 * near(L.fallDist * 0.8), t, k);                      // far water loses its hiss
    streamG.gain.gain.setTargetAtTime(0.085 * near(L.streamDist * 1.4), t, k); streamG.pan.pan.setTargetAtTime(L.streamPan, t, k);
    const w = Math.min(1, wind * (0.35 + 0.65 * gust));
    windG.gain.gain.setTargetAtTime(0.02 + 0.33 * w * w, t, 0.4); windF.frequency.setTargetAtTime(380 + 900 * w, t, 0.4);
    rainG.gain.gain.setTargetAtTime(0.11 * (L.rain || 0), t, 0.6); rainG2.gain.gain.setTargetAtTime((L.underRoof ? 0.2 : 0.1) * (L.rain || 0), t, 0.6);
    const sv = L.season ?? 2, warm = Math.max(0, 1 - Math.abs(sv - 1.4) / 1.3), snowy = sv > 2.6 && sv < 3.6;
    cricketG.gain.setTargetAtTime(0.018 * (L.night || 0) * warm * (1 - (L.rain || 0)), t, 1.5);
    if (t > nextBell) { if (nextBell > 0 && wind > 0.05) bell(t + 0.05, 0.5 + 0.5 * Math.min(1, wind)); nextBell = t + (5 + Math.random() * 16) / (0.35 + Math.min(1.2, wind)); }
    // birds: by day, not in rain; busiest in spring, quiet in winter
    const birds = (1 - Math.min(1, (L.night || 0) * 2.5)) * (1 - (L.rain || 0)) * (snowy ? 0.15 : sv < 0.8 || sv > 3.6 ? 1 : sv < 1.8 ? 0.7 : 0.4);
    if (t > nextBird) { if (nextBird > 0 && Math.random() < birds) bird(t + 0.05, sv < 0.8 || sv > 3.6); nextBird = t + 2.5 + Math.random() * 7; }
    if ((L.walking || 0) > 0.3 && t > nextStep) { footstep(!L.underRoof); nextStep = t + 0.62 / Math.min(2.2, L.walking / 1.3); }
  }
  /** A pebble into water: a short falling note and a breath of noise. */
  function plop(gain = 1, pan = 0) {
    if (!on) return;
    tone(520, 150, ctx.currentTime + 0.01, 0.13, 0.5 * gain, pan); tone(260, 90, ctx.currentTime + 0.05, 0.2, 0.3 * gain, pan);
  }
  /** Stone on stone: a dry click. */
  function click(gain = 1, pan = 0) { if (on) tone(2400 + Math.random() * 900, 1500, ctx.currentTime + 0.005, 0.03, 0.35 * gain, pan, 'triangle'); }
  return { setOn, update, knock, plop, click, ring(strength = 1) { if (on) bell(ctx.currentTime + 0.01, strength); }, get on() { return on; } };
}
