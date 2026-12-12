// Page furniture shared by every demo: loading screen with download progress, breadcrumb, explainer card.
// Classic script, first thing in <body>: <script src="./chrome.js" data-demo="wind"></script>. Does nothing under ?shot.
(function () {
  var demo = document.currentScript.dataset.demo;
  var DEMOS = {
    wind: {
      title: 'Baked wind, live particles', bytes: 54796747,
      what: 'A wind tunnel you can steer. The air was simulated once in Houdini; the smoke is computed live in your browser.',
      houdini: 'A Pyro smoke solve blows air past the sculpture. Its velocity field, with the real turbulent wake, is baked into a 3D texture.',
      blender: 'The pierced sculpture and its plinth are modelled by script, with soft shadowing baked in Cycles.',
      browser: 'A WebGPU compute shader carries 1.5 million particles through the baked field every frame.',
      tryit: 'Drag to orbit. Use the sliders to change wind speed and move the smoke sheets, or tick the box to see the baked field itself.'
    },
    destruction: {
      title: 'Scrubbable destruction', bytes: 40998019,
      what: 'A temple collapse you can play forwards, backwards and in slow motion, from any angle.',
      houdini: 'The stones are fractured and a rigid-body simulation (Bullet) knocks the building down. The motion of 4,369 pieces is baked frame by frame.',
      blender: 'The Doric temple porch is modelled by script as 359 separate stones, with baked weathering.',
      browser: 'The vertex shader moves every piece from the baked motion, so any moment of the collapse is one slider away.',
      tryit: 'Drag the time slider either way. The speed slider goes from reverse to slow motion to full speed. Drag the scene to orbit.'
    },
    growth: {
      title: 'Something that grows', bytes: 4242956,
      what: 'Gold veins spread over a ceramic sculpture, then beads and blossoms follow. Time is yours to drag.',
      houdini: 'Thousands of shortest paths are routed across the surface back to three roots, so branches merge like a river system. Each point records when growth reaches it.',
      blender: 'The pierced sculpture, the blossom and the plinth are sculpted by script.',
      browser: 'Veins are real tube geometry revealed by their arrival time, with a glowing front, depth of field and bloom.',
      tryit: 'Drag the time slider, or let it loop. Drag the scene to orbit and scroll to move in close.'
    },
    erosion: {
      title: 'Eroded world', bytes: 48467129,
      what: 'An island shaped by simulated erosion, with live rain gathering into rivers.',
      houdini: 'Hydraulic and thermal erosion carve the valleys from layered noise, and a flow field records where the water runs.',
      blender: 'Golden-hour light is baked in Cycles, and 158,000 trees and 26,000 boulders are scattered from Houdini\'s maps.',
      browser: 'Half a million raindrops follow the flow field downhill on the GPU and gather into rivers and lakes.',
      tryit: 'The camera flies on its own. Drag to take over, double-click to resume the flight. Sliders change the rainfall and show the flow alone.'
    },
    sand: {
      title: 'Sand figure', bytes: 57289629,
      what: 'A figure made of sand blows apart, settles into a pile, then re-forms.',
      houdini: 'The figure is filled with 126,000 material points and collapsed with the MPM solver, the same kind of solver used for sand and snow in film.',
      blender: 'The standing figure is built by script from a skeleton, then smoothed into one surface.',
      browser: 'Each simulated point carries eight grains, about a million in all, lit and shadowed live.',
      tryit: 'Drag through the figure or the pile to knock grains loose; they drift back. The slider scrubs the whole cycle. Drag empty space to orbit.'
    },
    garden: {
      title: 'Japanese garden', bytes: 28398297, collapsed: true,       // the view is the point: the explainer starts folded
      what: 'A pond garden to walk around in, in any season and at any hour: maples, a cherry, a cloud-pruned pine, bamboo, moss, stones, a waterfall and its stream, koi, small birds and a heron.',
      houdini: 'Every tree is grown branch by branch toward the light, stones are chipped from round blanks, and the pebbles are dropped and left to settle. Then the stream is solved: water is let run from the spring over those very stones until it finds its own depth, speed and white water, and the waterfall is the curve gravity draws from the lip. Each fern, grass tuft and fallen leaf is placed by rule; the cedar wood and hills beyond the fence are Houdini too.',
      blender: 'Leaves, needles, fronds, blossom and bare winter twigs are modelled and photographed into texture atlases; bark, moss and gravel are baked as seamless tiles; the lantern, bridge, veranda, koi, birds and dragonflies are built by script; soft shade is baked in Cycles.',
      browser: 'Wind moves every branch and leaf, sunlight shines through the leaves and falls in shafts, the pond is a live ripple simulation with a mirror reflection, the stream carries its ripples and foam along the solved current, and the seasons, weather and hour are yours to change. You walk against the real shapes of the stones and trunks, every click is a ray tested against that same geometry, the birds and the heron place each foot by inverse kinematics, and the tour moves the camera along a spline.',
      tryit: 'Drag to look around; walk with W A S D or the arrow keys, or double-click the ground. Click the pond to feed the koi, a branch to shake it, the wind bell to ring it. Press T to throw a pebble. Take the tour, pick a time of day and a season, and let it rain. Press H to clear the screen.'
    }
  };
  var cfg = DEMOS[demo];
  if (!cfg || /[?&]shot\b/.test(location.search)) return;

  // The index lives on metavert.io when deployed; next to the demos when run locally.
  var deployed = /(^|\.)metavert\.io$/.test(location.hostname);
  var INDEX = deployed ? 'https://metavert.io/houdini-blender-threejs-webgpu.html' : './';

  var css = document.createElement('style');
  css.textContent =
    '.hb{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#e9ecf1;-webkit-font-smoothing:antialiased}' +
    '.hb a{color:inherit;text-decoration:none}.hb a:hover{text-decoration:underline}' +
    '#hb-load{position:fixed;inset:0;z-index:40;background:#05060a;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px;transition:opacity .7s ease;text-align:center;padding:24px}' +
    '#hb-load h1{font-size:26px;font-weight:600;margin:0}#hb-load small{font-size:11px;letter-spacing:.22em;text-transform:uppercase;opacity:.6}' +
    '#hb-bar{width:min(340px,70vw);height:2px;background:#ffffff22;border-radius:2px;overflow:hidden}#hb-fill{height:100%;width:0;background:#e9ecf1;transition:width .25s linear}' +
    '#hb-fill.busy{width:35%!important;animation:hb-slide 1.3s ease-in-out infinite;transition:none}@keyframes hb-slide{0%{margin-left:-35%}100%{margin-left:100%}}' +
    '#hb-msg{font-size:13px;opacity:.75;min-height:18px;max-width:440px;line-height:1.5}' +
    '#hb-crumb{position:fixed;left:18px;top:16px;z-index:50;font-size:12px;letter-spacing:.04em;display:flex;gap:8px;align-items:center;padding:7px 13px;border-radius:99px;background:#05060a8c;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border:1px solid #ffffff17}' +
    '#hb-crumb a{opacity:.75}#hb-crumb a:hover{opacity:1}#hb-crumb i{font-style:normal;opacity:.35}#hb-crumb b{font-weight:600}' +
    '#hb-card{position:fixed;right:24px;top:18px;z-index:30;width:min(330px,calc(100vw - 48px));background:#0b0d13cc;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid #ffffff1f;border-radius:12px;font-size:13px;line-height:1.5;box-shadow:0 10px 40px #0007}' +
    '#hb-card summary{list-style:none;cursor:pointer;padding:10px 14px;font-size:11px;letter-spacing:.16em;text-transform:uppercase;opacity:.8;display:flex;justify-content:space-between;user-select:none}' +
    '#hb-card summary::-webkit-details-marker{display:none}#hb-card summary:after{content:"+";opacity:.6}#hb-card[open] summary:after{content:"\\2212"}' +
    '#hb-card .in{padding:0 14px 14px}#hb-card p{margin:0 0 10px}#hb-card dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:6px 12px}' +
    '#hb-card dt{font-size:10px;letter-spacing:.14em;text-transform:uppercase;opacity:.55;padding-top:3px}#hb-card dd{margin:0;opacity:.88}' +
    '@media (max-width:760px){#hb-crumb{left:14px;top:12px;font-size:11px}#hb-crumb .mid{display:none}#hb-card{right:12px;top:40px}}';
  document.head.appendChild(css);

  function el(html) { var d = document.createElement('div'); d.innerHTML = html; return d.firstElementChild; }

  var crumb = el('<nav id="hb-crumb" class="hb"><a href="https://metavert.io/">metavert.io</a><i>/</i>' +
    '<a href="' + INDEX + '"><span class="mid">Houdini &times; Blender &times; WebGPU</span><span class="short"></span></a><i>/</i><b>' + cfg.title + '</b></nav>');
  var mb = Math.round(cfg.bytes / 1e6);
  var load = el('<div id="hb-load" class="hb"><small>Houdini &rarr; Blender &rarr; three.js WebGPU</small><h1>' + cfg.title + '</h1>' +
    '<div id="hb-bar"><div id="hb-fill"></div></div><div id="hb-msg">Starting&hellip;</div></div>');
  var card = el('<details id="hb-card" class="hb"><summary>About this demo</summary><div class="in"><p>' + cfg.what + '</p><dl>' +
    '<dt>Houdini</dt><dd>' + cfg.houdini + '</dd><dt>Blender</dt><dd>' + cfg.blender + '</dd><dt>Browser</dt><dd>' + cfg.browser + '</dd>' +
    '<dt>Try</dt><dd>' + cfg.tryit + '</dd></dl></div></details>');
  if (innerWidth > 760 && !cfg.collapsed) card.open = true;
  card.style.display = 'none';   // shown once the scene is up
  document.body.append(load, crumb, card);
  var fill = load.querySelector('#hb-fill'), msg = load.querySelector('#hb-msg');

  var done = false, failed = false, loaded = 0;
  function fail(text) {
    if (done || failed) return; failed = true;
    fill.parentNode.style.display = 'none';
    msg.innerHTML = text + '<br><br><a href="' + INDEX + '" style="text-decoration:underline">Back to all the demos</a>';
  }
  if (!navigator.gpu) {
    fail('This demo needs WebGPU, which this browser doesn\'t have. It runs in current Chrome and Edge, and in Safari 26 or later.');
    throw new Error('WebGPU not available');   // stops nothing else, but leaves a clear console line
  }

  // Count bytes as the simulation data streams in.
  function progress() {
    if (failed) return;
    var f = Math.min(loaded / cfg.bytes, 1);
    fill.style.width = (f * 100).toFixed(1) + '%';
    if (f < 0.995) msg.textContent = 'Downloading simulation data: ' + Math.round(loaded / 1e6) + ' of ' + mb + ' MB';
    else { fill.classList.add('busy'); msg.textContent = 'Preparing the scene…'; }
  }
  var realFetch = window.fetch;
  window.fetch = function (input, init) {
    return realFetch.call(this, input, init).then(function (r) {
      var url = String(input && input.url ? input.url : input);
      if (url.indexOf('/data/') < 0 || !r.ok || !r.body) return r;
      var reader = r.body.getReader();
      var stream = new ReadableStream({
        pull: function (c) {
          return reader.read().then(function (x) {
            if (x.done) { c.close(); return; }
            loaded += x.value.byteLength; progress(); c.enqueue(x.value);
          });
        },
        cancel: function (why) { return reader.cancel(why); }
      });
      return new Response(stream, { status: r.status, statusText: r.statusText, headers: r.headers });
    });
  };

  addEventListener('error', function (e) { if (!done) fail('This demo couldn\'t start: ' + (e.message || 'unknown error') + '.'); });
  addEventListener('unhandledrejection', function (e) {
    if (!done) fail('This demo couldn\'t start: ' + String(e.reason && e.reason.message || e.reason).slice(0, 200) + '.');
  });

  // The shared shell sets window.__demo.ready after the first rendered frame.
  var poll = setInterval(function () {
    if (failed) { clearInterval(poll); return; }
    if (window.__demo && window.__demo.ready) {
      clearInterval(poll); done = true;
      setTimeout(function () {
        load.style.opacity = '0'; load.style.pointerEvents = 'none'; card.style.display = '';
        setTimeout(function () { load.remove(); }, 800);
      }, 250);
    }
  }, 100);
})();
