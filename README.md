# Houdini × Blender × three.js WebGPU

A Japanese garden you can walk around in and five physics simulations with millions of moving parts, all playing
live in a web browser. An AI coding agent ([Claude Code](https://www.anthropic.com/claude-code)) wrote every Houdini
network and every Blender scene as a script, and nobody opened either application's interface. There is no game
engine and no generative video: what you see is grown or simulated by script, baked to compact files, and drawn on
your own GPU by three.js.

**▶ Try the live demos: [metavert.io/houdini-blender-threejs-webgpu.html](https://metavert.io/houdini-blender-threejs-webgpu.html)**
(needs WebGPU: current Chrome or Edge, or Safari 26 and later)

https://github.com/user-attachments/assets/72b1647d-0451-46e0-9f30-ce6ea58b1f5b

That is the garden, the newest and largest scene: a pond garden in any season, at any hour, in rain or snow, with a
stream solved over its own pebbles, koi to feed, pebbles to throw, a heron that places every step and birds that
fly off when you walk up. The five simulations that came before it are in the second film:

https://github.com/user-attachments/assets/d302e08d-50ca-4ac7-a72e-67a2797cd97f

Both films were captured frame by frame from the running pages. What the garden lets you do is listed
[below](#what-you-can-do-in-it).

| | Demo | Houdini | Blender | Browser |
|---|---|---|---|---|
| <a href="https://metavert.io/assets/houdini-webgpu/garden.html"><img src="docs/images/garden.jpg" alt="Japanese garden" width="240"></a> | **[A garden to walk around in](https://metavert.io/assets/houdini-webgpu/garden.html)** | Every tree grown branch by branch; 5,300 pebbles settled with the Bullet solver; the stream solved as shallow water over those very stones | Leaves, needles, blossom and bare twigs rendered into atlases; bark, moss and gravel tiles; lantern, bridge, koi and birds | Wind in every branch, a live pond with a mirror, seasons, weather and time of day; walking and clicks tested against 644,000 real triangles; a heron and birds on inverse kinematics; a camera tour on a spline |
| <a href="https://metavert.io/assets/houdini-webgpu/wind.html"><img src="docs/images/wind.jpg" alt="Wind" width="240"></a> | **[Baked wind, live particles](https://metavert.io/assets/houdini-webgpu/wind.html)** | Pyro solve past a sculpture; the velocity field is baked to a 3D texture | Sculpture and plinth, baked shadowing | 1.5 million particles carried through the field by a compute shader |
| <a href="https://metavert.io/assets/houdini-webgpu/destruction.html"><img src="docs/images/destruction.jpg" alt="Destruction" width="240"></a> | **[Scrubbable destruction](https://metavert.io/assets/houdini-webgpu/destruction.html)** | Fracture and Bullet rigid bodies; 4,369 pieces baked frame by frame | A Doric temple porch of 359 stones | The vertex shader places every piece, so time is a slider that runs both ways |
| <a href="https://metavert.io/assets/houdini-webgpu/growth.html"><img src="docs/images/growth.jpg" alt="Growth" width="240"></a> | **[Something that grows](https://metavert.io/assets/houdini-webgpu/growth.html)** | Thousands of shortest paths over a surface, merging like rivers, with arrival times | Sculpture, blossom and plinth | Tube geometry revealed by arrival time, with depth of field and bloom |
| <a href="https://metavert.io/assets/houdini-webgpu/erosion.html"><img src="docs/images/erosion.jpg" alt="Erosion" width="240"></a> | **[Eroded world](https://metavert.io/assets/houdini-webgpu/erosion.html)** | Hydraulic and thermal erosion of a heightfield, plus a flow field | Golden-hour light baked in Cycles; 158,000 trees scattered from Houdini's maps | Half a million raindrops follow the flow field into rivers and lakes |
| <a href="https://metavert.io/assets/houdini-webgpu/sand.html"><img src="docs/images/sand.jpg" alt="Sand" width="240"></a> | **[Sand figure](https://metavert.io/assets/houdini-webgpu/sand.html)** | A figure filled with 126,000 material points and collapsed with the MPM solver | The standing figure, built from a skeleton | About a million grains, lit and shadowed live; drag through them |

## How it works

![The pipeline: Claude Code writes scripts for Blender, Houdini and the browser page](docs/images/pipeline.png)

Each simulation follows the same three steps, and each step is a file in this repository:

1. **Blender builds** (`pipeline/blender/<demo>.py`). A Python script models the assets and bakes lighting where it
   helps, then exports glTF.
2. **Houdini simulates** (`pipeline/houdini/<demo>.py`). A `hython` script builds a real node network (named nodes,
   laid out, saved as a `.hip` you can open), runs the solver, and bakes the result with numpy into
   `web/public/data/<demo>/`: a `meta.json` plus raw little-endian arrays, quantised to 16 or 8 bits where it
   doesn't show.
3. **The browser plays** (`web/<demo>.html`, `web/src/<demo>.js`). A three.js page loads those files and moves the
   particles and pieces with WebGPU compute and vertex shaders. `web/src/common.js` is the shell every page shares.

"Baked" means the expensive physics ran once, offline. What runs live is the playback and the particle systems on
top of it, which is how a laptop can draw a million grains of sand at 60 frames a second.

The agent could check its own work at every step: it rendered stills, opened each page in headless Chromium
(`tools/shot.mjs`), looked at the screenshot and read back the frame rate.

## The garden

The sixth scene is a Japanese pond garden: two maples, a cherry, a cloud-pruned pine, bamboo, azaleas, moss, 95
stones, a waterfall and its stream, koi, a grey heron and a few small birds. You can walk through it (W A S D, or
double-click the ground), feed the koi, shake a branch, throw a pebble, take a camera tour, and change the season,
the weather and the hour. It is built the same way as the
simulations, with nothing made by hand and nothing downloaded, but each of the three steps has more parts.

### What you can do in it

- **Walk through it** with W A S D or the arrow keys, or double-click the ground to go there. You meet the real
  shapes of the stones, trunks, bamboo, shrubs, lantern and fence, and step up onto the stepping stones and the
  bridge.
- **Change the season, the hour and the weather.** Blossom, summer green, autumn colour or bare branches under
  snow; any time from dawn to moonlight, when the lantern comes on and fireflies rise; wind, rain, and falling
  petals, leaves or snow.
- **Feed the koi** by clicking the pond. The nine fish cannot pass through each other, the stones or the pebbles.
- **Throw a pebble** with T. It bounces off whatever it hits, raises a splash and scatters the fish.
- **Click things.** A bough shakes and drops its leaves, petals or snow; the glass wind bell rings; the bamboo deer
  scarer tips; a bird flies off.
- **Watch the heron and the songbirds.** The heron wades the far shallows, placing each foot on the pond's bed,
  stalks and strikes, watches you from 6 m and leaves at 3 m. Sparrows and white-eyes perch, drink, hop and peck,
  and turn their heads to watch you.
- **Take the tour**, a camera path round the whole garden, or record a path of your own: K adds the view you have,
  P plays it, and the address bar then holds it to share.
- **Clear the screen** with H, and bring the controls back the same way.

### How it is built

`pipeline/garden_layout.py` is the plan of the garden: the pond's outline, the stream's course, the hills, and
where every tree, shrub and stone stands. Houdini and Blender both read it.

**Houdini grows and solves** (`pipeline/houdini/garden.py <stage> ...`; ten stages, about 75 seconds for `all`):

- **Trees** (`garden_trees.py`, used by the maple, cherry and pine stages). The trunk and main limbs are drawn as
  curves. The twigs are grown toward a cloud of points by space colonisation, under rules that keep them looking
  like wood: a node carries on and puts out at most one side shoot, and side shoots keep their distance and leave
  at a set angle. Radii follow the pipe model, so a branch is as thick as what it carries. Leaves are not
  geometry: each spray is a record (position, axis, size, which picture) that the page turns into a small bent
  card, and a spray that has lost its leaves shows a picture of bare twigs instead.
- **Stones and pebbles** (`garden_rocks.py`). Stones are chipped from round blanks, given straight sides below
  their middle and sunk until no rim hangs in the air; the ones standing in the pond are drawn down to its bed.
  The 5,300 pebbles are dropped and left to settle with the Bullet solver, with the stones as colliders, and each
  is then bedded a third of its thickness into what it came to rest on. The stage also bakes a small map of the
  shade every pebble casts on the ground at its own foot, which the page uses to make them look pressed in.
- **The stream** (`garden_stream.py`). Houdini casts a ray down onto the ground, the stones and the settled
  pebbles for every 2.5 cm cell of the stream bed. A shallow-water solver (numpy inside the stage: the inertial
  scheme that flood models use, with Manning friction) then runs 14 litres a second from the spring until the flow
  is steady, about 10,000 steps. The result is baked: the water surface with depth, velocity and foam at every
  vertex, and the waterfall as the curves gravity draws from each cell of the lip.
- The other stages make the terrain and the pond's slow current, the bamboo, the azaleas, the ground cover (ferns,
  grasses, lily pads, fallen leaves) and the cedar wood and hills beyond the fence.

**Blender builds and renders** (eight scripts in `pipeline/blender/`):

| Script | What it makes |
|---|---|
| `garden_atlas.py` | leaves, needles, fronds, blossom and bare winter twigs, modelled as real geometry and rendered into texture atlases (colour, normal, thickness) |
| `garden_textures.py` | seamless bark, moss, gravel, granite and wood, baked from procedural node materials |
| `garden_props.py` | lantern, bridge, water basin, deer scarer, fence, veranda and the koi |
| `garden_life.py`, `garden_birds.py` | dragonfly, butterfly and wind bell; a songbird whose wings, head, tail and legs the page can pose |
| `garden_heron.py` | the grey heron: one skinned mesh on 31 bones (neck, wings, legs and toes) |
| `garden.py` | assembles everything Houdini baked into `blend/garden.blend`, then bakes soft shade onto the ground, trunks and stones with Cycles |
| `garden_compress.py` | rewrites the normal maps as WebP to shrink the download |

**The browser plays** (`web/src/garden.js`, with one module per subject in `web/src/garden/`). The page adds
everything that moves: wind in every branch and leaf, a ripple simulation and a mirror on the pond, ripples and
foam carried along the stream's solved current, koi that steer by the depth of water over the real pebble tops and
cannot pass through each other, birds that perch, drink, hop and fly off when you come close, falling leaves, rain
and snow, and the light of any hour. The stream is not simulated live: its flow was solved once, and the page
animates that solution.

Four things in the page are worth a closer look:

- **Collision against the real geometry** (`collide.js`, `collide.worker.js`, `solids.js`). Every solid thing
  (stones, trunks and branches, bamboo, shrubs, lantern, bridge, basin, fence, veranda) goes into one
  bounding-volume tree as plain triangles: 644,000 of them, sorted in a worker in under 200 ms. The walker is an
  upright capsule against it. It steps up onto stones, the bridge and the veranda, and slides round everything
  else. There is no physics library.
- **Ray casting** (`play.js`). A click is a ray tested against those triangles, the ground and the pebbles lying
  on it, the pond, the leaf sprays and the creatures, and the nearest hit answers: the wind bell rings, the deer
  scarer tips, a shaken bough drops its leaves (or petals, or snow), the pond takes food. T throws a pebble, a
  small rigid body stepped against the same triangles, which bounces, splashes and scatters the koi. A ray against
  the triangles costs about 1.3 microseconds. `?debug=rays` draws the ray under the pointer with its hit and
  normal, and `?stress=32` has 32 sources fire 16 rays each every frame (about 2 ms a frame in all).
- **Inverse kinematics** (`heron.js`, `birds.js`). The heron's feet are footholds on the pond's bed. A planted foot
  does not move until it is lifted, the body is placed over the feet, each leg is an analytic two-bone solve from
  hip to foot, and the neck is solved by FABRIK. It wades water 3 to 22 cm deep, watches you from 6 m and leaves
  at 3 m. The songbirds' legs are solved in the vertex shader to contact points found each frame on the ground,
  the stones or the swaying branch under them, and their heads turn to watch a visitor.
- **A camera on a spline** (`tour.js`). The tour rides a centripetal Catmull-Rom curve through eye positions and a
  second through look-at points, read by distance so the pace is even. K adds your current view to a path of your
  own, P plays it, and the address bar then carries it.

The garden is a 48 MB download (28 MB of geometry, 20 MB of textures). On an Apple M5 Pro it runs at about 85 to
105 frames a second at 1600×900 with the frame cap off, and the page lowers its own resolution when frames drop
below 52 a second.

URL switches for the garden: `?season=spring|summer|autumn|winter`, `?hour=18.4`, `?rain`, `?cam=x,y,z,tx,ty,tz`,
`?ui=0` (start with the controls hidden; H brings them back), `?pr=1.5` (pin the pixel ratio),
`?off=mirror,shadow,bloom,msaa,ao,rays,env,moss,life,birds,heron,collide` (switch features off to measure what they
cost), `?tour=1` (start on the tour), `?debug=rays`, `?stress=32`, `?herontest=1|2|3` and `?birdtest=1|2|3` (the
creatures' test modes) and `?sound=1` (shows a Sound button: the garden's sound is synthesised in the page and
still experimental).

## Run it

### Quick start: the pages, with the baked data (no Houdini or Blender needed)

You need Node 20.19 or later and a browser with WebGPU.

```sh
git clone https://github.com/metavert-io/houdini-blender-webgpu
cd houdini-blender-webgpu
tools/fetch-data.sh              # 94 MB download, about 240 MB unpacked into web/public/data
cd web && npm install && npm run dev
```

Open http://127.0.0.1:4390/ for the index, or `/garden.html`, `/wind.html`, `/destruction.html`, `/growth.html`,
`/erosion.html`, `/sand.html`. The sliders in each page's panel are the interesting part.

Useful URL switches: `?shot` hides the panel and page furniture, `?t=<seconds>` freezes time.

### Full rebuild: bake everything yourself

You need:

- **Houdini 22** (the free [Apprentice](https://www.sidefx.com/products/houdini-apprentice/) edition is enough;
  these bakes were made with 22.0.508)
- **Blender 5.3**

```sh
tools/bake.sh                    # all six, or name some: tools/bake.sh growth sand
```

`tools/bake.sh` runs the scripts of each demo in the order they need. Four simulations go Blender → Houdini
(Houdini simulates Blender's model). Erosion goes Houdini → Blender, because Blender lights and scatters trees on
the terrain Houdini eroded. The garden runs all of Houdini's stages and then its eight Blender scripts; it takes
about 22 minutes on an M5 Pro, most of it Cycles rendering the leaf atlases. By hand it is the same thing:

```sh
tools/bl pipeline/blender/destruction.py     # the temple, as glTF in cache/
tools/hy pipeline/houdini/destruction.py     # fracture, simulate, bake to web/public/data/destruction/
```

`tools/hy` and `tools/bl` are thin launchers for headless Houdini and Blender. They find the usual install
locations; if yours differ, set `HOUDINI_RESOURCES` (the folder holding `houdini_setup`) or `BLENDER` (the
executable).

Inside the garden, order matters where one step reads another's result. The `stream` stage needs `terrain` and
`rocks` (run the three together, or the stream is solved over stale stones), `ground` needs `maple` and `cherry`,
and Blender's `garden.py` must be rerun after any Houdini stage that changes trees or stones, because the baked
shade is stored per vertex.

Along the way the scripts save `hip/<demo>.hip` and `blend/<demo>.blend`, so you can open what was built and look
around. Intermediate files go to `cache/`. All three folders are ignored by git.

Each script's header lists its options. A few worth knowing:

| Script | Option | What it does |
|---|---|---|
| `houdini/wind.py` | `WIND_VOX=<size>` (environment) | voxel size of the smoke solve (default 0.04) |
| `houdini/destruction.py` | `FRAMES=<n>`, `NO_BOULDER=1` (environment) | length of the simulation; collapse without the boulder |
| `houdini/erosion.py` | `--preview` | cook at 1024² and write preview images only |
| `blender/erosion.py` | `-- --fast`, `-- --scatter-only` | quicker light bake; redo only the tree and boulder scatter |
| `houdini/sand.py` | `--frames <n>`, `--step <n>` | length and sampling of the baked collapse |
| `houdini/garden.py` | `<stage> ...`, `--quick` | cook only the named stages (`terrain rocks stream maple cherry pine bamboo shrubs ground backdrop`, or `all`); solve the stream on a coarser grid in a few seconds |
| `blender/garden_atlas.py` | `-- --only maple,pine`, `-- --gpu`, `-- --fast` | redo only some atlases; render on the GPU (quicker, but not repeatable to the last bit); half-size drafts |

A full rebuild is mostly solver and render time. Expect the simulations to differ in fine detail from the published bakes
between Houdini builds.

### Check a page from the command line

```sh
cd web && npx playwright install chromium     # once
node tools/shot.mjs http://127.0.0.1:4390/sand.html sand.png 9000
```

This saves a screenshot and prints the page's state, including `fps`. The Chromium flags in the script select
Metal, so on Linux or Windows change `--use-angle=metal` to suit your GPU.

`node tools/garden-perf.mjs` prints the garden's frame rate from four viewpoints with the frame cap off.

`tools/checks/` holds the garden's own checks, each run against the dev server with `node tools/checks/<name>.mjs`
(set `BASE` if the pages are served somewhere other than `http://127.0.0.1:4390`):

| Check | What it measures |
|---|---|
| `garden-walk` | walks straight at the lantern, basin, trees, a shrub and stones from three sides each; the walker must never end up inside one |
| `garden-rays` | what rays hit when aimed at known things, four thrown pebbles, and the tour's path against solids and foliage |
| `garden-tour` | the tour live: pace, turning, handing control back, recording and playing a path |
| `garden-koi` | the fish against each other, the bed and the pebble tops |
| `garden-birds` | every planted bird foot against the surface under it, bone lengths, head turns, a scare and a landing |
| `garden-heron` | three minutes of the heron: planted feet that do not move, feet on the bed, bone lengths, five takeoffs and landings |

## What's here

```
pipeline/blender/   Blender scripts: one per simulation (models, lighting, scatter), seven for the garden
pipeline/houdini/   Houdini scripts: one per simulation (networks, solvers, bakes); garden.py and its stages
pipeline/garden_layout.py   the plan of the garden, read by both applications
web/                the pages: one HTML and one module per demo (the garden's parts are in web/src/garden/), shared shell, index
web/public/data/    baked data (fetched or rebuilt; not in git)
tools/              hy, bl, bake.sh, fetch-data.sh, shot.mjs, loadtest.mjs, garden-perf.mjs, checks/
docs/images/        the pictures in this README
```

Things the agent learned that may save you time:

- Houdini Apprentice blocks Alembic export. The bakes here are written straight from Python with numpy instead,
  which turned out simpler anyway.
- In three.js 0.187 the post-processing class for WebGPU is `THREE.RenderPipeline`.
- Driving every animation from one clock (`window.__demo.seek(t)` gives the same picture every time) is what makes
  scrubbing, screenshots and frame-accurate video capture possible.
- Houdini's group syntax has no `&&`: `@radius>=0 && @radius<0.006` is read as two groups joined, which is
  everything. A range is `@radius>=0 ^@radius>=0.006` (the first group without the second).
- VEX written by a script must use float literals (`3.0`, not `3`): an int literal sent to a float attribute is
  silently dropped.
- three.js applies an InstancedMesh's matrix before `positionNode` runs, so anything that deforms in its own space
  (the koi, the insects) keeps identity matrices and places itself from `positionGeometry`.
- A material that reads `viewportSharedTexture` (the stream) must be kept out of any second render of the scene
  (the pond's mirror), or WebGPU reports a destroyed texture on every frame.
- Leaf cards need a depth-only pass first, or overlapping layers cost about five times the frame time on Apple
  GPUs.
- The Bullet solver leaves pebbles piled up to 10 cm above the ground. Anything that has to clear them (the koi)
  must ask for their real tops, not the ground's height.
- Read a simulation's result at the frame you want, and keep a frozen copy (`geometry().freeze()`). The first
  version of the garden exported its pebbles after the frame had been reset, so the page drew every one where it
  had been lifted before the drop, 5 to 16 cm above the ground. A viewer spotted the floating stones before any
  test did.
- A three.js SkinnedMesh works in this WebGPU pipeline (shadows, the mirror pass, ambient occlusion, MSAA) with
  every bone placed by hand on the CPU each frame.
- A page whose clock is replaced for frame-by-frame capture reports every timing as zero. Measure costs in a
  normal run.

## Licence

The code is MIT licensed: see [LICENSE](LICENSE).

The baked data in the release was produced with Houdini Apprentice, which SideFX licenses for non-commercial use.
If you want to use simulation output commercially, rebuild it with a Houdini licence that allows that.

## More

- The write-up: [Meditations on Tech](https://meditations.metavert.io/) by Jon Radoff
- Live demos: [metavert.io/houdini-blender-threejs-webgpu.html](https://metavert.io/houdini-blender-threejs-webgpu.html)
