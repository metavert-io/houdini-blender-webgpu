# Houdini × Blender × three.js WebGPU

Five physics simulations with millions of moving parts, playing live in a web browser. An AI coding agent
([Claude Code](https://www.anthropic.com/claude-code)) wrote every Houdini network and every Blender scene as a
script, and nobody opened either application's interface. No generative video is involved: what you see is
simulated, baked to compact files, and played back on your own GPU.

**▶ Try the live demos: [metavert.io/houdini-blender-threejs-webgpu.html](https://metavert.io/houdini-blender-threejs-webgpu.html)**
(needs WebGPU: current Chrome or Edge, or Safari 26 and later)

https://github.com/user-attachments/assets/d302e08d-50ca-4ac7-a72e-67a2797cd97f

The 60-second reel above was captured frame by frame from the running pages.

| | Demo | Houdini | Blender | Browser |
|---|---|---|---|---|
| <a href="https://metavert.io/assets/houdini-webgpu/wind.html"><img src="docs/images/wind.jpg" alt="Wind" width="240"></a> | **[Baked wind, live particles](https://metavert.io/assets/houdini-webgpu/wind.html)** | Pyro solve past a sculpture; the velocity field is baked to a 3D texture | Sculpture and plinth, baked shadowing | 1.5 million particles carried through the field by a compute shader |
| <a href="https://metavert.io/assets/houdini-webgpu/destruction.html"><img src="docs/images/destruction.jpg" alt="Destruction" width="240"></a> | **[Scrubbable destruction](https://metavert.io/assets/houdini-webgpu/destruction.html)** | Fracture and Bullet rigid bodies; 4,369 pieces baked frame by frame | A Doric temple porch of 359 stones | The vertex shader places every piece, so time is a slider that runs both ways |
| <a href="https://metavert.io/assets/houdini-webgpu/growth.html"><img src="docs/images/growth.jpg" alt="Growth" width="240"></a> | **[Something that grows](https://metavert.io/assets/houdini-webgpu/growth.html)** | Thousands of shortest paths over a surface, merging like rivers, with arrival times | Sculpture, blossom and plinth | Tube geometry revealed by arrival time, with depth of field and bloom |
| <a href="https://metavert.io/assets/houdini-webgpu/erosion.html"><img src="docs/images/erosion.jpg" alt="Erosion" width="240"></a> | **[Eroded world](https://metavert.io/assets/houdini-webgpu/erosion.html)** | Hydraulic and thermal erosion of a heightfield, plus a flow field | Golden-hour light baked in Cycles; 158,000 trees scattered from Houdini's maps | Half a million raindrops follow the flow field into rivers and lakes |
| <a href="https://metavert.io/assets/houdini-webgpu/sand.html"><img src="docs/images/sand.jpg" alt="Sand" width="240"></a> | **[Sand figure](https://metavert.io/assets/houdini-webgpu/sand.html)** | A figure filled with 126,000 material points and collapsed with the MPM solver | The standing figure, built from a skeleton | About a million grains, lit and shadowed live; drag through them |

## How it works

![The pipeline: Claude Code writes scripts for Blender, Houdini and the browser page](docs/images/pipeline.png)

Each demo follows the same three steps, and each step is a file in this repository:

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

## Run it

### Quick start: the pages, with the baked data (no Houdini or Blender needed)

You need Node 20.19 or later and a browser with WebGPU.

```sh
git clone https://github.com/metavert-io/houdini-blender-webgpu
cd houdini-blender-webgpu
tools/fetch-data.sh              # 65 MB download, about 200 MB unpacked into web/public/data
cd web && npm install && npm run dev
```

Open http://127.0.0.1:4390/ for the index, or `/wind.html`, `/destruction.html`, `/growth.html`, `/erosion.html`,
`/sand.html`. The sliders in each page's panel are the interesting part.

Useful URL switches: `?shot` hides the panel and page furniture, `?t=<seconds>` freezes time.

### Full rebuild: bake everything yourself

You need:

- **Houdini 22** (the free [Apprentice](https://www.sidefx.com/products/houdini-apprentice/) edition is enough;
  these bakes were made with 22.0.508)
- **Blender 5.3**

```sh
tools/bake.sh                    # all five, or name some: tools/bake.sh growth sand
```

`tools/bake.sh` runs the two scripts of each demo in the order they need. Four demos go Blender → Houdini (Houdini
simulates Blender's model). Erosion goes Houdini → Blender, because Blender lights and scatters trees on the terrain
Houdini eroded. By hand it is the same thing:

```sh
tools/bl pipeline/blender/destruction.py     # the temple, as glTF in cache/
tools/hy pipeline/houdini/destruction.py     # fracture, simulate, bake to web/public/data/destruction/
```

`tools/hy` and `tools/bl` are thin launchers for headless Houdini and Blender. They find the usual install
locations; if yours differ, set `HOUDINI_RESOURCES` (the folder holding `houdini_setup`) or `BLENDER` (the
executable).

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

A full rebuild is mostly solver time. Expect the simulations to differ in fine detail from the published bakes
between Houdini builds.

### Check a page from the command line

```sh
cd web && npx playwright install chromium     # once
node tools/shot.mjs http://127.0.0.1:4390/sand.html sand.png 9000
```

This saves a screenshot and prints the page's state, including `fps`. The Chromium flags in the script select
Metal, so on Linux or Windows change `--use-angle=metal` to suit your GPU.

## What's here

```
pipeline/blender/   five Blender scripts (models, lighting, scatter)
pipeline/houdini/   five Houdini scripts (networks, solvers, bakes)
web/                the pages: one HTML and one module per demo, shared shell, index
web/public/data/    baked data (fetched or rebuilt; not in git)
tools/              hy, bl, bake.sh, fetch-data.sh, shot.mjs, loadtest.mjs
docs/images/        the pictures in this README
```

Things the agent learned that may save you time:

- Houdini Apprentice blocks Alembic export. The bakes here are written straight from Python with numpy instead,
  which turned out simpler anyway.
- In three.js 0.187 the post-processing class for WebGPU is `THREE.RenderPipeline`.
- Driving every animation from one clock (`window.__demo.seek(t)` gives the same picture every time) is what makes
  scrubbing, screenshots and frame-accurate video capture possible.

## Licence

The code is MIT licensed: see [LICENSE](LICENSE).

The baked data in the release was produced with Houdini Apprentice, which SideFX licenses for non-commercial use.
If you want to use simulation output commercially, rebuild it with a Houdini licence that allows that.

## More

- The write-up: [Meditations on Tech](https://meditations.metavert.io/) by Jon Radoff
- Live demos: [metavert.io/houdini-blender-threejs-webgpu.html](https://metavert.io/houdini-blender-threejs-webgpu.html)
