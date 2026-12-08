# Sand figure — Houdini side.  Run: tools/hy pipeline/houdini/sand.py [--sep 0.0074] [--frames 150] [--step 2]
#
# Fills the Blender figure (cache/sand/figure.glb) with MPM material points (sand preset), pins every grain to its
# rest position, and lets a noisy release front sweep diagonally through the body (downwind side and feet first,
# head and the upwind shoulder last).  Released grains are ordinary dry MPM sand: they fall, are carried by a gust,
# and pile up on the ground plane.  The MPM solver (OpenCL) does all of the granular motion.
#
# Bakes web/public/data/sand/: positions.bin (uint16 xyz per particle per baked frame, stable id order),
# normal.bin (int8 rest normal xyz + uint8 depth below the surface), release.bin (uint8 release order), meta.json.
# Saves hip/sand.hip.
import hou, os, sys, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
SEP = arg('--sep', 0.0074)            # particle separation (m): 0.0074 -> ~126k grains in the 0.052 m^3 figure
FRAMES = arg('--frames', 150, int)    # simulated frames at 24 fps
STEP = arg('--step', 2, int)          # bake every STEP-th frame (the page interpolates)
TAG = arg('--tag', '', str)           # optional suffix for test bakes (writes to cache/sand/bake<tag>/ instead)
FPS = 24
REL0, REL1 = 6.0, 98.0                # first / last release frame
WIND, TURB, DRAG = arg('--wind', 2.8), arg('--turb', 2.6), arg('--drag', 2.6)   # gust speed (m/s), turbulence, drag (1/s)
ESTIFF = arg('--e', 1.7685)           # stiffness mantissa (x10^6): 10x softer than the preset, ~3x fewer substeps
GLB = os.path.join(ROOT, 'cache', 'sand', 'figure.glb')
OUT = os.path.join(ROOT, 'web', 'public', 'data', 'sand') if not TAG else os.path.join(ROOT, 'cache', 'sand', 'bake' + TAG)
HIP = os.path.join(ROOT, 'hip', 'sand.hip')
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(HIP), exist_ok=True)

hou.hipFile.clear(suppress_save_prompt=True)
hou.setFps(FPS)
hou.playbar.setFrameRange(1, FRAMES); hou.playbar.setPlaybackRange(1, FRAMES)
print('[sand] OpenCL device:', hou.hscriptExpression('ocldeviceinfo("CL_DEVICE_NAME")'),
      '| type', hou.hscriptExpression('ocldeviceinfo("CL_DEVICE_TYPE")'), '(4 = GPU, 2 = CPU)')

def check(node):
    e, w = node.errors(), node.warnings()
    if e: print('[sand] ERROR', node.path(), e)
    if w: print('[sand] warn ', node.path(), w)
    return not e

geo = hou.node('/obj').createNode('geo', 'sand_figure')

# ------------------------------------------------------------------ 1. the figure from Blender
imp = geo.createNode('gltf::2.0', 'import_blender_figure')
imp.parm('gltffile').set(GLB)
imp.parm('importnodegeometryas').set('flattenedgeometry')
imp.parm('enablematerialimport').set(0)

clean = geo.createNode('attribdelete', 'strip_gltf_attribs')
clean.setInput(0, imp)
clean.parm('ptdel').set('* ^P'); clean.parm('vtxdel').set('*'); clean.parm('primdel').set('*'); clean.parm('dtldel').set('*')

sdf = geo.createNode('vdbfrompolygons', 'figure_sdf')
sdf.setInput(0, clean)
sdf.parm('voxelsize').set(0.008)
for p in ('exteriorband', 'interiorband'):
    if sdf.parm(p): sdf.parm(p).set(8)
if sdf.parm('fillinterior'): sdf.parm('fillinterior').set(1)

# ------------------------------------------------------------------ 2. MPM setup
cont = geo.createNode('mpmcontainer', 'mpm_container')
cont.parm('particlesep').set(SEP)
cont.parm('gridscale').set(2.0)
cont.parmTuple('size').set((9.0, 4.0, 6.0))
cont.parmTuple('center').set((1.5, 2.0, 0.0))
cont.parm('friction').set(1.0)

src = geo.createNode('mpmsource', 'fill_with_sand')
src.setInput(0, clean); src.setInput(1, cont)
src.parm('materialpreset').set('sidefx::recipe::sop/mpmsource::material_sand')   # applies the Sand recipe
src.parm('materialpreset').pressButton()
assert src.parm('materialtype').evalAsString() == 'sandy', 'sand preset did not apply'
src.parm('sandfrictionangle').set(36.0)
src.parm('e').set(ESTIFF); src.parm('eexp').set('6')
src.parm('relaxpoints').set(1); src.parm('relaxiterations').set(20)
src.parm('enablepinconstraint').set(1)        # every grain starts pinned to the statue
src.parm('initpinvalue').set(1)
print('[sand] sand preset: density', src.parm('density').eval(), 'E', src.parm('e').eval(), 'x10^', src.parm('eexp').evalAsString(),
      'nu', src.parm('nu').eval(), 'friction angle', src.parm('sandfrictionangle').eval())

# rest position, surface normal and depth for the page; release frame for the collapse
rest = geo.createNode('attribwrangle', 'rest_normal_depth')
rest.setInput(0, src); rest.setInput(1, sdf)
rest.parm('snippet').set('''// rest pose data used by the web page (and by the release schedule below)
v@rest = @P;
v@restN = normalize(volumegradient(1, 0, @P));
f@depth = max(0, -volumesample(1, 0, @P));
''')

score = geo.createNode('attribwrangle', 'release_score')
score.setInput(0, rest)
score.parm('snippet').set('''// Which grains let go first?  A noisy front sweeps diagonally through the figure:
// the downwind (+X) side and the feet score low (go first), the head and the upwind shoulder score high.
vector bmin = getbbox_min(0), bmax = getbbox_max(0);
float h    = fit(@P.y, bmin.y, bmax.y, 0, 1);
float side = fit(@P.x, bmin.x, bmax.x, 1, 0);
float big  = noise(@P * 2.3 + {7.1, 3.3, 1.7});          // large lobes: whole limbs go at once
float mid  = noise(@P * 7.0 + {2.0, 9.0, 4.0});          // ragged edge
float fine = rand(@ptnum);                                // grain-level fuzz so the front is a spray, not a cut
float skin = clamp(f@depth / 0.05, 0, 1);                 // the surface erodes a little before the core
f@score = 0.62 * h + 0.34 * side + 0.58 * (big - 0.5) + 0.20 * (mid - 0.5) + 0.09 * fine + 0.07 * skin;
''')

order = geo.createNode('sort', 'order_by_score')
order.setInput(0, score)
order.parm('ptsort').set('attribute'); order.parm('pointattrib').set('score')

sched = geo.createNode('attribwrangle', 'release_schedule')
sched.setInput(0, order)
sched.parm('snippet').set(f'''// rank -> release frame: a trickle at first, a steady stream, and the last few percent (the head) linger
float u = float(@ptnum) / max(1, npoints(0) - 1);
float e = 0.25 * pow(u, 0.6) + 0.55 * u + 0.20 * pow(u, 3.0);
f@release = fit01(e, {REL0}, {REL1});
''')

solver = geo.createNode('mpmsolver', 'mpm_solver')
solver.setInput(0, sched); solver.setInput(2, cont)
solver.parmTuple('gravity').set((0, -9.81, 0))
solver.parm('airdrag').set(0.0)       # the wind is applied per grain in the dive target instead (see wind_gust)
solver.parm('groundactive').set(1)
solver.parm('groundfriction').set(1.0)
solver.parm('staticmaterials').set(1)
solver.parm('pointextraattributes').set('rest restN depth release')
solver.parm('cachemaxsize').set(12000)
for p in ('exportorient', 'exportjp', 'exportje', 'exportage', 'exportsourcename', 'exportsleepdelay'):
    solver.parm(p).set(0)

# inside the solver's dive target: release the pins on schedule, and give the freed grains a turbulent gust
dive = solver.node('dopnet1/dive_target')
unpin = dive.createNode('popwrangle', 'release_pins')
unpin.parm('snippet').set('''// grains are pinned (pintoanimation = 1) until the release front reaches them
if (i@pintoanimation == 1 && @Frame >= f@release) i@pintoanimation = 0;
''')
gust = dive.createNode('popwrangle', 'wind_gust')
gust.setInput(0, unpin)
gust.parm('snippet').set(f'''// Freed, airborne grains are dragged toward a gusting, curling wind blowing along +X.
// Every grain has its own drag (fine dust is carried far, coarse grains drop almost straight down), the wind
// arrives in pulses, and it fades near the ground so the pile can settle; it dies away late in the shot.
if (i@pintoanimation == 0) {{
    float air   = smooth(0.05, 0.40, @P.y);
    float env   = smooth(0, 18, @Frame) * (1 - smooth({REL1} + 6, {REL1} + 30, @Frame));
    float pulse = 0.30 + 1.9 * pow(noise(set(@Time * 2.3 - @P.x * 0.5, @P.y * 0.7, 3.1)), 1.6);
    vector wind = set({WIND} * pulse, 0.2, 0.0);
    wind += curlnoise(@P * 1.3 + set(@Time * 0.8, 0, @Time * 0.3)) * {TURB};
    wind += curlnoise(@P * 4.1 + set(0, @Time * 1.7, 0)) * {TURB} * 0.45;
    float grain = rand(@ptnum * 1.371 + 0.5);
    float drag  = {DRAG} * fit01(grain * grain, 0.25, 2.2);
    float k = 1 - exp(-drag * @TimeInc);
    v@v += (wind * env - v@v) * k * air * env;
}}
''')
limit = dive.createNode('popwrangle', 'speed_limit')
limit.setInput(0, gust)
limit.parm('snippet').set('''// safety net: no grain may leave faster than a fall from twice the figure's height
float sp = length(v@v);
if (sp > 8.0) v@v *= 8.0 / sp;
''')
dive.node('PARTICLES').setInput(0, limit)
dive.layoutChildren()

out = geo.createNode('null', 'OUT_sand')
out.setInput(0, solver)
out.setDisplayFlag(True); out.setRenderFlag(True)
geo.layoutChildren()
hou.node('/obj').layoutChildren()

# ------------------------------------------------------------------ 3. simulate + bake
hou.setFrame(1)
g0 = sched.geometry(); check(src); check(rest); check(score); check(order); check(sched)
N0 = len(g0.iterPoints())
print(f'[sand] source: {N0} material points at separation {SEP}')

frames = list(range(1, FRAMES + 1, STEP))
bake = None; ids0 = None
lo = np.array([-1.2, -0.02, -1.6], np.float32); hi = np.array([4.8, 1.98, 1.6], np.float32)   # quantisation box
t0 = time.time()
for f in range(1, FRAMES + 1):
    hou.setFrame(f)
    g = out.geometry()
    if f == 1:
        if not check(solver): sys.exit(1)
        print('[sand] solver point attribs:', [a.name() for a in g.pointAttribs()])
    if f not in frames: continue
    P = np.array(g.pointFloatAttribValues('P'), np.float32).reshape(-1, 3)
    ids = np.array(g.pointIntAttribValues('id'), np.int64)
    order = np.argsort(ids, kind='stable')
    if bake is None:
        ids0 = ids[order]; N = len(ids0)
        bake = np.zeros((len(frames), N, 3), np.uint16)
        restP = np.array(g.pointFloatAttribValues('rest'), np.float32).reshape(-1, 3)[order]
        restN = np.array(g.pointFloatAttribValues('restN'), np.float32).reshape(-1, 3)[order]
        depth = np.array(g.pointFloatAttribValues('depth'), np.float32)[order]
        release = np.array(g.pointFloatAttribValues('release'), np.float32)[order]
    assert len(ids) == len(ids0) and np.array_equal(ids[order], ids0), f'particle set changed at frame {f}'
    P = P[order]
    if not np.isfinite(P).all(): print('[sand] non-finite positions at frame', f); sys.exit(1)
    oob = ((P < lo) | (P > hi)).any(axis=1).sum()
    q = np.clip((P - lo) / (hi - lo), 0, 1) * 65535.0 + 0.5
    bake[frames.index(f)] = q.astype(np.uint16)
    pinned = int(np.sum(np.array(g.pointIntAttribValues('pintoanimation')))) if g.findPointAttrib('pintoanimation') else -1
    if frames.index(f) % 6 == 0 or f == frames[-1]:
        sub = g.attribValue('substepcount') if g.findGlobalAttrib('substepcount') else '?'
        print(f'[sand] frame {f:4d}  pinned {pinned:7d}  out-of-box {oob}  substeps {sub}  x[{P[:,0].min():.2f},{P[:,0].max():.2f}] '
              f'ymax {P[:,1].max():.2f}  {time.time()-t0:6.1f}s', flush=True)
check(solver)
print(f'[sand] simulated {FRAMES} frames in {time.time()-t0:.1f}s; baked {len(frames)} frames x {N} particles')

# A handful of isolated material points get kicked into the air by the solver after landing (a known MPM artefact
# for lone particles).  Any particle that jumps upward faster than 3 m/s is held where it was from then on.
yq = bake[:, :, 1].astype(np.int32)
jump = (np.diff(yq, axis=0) * (hi[1] - lo[1]) / 65535.0) > 3.0 * STEP / FPS
strays = np.nonzero(jump.any(axis=0))[0]
for i in strays:
    k = int(np.argmax(jump[:, i]))
    bake[k + 1:, i] = bake[k, i]
print(f'[sand] held {len(strays)} stray particles (of {N}) in place after an upward kick')

bake.tofile(os.path.join(OUT, 'positions.bin'))
nq = np.zeros((N, 4), np.int8)
nq[:, :3] = np.clip(np.round(restN * 127), -127, 127)
nq[:, 3] = (np.clip(depth / 0.12, 0, 1) * 255).astype(np.uint8).view(np.int8)
nq.tofile(os.path.join(OUT, 'normal.bin'))
rq = (np.clip((release - REL0) / (REL1 - REL0), 0, 1) * 255 + 0.5).astype(np.uint8)
rq.tofile(os.path.join(OUT, 'release.bin'))
meta = dict(count=int(N), frames=len(frames), fps=FPS, frameStep=STEP, simFrames=FRAMES, particleSep=SEP,
            boxMin=lo.tolist(), boxMax=hi.tolist(), releaseFrames=[REL0, REL1],
            restFrame=0, solver='Houdini 22 MPM (sand preset), OpenCL device type ' + str(hou.hscriptExpression('ocldeviceinfo("CL_DEVICE_TYPE")')),
            files=dict(positions='positions.bin uint16 [frames][count][3]', normal='normal.bin int8 [count][nx,ny,nz] + uint8 depth/0.12m',
                       release='release.bin uint8 [count]'))
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print(f'[sand] wrote {OUT}: {size/1e6:.1f} MB')

if not TAG:
    hou.setFrame(1)
    hou.hipFile.save(HIP)
    print('[sand] saved', HIP)
