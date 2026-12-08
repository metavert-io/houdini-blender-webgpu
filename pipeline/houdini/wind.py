# wind — wind-tunnel sim around the Blender sculpture.  Run: tools/hy pipeline/houdini/wind.py
# Builds /obj/wind_tunnel: glTF import -> collider SDF -> Pyro Solver (dense smoke solve, velocity inflow,
# closed floor, open sides/outlet) -> resampled velocity + vorticity grid, and a sculpture SDF + gradient grid.
# Bakes N looping time slices of the velocity field and the SDF to web/public/data/wind/, saves hip/wind.hip.
import hou, numpy as np, json, os, time
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'web/public/data/wind'); os.makedirs(OUT, exist_ok=True)
SCRATCH = os.path.join(ROOT, 'cache/wind'); os.makedirs(SCRATCH, exist_ok=True)

U = 2.0                                   # free-stream speed (units / s), along +X
VOX = float(os.environ.get('WIND_VOX', 0.04))   # sim voxel size
BMIN, BMAX = (-3.0, 0.0, -2.0), (5.0, 4.0, 2.0)  # exported box (the sim container is a little larger)
RES = (128, 64, 64)                       # exported grid
N_SLICES, STRIDE, FIRST, FADE = 24, 4, 224, 6    # 24 slices, every 4th frame from frame 224; last 6 cross-fade into the pre-roll
VEL_RANGE, VORT_RANGE = 3.0, 24.0         # encoding ranges (deviation from free stream; |curl|)
SDF_MIN, SDF_MAX, SDF_RES, SDF_RANGE = (-0.8, 0.0, -0.8), (0.8, 3.0, 0.8), (64, 120, 64), 0.25

hou.hipFile.clear(suppress_save_prompt=True)
hou.setFps(24)
hou.playbar.setFrameRange(1, FIRST + N_SLICES * STRIDE); hou.playbar.setPlaybackRange(1, FIRST + N_SLICES * STRIDE)
geo = hou.node('/obj').createNode('geo', 'wind_tunnel')

def node(kind, nodename, *inputs, **parms):
    n = geo.createNode(kind, nodename)
    for i, src in enumerate(inputs):
        if src is not None: n.setInput(i, src)
    for k, v in parms.items():
        p = n.parm(k) or n.parmTuple(k)
        if p is None: raise RuntimeError('%s has no parm %s' % (kind, k))
        p.set(v)
    return n

def grid(name, field, rank, value, bmin, bmax, **kw):
    size = [b - a for a, b in zip(bmin, bmax)]; ctr = [(a + b) / 2 for a, b in zip(bmin, bmax)]
    n = node('volume', name, rank=rank, name=field, sizex=size[0], sizey=size[1], sizez=size[2], tx=ctr[0], ty=ctr[1], tz=ctr[2], **kw)
    for i, v in enumerate(value): n.parm('initialval%d' % (i + 1)).set(v)
    return n

# ------------------------------------------------------------------ sculpture in, collider out
sculpt = node('gltf::2.0', 'import_sculpture', gltffile=os.path.join(OUT, 'sculpture.glb'), importnodegeometryas='flattenedgeometry')
collider = node('vdbfrompolygons', 'collider_sdf', sculpt, voxelsize=VOX / 2, distancename='collision',
                exteriorbandvoxels=6, interiorbandvoxels=6, fillinterior=1)

# ------------------------------------------------------------------ wind sources (bigger than the container so it is filled edge to edge)
BIG0, BIG1 = (-6.0, -1.0, -4.0), (8.0, 7.0, 4.0)
air = grid('tunnel_air', 'density', 'scalar', (1,), BIG0, BIG1, uniformsamples='size', divsize=VOX * 4)
wind0 = grid('initial_wind', 'v', 'vector', (U, 0, 0), BIG0, BIG1, uniformsamples='size', divsize=VOX * 4)
inlet = grid('inlet_wind', 'v', 'vector', (U, 0, 0), BIG0, (BMIN[0], BIG1[1], BIG1[2]), uniformsamples='size', divsize=VOX * 4)
pick = node('switch', 'initial_then_inlet', wind0, inlet); pick.parm('input').setExpression('$F > 1')
merged = node('merge', 'merge_sources', air, pick)
tovdb = node('convertvdb', 'sources_to_vdb', merged, conversion='vdb')
src = node('vdbvectormerge', 'wind_vector', tovdb)

# ------------------------------------------------------------------ the solve
pyro = node('pyrosolver', 'wind_tunnel_solver', src, collider,
            solver='dense', divsize=VOX, substeps=2, clampsize=1, maxsizex=8.0, maxsizey=4.0, maxsizez=4.0, tx=1.0, ty=2.0, tz=0.0,
            resize_padding=0, col_type='volumevel', col_divsize=VOX / 2, closeystatus='below', closeyat=0.0,
            enable_buoyancy=0, enable_dissipation=0, addflamefield=0, adv_vel_reflect='single', numsources=2)
pyro.setParms({'source_voperator1': 'max', 'source_volume1': 'density', 'source_vfield1': 'density', 'source_rank1': 'scalar',
               'source_voperator2': 'copy', 'source_volume2': 'v', 'source_vfield2': 'vel', 'source_rank2': 'vector', 'source_vnormalize2': 0})

# ------------------------------------------------------------------ resample for export: velocity + |curl|
ex_wind = grid('export_grid_wind', 'wind', 'vector', (0, 0, 0), BMIN, BMAX, uniformsamples='nonsquare', divsx=RES[0], divsy=RES[1], divsz=RES[2])
ex_vort = grid('export_grid_vorticity', 'vort', 'scalar', (0,), BMIN, BMAX, uniformsamples='nonsquare', divsx=RES[0], divsy=RES[1], divsz=RES[2])
ex = node('merge', 'export_grids', ex_wind, ex_vort)
bake = node('volumewrangle', 'sample_velocity_and_curl', ex, pyro, snippet='''
// trilinear resample of the solver's face-centred velocity, and the curl by central differences
function vector vel(vector p) { return set(volumesample(1, "vel.x", p), volumesample(1, "vel.y", p), volumesample(1, "vel.z", p)); }
float h = %g;
v@wind = vel(@P);
vector dx = (vel(@P + set(h,0,0)) - vel(@P - set(h,0,0))) / (2*h);
vector dy = (vel(@P + set(0,h,0)) - vel(@P - set(0,h,0))) / (2*h);
vector dz = (vel(@P + set(0,0,h)) - vel(@P - set(0,0,h))) / (2*h);
f@vort = length(set(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x));
''' % (VOX * 1.5))
out_field = node('null', 'OUT_FIELD', bake)

# ------------------------------------------------------------------ sculpture SDF + gradient for particle collision in the browser
fine = node('vdbfrompolygons', 'sculpture_sdf_fine', sculpt, voxelsize=0.0125, distancename='surface', useworldspaceunits=1,
            exteriorband=0.45, interiorband=0.3, fillinterior=1)
sd_d = grid('sdf_grid_distance', 'sdf', 'scalar', (0,), SDF_MIN, SDF_MAX, uniformsamples='nonsquare', divsx=SDF_RES[0], divsy=SDF_RES[1], divsz=SDF_RES[2])
sd_g = grid('sdf_grid_gradient', 'grad', 'vector', (0, 0, 0), SDF_MIN, SDF_MAX, uniformsamples='nonsquare', divsx=SDF_RES[0], divsy=SDF_RES[1], divsz=SDF_RES[2])
sd = node('merge', 'sdf_grids', sd_d, sd_g)
sdbake = node('volumewrangle', 'sample_sdf_and_normal', sd, fine, snippet='''
f@sdf = volumesample(1, 0, @P);
v@grad = normalize(volumegradient(1, 0, @P));
''')
out_sdf = node('null', 'OUT_SDF', sdbake)

# ------------------------------------------------------------------ make the network readable
geo.layoutChildren()
def box(label, nodes, color):
    b = geo.createNetworkBox(); b.setComment(label); b.setColor(hou.Color(color))
    for n in nodes: b.addNode(n)
    b.fitAroundContents(); return b
box('1  Sculpture from Blender (glTF) -> collider', [sculpt, collider], (0.30, 0.34, 0.42))
box('2  Wind: whole tunnel on frame 1, then only the inlet slab', [air, wind0, inlet, pick, merged, tovdb, src], (0.25, 0.40, 0.45))
box('3  Pyro solve: dense, floor closed, sides and outlet open', [pyro], (0.55, 0.35, 0.20))
box('4  Bake: velocity + vorticity on a 128x64x64 grid', [ex_wind, ex_vort, ex, bake, out_field], (0.30, 0.45, 0.30))
box('5  Bake: sculpture SDF + normals for particle collision', [fine, sd_d, sd_g, sd, sdbake, out_sdf], (0.42, 0.32, 0.45))
note = geo.createStickyNote(); note.setText('WIND TUNNEL\nU = %g along +X. No smoke is rendered: the solver exists for its velocity field.\npipeline/houdini/wind.py bakes %d slices (every %d frames from frame %d) to web/public/data/wind.' % (U, N_SLICES, STRIDE, FIRST))
note.setSize(hou.Vector2(7, 1.6)); note.setPosition(geo.children()[0].position() + hou.Vector2(-9, 3))
out_field.setDisplayFlag(True); out_field.setRenderFlag(True)

# ------------------------------------------------------------------ bake helpers
def vols(n):
    d = {}
    for pr in n.geometry().prims():
        if isinstance(pr, hou.Volume):
            d[pr.attribValue('name')] = np.frombuffer(pr.allVoxelsAsString(), dtype=np.float32).reshape(pr.resolution()[::-1]).copy()   # [z, y, x]
    return d
def check(n):
    if n.errors(): raise RuntimeError('%s: %s' % (n.path(), n.errors()))
    if n.warnings(): print('  warning', n.name(), n.warnings())

# SDF (static)
hou.setFrame(1)
s = vols(out_sdf); check(sdbake); check(fine)
d = s['sdf']; nrm = np.stack([s['grad.x'], s['grad.y'], s['grad.z']], -1)
sdf8 = np.empty(d.shape + (4,), np.uint8)
sdf8[..., :3] = np.clip(nrm * 127.5 + 127.5, 0, 255).round()
sdf8[..., 3] = np.clip(d / SDF_RANGE * 127.5 + 127.5, 0, 255).round()
sdf8.tofile(os.path.join(OUT, 'sdf.bin'))
print('sdf', d.shape, 'min %.3f max %.3f' % (d.min(), d.max()))

# velocity slices
def encode(f):
    v = np.stack([f['wind.x'] - U, f['wind.y'], f['wind.z']], -1) / VEL_RANGE
    w = np.clip(f['vort'] / VORT_RANGE, 0, 1)
    o = np.empty(v.shape[:3] + (4,), np.float32)
    o[..., :3] = np.sign(v) * np.sqrt(np.clip(np.abs(v), 0, 1))       # signed square root: fine steps near the free stream
    o[..., 3] = np.sqrt(w) * 2 - 1
    return o
wanted = {FIRST + STRIDE * i: i for i in range(-FADE, N_SLICES)}
raw, t0, stats = {}, time.time(), []
for f in range(1, FIRST + STRIDE * (N_SLICES - 1) + 1):
    hou.setFrame(f)
    if f in wanted:
        fld = vols(out_field); check(pyro); check(bake)
        raw[wanted[f]] = encode(fld)
        stats.append((np.abs(fld['wind.x'] - U).max(), np.abs(fld['wind.y']).max(), np.abs(fld['wind.z']).max(), fld['vort'].max(), np.percentile(fld['vort'], 99)))
        print('frame %d slice %d  %.0fs  |dv|max %.2f %.2f %.2f  vort max %.1f p99 %.1f' % ((f, wanted[f], time.time() - t0) + stats[-1]), flush=True)
    else:
        pyro.cook()
        if f % 20 == 0: print('frame %d  %.0fs' % (f, time.time() - t0), flush=True)
    if f == 2:
        bb = [p for p in pyro.geometry().prims() if isinstance(p, hou.Volume)][0]
        print('container', bb.resolution(), bb.boundingBox(), flush=True)

out = np.empty((N_SLICES,) + raw[0].shape[:3] + (4,), np.uint8)
for i in range(N_SLICES):
    a = raw[i]
    j = i - (N_SLICES - FADE)
    if j >= 0:                                 # cross-fade the tail into the frames just before the loop start
        w = (j + 1) / (FADE + 1); a = a * (1 - w) + raw[i - N_SLICES] * w
    out[i] = np.clip(a * 127.5 + 127.5, 0, 255).round()
out.tofile(os.path.join(OUT, 'velocity.bin'))

meta = dict(U=U, fps=24, res=RES, bmin=BMIN, bmax=BMAX, slices=N_SLICES, sliceDt=STRIDE / 24.0,
            velRange=VEL_RANGE, vortRange=VORT_RANGE, encoding='rgba8: sign*sqrt(|(v-U)/velRange|), a = sqrt(|curl|/vortRange); slices stacked in z',
            sdf=dict(res=SDF_RES, bmin=SDF_MIN, bmax=SDF_MAX, range=SDF_RANGE, encoding='rgba8: normal*0.5+0.5, a = d/range*0.5+0.5'),
            simVoxel=VOX, houdini=hou.applicationVersionString())
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)

# quick-look: mid-span vorticity of 4 slices (scratch only)
row = np.concatenate([out[i][RES[2] // 2, ::-1, :, 3] for i in (0, 8, 16, 23)], 0)
Image.fromarray(row).save(os.path.join(SCRATCH, 'vorticity_check.png'))
row = np.concatenate([out[i][::-1, int(RES[1] * 1.5 / 4), :, 3] for i in (0, 8, 16, 23)], 0)
Image.fromarray(row).save(os.path.join(SCRATCH, 'vorticity_check_top.png'))

hou.setFrame(FIRST)
os.makedirs(os.path.join(ROOT, 'hip'), exist_ok=True)
hou.hipFile.save(os.path.join(ROOT, 'hip/wind.hip'))
print('saved', hou.hipFile.path(), '| velocity.bin %.1f MB' % (out.nbytes / 1e6))
