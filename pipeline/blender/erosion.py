# Eroded world — Blender side.  Run:  tools/bl pipeline/blender/erosion.py [-- --fast] [-- --scatter-only]
#
# 1. Builds the Houdini height field as a real mesh and bakes golden-hour light with Cycles:
#      sunvis  : soft sun shadow visibility (2048^2)          -> light_sun.bin  (r8)
#      ambient : sky light with occlusion + bounced sunlight   -> light_amb.bin  (rgba8, sqrt-encoded rgb, a = forest cover)
# 2. Models low-poly conifers and boulders, exports them as assets.glb.
# 3. Scatters them from Houdini's masks (trees on gentle low ground, none on scree / snow / river beds; boulders on scree)
#    -> trees.bin / rocks.bin  (float32 x,y,z,scale,rotY,tint per instance, three.js axes, scene units).
# Saves blend/erosion.blend.
import bpy, bmesh, sys, os, json, math, time
import numpy as np
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(ROOT, 'web/public/data/erosion')
CACHE = os.path.join(ROOT, 'cache/erosion')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
FAST = '--fast' in ARGS
SCATTER_ONLY = '--scatter-only' in ARGS
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)

U = 0.01                                   # scene units per metre (same as the web page)
SUN_AZ, SUN_EL = 172.0, 17.0               # degrees; azimuth measured from +x toward +z (three.js axes)
SUN_COLOR = (1.0, 0.66, 0.36)              # golden hour
SUN_ANGLE = 3.2                            # degrees: wider than the real sun for long soft penumbrae
SKY_FILL = 0.19                            # open-sky irradiance as a fraction of the sun's (normal incidence)
ALBEDO = (0.30, 0.25, 0.19)                # average ground colour, tints the bounce light
BOUNCE_GAIN = 1.6                          # artistic: a little more warm fill in the shadows than the physical bounce

meta = json.load(open(os.path.join(OUT, 'meta.json')))
N, SIZE, SEA = meta['res'], meta['size'], meta['sea']
H = np.fromfile(os.path.join(OUT, 'height.bin'), '<u2').reshape(N, N).astype(np.float32) / 65535 * (meta['hmax'] - meta['hmin']) + meta['hmin']
Lyr = np.load(os.path.join(CACHE, 'layers.npz'))

def to_blender(x, y, z): return (x, -z, y)          # three.js (y up) -> Blender (z up)
a, e = math.radians(SUN_AZ), math.radians(SUN_EL)
sun3 = (math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a))
sunB = Vector(to_blender(*sun3))

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'; prefs.get_devices()
for d in prefs.devices: d.use = d.type == 'METAL'
scene.cycles.device = 'GPU'

def half(a): return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))

def terrain_mesh(name, h):
    n = h.shape[0]; step = SIZE / n
    c = (np.arange(n) + 0.5) * step - SIZE / 2
    X, Z = np.meshgrid(c, c)                                        # row = z, col = x
    co = np.stack([X * U, -Z * U, np.maximum(h, SEA - 40) * U], -1).reshape(-1, 3).astype(np.float32)
    r, cc = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
    i0 = (r * n + cc).ravel()
    quads = np.stack([i0, i0 + n, i0 + n + 1, i0 + 1], -1).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    me.loops.add(quads.size); me.loops.foreach_set('vertex_index', quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set('loop_start', np.arange(len(quads), dtype=np.int32) * 4)
    me.polygons.foreach_set('loop_total', np.full(len(quads), 4, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(quads), dtype=bool))
    uvv = np.stack([(X + SIZE / 2) / SIZE, (Z + SIZE / 2) / SIZE], -1).reshape(-1, 2).astype(np.float32)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uvv[quads.ravel()].ravel())
    me.update(); me.validate()
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    return ob

terrain = terrain_mesh('terrain', half(H))
log('terrain mesh', len(terrain.data.vertices), 'verts')

sun_data = bpy.data.lights.new('sun', 'SUN'); sun_data.energy = 3.0; sun_data.color = SUN_COLOR; sun_data.angle = math.radians(SUN_ANGLE)
sun = bpy.data.objects.new('sun', sun_data); scene.collection.objects.link(sun)
sun.rotation_euler = sunB.to_track_quat('Z', 'Y').to_euler(); sun.location = sunB * 60

world = bpy.data.worlds.new('golden_hour_sky'); scene.world = world; world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links
sky = wn.new('ShaderNodeTexSky'); sky.sky_type = 'MULTIPLE_SCATTERING'
sky.sun_elevation = math.radians(SUN_EL); sky.sun_rotation = math.atan2(sunB.x, sunB.y); sky.sun_disc = False
bg = wn['Background']; wl.new(sky.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 0.4

mat = bpy.data.materials.new('terrain_bake'); mat.use_nodes = True
nt = mat.node_tree; nodes = nt.nodes; links = nt.links
for nd in list(nodes): nodes.remove(nd)
outn = nodes.new('ShaderNodeOutputMaterial'); bsdf = nodes.new('ShaderNodeBsdfDiffuse'); bsdf.inputs['Color'].default_value = (*ALBEDO, 1)
links.new(bsdf.outputs[0], outn.inputs[0])
to_sun = nodes.new('ShaderNodeCombineXYZ'); to_sun.label = 'normal toward sun (shadow-only bake)'
for i in range(3): to_sun.inputs[i].default_value = sunB[i]
terrain.data.materials.append(mat)

def bake(name, res, samples, direct, indirect, normal_to_sun=False, sun_on=True, bounces=3):
    img = bpy.data.images.new(name, res, res, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    tex = nodes.new('ShaderNodeTexImage'); tex.image = img; tex.label = name
    for nd in nodes: nd.select = False
    tex.select = True; nodes.active = tex
    for l in list(bsdf.inputs['Normal'].links): links.remove(l)
    if normal_to_sun: links.new(to_sun.outputs[0], bsdf.inputs['Normal'])
    sun.hide_render = not sun_on
    scene.cycles.samples = samples; scene.cycles.max_bounces = bounces; scene.cycles.diffuse_bounces = bounces
    scene.cycles.use_denoising = False
    b = scene.render.bake; b.use_pass_direct = direct; b.use_pass_indirect = indirect; b.use_pass_color = False
    b.margin = 2; b.use_clear = True; b.target = 'IMAGE_TEXTURES'
    bpy.context.view_layer.objects.active = terrain
    for o in scene.objects: o.select_set(o is terrain)
    t = time.time(); bpy.ops.object.bake(type='DIFFUSE')
    px = np.empty(res * res * 4, dtype=np.float32); img.pixels.foreach_get(px)
    log('baked', name, res, 'px', samples, 'spp', '%.1fs' % (time.time() - t))
    return px.reshape(res, res, 4)[..., :3]                      # row 0 = v 0 = z min: same layout as Houdini's layers

def blur(a, n=1):
    for _ in range(n):
        a = (np.roll(a, 1, 0) + np.roll(a, -1, 0) + 2 * a) / 4; a = (np.roll(a, 1, 1) + np.roll(a, -1, 1) + 2 * a) / 4
    return a
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lum(c): return c @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
def u8(a): return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)

light = {}
SUN_E = sun_data.energy / math.pi                                 # what the diffuse bake pass returns for unshadowed sun at normal incidence
if not SCATTER_ONLY:
    RS, RA = (1024, 512) if FAST else (2048, 1024)
    # 1. Sun visibility only: every shading normal temporarily points at the sun, so N.L = 1 and the bake holds
    #    nothing but the soft shadow (the page multiplies by N.L from the full-resolution normal map).
    me = terrain.data
    me.normals_split_custom_set_from_vertices([tuple(sunB)] * len(me.vertices)); me.update()
    bg.inputs[1].default_value = 0.0
    vis = lum(bake('sun_visibility', RS, 24 if FAST else 64, True, False)) / (SUN_E * lum(np.array(SUN_COLOR, dtype=np.float32)))
    vis = np.clip(blur(vis, 1), 0, 1)
    bpy.context.view_layer.objects.active = terrain; bpy.ops.mesh.customdata_custom_splitnormals_clear()
    # 2. Sky light with occlusion (sun lamp off). Measure the open-sky level and set the world strength so the
    #    sky is SKY_FILL of the sun; then 3. bounce light (indirect only) with sun and sky in the same units.
    bg.inputs[1].default_value = 0.4
    skyd = bake('sky_direct', RA, 48 if FAST else 256, True, False, sun_on=False)
    open_sky = float(np.percentile(lum(skyd), 99.0)); k = SKY_FILL * SUN_E * lum(np.array(SUN_COLOR, dtype=np.float32)) / open_sky
    bg.inputs[1].default_value = 0.4 * k; skyd *= k
    bounce = bake('bounce_indirect', RA, 48 if FAST else 256, False, True)
    skyd = np.stack([blur(skyd[..., i], 2) for i in range(3)], -1); bounce = np.stack([blur(bounce[..., i], 3) for i in range(3)], -1)
    amb = (skyd + BOUNCE_GAIN * bounce) / SUN_E                   # in units where unshadowed sun = SUN_COLOR
    amb_max = float(np.percentile(amb, 99.95))
    light = dict(sun_dir=sun3, sun_color=SUN_COLOR, sun_az=SUN_AZ, sun_el=SUN_EL, amb_max=amb_max, sun_res=RS, amb_res=RA,
                 sky_fill=SKY_FILL, open_sky_rgb=[float(v) for v in np.percentile(skyd.reshape(-1, 3), 99, axis=0)])
    u8(vis).tofile(os.path.join(OUT, 'light_sun.bin'))
    np.save(os.path.join(CACHE, 'amb.npy'), amb)
    log('open sky', open_sky, 'world strength', 0.4 * k, 'amb max', amb_max, 'bounce/sun mean', bounce.mean(0).mean(0) / SUN_E, 'shadowed fraction', float((vis < 0.5).mean()))
    try:
        for nm, arr in (('bake_vis', np.stack([vis] * 3, -1)), ('bake_amb', np.sqrt(np.clip(amb / amb_max, 0, 1)))):
            im = bpy.data.images.new(nm, arr.shape[1], arr.shape[0]); p = np.ones((*arr.shape[:2], 4), np.float32); p[..., :3] = arr
            im.pixels.foreach_set(p[::-1].ravel()); im.filepath_raw = os.path.join(CACHE, nm + '.png'); im.file_format = 'PNG'; im.save()   # flipped: north (z min) at top like the Houdini previews
    except Exception as ex: log('preview save failed', ex)
else:
    light = json.load(open(os.path.join(OUT, 'light.json')))
    amb = np.load(os.path.join(CACHE, 'amb.npy')); amb_max = light['amb_max']

# ------------------------------------------------------------------ assets
def new_obj(name, bm, smooth=False):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob); return ob

def conifer(name, tiers, seg, seed):
    rng = np.random.default_rng(seed); bm = bmesh.new()
    z0 = 0.16
    for k in range(tiers):                                        # stacked, slightly drooping cones; unit height overall
        f = k / tiers
        r = 0.30 * (1 - f * 0.72) * (1 + rng.uniform(-0.08, 0.08)); hgt = (1 - z0) / tiers * 1.75
        zc = z0 + (1 - z0) * f
        geom = bmesh.ops.create_cone(bm, cap_ends=False, segments=seg, radius1=r, radius2=0.0, depth=hgt)
        ang = rng.uniform(0, 6.28)
        for v in geom['verts']:
            x, y = v.co.x, v.co.y
            v.co.x = x * math.cos(ang) - y * math.sin(ang); v.co.y = x * math.sin(ang) + y * math.cos(ang)
            v.co.z = min(v.co.z + hgt / 2 + zc, 1.0) - (0.05 if abs(v.co.z + hgt / 2) < 1e-4 else 0)
    geom = bmesh.ops.create_cone(bm, cap_ends=False, segments=3, radius1=0.04, radius2=0.03, depth=z0 + 0.05)
    for v in geom['verts']: v.co.z += (z0 + 0.05) / 2
    return new_obj(name, bm)

def boulder(name, seed):
    rng = np.random.default_rng(seed); bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
    sq = Vector((1, rng.uniform(0.7, 1.0), rng.uniform(0.5, 0.75)))
    for v in bm.verts:
        v.co = Vector((v.co.x * sq.x, v.co.y * sq.y, v.co.z * sq.z)) * rng.uniform(0.78, 1.15); v.co.z += 0.18
    return new_obj(name, bm)

assets = [conifer('conifer_a', 3, 6, 1), conifer('conifer_b', 2, 5, 2), boulder('boulder_a', 3), boulder('boulder_b', 4)]
for i, ob in enumerate(assets): ob.location = (-46 + i * 1.5, -46, 0)
green = bpy.data.materials.new('conifer'); green.diffuse_color = (0.05, 0.12, 0.06, 1)
grey = bpy.data.materials.new('boulder'); grey.diffuse_color = (0.3, 0.28, 0.26, 1)
for ob in assets: ob.data.materials.append(green if 'conifer' in ob.name else grey)
for o in scene.objects: o.select_set(o in assets)
saved = [tuple(o.location) for o in assets]
for o in assets: o.location = (0, 0, 0)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'assets.glb'), export_format='GLB', use_selection=True, export_yup=True,
                          export_apply=True, export_materials='NONE', export_animations=False)
for o, l in zip(assets, saved): o.location = l
log('exported assets.glb', os.path.getsize(os.path.join(OUT, 'assets.glb')), 'bytes; tris', [sum(len(p.vertices) - 2 for p in o.data.polygons) for o in assets])

# ------------------------------------------------------------------ scatter from Houdini's masks
rng = np.random.default_rng(11)
def vnoise(n, cells, seed):                                       # smooth value noise by bicubic-ish upsampling
    r = np.random.default_rng(seed).random((cells + 3, cells + 3)).astype(np.float32)
    t = np.linspace(1, cells + 1, n, endpoint=False); i = t.astype(int); f = (t - i).astype(np.float32); f = f * f * (3 - 2 * f)
    rows = r[i] * (1 - f)[:, None] + r[i + 1] * f[:, None]
    return rows[:, i] * (1 - f)[None] + rows[:, i + 1] * f[None]

slope_deg = Lyr['slope'] * 75.0
debris01 = np.sqrt(np.clip(Lyr['debris'] / meta['debris_max'], 0, 1)); sediment01 = np.sqrt(np.clip(Lyr['sediment'] / meta['sediment_max'], 0, 1))
acc, lake, snow = Lyr['acc'], Lyr['lake'], Lyr['snow']
TREELINE = 560.0
clump = 0.6 * vnoise(N, 14, 5) + 0.3 * vnoise(N, 44, 6) + 0.1 * vnoise(N, 160, 7)
tree_p = (sstep(4, 14, H - SEA) * (1 - sstep(TREELINE - 240, TREELINE, H + 200 * (clump - 0.5)))      # low ground only, ragged treeline
          * (1 - sstep(24, 37, slope_deg))                                                             # gentle slopes
          * (1 - sstep(0.30, 0.52, blur(acc, 1)))                                                      # not in river beds
          * (1 - sstep(0.35, 0.7, debris01) * sstep(14, 26, slope_deg))                                # not on scree
          * (1 - sstep(0.55, 0.85, sediment01)) * (1 - sstep(0.02, 0.2, blur(lake, 2))) * (1 - snow)   # nor fresh fans, lakes, snow
          * sstep(0.36, 0.56, clump))                                                                  # forests and clearings
rock_p = (sstep(0.3, 0.7, debris01) * sstep(16, 28, slope_deg) * (1 - sstep(40, 52, slope_deg)) * sstep(6, 30, H - SEA) * (1 - sstep(0.4, 0.6, acc))
          + 0.25 * sstep(0.5, 0.9, sediment01) * sstep(6, 30, H - SEA))

def scatter(p, target, smin, smax, lift):
    k = target / p.sum(); pick = rng.random(p.shape) < p * k
    r, c = np.nonzero(pick); n = len(r)
    step = SIZE / N
    x = (c + rng.random(n)) * step - SIZE / 2; z = (r + rng.random(n)) * step - SIZE / 2
    s = (smin + (smax - smin) * rng.random(n) ** 1.6) * (0.75 + 0.5 * p[r, c])
    out = np.stack([x * U, (H[r, c] - lift) * U, z * U, s, rng.random(n) * 6.2832, rng.random(n)], -1).astype('<f4')
    return out, (r, c)

trees, (tr, tc) = scatter(tree_p, 60000 if FAST else 230000, 0.09, 0.20, 0.6)
rocks, _ = scatter(rock_p, 8000 if FAST else 26000, 0.03, 0.12, 0.4)
trees.tofile(os.path.join(OUT, 'trees.bin')); rocks.tofile(os.path.join(OUT, 'rocks.bin'))
cover = np.zeros((N // 2, N // 2), np.float32); np.add.at(cover, (tr // 2, tc // 2), 1.0)
cover = np.clip(blur(cover, 2) * 2.2, 0, 1)
log('scattered', len(trees), 'trees', len(rocks), 'rocks; forest cover', float(cover.mean()))

RA = amb.shape[0]
cov = cover if cover.shape[0] == RA else half(cover)
amb8 = np.dstack([u8(np.sqrt(np.clip(amb / amb_max, 0, 1))), u8(cov)])
amb8.tofile(os.path.join(OUT, 'light_amb.bin'))
light.update(trees=len(trees), rocks=len(rocks), treeline=TREELINE, blender=bpy.app.version_string,
             files=dict(light_sun='light_sun.bin r8 sun_res^2: soft sun visibility', light_amb='light_amb.bin rgba8 amb_res^2: sqrt(ambient/amb_max) rgb, forest cover a',
                        trees='trees.bin float32 x,y,z,scale,rotY,tint', rocks='rocks.bin float32 x,y,z,scale,rotY,tint', assets='assets.glb: conifer_a, conifer_b, boulder_a, boulder_b'))
json.dump(light, open(os.path.join(OUT, 'light.json'), 'w'), indent=1)

# ------------------------------------------------------------------ dress the .blend: instance the assets on point clouds
def instancer(name, inst, protos):
    for j, proto in enumerate(protos):
        sel = inst[j::len(protos)][:: (6 if name == 'forest' else 2)]          # a readable subset keeps the file small
        me = bpy.data.meshes.new('%s_points_%d' % (name, j)); me.vertices.add(len(sel))
        me.vertices.foreach_set('co', np.stack([sel[:, 0], -sel[:, 2], sel[:, 1]], -1).ravel())
        ob = bpy.data.objects.new('%s_%d' % (name, j), me); scene.collection.objects.link(ob)
        ob.instance_type = 'VERTS'
        dup = proto.copy(); scene.collection.objects.link(dup); dup.parent = ob; dup.location = (0, 0, 0); dup.scale = (0.25,) * 3 if name == 'forest' else (0.1,) * 3
instancer('forest', trees, assets[:2]); instancer('scree', rocks, assets[2:])
cam_d = bpy.data.cameras.new('cam'); cam = bpy.data.objects.new('cam', cam_d); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (-58, -52, 16); cam.rotation_euler = (Vector((0, 0, 3)) - cam.location).to_track_quat('-Z', 'Y').to_euler(); cam_d.lens = 40; cam_d.clip_end = 1000
sun.hide_render = False
os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend/erosion.blend'), compress=True)
log('saved blend/erosion.blend', os.path.getsize(os.path.join(ROOT, 'blend/erosion.blend')) // 1024, 'KB')
log('data', {f: os.path.getsize(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))})
