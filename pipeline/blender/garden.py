# Japanese garden — Blender side, assembly.  Run:  tools/bl pipeline/blender/garden.py [-- --fast]
#
# Rebuilds the whole garden from Houdini's baked geometry (cache/garden/*.npz) as real Blender objects: ground, stones,
# pebbles, the trees' wood and leaf sprays, shrubs, ferns and grasses, plus the props from blend/garden_props.blend.
# Then bakes, with Cycles, how much open sky every point of the ground can see (soft occlusion under the trees, shrubs
# and stones) -> web/public/data/garden/ground_ao.bin.  The page uses it to darken only the ambient light, so the live
# sun shadows stay crisp on top.  Saves blend/garden.blend.
# (Leaf atlases, tileable textures and props are made by garden_atlas.py, garden_textures.py and garden_props.py.)
import bpy, sys, os, json, math, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(ROOT, 'web/public/data/garden')
CACHE = os.path.join(ROOT, 'cache/garden')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
FAST = '--fast' in ARGS
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)

manifest = json.load(open(os.path.join(OUT, 'garden.json')))
TM = manifest['terrain']; SIZE, N = TM['size'], TM['res']
H = np.fromfile(os.path.join(OUT, 'height.bin'), '<u2').reshape(N, N).astype(np.float32) / 65535 * (TM['hmax'] - TM['hmin']) + TM['hmin']

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'; prefs.get_devices()
for d in prefs.devices: d.use = d.type == 'METAL'
scene.cycles.device = 'GPU'

def B(p): return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1).astype(np.float32)          # three.js / Houdini (y up) -> Blender (z up)

def collection(name):
    c = bpy.data.collections.new(name); scene.collection.children.link(c); return c

def material(name, colour):
    m = bpy.data.materials.new(name); m.diffuse_color = (*colour, 1); m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf: bsdf.inputs['Base Color'].default_value = (*colour, 1); bsdf.inputs['Roughness'].default_value = 0.8
    return m

def mesh_object(name, co, tris, coll, mat=None, smooth=True, uv=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', np.ascontiguousarray(co, dtype=np.float32).ravel())
    tris = np.ascontiguousarray(tris, dtype=np.int32)
    me.loops.add(tris.size); me.loops.foreach_set('vertex_index', tris.ravel())
    k = tris.shape[1]
    me.polygons.add(len(tris))
    me.polygons.foreach_set('loop_start', np.arange(len(tris), dtype=np.int32) * k)
    me.polygons.foreach_set('loop_total', np.full(len(tris), k, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(tris), smooth, dtype=bool))
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.ascontiguousarray(uv[tris.ravel()], dtype=np.float32).ravel())
    me.update(); me.validate()
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    if mat: me.materials.append(mat)
    return ob

def load(name):
    p = os.path.join(CACHE, name + '.npz')
    return np.load(p) if os.path.exists(p) else None

def cards_mesh(name, P, axis, Nn, size, coll, mat, aspect=1.0, keep=1.0, seed=0):
    """Leaf sprays as plain quads (enough for the .blend and as occluders). keep < 1 drops some at random,
    standing in for the gaps between leaves so the baked shade under a crown is not solid."""
    rng = np.random.default_rng(seed); m = rng.random(len(P)) < keep
    P, axis, Nn, size = P[m], axis[m], Nn[m], size[m]
    side = np.cross(axis, Nn); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    w = (size * aspect * 0.5)[:, None]; l = size[:, None]
    co = np.stack([P - side * w, P + side * w, P + side * w + axis * l, P - side * w + axis * l], 1).reshape(-1, 3)
    quads = np.arange(len(co), dtype=np.int32).reshape(-1, 4)
    return mesh_object(name, B(co), quads, coll, mat, smooth=False)

# ------------------------------------------------------------------ ground
G = manifest['layout']['garden']
def terrain_object(coll, step=2):
    h = H[::step, ::step]; n = h.shape[0]
    c = (np.arange(n) * step + 0.5) * (SIZE / N) - SIZE / 2
    X, Z = np.meshgrid(c, c)
    co = np.stack([X, -Z, h], -1).reshape(-1, 3)
    r, cc = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
    i0 = (r * n + cc).ravel()
    quads = np.stack([i0, i0 + 1, i0 + n + 1, i0 + n], -1)
    uv = np.stack([(X + SIZE / 2) / SIZE, (Z + SIZE / 2) / SIZE], -1).reshape(-1, 2)
    return mesh_object('ground', co, quads, coll, material('moss_ground', (0.10, 0.20, 0.05)), uv=uv)

c_ground = collection('ground'); ground = terrain_object(c_ground)
log('ground', len(ground.data.vertices), 'verts')

# the pond's surface (in the page it is a live simulation; here a still sheet so the .blend reads as the garden)
wm = bpy.data.materials.new('pond_water'); wm.use_nodes = True
wb = wm.node_tree.nodes.get('Principled BSDF')
if wb: wb.inputs['Base Color'].default_value = (0.04, 0.09, 0.07, 1); wb.inputs['Roughness'].default_value = 0.04
water = mesh_object('pond_water', np.array([[-9, -4.5, TM['water']], [7.5, -4.5, TM['water']], [7.5, 5.5, TM['water']], [-9, 5.5, TM['water']]], np.float32),
                    np.array([[0, 1, 2, 3]]), c_ground, wm, smooth=False)
water.visible_shadow = False

# ------------------------------------------------------------------ stones, pebbles
c_stone = collection('stones')
st = load('stones')
stones_ob = mesh_object('stones', B(st['P']), st['idx'], c_stone, material('granite', (0.36, 0.36, 0.35))) if st is not None else None
pb = load('pebbles')
if pb is not None:                                                  # one object per pebble shape, instanced on a point cloud
    inst = pb['inst']; shapes = []
    stone_mat = material('stone_dark', (0.15, 0.16, 0.18))
    for v, (start, count) in enumerate(pb['ranges']):
        tri = pb['idx'].reshape(-1, 3)[start // 3:(start + count) // 3]; used, inv = np.unique(tri, return_inverse=True)
        shapes.append(mesh_object('pebble_shape_%d' % v, B(pb['P'][used]), inv.reshape(-1, 3), c_stone, stone_mat))
    for v, sh in enumerate(shapes):
        sel = inst[inst[:, 10].astype(int) == v]
        me = bpy.data.meshes.new('pebbles_%d_points' % v); me.vertices.add(len(sel)); me.vertices.foreach_set('co', B(sel[:, :3]).ravel())
        ob = bpy.data.objects.new('pebbles_%d' % v, me); c_stone.objects.link(ob); ob.instance_type = 'VERTS'
        sh.parent = ob; sh.scale = (float(sel[:, 7].mean()),) * 3 if len(sel) else (0.04,) * 3
    log('pebbles', len(inst))

# ------------------------------------------------------------------ trees, shrubs, ground cover
c_trees = collection('trees'); occluders = []
bark = material('bark', (0.20, 0.17, 0.14))
LEAF = dict(maple_a=(0.75, 0.16, 0.03), maple_b=(0.92, 0.6, 0.06), cherry=(0.85, 0.42, 0.08), pine=(0.05, 0.14, 0.05), bamboo=(0.2, 0.34, 0.06))
KEEP = dict(maple_a=0.5, maple_b=0.5, cherry=0.5, pine=0.75, bamboo=0.4)
woods = {}
for name in ('maple_a', 'maple_b', 'cherry', 'pine', 'bamboo'):
    d = load(name)
    if d is None: continue
    w = mesh_object(name + '_wood', B(d['wood_P']), d['wood_idx'], c_trees, bark); occluders.append(w); woods[name + '_wood'] = w
    full = cards_mesh(name + '_leaf_sprays', d['card_P'], d['card_axis'], d['card_N'], d['card_size'], c_trees, material(name + '_leaves', LEAF[name]))
    occ = cards_mesh(name + '_shade_cards', d['card_P'], d['card_axis'], d['card_N'], d['card_size'], c_trees, None, keep=KEEP[name], seed=3)
    full.hide_render = True; occ.hide_viewport = True; occluders.append(occ)
    log(name, len(d['wood_P']), 'wood verts,', len(d['card_P']), 'sprays')
az = load('azalea')
if az is not None:
    occluders.append(mesh_object('azalea_domes', B(az['body_P']), az['body_idx'], c_trees, material('azalea', (0.05, 0.14, 0.04))))
    a2 = cards_mesh('azalea_shoots', az['card_P'], az['card_axis'], az['card_N'], az['card_size'], c_trees, material('azalea_leaves', (0.07, 0.18, 0.05)))
    a2.hide_render = True
fe = load('ferns')
if fe is not None: occluders.append(cards_mesh('fern_fronds', fe['P'], fe['axis'], fe['N'], fe['size'], c_trees, material('fern', (0.12, 0.28, 0.08)), aspect=0.27, keep=0.6))
sa = load('sasa')
if sa is not None: occluders.append(cards_mesh('dwarf_bamboo', sa['P'], sa['axis'], sa['N'], sa['size'], c_trees, material('dwarf_bamboo', (0.14, 0.26, 0.06)), keep=0.6))
cd = load('cedars')
if cd is not None:                                                   # the wood beyond the fence, and the hills behind it
    c_back = collection('beyond_the_fence')
    mesh_object('cedar_trunks', B(cd['wood_P']), cd['wood_idx'], c_back, bark)
    occluders.append(cards_mesh('cedar_plumes', cd['card_P'], cd['card_axis'], cd['card_N'], cd['card_size'], c_back, material('cedar', (0.04, 0.10, 0.04)), keep=0.7))
    mesh_object('hills', B(cd['hills_P']), cd['hills_idx'], c_back, material('wooded_hills', (0.05, 0.11, 0.05)))
bl = load('blades')
if bl is not None: mesh_object('grasses_and_irises', B(bl['P']), bl['idx'], c_trees, material('blades', (0.16, 0.3, 0.08)))

# ------------------------------------------------------------------ props (from garden_props.blend, placed by the plan)
props_blend = os.path.join(ROOT, 'blend/garden_props.blend'); placed = 0
if os.path.exists(props_blend):
    c_props = collection('props')
    with bpy.data.libraries.load(props_blend, link=False) as (src, dst):
        want = [n for n in src.objects if n in ('lantern', 'bridge', 'basin', 'deer_scarer', 'veranda')]
        dst.objects = want
    L = manifest['layout']; rocks = manifest.get('stones', {}).get('rocks', [])
    def ground_at(x, z):
        i = int(np.clip((z / SIZE + 0.5) * N, 0, N - 1)); j = int(np.clip((x / SIZE + 0.5) * N, 0, N - 1)); return float(H[i, j])
    lr = [r for r in rocks if abs(r['x'] - L['lantern']['x']) < 0.05 and abs(r['z'] - L['lantern']['z']) < 0.05]
    a, b = L['bridge']['a'], L['bridge']['b']
    where = dict(lantern=(L['lantern']['x'], (lr[0]['top'] if lr else ground_at(L['lantern']['x'], L['lantern']['z'])), L['lantern']['z'], L['lantern']['yaw']),
                 bridge=((a[0] + b[0]) / 2, L['bridge']['top'], (a[1] + b[1]) / 2, math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) + 180),
                 basin=(L['basin']['x'], ground_at(L['basin']['x'], L['basin']['z']), L['basin']['z'], L['basin']['yaw']),
                 deer_scarer=(L['deer_scarer']['x'], ground_at(L['deer_scarer']['x'], L['deer_scarer']['z']), L['deer_scarer']['z'], L['deer_scarer']['yaw']),
                 veranda=(0, ground_at(0, L['veranda']['z']), L['veranda']['z'], 0))
    for ob in dst.objects:
        if ob is None or ob.name not in where: continue
        x, y, z, yaw = where[ob.name]
        c_props.objects.link(ob); ob.location = (x, -z, y); ob.rotation_euler = (0, 0, math.radians(yaw)); placed += 1
        if ob.type == 'MESH': occluders.append(ob)
        for ch in ob.children_recursive:
            if ch.name not in c_props.objects: c_props.objects.link(ch)
    log('props placed', placed)

# ------------------------------------------------------------------ sky and sun for looking at the .blend
world = bpy.data.worlds.new('afternoon_sky'); scene.world = world; world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
bg = wn['Background']; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.0      # uniform white: the bake is pure sky visibility
sun_d = bpy.data.lights.new('sun', 'SUN'); sun_d.energy = 3.0; sun_d.angle = math.radians(2.0)
sun = bpy.data.objects.new('sun', sun_d); scene.collection.objects.link(sun); sun.rotation_euler = (math.radians(62), 0, math.radians(125))
cam_d = bpy.data.cameras.new('veranda_view'); cam = bpy.data.objects.new('veranda_view', cam_d); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (3.6, -12.9, 1.5); cam_d.lens = 28
from mathutils import Vector
cam.rotation_euler = (Vector((-0.2, 0.0, 0.8)) - cam.location).to_track_quat('-Z', 'Y').to_euler()

# ------------------------------------------------------------------ bake: occlusion on trunks, limbs and stones (per vertex)
def write_pack(name, arrays, extra=None):
    blob = bytearray(); table = {}
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        while len(blob) % 4: blob.append(0)
        table[k] = [a.dtype.name, 1 if a.ndim == 1 else int(np.prod(a.shape[1:])), len(blob), int(a.shape[0])]; blob += a.tobytes()
    open(os.path.join(OUT, name + '.bin'), 'wb').write(blob)
    m = json.load(open(os.path.join(OUT, 'garden.json'))); e = dict(file=name + '.bin', bytes=len(blob), arrays=table); e.update(extra or {})
    m.setdefault('packs', {})[name] = e; json.dump(m, open(os.path.join(OUT, 'garden.json'), 'w'), indent=1)

def bake_vertex_ao(ob):
    me = ob.data
    attr = me.color_attributes.new('occlusion', 'FLOAT_COLOR', 'POINT'); me.color_attributes.active_color = attr
    bpy.context.view_layer.objects.active = ob
    for o in scene.objects: o.select_set(o is ob)
    scene.render.bake.target = 'VERTEX_COLORS'
    bpy.ops.object.bake(type='AO')
    a = np.empty(len(me.vertices) * 4, dtype=np.float32); attr.data.foreach_get('color', a)
    a = a.reshape(-1, 4)[:, 0]
    return np.clip(a / max(float(np.percentile(a, 96)), 1e-3), 0, 1)

scene.cycles.samples = 24 if FAST else 64; scene.cycles.use_denoising = False
scene.world.light_settings.distance = 1.6                              # close contact only: forks, undersides, stones against the ground
shade = [o for o in scene.objects if o.name.endswith('_shade_cards') or o.name in ('fern_fronds', 'dwarf_bamboo', 'cedar_plumes')]
for o in shade: o.hide_render = True                                   # leaves would black out every twig: wood is shaded by wood, stone and ground only
for nm, ob in list(woods.items()) + ([('stones', stones_ob)] if stones_ob else []):
    t = time.time(); occ = bake_vertex_ao(ob)
    write_pack(nm + '_ao', dict(ao=((0.18 + 0.82 * occ ** 0.9) * 255 + 0.5).astype(np.uint8)), dict(kind='vertex occlusion', of=nm))
    log('baked vertex occlusion', nm, len(occ), 'verts in %.1fs' % (time.time() - t), 'mean %.2f' % float(occ.mean()))

for o in shade: o.hide_render = False

# ------------------------------------------------------------------ bake: how much sky the ground sees
RES = 256 if FAST else 512                                              # 8 cm of ground per texel is plenty for soft shade
img = bpy.data.images.new('ground_sky_visibility', RES, RES, alpha=False, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
gm = ground.data.materials[0]; nt = gm.node_tree
tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img
for nd in nt.nodes: nd.select = False
tex.select = True; nt.nodes.active = tex
scene.cycles.samples = 48 if FAST else 160
scene.cycles.use_denoising = False
scene.world.light_settings.distance = 6.0                              # occlusion from things within 6 m
scene.render.bake.margin = 2; scene.render.bake.use_clear = True; scene.render.bake.target = 'IMAGE_TEXTURES'
water.hide_render = True                                               # the sheet must not shade the pond bed in the bake
if 'hills' in bpy.data.objects: bpy.data.objects['hills'].hide_render = True          # nor the far ground the near
bpy.context.view_layer.objects.active = ground
for o in scene.objects: o.select_set(o is ground)
t = time.time(); bpy.ops.object.bake(type='AO')
water.hide_render = False
if 'hills' in bpy.data.objects: bpy.data.objects['hills'].hide_render = False
px = np.empty(RES * RES * 4, dtype=np.float32); img.pixels.foreach_get(px)
ao = px.reshape(RES, RES, 4)[..., 0]                                    # row 0 = v 0 = z min, like Houdini's layers
log('baked sky visibility', RES, 'px', scene.cycles.samples, 'spp in %.1fs' % (time.time() - t), 'range', float(ao.min()), float(ao.max()), 'mean', float(ao.mean()))

def blur(a, n=1):
    for _ in range(n):
        a = (np.roll(a, 1, 0) + np.roll(a, -1, 0) + 2 * a) / 4; a = (np.roll(a, 1, 1) + np.roll(a, -1, 1) + 2 * a) / 4
    return a
ao = np.clip(blur(ao, 2), 0, 1)
# open ground reads as 1: scale so the 97th percentile is white, then give the shade a floor so nothing goes black
ao = np.clip(ao / max(float(np.percentile(ao, 97)), 1e-3), 0, 1)
ao = 0.22 + 0.78 * ao ** 1.15
(ao * 255 + 0.5).astype(np.uint8).tofile(os.path.join(OUT, 'ground_ao.bin'))
manifest = json.load(open(os.path.join(OUT, 'garden.json')))
manifest['ground_ao'] = dict(file='ground_ao.bin', res=RES, note='uint8, row = +z, col = +x over the whole height field; open sky = 255', blender=bpy.app.version_string)
json.dump(manifest, open(os.path.join(OUT, 'garden.json'), 'w'), indent=1)
try:
    pv = bpy.data.images.new('ao_preview', RES, RES); p4 = np.ones((RES, RES, 4), np.float32); p4[..., :3] = ao[::-1, :, None]
    pv.pixels.foreach_set(p4.ravel()); pv.filepath_raw = os.path.join(CACHE, 'bake_ground_ao.png'); pv.file_format = 'PNG'; pv.save()
except Exception as ex: log('preview save failed', ex)

os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend/garden.blend'), compress=True)
log('saved blend/garden.blend', os.path.getsize(os.path.join(ROOT, 'blend/garden.blend')) // 1024, 'KB')
