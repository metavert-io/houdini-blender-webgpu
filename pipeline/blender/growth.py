# growth — Blender side.  Run: tools/bl pipeline/blender/growth.py
#
# Sculpts the host form procedurally (no hand work):
#   metaballs (positive lobes + a negative element that pierces the form)  ->  mesh
#   -> voxel remesh -> low-frequency displacement -> Laplacian smoothing -> corrective smooth
# and models the dressing: one blossom (cupped petals + stamen dome) and a turned stone plinth.
#
# Outputs
#   web/public/data/growth/host.glb      the sculpture, read by Houdini (pipeline/houdini/growth.py)
#   web/public/data/growth/set.glb       blossom + plinth, loaded directly by the page
#   blend/growth.blend                   the scene, with modifiers left live on a copy for inspection
#   cache/growth/blender_preview.png     quick look
import bpy, bmesh, math, os, sys
from mathutils import Vector, Matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'web', 'public', 'data', 'growth')
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
os.makedirs(os.path.join(ROOT, 'cache', 'growth'), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection


def link(o):
    col.objects.link(o)
    return o


# ---------------------------------------------------------------- host form: metaballs
mb = bpy.data.metaballs.new('HostBalls')
mb.resolution = 0.022
mb.render_resolution = 0.022
mb.threshold = 0.6
# (x, y, z, radius, (sx, sy, sz), negative, stiffness)   Blender Z is up
ELEMS = [
    (0.00, 0.00, 0.86, 1.00, (0.80, 0.56, 1.05), False, 2.0),   # main body
    (0.20, 0.02, 1.52, 0.80, (0.66, 0.52, 0.80), False, 2.0),   # shoulder, leaning
    (-0.30, -0.04, 0.44, 0.80, (0.78, 0.62, 0.56), False, 2.0),  # hip / foot
    (-0.44, 0.06, 1.30, 0.50, (0.50, 0.46, 0.66), False, 1.6),   # counter lobe
    (0.50, -0.05, 0.62, 0.46, (0.50, 0.50, 0.60), False, 1.4),   # heel
    (0.04, 0.00, 1.02, 0.90, (0.40, 2.00, 0.56), True, 4.0),     # the piercing (negative)
    (0.74, 0.30, 1.30, 0.42, (0.50, 0.50, 0.70), True, 1.2),     # a scooped hollow
]
for x, y, z, r, s, neg, stiff in ELEMS:
    e = mb.elements.new(type='ELLIPSOID')
    e.co = (x, y, z)
    e.radius = r
    e.size_x, e.size_y, e.size_z = s
    e.use_negative = neg
    e.stiffness = stiff
balls = link(bpy.data.objects.new('HostBalls', mb))
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
raw = bpy.data.meshes.new_from_object(balls.evaluated_get(dg), depsgraph=dg)
raw.name = 'HostRaw'
host = link(bpy.data.objects.new('Host', raw))
balls.hide_render = True
balls.hide_viewport = True
print('metaball mesh verts', len(raw.vertices))

# ---------------------------------------------------------------- modifiers: remesh, displace, smooth
m = host.modifiers.new('VoxelRemesh', 'REMESH')
m.mode = 'VOXEL'
m.voxel_size = 0.018
m.use_smooth_shade = True

tex = bpy.data.textures.new('BroadClouds', 'CLOUDS')
tex.noise_scale = 0.9
tex.noise_depth = 1
m = host.modifiers.new('BroadDisplace', 'DISPLACE')
m.texture = tex
m.texture_coords = 'GLOBAL'
m.strength = 0.11
m.mid_level = 0.5

m = host.modifiers.new('LaplacianSmooth', 'LAPLACIANSMOOTH')
m.iterations = 30
m.lambda_factor = 2.2
m.use_volume_preserve = True

m = host.modifiers.new('FinalSmooth', 'SMOOTH')
m.factor = 0.6
m.iterations = 24

bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
final = bpy.data.meshes.new_from_object(host.evaluated_get(dg), depsgraph=dg)
final.name = 'HostFinal'
# keep a live-modifier copy in the .blend, export the applied one
host.name = 'Host_live_modifiers'
host.hide_render = True
hostf = link(bpy.data.objects.new('Host', final))

# sit it on the ground: flatten slightly below z=0.035 and move so min z = 0
bm = bmesh.new()
bm.from_mesh(final)
zmin = min(v.co.z for v in bm.verts)
for v in bm.verts:
    v.co.z -= zmin
    if v.co.z < 0.03:
        v.co.z = 0.03 * (v.co.z / 0.03) ** 2  # soft foot
cx = sum(v.co.x for v in bm.verts) / len(bm.verts)
cy = sum(v.co.y for v in bm.verts) / len(bm.verts)
for v in bm.verts:
    v.co.x -= cx
    v.co.y -= cy
zmax = max(v.co.z for v in bm.verts)
s = 2.0 / zmax
for v in bm.verts:
    v.co *= s
bm.normal_update()
bm.to_mesh(final)
bm.free()
for p in final.polygons:
    p.use_smooth = True
print('host verts', len(final.vertices), 'polys', len(final.polygons), 'dims', tuple(round(d, 3) for d in hostf.dimensions))

# ---------------------------------------------------------------- blossom: 5 cupped petals + dome
def make_blossom():
    bm = bmesh.new()
    NP, NU, NV = 5, 7, 5
    for p in range(NP):
        rot = Matrix.Rotation(p * 2 * math.pi / NP + 0.13 * math.sin(p * 2.1), 4, 'Z')
        grid = []
        for iu in range(NU):
            u = iu / (NU - 1)                      # 0 at the centre, 1 at the tip
            row = []
            w = 0.46 * math.sin(math.pi * (0.12 + 0.88 * u) ** 0.75) ** 0.9 + 0.03  # petal outline
            for iv in range(NV):
                v = iv / (NV - 1) * 2 - 1
                x = 0.08 + u * 0.95
                y = v * w
                # cup: rises from the centre, tip curls back; cross-section is a shallow V
                z = 0.42 * u ** 1.4 - 0.20 * u ** 4 + 0.16 * (abs(v) ** 1.6) * w / 0.46
                row.append(bm.verts.new(rot @ Vector((x, y, z))))
            grid.append(row)
        for iu in range(NU - 1):
            for iv in range(NV - 1):
                bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
    me = bpy.data.meshes.new('Blossom')
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = link(bpy.data.objects.new('Blossom', me))
    sub = ob.modifiers.new('Subdiv', 'SUBSURF')
    sub.levels = 1
    # stamen dome
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.15)
    for v in bm.verts:
        v.co.z = max(v.co.z, -0.02) * 0.8 + 0.05
    me2 = bpy.data.meshes.new('Stamen')
    bm.to_mesh(me2)
    bm.free()
    for p in me2.polygons:
        p.use_smooth = True
    st = link(bpy.data.objects.new('Stamen', me2))
    return ob, st


blossom, stamen = make_blossom()

# ---------------------------------------------------------------- plinth: turned stone disc (lathe profile)
def make_plinth():
    prof = [(0.0, 0.0), (1.50, 0.0), (1.56, -0.012), (1.60, -0.045), (1.60, -0.20), (1.57, -0.235), (1.50, -0.25),
            (1.46, -0.27), (1.46, -0.42), (0.0, -0.42)]
    bm = bmesh.new()
    SEG = 128
    rings = []
    for r, z in prof:
        if r == 0.0:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / SEG), r * math.sin(2 * math.pi * i / SEG), z)) for i in range(SEG)])
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(SEG):
            j = (i + 1) % SEG
            if len(a) == 1:
                bm.faces.new((a[0], b[i], b[j]))
            elif len(b) == 1:
                bm.faces.new((a[i], b[0], a[j]))
            else:
                bm.faces.new((a[i], b[i], b[j], a[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new('Plinth')
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = link(bpy.data.objects.new('Plinth', me))
    ob.modifiers.new('Bevel', 'BEVEL').width = 0.004
    es = ob.modifiers.new('EdgeSplit', 'EDGE_SPLIT')
    es.split_angle = math.radians(40)
    return ob


plinth = make_plinth()

# ---------------------------------------------------------------- materials (for the .blend / preview only)
def mat(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m


hostf.data.materials.append(mat('HostCeramic', (0.03, 0.03, 0.035), 0.35))
blossom.data.materials.append(mat('Petal', (0.9, 0.82, 0.74), 0.5))
stamen.data.materials.append(mat('Stamen', (1.0, 0.6, 0.15), 0.4))
plinth.data.materials.append(mat('PlinthStone', (0.05, 0.05, 0.055), 0.6))
blossom.scale = stamen.scale = (0.25, 0.25, 0.25)
blossom.location = stamen.location = (1.2, -0.6, 0.02)

# ---------------------------------------------------------------- export
def export(objs, path):
    for o in bpy.data.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_apply=True,
                              export_yup=True, export_materials='NONE', export_normals=True, export_texcoords=False)
    print('wrote', path, os.path.getsize(path))


export([hostf], os.path.join(OUT, 'host.glb'))
blossom.location = stamen.location = (0, 0, 0)
blossom.scale = stamen.scale = (1, 1, 1)
export([blossom, stamen, plinth], os.path.join(OUT, 'set.glb'))
blossom.scale = stamen.scale = (0.25, 0.25, 0.25)
blossom.location = stamen.location = (1.2, -0.6, 0.02)

# ---------------------------------------------------------------- camera, light, preview, save
cam = link(bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera')))
cam.location = (4.6, -4.6, 1.9)
cam.data.lens = 60
tgt = link(bpy.data.objects.new('Target', None))
tgt.location = (0, 0, 0.95)
c = cam.constraints.new('TRACK_TO')
c.target = tgt
scene.camera = cam
for name, loc, energy, size in [('Key', (3, -3, 5), 900, 3), ('Rim', (-4, 3, 3), 600, 2), ('Fill', (-2, -5, 1), 150, 5)]:
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = energy
    ld.size = size
    lo = link(bpy.data.objects.new(name, ld))
    lo.location = loc
    cc = lo.constraints.new('TRACK_TO')
    cc.target = tgt
world = bpy.data.worlds.new('World')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.01, 0.01, 0.012, 1)
scene.world = world
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend', 'growth.blend'))
try:
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'MATCAP'
    scene.display.shading.color_type = 'SINGLE'
    scene.display.shading.single_color = (0.75, 0.73, 0.7)
    for nm, loc in [('front', (0.6, -7.5, 1.6)), ('side', (6.5, -3.5, 1.8))]:
        cam.location = loc
        scene.render.filepath = os.path.join(ROOT, 'cache', 'growth', 'blender_preview_%s.png' % nm)
        bpy.ops.render.render(write_still=True)
except Exception as ex:  # preview is a convenience only
    print('preview render skipped:', ex)
print('done')
