# Japanese garden — small life, modelled in Blender by script.  Run:  tools/bl pipeline/blender/garden_life.py
#   dragonfly  red autumn darter (akatombo): body along +z, four wings; butterfly: body and two pairs of wings;
#   furin      a glass wind bell with its clapper, and the paper strip that catches the wind (child object `furin_paper`).
# Wings carry a point attribute `_WING` (-1 left, +1 right, 0 body) so the page can beat them in the vertex shader.
# Writes web/public/data/garden/life.glb and blend/garden_life.blend.
import bpy, bmesh, os, math
import numpy as np
from mathutils import Vector, Matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def mat(name, colour, two_sided=False):
    m = bpy.data.materials.new(name); m.diffuse_color = (*colour, 1); m.use_backface_culling = not two_sided
    b = m.node_tree.nodes.get('Principled BSDF') if m.node_tree else None
    if b: b.inputs['Base Color'].default_value = (*colour, 1)
    return m

def finish(name, bm, wing, material, smooth=True):
    """bm -> object with the _WING attribute (wing: dict vert index -> value)."""
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = smooth
    a = me.attributes.new('_WING', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.array([wing.get(i, 0.0) for i in range(len(me.vertices))], dtype=np.float32))
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob); return ob

def ellipsoid(bm, centre, radii, seg=10, rings=6):
    g = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=1.0)
    for v in g['verts']: v.co = Vector((v.co.x * radii[0], v.co.y * radii[1], v.co.z * radii[2])) + Vector(centre)
    return g['verts']

def wing_blade(bm, root, length, width, sweep, side, lift=0.0, n=9):
    """A flat blade from `root` out along x (side = +1 or -1), outline by a rounded profile; returns its verts."""
    top = []; bot = []
    for i in range(n + 1):
        t = i / n; w = width * (math.sin(math.pi * t ** 0.75)) ** 0.8 * 0.5
        x = side * length * t; y = sweep * length * t
        top.append(bm.verts.new(Vector(root) + Vector((x, lift * t, y + w)))); bot.append(bm.verts.new(Vector(root) + Vector((x, lift * t, y - w))))
    for i in range(n):
        f = (top[i], top[i + 1], bot[i + 1], bot[i]) if side > 0 else (top[i], bot[i], bot[i + 1], top[i + 1])
        bm.faces.new(f)
    return top + bot

# Blender is z-up; the page is y-up with the creature's nose toward +z. Model here with nose toward -Y (which exports to +z), up = +Z.
def to_blender(v): return Vector((v[0], -v[2], v[1]))

def creature(name, body_parts, wings, colour):
    bm = bmesh.new(); wing = {}
    for centre, radii in body_parts: ellipsoid(bm, to_blender(centre), (radii[0], radii[2], radii[1]))
    bm.verts.index_update()
    for root, length, width, sweep, side, lift in wings:
        vs = wing_blade(bm, (0, 0, 0), length, width, 0.0, side, 0.0)
        for v in vs:                                                 # blade built in the page's axes (x out, y up, z fore-aft), then moved to Blender's
            p = Vector((v.co.x, v.co.y, v.co.z)); t = abs(p.x) / length
            v.co = to_blender((root[0] + p.x, root[1] + lift * t, root[2] + p.z + sweep * length * t))
        bm.verts.index_update()
        for v in vs: wing[v.index] = float(side)
    bm.normal_update()
    return finish(name, bm, wing, colour)

# dragonfly, 5.5 cm long, 9 cm across
dragonfly = creature('dragonfly',
    [((0, 0, 0.012), (0.0045, 0.0045, 0.0045)), ((0, 0, 0.002), (0.004, 0.0045, 0.008)), ((0, -0.0005, -0.022), (0.0016, 0.0016, 0.019))],
    [((0.002, 0.003, 0.004), 0.044, 0.011, 0.06, 1, 0.004), ((-0.002, 0.003, 0.004), 0.044, 0.011, 0.06, -1, 0.004),
     ((0.002, 0.003, -0.003), 0.041, 0.013, -0.12, 1, 0.003), ((-0.002, 0.003, -0.003), 0.041, 0.013, -0.12, -1, 0.003)], mat('dragonfly', (0.75, 0.12, 0.05), True))
# butterfly, 5.5 cm across
butterfly = creature('butterfly',
    [((0, 0, 0.0), (0.0016, 0.0016, 0.011))],
    [((0.001, 0.001, 0.004), 0.028, 0.026, 0.25, 1, 0.0), ((-0.001, 0.001, 0.004), 0.028, 0.026, 0.25, -1, 0.0),
     ((0.001, 0.001, -0.003), 0.021, 0.024, -0.45, 1, 0.0), ((-0.001, 0.001, -0.003), 0.021, 0.024, -0.45, -1, 0.0)], mat('butterfly', (0.95, 0.9, 0.55), True))
butterfly.location = (0.15, 0, 0)

# wind bell: glass dome (open below), a cord and clapper, and the paper strip
bm = bmesh.new()
g = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.036)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -0.012], context='VERTS')
for v in bm.verts: v.co.z = v.co.z * 1.05 - 0.0;  v.co.x *= 1 + 0.12 * max(0, -v.co.z / 0.012); v.co.y *= 1 + 0.12 * max(0, -v.co.z / 0.012)   # a flared lip
bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=0.0006, radius2=0.0006, depth=0.085, matrix=Matrix.Translation((0, 0, -0.0125)))        # cord through the bell
bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=5, radius=0.0045, matrix=Matrix.Translation((0, 0, -0.004)))                                    # clapper bead
bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=0.0006, radius2=0.0006, depth=0.05, matrix=Matrix.Translation((0, 0, 0.06)))             # hanging cord
furin = finish('furin', bm, {}, mat('glass', (0.75, 0.9, 0.95), True))
furin.location = (0.3, 0, 0)
bm = bmesh.new()
bmesh.ops.create_grid(bm, x_segments=1, y_segments=6, size=0.5)
for v in bm.verts: v.co = Vector((v.co.x * 0.03, 0, v.co.y * 0.14 - 0.07))                                     # 3 cm x 14 cm, hanging from its top edge at the origin
paper = finish('furin_paper', bm, {}, mat('tanzaku', (0.93, 0.90, 0.80), True), smooth=False)
paper.parent = furin; paper.location = (0, 0, -0.058)

for o in scene.objects: o.select_set(True)
out = os.path.join(ROOT, 'web/public/data/garden/life.glb')
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_materials='EXPORT',
                          export_image_format='NONE', export_attributes=True, export_normals=True, export_texcoords=False, export_animations=False)
os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend/garden_life.blend'), compress=True)
print('wrote', out, os.path.getsize(out), 'bytes;', {o.name: len(o.data.polygons) for o in scene.objects if o.type == 'MESH'})
