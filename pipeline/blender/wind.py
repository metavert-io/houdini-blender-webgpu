# wind — sculpture for the wind-tunnel demo.  Run: tools/bl pipeline/blender/wind.py
# Models a twisted, pierced monolith (Hepworth-ish) with modifiers, bakes Cycles AO into vertex colours,
# exports web/public/data/wind/sculpture.glb and saves blend/wind.blend.
# Blender is Z-up; the glTF exporter converts to Y-up. Wind blows along +X.
import bpy, bmesh, math, os
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_GLB = os.path.join(ROOT, 'web/public/data/wind/sculpture.glb')
OUT_BLEND = os.path.join(ROOT, 'blend/wind.blend')

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

# ---------------------------------------------------------------- body: lofted superellipse blade
H, RINGS, SEG = 2.7, 96, 96
bm = bmesh.new()
rings = []
for i in range(RINGS + 1):
    t = i / RINGS
    z = 0.05 + t * H
    # half-width across the wind (Y) swells like a leaf, half-thickness along the wind (X) stays slim
    w = 0.30 + 0.34 * math.sin(math.pi * t ** 0.85) ** 1.2 - 0.10 * t
    d = 0.17 + 0.07 * math.sin(math.pi * t) - 0.05 * t
    if t > 0.86:                                    # close the crown as a rounded tip instead of a flat cut
        k = math.sqrt(max(1e-4, 1 - ((t - 0.86) / 0.14) ** 2)); w *= k; d *= k
    lean = 0.10 * math.sin(math.pi * t)            # a slight bow into the wind
    n = 2.6                                         # superellipse exponent: soft-cornered slab
    ring = []
    for j in range(SEG):
        a = 2 * math.pi * j / SEG
        c, s = math.cos(a), math.sin(a)
        x = d * math.copysign(abs(c) ** (2 / n), c) - lean
        y = w * math.copysign(abs(s) ** (2 / n), s)
        ring.append(bm.verts.new((x, y, z)))
    rings.append(ring)
for i in range(RINGS):
    for j in range(SEG):
        bm.faces.new((rings[i][j], rings[i][(j + 1) % SEG], rings[i + 1][(j + 1) % SEG], rings[i + 1][j]))
bm.faces.new(reversed(rings[0])); bm.faces.new(rings[-1])
me = bpy.data.meshes.new('Monolith'); bm.to_mesh(me); bm.free()
body = bpy.data.objects.new('Monolith', me); scene.collection.objects.link(body)

# ---------------------------------------------------------------- cutters: one large eye, one small
def cutter(name, loc, scale, rot_y=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, location=loc)
    o = bpy.context.object; o.name = name; o.scale = scale; o.rotation_euler = (0, rot_y, 0)
    o.display_type = 'WIRE'; o.hide_render = True
    return o
eye = cutter('Cutter_Eye', (-0.08, 0.05, 1.62), (0.9, 0.30, 0.52))
eye2 = cutter('Cutter_Small', (-0.05, -0.16, 0.74), (0.9, 0.13, 0.20))

def mod(obj, name, kind, **kw):
    m = obj.modifiers.new(name, kind)
    for k, v in kw.items(): setattr(m, k, v)
    return m
for c in (eye, eye2):
    mod(body, 'Pierce_' + c.name, 'BOOLEAN', operation='DIFFERENCE', object=c, solver='EXACT')
mod(body, 'Twist', 'SIMPLE_DEFORM', deform_method='TWIST', deform_axis='Z', angle=math.radians(115))
mod(body, 'Remesh', 'REMESH', mode='VOXEL', voxel_size=0.014, use_smooth_shade=True)
mod(body, 'Soften', 'SMOOTH', factor=0.6, iterations=24)          # rounds the pierced rims (a soft bevel)

bpy.context.view_layer.objects.active = body
for o in bpy.context.selected_objects: o.select_set(False)
body.select_set(True)
for m in list(body.modifiers):
    bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.object.shade_smooth()
# face the broad side of the lower half into the wind
body.rotation_euler = (0, 0, math.radians(-12)); bpy.ops.object.transform_apply(rotation=True)

# ---------------------------------------------------------------- plinth: bevelled disc
bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.66, depth=0.07, location=(0, 0, 0.035))
plinth = bpy.context.object; plinth.name = 'Plinth'
mod(plinth, 'Bevel', 'BEVEL', width=0.025, segments=5, limit_method='ANGLE')
mod(plinth, 'Subdiv', 'SUBSURF', levels=1)
bpy.ops.object.modifier_apply(modifier='Bevel'); bpy.ops.object.modifier_apply(modifier='Subdiv')
bpy.ops.object.shade_smooth()

# ---------------------------------------------------------------- materials
def material(name, base, rough, coat):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*base, 1); p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = 0.0; p.inputs['Coat Weight'].default_value = coat
    p.inputs['Coat Roughness'].default_value = 0.05
    return m
mats = {body: material('Lacquer', (0.012, 0.013, 0.016), 0.22, 1.0), plinth: material('PlinthStone', (0.02, 0.02, 0.022), 0.55, 0.0)}
for o, m in mats.items():
    o.data.materials.clear(); o.data.materials.append(m)
    print('WIND material', o.name, [x.name if x else None for x in o.data.materials])

# ---------------------------------------------------------------- bake ambient occlusion to vertex colours (Cycles)
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0)); floor = bpy.context.object; floor.name = 'AO_Floor'
scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = 48
scene.render.bake.target = 'VERTEX_COLORS'
for o in (body, plinth):
    ca = o.data.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER')
    o.data.color_attributes.active_color = ca; o.data.color_attributes.render_color_index = 0
    for s in bpy.context.selected_objects: s.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type='AO')
bpy.data.objects.remove(floor)

# ---------------------------------------------------------------- a camera + light so the .blend opens as a scene
bpy.ops.object.camera_add(location=(-5.2, -6.4, 2.1)); cam = bpy.context.object; scene.camera = cam
cam.rotation_euler = (Vector((0, 0, 1.35)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.ops.object.light_add(type='AREA', location=(3, 3, 4)); bpy.context.object.data.energy = 800
world = bpy.data.worlds.new('Dark'); scene.world = world

# ---------------------------------------------------------------- export
for s in bpy.context.selected_objects: s.select_set(False)
body.select_set(True); plinth.select_set(True)
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True); os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=OUT_GLB, export_format='GLB', use_selection=True, export_yup=True,
                          export_apply=True, export_normals=True, export_vertex_color='ACTIVE',
                          export_all_vertex_colors=True, export_materials='EXPORT')
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
for o in (body, plinth):
    bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
    print('WIND', o.name, 'verts', len(o.data.vertices), 'polys', len(o.data.polygons),
          'min', [round(min(v[i] for v in bb), 3) for i in range(3)], 'max', [round(max(v[i] for v in bb), 3) for i in range(3)])

# preview render for self-checking (not used by the page)
scene.cycles.samples = 32; scene.render.resolution_x = 700; scene.render.resolution_y = 900
world.use_nodes = True; world.node_tree.nodes['Background'].inputs[0].default_value = (0.25, 0.27, 0.3, 1)
for o in (body, plinth):
    nt = mats[o].node_tree; p = nt.nodes['Principled BSDF']
    vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = 'Col'
    nt.links.new(vc.outputs['Color'], p.inputs['Base Color']); p.inputs['Coat Weight'].default_value = 0
scene.render.filepath = os.path.join(ROOT, 'cache/wind/sculpture_preview.png')
cam.location = (-4.5, -5.5, 1.9); cam.rotation_euler = (Vector((0, 0, 1.4)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.ops.render.render(write_still=True)
