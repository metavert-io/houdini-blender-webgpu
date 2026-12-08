# Sand figure — Blender side.  Run: tools/bl pipeline/blender/sand.py
# Builds a stylised standing figure (a calm contrapposto mannequin) from a vertex skeleton:
#   skeleton edges -> Skin modifier (per-vertex radii) -> Subdivision -> voxel Remesh (watertight) -> Smooth
# then sculpts the head with a second skin island, exports cache/sand/figure.glb for Houdini and a lighter
# display copy to web/public/data/sand/figure.glb, and saves blend/sand.blend.
import bpy, bmesh, os, math
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_GLB = os.path.join(ROOT, 'cache', 'sand', 'figure.glb')
OUT_BLEND = os.path.join(ROOT, 'blend', 'sand.blend')
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ---------------------------------------------------------------- skeleton (Blender Z-up, metres, ~1.8 m tall)
# name: (position, skin radius x, skin radius y)   x = figure's left/right, y = front(-)/back(+)
J = {
    # spine — slight S-curve, weight on the figure's right leg (contrapposto)
    'pelvis':   ((0.015, 0.010, 0.975), 0.160, 0.110),
    'belly':    ((0.008, -0.012, 1.085), 0.128, 0.098),
    'waist':    ((0.000, -0.004, 1.185), 0.118, 0.090),
    'ribs':     ((-0.008, 0.004, 1.300), 0.150, 0.108),
    'chest':    ((-0.012, 0.010, 1.395), 0.172, 0.116),
    'collar':   ((-0.012, 0.022, 1.480), 0.120, 0.080),
    'neck':     ((-0.008, 0.012, 1.550), 0.054, 0.058),
    'jaw':      ((0.000, -0.010, 1.615), 0.070, 0.082),
    'head':     ((0.004, -0.008, 1.690), 0.092, 0.108),
    'crown':    ((0.006, 0.008, 1.752), 0.070, 0.084),
    # right leg (standing leg, straight)
    'hipR':     ((-0.088, 0.008, 0.890), 0.104, 0.106),
    'thighR':   ((-0.098, -0.006, 0.700), 0.086, 0.090),
    'kneeR':    ((-0.102, -0.012, 0.505), 0.056, 0.060),
    'calfR':    ((-0.106, 0.020, 0.360), 0.062, 0.068),
    'ankleR':   ((-0.108, 0.018, 0.090), 0.036, 0.040),
    'heelR':    ((-0.108, 0.030, 0.035), 0.038, 0.034),
    'toeR':     ((-0.125, -0.150, 0.026), 0.044, 0.024),
    # left leg (relaxed, knee forward, foot turned out)
    'hipL':     ((0.104, 0.000, 0.885), 0.104, 0.106),
    'thighL':   ((0.128, -0.050, 0.700), 0.086, 0.090),
    'kneeL':    ((0.142, -0.085, 0.510), 0.056, 0.060),
    'calfL':    ((0.150, -0.040, 0.360), 0.062, 0.068),
    'ankleL':   ((0.160, -0.010, 0.090), 0.036, 0.040),
    'heelL':    ((0.160, 0.004, 0.035), 0.038, 0.034),
    'toeL':     ((0.215, -0.165, 0.026), 0.044, 0.024),
    # right arm — hangs, slightly away from the body
    'shoulderR': ((-0.208, 0.016, 1.418), 0.068, 0.066),
    'bicepR':   ((-0.250, 0.022, 1.300), 0.050, 0.052),
    'elbowR':   ((-0.272, 0.030, 1.150), 0.040, 0.042),
    'forearmR': ((-0.282, 0.000, 1.040), 0.040, 0.038),
    'wristR':   ((-0.288, -0.040, 0.905), 0.026, 0.030),
    'handR':    ((-0.286, -0.058, 0.790), 0.022, 0.040),
    # left arm — elbow bent a little, hand resting forward of the thigh
    'shoulderL': ((0.186, 0.016, 1.424), 0.068, 0.066),
    'bicepL':   ((0.240, 0.026, 1.310), 0.050, 0.052),
    'elbowL':   ((0.275, 0.036, 1.165), 0.040, 0.042),
    'forearmL': ((0.280, -0.030, 1.060), 0.040, 0.038),
    'wristL':   ((0.270, -0.100, 0.945), 0.026, 0.030),
    'handL':    ((0.258, -0.135, 0.840), 0.022, 0.040),
}
E = [
    ('pelvis', 'belly'), ('belly', 'waist'), ('waist', 'ribs'), ('ribs', 'chest'), ('chest', 'collar'),
    ('collar', 'neck'), ('neck', 'jaw'), ('jaw', 'head'), ('head', 'crown'),
    ('pelvis', 'hipR'), ('hipR', 'thighR'), ('thighR', 'kneeR'), ('kneeR', 'calfR'), ('calfR', 'ankleR'),
    ('ankleR', 'heelR'), ('heelR', 'toeR'),
    ('pelvis', 'hipL'), ('hipL', 'thighL'), ('thighL', 'kneeL'), ('kneeL', 'calfL'), ('calfL', 'ankleL'),
    ('ankleL', 'heelL'), ('heelL', 'toeL'),
    ('chest', 'shoulderR'), ('shoulderR', 'bicepR'), ('bicepR', 'elbowR'), ('elbowR', 'forearmR'),
    ('forearmR', 'wristR'), ('wristR', 'handR'),
    ('chest', 'shoulderL'), ('shoulderL', 'bicepL'), ('bicepL', 'elbowL'), ('elbowL', 'forearmL'),
    ('forearmL', 'wristL'), ('wristL', 'handL'),
]

names = list(J)
mesh = bpy.data.meshes.new('skeleton')
mesh.from_pydata([J[n][0] for n in names], [(names.index(a), names.index(b)) for a, b in E], [])
mesh.update()
fig = bpy.data.objects.new('SandFigure', mesh)
scene.collection.objects.link(fig)
bpy.context.view_layer.objects.active = fig
fig.select_set(True)

# keep an editable copy of the bare skeleton in the .blend so the construction is readable
skel = bpy.data.objects.new('Skeleton_guide', mesh.copy())
skel.location.x = 1.0
scene.collection.objects.link(skel)

# ---------------------------------------------------------------- modifier stack
skin = fig.modifiers.new('Skin', 'SKIN')
skin.use_smooth_shade = True
skin.branch_smoothing = 0.6
for i, n in enumerate(names):
    v = mesh.skin_vertices[0].data[i]
    v.radius = (J[n][1], J[n][2])
    v.use_root = (n == 'pelvis')

sub = fig.modifiers.new('Subdivision', 'SUBSURF')
sub.levels = sub.render_levels = 3

rem = fig.modifiers.new('Remesh_watertight', 'REMESH')   # one closed manifold surface for the particle fill
rem.mode = 'VOXEL'
rem.voxel_size = 0.011
rem.adaptivity = 0.0
rem.use_smooth_shade = True

sm = fig.modifiers.new('Smooth', 'CORRECTIVE_SMOOTH')
sm.factor = 0.7
sm.iterations = 12
sm.smooth_type = 'SIMPLE'
sm.use_only_smooth = True

bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
ev = fig.evaluated_get(dg)
final = bpy.data.meshes.new_from_object(ev, depsgraph=dg)
baked = bpy.data.objects.new('SandFigure_baked', final)
scene.collection.objects.link(baked)

# put the soles exactly on z = 0 and report
zmin = min(v.co.z for v in final.vertices)
for v in final.vertices:
    v.co.z -= zmin
final.update()
bm = bmesh.new(); bm.from_mesh(final)
closed = all(e.is_manifold for e in bm.edges)
vol = bm.calc_volume()
bm.free()
zs = [v.co.z for v in final.vertices]; xs = [v.co.x for v in final.vertices]
print(f'[sand] figure: {len(final.vertices)} verts, {len(final.polygons)} faces, manifold={closed}, '
      f'volume={vol:.4f} m^3, height={max(zs):.3f}, width={max(xs)-min(xs):.3f}')

# ---------------------------------------------------------------- dressing: plinth-less ground, key light, camera (for the .blend)
mat = bpy.data.materials.new('Sandstone')
mat.diffuse_color = (0.78, 0.60, 0.38, 1)
mat.roughness = 0.9
final.materials.append(mat)
bpy.ops.object.select_all(action='DESELECT')
key = bpy.data.objects.new('Key_raking', bpy.data.lights.new('Key_raking', 'SUN'))
key.rotation_euler = (math.radians(72), 0, math.radians(-115)); key.data.energy = 4; key.data.color = (1.0, 0.78, 0.5)
scene.collection.objects.link(key)
cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
cam.location = (0.4, -5.2, 1.15); cam.rotation_euler = (math.radians(88), 0, math.radians(4)); cam.data.lens = 60
scene.collection.objects.link(cam); scene.camera = cam
fig.hide_render = True; fig.hide_set(True)

# ---------------------------------------------------------------- export
baked.select_set(True)
bpy.context.view_layer.objects.active = baked
bpy.ops.export_scene.gltf(filepath=OUT_GLB, export_format='GLB', use_selection=True, export_yup=True,
                          export_apply=True, export_materials='NONE', export_normals=True)
print('[sand] wrote', OUT_GLB, os.path.getsize(OUT_GLB) // 1024, 'KB')
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
print('[sand] saved', OUT_BLEND)

# preview render (workbench) for a quick look: front + 3/4
if '--preview' in os.sys.argv:
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y = 700, 1000
    scene.display.shading.light = 'STUDIO'
    scene.world = bpy.data.worlds.new('w')
    for tag, loc, rz in (('front', (0, -5.4, 0.95), 0), ('side', (5.4, 0, 0.95), 90), ('q', (3.6, -4.0, 0.95), 42)):
        cam.location = loc; cam.rotation_euler = (math.radians(90), 0, math.radians(rz)); cam.data.lens = 85
        scene.render.filepath = os.path.join(ROOT, 'cache', 'sand', f'bl_{tag}.png')
        bpy.ops.render.render(write_still=True)
