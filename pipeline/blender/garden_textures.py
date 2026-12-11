# Japanese garden — seamless surface textures, Blender side.
# Run:  tools/bl pipeline/blender/garden_textures.py [-- --only moss,gravel] [--ss 4]      (about two minutes for all twelve)
#
# Every surface is a real procedural node material (blend/garden_textures.blend, one named material per surface).
# The 4D Noise / Voronoi nodes are driven by a torus mapping of the UVs,
#       (Ru cos 2πu, Ru sin 2πu, Rv cos 2πv | W = Rv sin 2πv),   Ru = cells_u / 2π, Rv = cells_v / 2π
# which is a flat (Clifford) torus: locally undistorted, periodic in u and v, so everything tiles; Ru ≠ Rv stretches a
# pattern along the trunk / culm / grain.  Each material is baked on a 0..1 UV triangle with two Cycles Emission bakes
# (albedo; height-mm + roughness), the rest is numpy:
#   <name>_c.webp  sRGB albedo, no lighting
#   <name>_n.png   RGBA channel-packed data: R,G = tangent normal x,y (n*0.5+0.5, OpenGL, +Y up), B = roughness,
#                  A = height (0.5 = mean surface, full 0..1 range = relief_mm in materials.json)
# Normals are the true slope of that same height over the tile's real size (normal_strength 1), wrap-around differences.
# 8-bit values are rounded to coarser steps where a surface is rough and steep (steps_8bit in materials.json): that is
# what keeps everything under the 14 MB budget. WebP quality 100 is lossless (used for the streaky bamboo and wood, where
# lossy blocks leave a one-level step at the wrap).
# Also: materials.json, cache/garden/tex_<name>_preview.png (3x3 tiling: albedo | raking light) and tex_<name>_detail.png
# (1:1 crops across both seams: albedo, lit, height, roughness).
import bpy, sys, os, json, math, time
import numpy as np
from types import SimpleNamespace as NS

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(ROOT, 'web/public/data/garden/tex')
CACHE = os.path.join(ROOT, 'cache/garden')
BLEND = os.path.join(ROOT, 'blend/garden_textures.blend')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS and ARGS.index(name) + 1 < len(ARGS) else default
ONLY = [s for s in (arg('--only') or '').split(',') if s]
RES = 1024
SS = int(arg('--ss', 4))                    # antialiasing: bake at SS x the size, one sample per texel, box-filter down in numpy.
                                            # (Multi-sample bakes on the Metal GPU differ by a few float ulps from run to run;
                                            # single-sample ones are bit-identical, so the files come out the same every time.)
BUDGET_MB = 14.0                            # everything this script writes into tex/
H_BIAS = 100.0                              # mm added to the height for the bake so the emission is never negative
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)

# ------------------------------------------------------------------ numpy helpers
def srgb_to_lin(c):
    c = np.asarray(c, np.float64); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, None); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
def lin(c):
    """'#rrggbb' or (r, g, b) 0..255 sRGB -> linear RGBA tuple for node sockets."""
    if isinstance(c, str): c = [int(c.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)]
    return (*[float(v) for v in srgb_to_lin(np.array(c[:3]) / 255.0)], 1.0)
def gauss_wrap(a, sigma):
    """Periodic Gaussian blur (exact, via FFT)."""
    if sigma <= 0: return a
    fy = np.fft.fftfreq(a.shape[0])[:, None]; fx = np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy)), s=a.shape)
def box_down(a, f):
    h, w = a.shape[:2]; return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean((1, 3))
def u8(a): return np.clip(np.round(np.asarray(a) * 255.0), 0, 255).astype(np.uint8)
def seam(a):
    """Seam check. For the v wrap (first row against last) and the u wrap (first column against last): the mean absolute
    wrap-around difference and the largest interior neighbour difference, both as multiples of the mean interior
    neighbour difference. A seamless tile has a wrap figure near 1 and no larger than the interior maximum."""
    a = a.astype(np.float64)
    if a.ndim == 2: a = a[..., None]
    out = {}
    for axis, key in ((0, 'v_wrap'), (1, 'u_wrap')):
        d = np.abs(a - np.roll(a, 1, axis)).mean(tuple(i for i in range(3) if i != axis))     # d[0] is the wrap pair
        m = max(d[1:].mean(), 1e-9)
        out[key] = [round(float(d[0] / m), 2), round(float(d[1:].max() / m), 2)]
    return out

def save_image(path, arr, fmt='PNG', colorspace='sRGB', quality=None, data=False):
    """arr: float 0..1 or uint8, (h, w, 3|4), row 0 = bottom (v = 0), already in the file's encoding."""
    if arr.dtype == np.uint8: arr = arr.astype(np.float32) / 255.0
    h, w, ch = arr.shape
    im = bpy.data.images.new('save_tmp', w, h, alpha=(ch == 4))
    im.colorspace_settings.name = 'Non-Color' if data else colorspace
    im.alpha_mode = 'CHANNEL_PACKED' if ch == 4 else 'NONE'
    p = np.ones((h, w, 4), np.float32); p[..., :ch] = arr
    im.pixels.foreach_set(p.ravel()); im.filepath_raw = path; im.file_format = fmt
    if data and fmt == 'PNG':                       # Image.save() ignores PNG compression; save_render honours the scene's
        s = bpy.context.scene.render.image_settings
        s.file_format = 'PNG'; s.color_mode = 'RGBA' if ch == 4 else 'RGB'; s.color_depth = '8'; s.compression = 100
        im.save_render(path, scene=bpy.context.scene)
    elif quality: im.save(quality=quality)
    else: im.save()
    bpy.data.images.remove(im)
    return os.path.getsize(path)

def load_image(path, data=False):
    im = bpy.data.images.load(path, check_existing=False)
    if data: im.colorspace_settings.name = 'Non-Color'; im.alpha_mode = 'CHANNEL_PACKED'
    w, h = im.size; px = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(px)
    info = (im.channels, im.depth); bpy.data.images.remove(im)
    return np.round(px.reshape(h, w, 4) * 255).astype(np.uint8), info

# ------------------------------------------------------------------ scene + bake rig
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'; prefs.get_devices()
for d in prefs.devices: d.use = d.type == 'METAL'
scene.cycles.device = 'GPU'; scene.cycles.seed = 0
scene.cycles.use_denoising = False; scene.cycles.use_adaptive_sampling = False

def make_bake_rig():
    """One triangle whose UVs cover 0..1 with room to spare: no diagonal edge crosses the tile."""
    me = bpy.data.meshes.new('bake_triangle'); me.from_pydata([(0, 0, 0), (2, 0, 0), (0, 2, 0)], [], [(0, 1, 2)])
    uv = me.uv_layers.new(name='UVMap')
    for i, c in enumerate([(0, 0), (2, 0), (0, 2)]): uv.data[i].uv = c
    ob = bpy.data.objects.new('bake_triangle', me); scene.collection.objects.link(ob); return ob
RIG = make_bake_rig()

def bake_emit(mat, socket, name):
    nt = mat.node_tree; N, L = nt.nodes, nt.links
    out = next(n for n in N if n.bl_idname == 'ShaderNodeOutputMaterial')
    old = [(l.from_socket, l.to_socket) for l in out.inputs['Surface'].links] + [(l.from_socket, l.to_socket) for l in out.inputs['Displacement'].links]
    for l in list(out.inputs['Surface'].links) + list(out.inputs['Displacement'].links): L.remove(l)
    em = N.new('ShaderNodeEmission'); L.new(socket, em.inputs['Color']); L.new(em.outputs[0], out.inputs['Surface'])
    R = RES * SS
    img = bpy.data.images.new('bake_' + name, R, R, alpha=False, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
    tex = N.new('ShaderNodeTexImage'); tex.image = img
    for n in N: n.select = False
    tex.select = True; N.active = tex
    RIG.data.materials.clear(); RIG.data.materials.append(mat)
    scene.cycles.samples = 1                                            # the one sample sits at the texel centre
    b = scene.render.bake; b.margin = 0; b.use_clear = True; b.target = 'IMAGE_TEXTURES'
    bpy.context.view_layer.objects.active = RIG
    for o in scene.objects: o.select_set(o is RIG)
    bpy.ops.object.bake(type='EMIT')
    px = np.empty(R * R * 4, np.float32); img.pixels.foreach_get(px)
    N.remove(tex); N.remove(em); bpy.data.images.remove(img)
    for a, b_ in old: L.new(a, b_)
    return px.reshape(RES, SS, RES, SS, 4).mean((1, 3), dtype=np.float64)[..., :3]      # row 0 = v 0 (bottom)

# ------------------------------------------------------------------ node groups shared by all materials
TWO_PI = 2 * math.pi
ROT4 = np.linalg.qr(np.random.default_rng(11).normal(size=(4, 4)))[0]      # fixed generic rotation of the 4D torus
def _grp_math(N, L, op, a, b=None, c=None):
    n = N.new('ShaderNodeMath'); n.operation = op
    for i, v in enumerate((a, b, c)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: L.new(v, n.inputs[i])
    return n.outputs[0]

def torus_group():
    g = bpy.data.node_groups.get('Torus Coordinates')
    if g: return g
    g = bpy.data.node_groups.new('Torus Coordinates', 'ShaderNodeTree')
    g.description = '4D coordinates on a flat torus: periodic in U and V. Cells U / V = noise cells across the tile at scale 1.'
    for nm, dv in (('Cells U', 8.0), ('Cells V', 8.0), ('Seed', 0.0), ('Offset U', 0.0), ('Offset V', 0.0)):
        s = g.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat'); s.default_value = dv
    g.interface.new_socket('Vector', in_out='OUTPUT', socket_type='NodeSocketVector')
    g.interface.new_socket('W', in_out='OUTPUT', socket_type='NodeSocketFloat')
    N, L = g.nodes, g.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    tc = N.new('ShaderNodeTexCoord'); sep = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['UV'], sep.inputs[0])
    au = _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'ADD', sep.outputs[0], gi.outputs['Offset U']), TWO_PI)
    av = _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'ADD', sep.outputs[1], gi.outputs['Offset V']), TWO_PI)
    ru = _grp_math(N, L, 'DIVIDE', gi.outputs['Cells U'], TWO_PI); rv = _grp_math(N, L, 'DIVIDE', gi.outputs['Cells V'], TWO_PI)
    # the four torus coordinates, then a fixed generic 4D rotation: Blender's noise and Voronoi sit on an integer lattice,
    # and an unrotated torus runs parallel to the lattice axes four times per turn, which shows as bands of more regular cells
    P = [_grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'COSINE', au), ru), _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'SINE', au), ru),
         _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'COSINE', av), rv), _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'SINE', av), rv)]
    sd = gi.outputs['Seed']
    def row(i, k):
        acc = _grp_math(N, L, 'MULTIPLY', sd, k)
        for j in range(4): acc = _grp_math(N, L, 'MULTIPLY_ADD', P[j], float(ROT4[i, j]), acc)
        return acc
    cx = N.new('ShaderNodeCombineXYZ')
    for i, k in enumerate((12.9898, 78.233, 37.719)): L.new(row(i, k), cx.inputs[i])
    L.new(cx.outputs[0], go.inputs['Vector']); L.new(row(3, 53.117), go.inputs['W'])
    layout(g); return g

def local_group():
    g = bpy.data.node_groups.get('Torus Local Offset')
    if g: return g
    g = bpy.data.node_groups.new('Torus Local Offset', 'ShaderNodeTree')
    g.description = 'Offset from a Voronoi feature point, projected on the torus tangents: X along U, Y along V (noise units).'
    for nm, st in (('Vector', 'NodeSocketVector'), ('W', 'NodeSocketFloat'), ('Position', 'NodeSocketVector'), ('Position W', 'NodeSocketFloat')):
        g.interface.new_socket(nm, in_out='INPUT', socket_type=st)
    g.interface.new_socket('X', in_out='OUTPUT', socket_type='NodeSocketFloat')
    g.interface.new_socket('Y', in_out='OUTPUT', socket_type='NodeSocketFloat')
    N, L = g.nodes, g.links
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    tc = N.new('ShaderNodeTexCoord'); sep = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['UV'], sep.inputs[0])
    au = _grp_math(N, L, 'MULTIPLY', sep.outputs[0], TWO_PI); av = _grp_math(N, L, 'MULTIPLY', sep.outputs[1], TWO_PI)
    dv = N.new('ShaderNodeVectorMath'); dv.operation = 'SUBTRACT'; L.new(gi.outputs['Vector'], dv.inputs[0]); L.new(gi.outputs['Position'], dv.inputs[1])
    ds = N.new('ShaderNodeSeparateXYZ'); L.new(dv.outputs[0], ds.inputs[0])
    D = [ds.outputs[0], ds.outputs[1], ds.outputs[2], _grp_math(N, L, 'SUBTRACT', gi.outputs['W'], gi.outputs['Position W'])]
    def unrot(j):                                           # component j of the offset, back in the unrotated torus frame
        acc = _grp_math(N, L, 'MULTIPLY', D[0], float(ROT4[0, j]))
        for i in range(1, 4): acc = _grp_math(N, L, 'MULTIPLY_ADD', D[i], float(ROT4[i, j]), acc)
        return acc
    x = _grp_math(N, L, 'SUBTRACT', _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'COSINE', au), unrot(1)), _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'SINE', au), unrot(0)))
    y = _grp_math(N, L, 'SUBTRACT', _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'COSINE', av), unrot(3)), _grp_math(N, L, 'MULTIPLY', _grp_math(N, L, 'SINE', av), unrot(2)))
    L.new(x, go.inputs['X']); L.new(y, go.inputs['Y'])
    layout(g); return g

def layout(nt):
    """Columns by distance from the output, so the tree is readable when someone opens the file."""
    N = list(nt.nodes); depth = {n: 0 for n in N}
    changed = True; guard = 0
    while changed and guard < 400:
        changed = False; guard += 1
        for l in nt.links:
            if depth[l.from_node] < depth[l.to_node] + 1: depth[l.from_node] = depth[l.to_node] + 1; changed = True
    cols = {}
    for n in N: cols.setdefault(depth[n], []).append(n)
    ypos = {}
    for d in sorted(cols):
        def key(n):
            ys = [ypos[l.to_node] for o in n.outputs for l in o.links if l.to_node in ypos]
            return -(sum(ys) / len(ys)) if ys else 0.0
        y = 0.0
        for n in sorted(cols[d], key=key):
            n.location = (-d * 230.0, y); ypos[n] = y
            y -= 60.0 + 24.0 * (len([i for i in n.inputs if i.enabled]) + len([o for o in n.outputs if o.enabled])) + (120 if n.bl_idname == 'ShaderNodeValToRGB' else 0)
        for n in cols[d]: n.location.y += -y / 2; ypos[n] = n.location.y

# ------------------------------------------------------------------ node graph builder
class S:
    """A node output with arithmetic sugar: every operation adds a Math node to the material."""
    __slots__ = ('g', 'o')
    def __init__(s, g, o): s.g = g; s.o = o
    def __add__(s, b): return s.g.math('ADD', s, b)
    __radd__ = __add__
    def __sub__(s, b): return s.g.math('SUBTRACT', s, b)
    def __rsub__(s, b): return s.g.math('SUBTRACT', b, s)
    def __mul__(s, b): return s.g.math('MULTIPLY', s, b)
    __rmul__ = __mul__
    def __truediv__(s, b): return s.g.math('DIVIDE', s, b)
    def __rtruediv__(s, b): return s.g.math('DIVIDE', b, s)
    def __neg__(s): return s.g.math('MULTIPLY', s, -1.0)
    def __pow__(s, b): return s.g.math('POWER', s, b)
    def abs(s): return s.g.math('ABSOLUTE', s)
    def sqrt(s): return s.g.math('SQRT', s)
    def fract(s): return s.g.math('FRACT', s)
    def floor(s): return s.g.math('FLOOR', s)
    def sin(s): return s.g.math('SINE', s)
    def cos(s): return s.g.math('COSINE', s)
    def max(s, b): return s.g.math('MAXIMUM', s, b)
    def min(s, b): return s.g.math('MINIMUM', s, b)
    def gt(s, b): return s.g.math('GREATER_THAN', s, b)
    def lt(s, b): return s.g.math('LESS_THAN', s, b)
    def clamp(s): return s.g.math('ADD', s, 0.0, clamp=True)
    def sm(s, lo, hi): return s.g.sm(s, lo, hi)

class Graph:
    def __init__(g, name):
        g.mat = bpy.data.materials.new(name)
        if g.mat.node_tree is None: g.mat.use_nodes = True
        g.nt = g.mat.node_tree; g.N = g.nt.nodes; g.L = g.nt.links
        for n in list(g.N): g.N.remove(n)
        g.tag = None; g.tint = None
        tc = g.new('ShaderNodeTexCoord'); sep = g.new('ShaderNodeSeparateXYZ', 'UV'); g.L.new(tc.outputs['UV'], sep.inputs[0])
        g.u = S(g, sep.outputs[0]); g.v = S(g, sep.outputs[1])
    # sections colour and label the nodes they create
    def section(g, name, tint=None):
        g.tag = name
        g.tint = tint or [(0.20, 0.26, 0.20), (0.26, 0.22, 0.18), (0.18, 0.22, 0.28), (0.26, 0.24, 0.16), (0.24, 0.18, 0.24), (0.17, 0.25, 0.25)][sum(map(ord, name)) % 6]
    def new(g, typ, label=None, **props):
        n = g.N.new(typ)
        for k, v in props.items(): setattr(n, k, v)
        if label: n.label = label
        elif g.tag and typ in ('ShaderNodeTexNoise', 'ShaderNodeTexVoronoi', 'ShaderNodeValToRGB', 'ShaderNodeGroup'): n.label = g.tag
        if g.tint: n.use_custom_color = True; n.color = g.tint
        return n
    def put(g, sock, v):
        if isinstance(v, S): g.L.new(v.o, sock)
        elif sock.type == 'RGBA': sock.default_value = lin(v) if isinstance(v, str) or max(v) > 1.0 else (*v[:3], 1.0)
        else: sock.default_value = v
    def math(g, op, a, b=None, c=None, clamp=False):
        n = g.new('ShaderNodeMath', operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None: g.put(n.inputs[i], v)
        return S(g, n.outputs[0])
    def maprange(g, x, a, b, c=0.0, d=1.0, interp='SMOOTHSTEP'):
        n = g.new('ShaderNodeMapRange', interpolation_type=interp, clamp=True)
        for i, v in enumerate((x, a, b, c, d)): g.put(n.inputs[i], v)
        return S(g, n.outputs[0])
    def sm(g, x, lo, hi): return g.maprange(x, lo, hi, 0.0, 1.0, 'SMOOTHSTEP')
    def mix(g, f, a, b):
        n = g.new('ShaderNodeMix', data_type='FLOAT', clamp_factor=True)
        g.put(n.inputs[0], f); g.put(n.inputs[2], a); g.put(n.inputs[3], b); return S(g, n.outputs[0])
    def mixc(g, f, a, b, blend='MIX'):
        n = g.new('ShaderNodeMix', data_type='RGBA', blend_type=blend, clamp_factor=True)
        g.put(n.inputs[0], f); g.put(n.inputs[6], a); g.put(n.inputs[7], b); return S(g, n.outputs[2])
    def shade(g, c, k):
        """colour * scalar"""
        n = g.new('ShaderNodeVectorMath', operation='SCALE'); g.L.new(c.o, n.inputs[0]); g.put(n.inputs['Scale'], k); return S(g, n.outputs[0])
    def hsv(g, c, h=0.5, s=1.0, v=1.0):
        n = g.new('ShaderNodeHueSaturation'); g.put(n.inputs['Hue'], h); g.put(n.inputs['Saturation'], s); g.put(n.inputs['Value'], v)
        n.inputs['Factor'].default_value = 1.0; g.put(n.inputs['Color'], c); return S(g, n.outputs[0])
    def ramp(g, x, stops, interp='LINEAR', label=None):
        n = g.new('ShaderNodeValToRGB', label); cr = n.color_ramp; cr.interpolation = interp
        e0, e1 = cr.elements[0], cr.elements[1]
        e0.position, e0.color = stops[0][0], lin(stops[0][1]); e1.position, e1.color = stops[-1][0], lin(stops[-1][1])
        for p, c in stops[1:-1]: cr.elements.new(p).color = lin(c)
        g.put(n.inputs[0], x); return S(g, n.outputs[0])
    def rgb(g, c):
        n = g.new('ShaderNodeSeparateColor'); g.L.new(c.o, n.inputs[0]); return S(g, n.outputs[0]), S(g, n.outputs[1]), S(g, n.outputs[2])
    # coordinates
    def torus(g, nu, nv=None, seed=0.0, du=0.0, dv=0.0):
        n = g.new('ShaderNodeGroup'); n.node_tree = torus_group()
        n.inputs['Cells U'].default_value = nu; n.inputs['Cells V'].default_value = nu if nv is None else nv; n.inputs['Seed'].default_value = seed
        n.inputs['Offset U'].default_value = du; n.inputs['Offset V'].default_value = dv
        n.label = 'torus %g x %g' % (nu, nu if nv is None else nv)
        return NS(vec=S(g, n.outputs['Vector']), w=S(g, n.outputs['W']))
    def warp(g, co, amount, by, detail=2.0, rough=0.5):
        """Domain warp: push the 4D coordinates around with another (periodic) noise."""
        nz = g.noise(by, detail=detail, rough=rough, out='Color')
        d = g.new('ShaderNodeVectorMath', operation='SUBTRACT'); g.L.new(nz.o, d.inputs[0]); d.inputs[1].default_value = (0.5, 0.5, 0.5)
        sc = g.new('ShaderNodeVectorMath', operation='SCALE'); g.L.new(d.outputs[0], sc.inputs[0]); g.put(sc.inputs['Scale'], amount)
        ad = g.new('ShaderNodeVectorMath', operation='ADD'); g.L.new(co.vec.o, ad.inputs[0]); g.L.new(sc.outputs[0], ad.inputs[1])
        r, gg, b = g.rgb(nz)
        return NS(vec=S(g, ad.outputs[0]), w=co.w + (gg - 0.5) * amount)
    # textures
    def noise(g, co, scale=1.0, detail=0.0, rough=0.5, lac=2.0, dist=0.0, kind='FBM', out='Factor', norm=True):
        n = g.new('ShaderNodeTexNoise', noise_dimensions='4D', noise_type=kind, normalize=norm)
        g.L.new(co.vec.o, n.inputs['Vector']); g.L.new(co.w.o, n.inputs['W'])
        for k, v in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Lacunarity', lac), ('Distortion', dist)): g.put(n.inputs[k], v)
        return S(g, n.outputs[out])
    def voronoi(g, co, feature='F1', scale=1.0, rand=1.0, smooth=0.5):
        n = g.new('ShaderNodeTexVoronoi', voronoi_dimensions='4D', feature=feature)
        g.L.new(co.vec.o, n.inputs['Vector']); g.L.new(co.w.o, n.inputs['W'])
        n.inputs['Scale'].default_value = scale; n.inputs['Randomness'].default_value = rand
        if feature == 'SMOOTH_F1': n.inputs['Smoothness'].default_value = smooth
        return n
    def cells(g, co, edge=True, local=True):
        """Voronoi cells on the torus: d = distance to the feature point, r1..r3 = per-cell randoms, edge = distance to the
        cell border, x / y = in-surface offset from the feature point (cell units when the torus is isotropic)."""
        f = g.voronoi(co, 'F1'); c = NS(d=S(g, f.outputs['Distance']), col=S(g, f.outputs['Color']))
        c.r1, c.r2, c.r3 = g.rgb(c.col)
        if edge: c.edge = S(g, g.voronoi(co, 'DISTANCE_TO_EDGE').outputs['Distance'])
        if local:
            n = g.new('ShaderNodeGroup'); n.node_tree = local_group()
            g.L.new(co.vec.o, n.inputs['Vector']); g.L.new(co.w.o, n.inputs['W'])
            g.L.new(f.outputs['Position'], n.inputs['Position']); g.L.new(f.outputs['W'], n.inputs['Position W'])
            c.x = S(g, n.outputs['X']); c.y = S(g, n.outputs['Y'])
            c.r = (c.x * c.x + c.y * c.y).sqrt()
        return c
    def rot(g, x, y, ang):
        ca, sa = ang.cos(), ang.sin(); return x * ca + y * sa, y * ca - x * sa
    # outputs
    def finish(g, color, height_mm, rough):
        g.section('output', (0.12, 0.12, 0.12))
        rr = g.new('NodeReroute'); rr.label = 'ALBEDO'; g.L.new(color.o, rr.inputs[0])
        rh = g.new('NodeReroute'); rh.label = 'HEIGHT (mm)'; g.L.new(height_mm.o, rh.inputs[0])
        ro = g.new('NodeReroute'); ro.label = 'ROUGHNESS'; g.L.new(rough.o, ro.inputs[0])
        bsdf = g.new('ShaderNodeBsdfPrincipled'); out = g.new('ShaderNodeOutputMaterial')
        bump = g.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 1.0; bump.inputs['Distance'].default_value = 0.001   # mm -> m
        disp = g.new('ShaderNodeDisplacement'); disp.inputs['Scale'].default_value = 0.001; disp.inputs['Midlevel'].default_value = 0.0
        g.L.new(rr.outputs[0], bsdf.inputs['Base Color']); g.L.new(ro.outputs[0], bsdf.inputs['Roughness'])
        g.L.new(rh.outputs[0], bump.inputs['Height']); g.L.new(bump.outputs[0], bsdf.inputs['Normal'])
        g.L.new(rh.outputs[0], disp.inputs['Height'])
        g.L.new(bsdf.outputs[0], out.inputs['Surface']); g.L.new(disp.outputs[0], out.inputs['Displacement'])
        pk = g.new('ShaderNodeCombineColor', 'bake pack: height + %g mm, roughness' % H_BIAS)
        g.L.new((height_mm + H_BIAS).o, pk.inputs[0]); g.L.new(rough.o, pk.inputs[1])
        g.albedo = rr.outputs[0]; g.pack = pk.outputs[0]
        layout(g.nt)
        return g

# ------------------------------------------------------------------ shared pattern pieces
def more_randoms(g, col, k=7.31):
    """Three more per-cell randoms from a Voronoi colour."""
    n = g.new('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    sc = g.new('ShaderNodeVectorMath', operation='SCALE'); g.L.new(col.o, sc.inputs[0]); sc.inputs['Scale'].default_value = k
    g.L.new(sc.outputs[0], n.inputs['Vector'])
    return g.rgb(S(g, n.outputs['Color']))

def lichen(g, n, seed, thr=0.60, soft=0.035):
    """Crusty blotches with ragged, lobed edges. Returns (mask 0..1, inner 0..1 rising toward the middle of a patch)."""
    co = g.warp(g.torus(n, n, seed), 0.45, g.torus(n * 3.5, n * 3.5, seed + 0.31), detail=3, rough=0.6)
    m = g.noise(co, detail=3, rough=0.55)
    fine = g.noise(g.torus(n * 26, n * 26, seed + 0.57), detail=2, rough=0.6)
    v = m + (fine - 0.5) * 0.16
    return g.sm(v, thr, thr + soft), g.sm(v, thr, thr + 0.14)

def stones(g, co, density, rmin, rmax, stretch=0.6):
    """Sparse rounded stones, one per chosen Voronoi cell: an ellipse at a random angle, smoothly limited by the cell so
    nothing is ever cut straight. Returns cell data plus .mask (footprint) and .dome (0..1 height)."""
    c = g.cells(co)
    c.q1, c.q2, c.q3 = more_randoms(g, c.col)
    a, b = g.rot(c.x, c.y, c.r3 * TWO_PI)
    rad = c.r2 * (rmax - rmin) + rmin
    b = b * (c.q1 * stretch + 1.0)
    q = (a * a + b * b).sqrt() / rad
    f = g.math('SMOOTH_MIN', 1.0 - q, (c.edge - 0.03) / (rad * 0.6), 0.3)
    present = c.r1.lt(density)
    c.f = f
    c.dome = (f * (2.0 - f)).clamp().sqrt() * present
    c.mask = g.sm(f, 0.0, 0.10) * present
    return c

def flecks(g, co, density, half_len, half_wid, ragged=0.0, rag_co=None, angle=None):
    """Sparse elongated bits (leaf fragments, straw) with a random direction per cell. Returns cell data plus .mask,
    .a / .b (along / across, -1..1 inside the fleck)."""
    c = g.cells(co)
    c.q1, c.q2, c.q3 = more_randoms(g, c.col)
    a, b = g.rot(c.x, c.y, c.r3 * TWO_PI if angle is None else (c.r3 - 0.5) * 0.06 + angle)
    c.a = a / (half_len * (c.q1 * 0.5 + 0.6)); c.b = b / (half_wid * (c.q2 * 0.5 + 0.6))
    e = 1.0 - c.a * c.a - c.b * c.b
    f = g.math('SMOOTH_MIN', e, (c.edge - 0.02) * 8.0, 0.2)
    if ragged: f = f - (g.noise(rag_co, detail=2, rough=0.6) - 0.5) * ragged
    c.mask = g.sm(f, 0.0, 0.25) * c.r1.lt(density)
    return c

def grains(g, nu, nv=None, seed=0.0):
    """One random value per cell of a fine Voronoi: crisp grain, or crisp fibres when the torus is stretched."""
    return g.rgb(S(g, g.voronoi(g.torus(nu, nv, seed), 'F1').outputs['Color']))[0]

def cracks(g, nu, nv, seed, width, warp=0.0, by=None):
    """Crack lines of even width along Voronoi cell borders: a point is on a crack when a tap `width` away (in UV) lands
    in another cell. (The node's own distance-to-edge is measured in 4D, so on the torus slice it fattens into blobs
    wherever the slice grazes a cell wall.) Returns 0 / 1; the supersampled bake antialiases it."""
    off = None
    if warp:
        nz = g.noise(by, detail=1, out='Color')
        d = g.new('ShaderNodeVectorMath', operation='SUBTRACT'); g.L.new(nz.o, d.inputs[0]); d.inputs[1].default_value = (0.5, 0.5, 0.5)
        sc = g.new('ShaderNodeVectorMath', operation='SCALE'); g.L.new(d.outputs[0], sc.inputs[0]); sc.inputs['Scale'].default_value = warp
        off = S(g, sc.outputs[0]); woff = (g.rgb(nz)[1] - 0.5) * warp
    def tap(du, dv):
        co = g.torus(nu, nv, seed, du, dv)
        if warp:
            ad = g.new('ShaderNodeVectorMath', operation='ADD'); g.L.new(co.vec.o, ad.inputs[0]); g.L.new(off.o, ad.inputs[1])
            co = NS(vec=S(g, ad.outputs[0]), w=co.w + woff)
        return S(g, g.voronoi(co, 'F1').outputs['Color'])
    c0 = tap(0.0, 0.0); out = None
    for du, dv in ((width, 0.0), (-width, 0.0), (0.0, width), (0.0, -width)):
        dn = g.new('ShaderNodeVectorMath', operation='DISTANCE'); g.L.new(c0.o, dn.inputs[0]); g.L.new(tap(du, dv).o, dn.inputs[1])
        d = S(g, dn.outputs['Value']); out = d if out is None else out.max(d)
    return out.gt(1e-4)

def vein(g, a, b, phase, co, bend, width):
    """Straight line family a*u + b*v = const (integers, so it tiles), bent a little by a noise. Returns 0..1 on the lines."""
    t = g.u * float(a) + g.v * float(b) + phase + (g.noise(co, detail=2, rough=0.5) - 0.5) * bend
    return g.sm((t.fract() - 0.5).abs(), width, width * 0.25)

# ------------------------------------------------------------------ the materials: each returns (albedo, height in mm, roughness)
# Height detail is kept structural (plates, stones, fibres): per-pixel height noise only sparkles in real time and
# makes the data PNG several times larger. Fine speckle lives in the albedo.
HALF_PI = math.pi / 2

def m_bark_maple(g):
    g.section('fissures')
    n1 = g.noise(g.warp(g.torus(40, 3.6, 1.0), 0.28, g.torus(9, 3, 1.2), detail=1), detail=2, rough=0.5)
    where = g.sm(g.noise(g.torus(9, 3.5, 1.5), detail=2), 0.38, 0.60)
    fis = g.sm((n1 - 0.5).abs(), 0.028, 0.004) * where                # thin lines along the level lines of a stretched noise
    n2 = g.noise(g.torus(80, 9, 1.8), detail=1)
    hair = g.sm((n2 - 0.5).abs(), 0.020, 0.0) * g.sm(g.noise(g.torus(12, 6, 1.9), detail=1), 0.45, 0.60)
    g.section('lenticels')
    lent = g.sm(g.noise(g.torus(60, 22, 2.0), detail=1), 0.67, 0.75)   # short pale dashes
    g.section('skin')
    tone = g.noise(g.warp(g.torus(12, 5, 2.5), 0.5, g.torus(30, 12, 2.7)), detail=4, rough=0.6)
    col = g.ramp(tone, [(0.25, '#6a655d'), (0.5, '#858076'), (0.75, '#9e988c')])
    col = g.mixc(g.sm(g.noise(g.torus(5, 3, 3.0), detail=2), 0.4, 0.7) * 0.5, col, '#8a7862')
    streak = g.noise(g.torus(150, 9, 3.3), detail=2, rough=0.65)       # fine vertical streaking of the skin
    fibc = grains(g, 250, 30, 3.4)                                     # crisp short fibres
    pore = grains(g, 300, 220, 3.6)                                    # pore-scale mottling
    col = g.shade(col, streak * 0.20 + fibc * 0.12 + pore * 0.24 + 0.72)
    stripe = g.sm(g.noise(g.torus(26, 5.0, 3.9), detail=2), 0.56, 0.70)   # faint paler striations, a few centimetres long
    col = g.mixc(stripe * 0.12, col, '#aaa598')
    col = g.mixc(lent * 0.5, col, '#beb8a8')
    col = g.mixc(fis * 0.85, col, '#3a322b'); col = g.mixc(hair * 0.35, col, '#4b423a')
    g.section('lichen')
    film = g.sm(g.noise(g.torus(4, 3, 4.8), detail=3, rough=0.6), 0.50, 0.75)
    col = g.mixc(film * 0.25, col, '#7c876a')                           # soft algal film
    lm, li = lichen(g, 6.5, 4.0, thr=0.635)
    lcol = g.ramp(grains(g, 150, 150, 4.5), [(0.0, '#788368'), (0.5, '#949d84'), (1.0, '#b9bea9')])
    col = g.mixc(lm * 0.78, col, lcol)
    swell = g.noise(g.torus(5, 3, 5.0), detail=1)
    height = swell * 0.9 - fis * 1.1 - hair * 0.25 + lent * 0.16 + lm * 0.12 + li * 0.10 + (streak - 0.5) * 0.05
    rough = 0.76 + lm * 0.12 + fis * 0.10 + (tone - 0.5) * 0.15
    return col, height, rough

def m_bark_pine(g):
    g.section('plates')
    wob = g.noise(g.torus(24, 10, 1.8), detail=2, rough=0.55)
    chip = g.noise(g.torus(64, 30, 1.9), detail=1)
    co = g.warp(g.torus(7.0, 2.6, 1.0), 0.34, g.torus(15, 6.5, 1.4), detail=2, rough=0.55)
    edge = S(g, g.voronoi(co, 'DISTANCE_TO_EDGE').outputs['Distance'])
    p1, p2, p3 = g.rgb(S(g, g.voronoi(co, 'F1').outputs['Color']))
    e = edge + (chip - 0.5) * 0.03 + (wob - 0.5) * 0.05                # ragged, chipped plate edges
    fw = g.noise(g.torus(5, 3, 1.6), detail=1) * 0.06 + 0.025          # the furrows widen and pinch along the trunk
    plate = g.sm(e, fw * 0.35, fw)                                     # 0 in the furrow, 1 on the plate: a steep wall
    shoulder = g.sm(e, fw * 0.5, fw + 0.17)                            # plates are pillowed, highest in the middle
    deep = g.sm(e, fw * 0.5, 0.0)
    split = cracks(g, 5.0, 6.0, 1.5, 0.0020, 0.4, g.torus(12, 9, 1.6)) * plate      # thinner breaks across the plates
    g.section('flaking layers')
    t = edge * 2.4 + wob * 1.7 + p1 * 0.7
    LV = 3.4
    step = (t * LV).floor(); fr = (t * LV).fract()
    riser = g.sm(fr, 0.0, 0.10)                                        # sharp scalloped edge of each flake
    terr = (step + riser) / LV
    g.section('surface')
    crack = S(g, g.voronoi(g.warp(g.torus(30, 13, 2.0), 0.3, g.torus(60, 30, 2.3)), 'DISTANCE_TO_EDGE').outputs['Distance'])
    crack = g.sm(crack, 0.045, 0.0) * plate
    grain = g.noise(g.torus(120, 36, 2.6), detail=3, rough=0.65)
    fibc = grains(g, 230, 40, 2.8)
    height = plate * 6.0 + shoulder * 2.6 + plate * p3 * 2.0 + plate * terr * 3.0 - split * 2.0 - crack * 0.5
    g.section('colour')
    tone = (step * 0.37 + p2 * 0.6).fract()
    col = g.ramp(tone, [(0.0, '#4b4749'), (0.25, '#343036'), (0.5, '#5f5b5c'), (0.75, '#3d383d'), (1.0, '#7b7672')])
    col = g.shade(col, grain * 0.60 + fibc * 0.22 + 0.58)
    col = g.mixc(g.sm(fr, 0.16, 0.0) * plate * 0.40, col, '#684634')    # freshly exposed flake edges
    inner = g.shade(g.ramp(e / fw, [(0.0, '#38231b'), (0.5, '#4f3428'), (1.0, '#5e4638')]), fibc * 0.3 + 0.85)
    col = g.mixc(g.sm(e, fw * 0.95, fw * 0.45), col, inner)             # reddish-brown inner bark in the furrows
    col = g.mixc(split * 0.8, col, '#3a251d'); col = g.mixc(crack * 0.55, col, '#262020')
    rough = 0.90 + (wob - 0.5) * 0.10 + deep * 0.05
    return col, height, rough

def bamboo(g, dry):
    g.section('fibres')
    fibc = grains(g, 340, 2.5, 1.0)                                    # crisp fibres: slivers of a stretched Voronoi
    fib = g.noise(g.torus(250, 1.6, 1.05), detail=2, rough=0.65)
    fib2 = g.noise(g.torus(110, 2.2, 1.2), detail=1)
    band = g.noise(g.torus(40, 0.9, 1.3), detail=2, rough=0.55)        # broader streaks
    streak = g.noise(g.torus(9, 0.6, 1.6), detail=3, rough=0.5)        # long tonal streaks
    patch = g.noise(g.warp(g.torus(4.0, 1.6, 2.0), 0.5, g.torus(9, 5, 2.2)), detail=4, rough=0.65)
    mott = g.noise(g.torus(90, 40, 2.5), detail=2, rough=0.65)
    g.section('specks')
    sp = g.cells(g.torus(30, 30, 3.0), edge=False)
    rad = sp.r2 * 0.08 + 0.03
    speck = g.sm(sp.r, rad, rad * 0.5) * sp.r1.lt(0.25 if not dry else 0.45)
    g.section('colour')
    if not dry:
        col = g.ramp(band * 0.45 + streak * 0.55, [(0.34, '#235222'), (0.5, '#30652a'), (0.66, '#457b33')])
        col = g.shade(col, fibc * 0.16 + fib * 0.36 + fib2 * 0.24 + 0.62)
        col = g.mixc(g.sm(streak, 0.56, 0.80) * g.sm(g.noise(g.torus(5, 2.5, 1.8), detail=2), 0.35, 0.65) * 0.30, col, '#869244')   # yellowing streaks
        bloom = g.sm(patch + (fib2 - 0.5) * 0.25, 0.48, 0.70) * (mott * 1.2 + 0.1).clamp()
        col = g.mixc(bloom * 0.36, col, '#a9c2b0')                                   # waxy bloom
        col = g.mixc(speck * 0.5, col, '#2c3a20')
        height = (fibc - 0.5) * 0.03 + (fib - 0.5) * 0.06 + (fib2 - 0.5) * 0.06 + (band - 0.5) * 0.08 - speck * 0.04
        rough = 0.27 + bloom * 0.15 + (band - 0.5) * 0.08 + speck * 0.12
    else:
        col = g.ramp(band * 0.45 + streak * 0.55, [(0.34, '#a08257'), (0.5, '#bfa26f'), (0.66, '#d3ba89')])
        grey = g.sm(patch, 0.42, 0.66)
        col = g.mixc(grey * 0.6, col, g.ramp(band, [(0.35, '#82796c'), (0.65, '#a8a092')]))     # weathered silver-grey
        col = g.shade(col, fibc * 0.30 + fib * 0.50 + fib2 * 0.36 + 0.42)
        col = g.mixc(g.sm(streak, 0.58, 0.78) * 0.35, col, '#86633f')                # brown water stains
        slit = flecks(g, g.torus(22, 1.5, 2.8), 0.30, 0.42, 0.030, angle=HALF_PI)    # drying cracks along the culm
        col = g.mixc(slit.mask * 0.85, col, '#3d3024'); col = g.mixc(speck * 0.6, col, '#3a342c')
        height = (fibc - 0.5) * 0.08 + (fib - 0.5) * 0.14 + (fib2 - 0.5) * 0.14 + (band - 0.5) * 0.15 - slit.mask * 0.55 - speck * 0.04
        rough = 0.70 + grey * 0.10 + (fib2 - 0.5) * 0.15 + slit.mask * 0.1
    return col, height, rough
def m_bamboo(g): return bamboo(g, False)
def m_bamboo_dry(g): return bamboo(g, True)

def m_moss(g):
    g.section('cushions')
    cu = g.voronoi(g.warp(g.torus(5.5, 5.5, 1.0), 0.45, g.torus(12, 12, 1.3), detail=2), 'SMOOTH_F1', smooth=0.6)
    pil = g.sm(S(g, cu.outputs['Distance']), 0.80, 0.10)               # 1 on the pillow tops, 0 in the folds between
    swell = g.noise(g.torus(3, 3, 1.7), detail=2, rough=0.5)
    lump = g.noise(g.torus(17, 17, 1.9), detail=1)
    g.section('tufts')
    c = g.cells(g.warp(g.torus(90, 90, 2.0), 0.25, g.torus(30, 30, 2.4)))
    q1, q2, q3 = more_randoms(g, c.col)
    k = (c.r2 * 3.0).floor() + 6.0                                     # 6..8 leaves in a rosette
    star = (g.math('ARCTAN2', c.y, c.x) * k + c.r1 * TWO_PI).cos() * 0.5 + 0.5
    q = c.r / (q1 * 0.25 + 0.62)
    dome = (1.0 - q * q).clamp() * g.sm(c.edge, 0.0, 0.07)
    leaf = star * g.sm(q, 0.04, 0.4)
    tuft = dome * (leaf * 0.55 + 0.45)
    fine = g.noise(g.torus(300, 300, 2.7), detail=1, rough=0.7)
    g.section('colour')
    col = g.ramp(tuft + (fine - 0.5) * 0.22, [(0.0, '#1c2e12'), (0.2, '#2d4b19'), (0.5, '#476d21'), (0.78, '#6b902c'), (1.0, '#a0b646')])
    col = g.hsv(col, (c.r3 - 0.5) * 0.07 + 0.5, q2 * 0.35 + 0.72, q3 * 0.5 + 0.75)
    sun = g.sm(pil * 0.5 + swell * 0.9 + lump * 0.3, 0.75, 1.15)
    col = g.mixc(sun * 0.5, col, g.shade(g.hsv(col, 0.47, 1.05, 1.0), 1.25))            # yellow-green crowns
    damp = g.sm(g.noise(g.warp(g.torus(4.4, 4.4, 4.0), 0.5, g.torus(11, 11, 4.2)), detail=3, rough=0.6), 0.53, 0.68)
    col = g.mixc(damp * 0.6, col, g.shade(g.hsv(col, 0.53, 0.85, 1.0), 0.45))           # darker, damper patches
    col = g.shade(col, pil * 0.25 + 0.78)                               # folds a little darker
    height = pil * 11.0 + swell * 5.0 + lump * 2.0 + dome * 1.6 + leaf * dome * 0.5
    rough = 0.96 - damp * 0.12
    return col, height, rough

def m_gravel(g):
    def layer(n, seed, tag, keep):
        g.section(tag)
        c = g.cells(g.torus(n, n, seed))
        q1, q2, q3 = more_randoms(g, c.col)
        w1, w2, w3 = more_randoms(g, c.col, 3.77)
        # two tilted facets meeting in a ridge, with a rounded shoulder at the border: angular chips
        f1 = 1.0 + c.x * ((c.r1 - 0.5) * 1.6) + c.y * ((c.r2 - 0.5) * 1.6)
        f2 = 1.0 + c.x * ((q1 - 0.5) * 1.6) + c.y * ((q2 - 0.5) * 1.6)
        inset = w1 * 0.07
        c.body = g.sm(c.edge, inset, inset + 0.16) * w2.lt(keep)
        c.h = f1.min(f2) * c.body * (q3 * 0.45 + 0.55)
        pal = g.ramp(c.r3, [(0.0, '#e9e7e1'), (0.34, '#dcd9d1'), (0.50, '#c9c4b9'), (0.66, '#b2ada3'), (0.78, '#97938d'),
                            (0.83, '#66666a'), (0.87, '#a3a09a'), (0.90, '#bf9a78'), (0.93, '#cfc6b8'), (1.0, '#f0efea')], label=tag + ' palette')
        c.colour = g.shade(pal, w3 * 0.20 + 0.90); c.q = q3
        return c
    A = layer(60, 1.0, 'stones upper', 0.86); B = layer(74, 2.0, 'stones lower', 2.0)
    g.section('combine')
    hB = B.h * 0.62 - 0.10
    top = g.sm(A.h - hB, -0.02, 0.02)                                   # 1 where the upper stone wins
    h = A.h.max(hB)
    col = g.mixc(top, g.shade(B.colour, 0.84), A.colour)
    g.section('grain')
    speck = grains(g, 400, 400, 3.0)                                    # granite speckle inside each chip (albedo only)
    cloud = g.noise(g.torus(110, 110, 3.3), detail=1)
    col = g.shade(col, speck * 0.22 + cloud * 0.24 + 0.77)
    gap = g.sm(h, 0.14, 0.0)                                            # dusty dirt between the stones
    col = g.mixc(gap * 0.9, col, '#756d61')
    col = g.shade(col, g.sm(h, 0.0, 0.5) * 0.18 + 0.82)                 # a little darker low down
    height = h * 9.0
    rough = g.mix(top, B.q, A.q) * 0.16 + 0.72 + gap * 0.12
    return col, height, rough

def m_earth(g):
    g.section('soil')
    lump = g.noise(g.torus(7, 7, 1.0), detail=3, rough=0.55)
    cr1 = S(g, g.voronoi(g.warp(g.torus(26, 26, 1.2), 0.5, g.torus(50, 50, 1.25)), 'SMOOTH_F1', smooth=0.6).outputs['Distance'])
    cr2 = S(g, g.voronoi(g.warp(g.torus(62, 62, 1.3), 0.5, g.torus(120, 120, 1.5)), 'SMOOTH_F1', smooth=0.5).outputs['Distance'])
    clod = g.sm(cr1, 0.80, 0.15); crumb = g.sm(cr2, 0.75, 0.15)         # rounded clods and smaller crumbs
    tone = g.noise(g.torus(14, 14, 1.8), detail=4, rough=0.65)
    grainy = grains(g, 340, 340, 1.7)                                   # crisp soil grains
    damp = g.sm(lump, 0.58, 0.40)
    col = g.ramp(tone + (grainy - 0.5) * 0.55, [(0.2, '#241b15'), (0.5, '#3a2d23'), (0.8, '#58452f')])
    col = g.shade(col, crumb * 0.30 + clod * 0.22 + 0.68)
    col = g.mixc(damp * 0.45, col, '#1f1813')
    ck = cracks(g, 22, 22, 1.9, 0.0009, 0.45, g.torus(48, 48, 1.95)) * g.sm(g.noise(g.torus(5, 5, 1.97), detail=2), 0.44, 0.58)
    col = g.mixc(ck * 0.6, col, '#17110d')                              # shrinkage cracks in the packed surface
    g.section('grit')
    gr = g.cells(g.torus(130, 130, 2.0), edge=False)
    grad = gr.r2 * 0.16 + 0.08
    grain = g.sm(gr.r, grad, grad * 0.55) * gr.r1.lt(0.30) * g.sm(g.noise(g.torus(9, 9, 2.2), detail=2), 0.36, 0.60)
    col = g.mixc(grain * 0.8, col, g.ramp(gr.r3, [(0.0, '#57493b'), (0.4, '#6d5e4c'), (0.75, '#8a7b66'), (0.95, '#a39680'), (1.0, '#bdb19b')]))
    g.section('pebbles')
    pb = stones(g, g.torus(12, 12, 3.0), 0.15, 0.10, 0.26)
    pcol = g.ramp(pb.q2, [(0.0, '#4a423b'), (0.3, '#5b5751'), (0.6, '#6d6860'), (0.85, '#7a7164'), (1.0, '#8c867b')])
    pcol = g.mixc(g.sm(pb.f, 0.35, 0.0) * 0.6, g.shade(pcol, grainy * 0.3 + 0.85), col)       # soil creeping over the rim
    col = g.mixc(pb.mask, col, pcol)
    g.section('leaf litter')
    bit = g.cells(g.torus(46, 46, 4.0), local=False)                    # crumbled leaf fragments: small angular scraps
    scrap = g.sm(bit.edge, 0.07, 0.12) * bit.r1.lt(0.07)
    col = g.mixc(scrap * 0.9, col, g.shade(g.ramp(bit.r2, [(0.0, '#33251a'), (0.35, '#44311f'), (0.7, '#574027'), (1.0, '#6a5030')]), grainy * 0.3 + 0.85))
    nd = flecks(g, g.torus(13, 13, 4.5), 0.30, 0.44, 0.022)             # fallen pine needles
    col = g.mixc(nd.mask * 0.9, col, g.ramp(nd.q3, [(0.0, '#553720'), (0.5, '#6f4a28'), (1.0, '#8a6034')]))
    height = lump * 5.0 + clod * 1.3 + crumb * 0.7 - ck * 0.8 + grain * 0.4 + pb.dome * 4.0 + scrap * 0.35 + nd.mask * 0.45
    rough = 0.90 - damp * 0.20 - pb.mask * 0.18 - scrap * 0.10
    return col, height, rough

def m_granite(g):
    g.section('crystals')
    c = g.cells(g.torus(240, 240, 1.0), edge=False, local=False)        # ~3 mm grains
    col = g.ramp(c.r1, [(0.0, '#2b2a2a'), (0.10, '#3b3939'), (0.13, '#8d8d8c'), (0.45, '#a4a3a0'), (0.55, '#bcbab5'), (0.88, '#d5d3cd'), (1.0, '#e4e2db')])
    big = g.cells(g.torus(80, 80, 1.5), edge=False)
    col = g.mixc(g.sm(big.r, 0.34, 0.22) * big.r1.lt(0.22) * 0.8, col, '#dbd8d0')       # feldspar phenocrysts
    mica = g.cells(g.torus(300, 300, 1.8), edge=False)
    flake = g.sm(mica.r, 0.30, 0.18) * mica.r1.lt(0.16)
    col = g.mixc(flake * 0.9, col, '#252424')
    g.section('weathering')
    stain = g.noise(g.warp(g.torus(5, 5, 2.0), 0.6, g.torus(12, 12, 2.2)), detail=4, rough=0.6)
    col = g.mixc(g.sm(stain, 0.35, 0.75) * 0.42, col, '#8b8272')
    rain = g.sm(g.noise(g.torus(22, 2.2, 2.5), detail=3, rough=0.55), 0.54, 0.74) * g.sm(g.noise(g.torus(4, 2, 2.7), detail=2), 0.40, 0.60)
    col = g.mixc(rain * 0.26, col, '#55524c')                           # faint rain streaks
    g.section('lichen')
    lm, li = lichen(g, 5.5, 3.0, thr=0.635)
    lcol = g.ramp(grains(g, 170, 170, 3.5), [(0.0, '#858d78'), (0.5, '#a0a893'), (1.0, '#c9cdbb')])
    col = g.mixc(lm * 0.8, col, lcol)
    g.section('pits and cracks')
    pc = g.cells(g.torus(38, 38, 4.0), edge=False)
    prad = pc.r2 * 0.20 + 0.05
    pit = g.sm(pc.r, prad, prad * 0.4) * pc.r1.lt(0.28)
    dimple = g.sm(g.noise(g.torus(26, 26, 4.2), detail=2, rough=0.55), 0.56, 0.80)
    crack = cracks(g, 2.3, 2.3, 4.5, 0.0008, 0.22, g.torus(6, 6, 4.7)) * g.sm(g.noise(g.torus(2.5, 2.5, 4.9), detail=1), 0.50, 0.58)
    col = g.mixc(pit * 0.5, col, '#4a4741'); col = g.mixc(crack * 0.75, col, '#3b3833')
    col = g.shade(col, 1.0 - dimple * 0.10)
    undul = g.noise(g.torus(6, 6, 5.0), detail=3, rough=0.5)
    height = undul * 2.4 + (big.r2 - 0.5) * 0.45 + (c.r2 - 0.5) * 0.12 - pit * 0.8 - dimple * 0.7 - crack * 0.9 + lm * 0.12 + li * 0.12
    rough = 0.80 - flake * 0.25 + lm * 0.08 + (stain - 0.5) * 0.12
    return col, height, rough

def m_stone_dark(g):
    g.section('body')
    body = g.noise(g.warp(g.torus(3.5, 3.5, 1.0), 1.0, g.torus(2.5, 2.5, 1.3), detail=3), detail=5, rough=0.6)
    col = g.ramp(body, [(0.25, '#23262b'), (0.45, '#333941'), (0.6, '#434c57'), (0.8, '#56606e')])
    g.section('veins')
    v1 = vein(g, 1, 2, 0.13, g.torus(3, 3, 2.0), 0.20, 0.0035) * g.sm(g.noise(g.torus(2.5, 2.5, 2.3), detail=2), 0.46, 0.58)
    v2 = vein(g, -2, 1, 0.61, g.torus(4, 4, 2.6), 0.25, 0.0025) * g.sm(g.noise(g.torus(3, 3, 2.9), detail=2), 0.50, 0.62)
    v3 = vein(g, 3, 1, 0.37, g.torus(5, 5, 3.1), 0.30, 0.0030) * g.sm(g.noise(g.torus(3.5, 3.5, 3.3), detail=2), 0.54, 0.64)
    col = g.mixc(v1 * 0.50, col, '#a4abb2'); col = g.mixc(v2 * 0.35, col, '#8e969d'); col = g.mixc(v3 * 0.25, col, '#7f8891')
    g.section('speckle')
    sp = g.cells(g.torus(270, 270, 4.0), edge=False, local=False)
    mott = g.noise(g.torus(90, 90, 4.3), detail=2, rough=0.6)
    col = g.shade(col, sp.r1 * 0.22 + mott * 0.30 + 0.74)
    col = g.mixc(sp.r2.lt(0.05) * 0.22, col, '#7b848e')
    swell = g.noise(g.torus(5, 5, 5.0), detail=2, rough=0.45)
    pc = g.cells(g.torus(34, 34, 5.5), edge=False)
    prad = pc.r2 * 0.12 + 0.04
    pit = g.sm(pc.r, prad, prad * 0.4) * pc.r1.lt(0.18)
    col = g.mixc(pit * 0.4, col, '#1c1e22')
    veins = v1.max(v2)
    height = swell * 1.1 + veins * 0.05 - pit * 0.25
    rough = 0.52 + (body - 0.5) * 0.16 - veins * 0.05 + pit * 0.1
    return col, height, rough

def m_wood(g):
    u, v = g.u, g.v
    g.section('growth rings')
    K = 44.0
    wig = g.noise(g.torus(2.5, 0.45, 1.0), detail=2, rough=0.5)        # slow sideways wander of the grain
    wid = g.noise(g.torus(9, 0.03, 1.3), detail=2, rough=0.6)          # ring width varies: a function of u almost alone
    t = u * K + (wig - 0.5) * 5.0 + (wid - 0.5) * 6.0
    g.section('knots')
    kmask = None; kring = None
    for ku, kv, kr in ((0.23, 0.31, 0.011), (0.71, 0.78, 0.008), (0.56, 0.08, 0.006)):
        du = g.math('WRAP', u - ku, 0.5, -0.5); dv = g.math('WRAP', v - kv, 0.5, -0.5)
        d = (du * du + dv * dv * 0.4).sqrt()                            # longer along the grain
        infl = g.math('EXPONENT', -((d / (kr * 3.2)) ** 2.0))
        t = t - du * (K * 0.92) * infl                                  # rings flow around the knot
        m = g.sm(d, kr * 1.05, kr * 0.80); rg = (d / kr * 9.0).sin() * 0.5 + 0.5
        kmask = m if kmask is None else kmask.max(m); kring = rg * m if kring is None else kring.max(rg * m)
    g.section('grain')
    fr = t.fract()
    late = g.sm(fr, 0.50, 0.86) * g.sm(fr, 1.0, 0.93)                  # latewood darkens, then the ring ends sharply
    ridge = g.sm(fr, 0.55, 0.82) * g.sm(fr, 1.0, 0.90)                 # ...and stands proud where the soft earlywood has worn
    fibc = grains(g, 330, 3.0, 2.0)                                    # crisp fibres
    fib2 = g.noise(g.torus(120, 4.0, 2.2), detail=1)
    pore = g.sm(g.noise(g.torus(200, 10, 2.3), detail=1), 0.64, 0.72)
    chk = flecks(g, g.torus(24, 2.2, 2.6), 0.22, 0.42, 0.035, angle=HALF_PI)     # weather checks: thin slits along the grain
    g.section('colour')
    col = g.ramp(late, [(0.0, '#b5a691'), (0.5, '#9b8b76'), (1.0, '#6b5b4b')])
    silver = g.sm(g.noise(g.warp(g.torus(3, 1.2, 3.0), 0.5, g.torus(8, 3, 3.2)), detail=3), 0.36, 0.66)
    col = g.mixc(silver * 0.62, col, g.ramp(late, [(0.0, '#b4b0a8'), (1.0, '#75716a')]))
    col = g.shade(col, fibc * 0.30 + fib2 * 0.35 + 0.68)
    col = g.mixc(pore * 0.35, col, '#5a4e42')
    col = g.mixc(kmask, col, g.ramp(kring, [(0.0, '#3f2c20'), (1.0, '#6a4a33')]))
    col = g.mixc(chk.mask * 0.85, col, '#352d27')
    height = ridge * 0.30 + (fibc - 0.5) * 0.10 + (fib2 - 0.5) * 0.10 - chk.mask * 0.9 + kmask * 0.3 - pore * 0.06
    rough = 0.82 - late * 0.08 + silver * 0.05 - kmask * 0.1
    return col, height, rough

def m_pond_bed(g):
    g.section('silt')
    mound = g.noise(g.torus(4.5, 4.5, 1.0), detail=3, rough=0.45)
    ripple = g.noise(g.warp(g.torus(16, 16, 1.4), 0.6, g.torus(6, 6, 1.6)), detail=1)
    tone = g.noise(g.torus(10, 10, 1.9), detail=4, rough=0.6)
    grainy = grains(g, 330, 330, 2.0)
    mott = g.noise(g.torus(70, 70, 2.1), detail=2, rough=0.6)
    silt = g.ramp(tone + (grainy - 0.5) * 0.30 + (mott - 0.5) * 0.3, [(0.3, '#473f25'), (0.5, '#5c5431'), (0.7, '#72683e')])
    algae = g.sm(g.noise(g.warp(g.torus(5, 5, 2.2), 0.5, g.torus(12, 12, 2.4)), detail=3), 0.50, 0.70)
    silt = g.mixc(algae * 0.45, silt, '#4b5727')
    silt = g.mixc(g.sm(mound, 0.5, 0.3) * 0.5, silt, '#2f2b1c')         # darker settled muck in the hollows
    g.section('stones')
    s1 = stones(g, g.torus(13, 13, 3.0), 0.22, 0.14, 0.36); s2 = stones(g, g.torus(30, 30, 3.5), 0.10, 0.14, 0.34)
    def scol(s): return g.ramp(s.q2, [(0.0, '#4f4b42'), (0.25, '#63533f'), (0.5, '#66655d'), (0.75, '#7c7766'), (1.0, '#8c8877')])
    def dusted(s): return g.mixc(g.sm(s.f, 0.35, 0.0) * 0.6 + 0.10, g.shade(scol(s), grainy * 0.3 + 0.85), silt)   # silt settles on the shoulders
    col = g.mixc(s2.mask, silt, dusted(s2)); col = g.mixc(s1.mask, col, dusted(s1))
    g.section('leaves')
    bit = g.cells(g.torus(34, 34, 4.0), local=False)                    # sunken leaf fragments: dark angular scraps
    scrap = g.sm(bit.edge, 0.06, 0.11) * bit.r1.lt(0.08)
    col = g.mixc(scrap * 0.8, col, g.ramp(bit.r2, [(0.0, '#2b2114'), (0.4, '#43341c'), (0.75, '#574523'), (1.0, '#6b582d')]))
    tw = flecks(g, g.torus(10, 10, 4.5), 0.22, 0.42, 0.030)             # waterlogged twigs and stems
    col = g.mixc(tw.mask * 0.8, col, '#2c2416')
    height = mound * 6.0 + ripple * 1.0 + s1.dome * 7.0 + s2.dome * 3.0 + scrap * 0.35 + tw.mask * 0.6
    rough = 0.74 - s1.mask * 0.14 - s2.mask * 0.10 + (tone - 0.5) * 0.1
    return col, height, rough

def m_plaster(g):
    g.section('wall')
    tone = g.noise(g.warp(g.torus(5, 5, 1.0), 0.6, g.torus(11, 11, 1.2)), detail=5, rough=0.6)
    col = g.ramp(tone, [(0.25, '#c2a270'), (0.5, '#d2b786'), (0.75, '#dfc99d')])
    col = g.mixc(g.sm(g.noise(g.torus(2.6, 2.6, 1.6), detail=3), 0.5, 0.75) * 0.32, col, '#b08e5d')
    col = g.mixc(g.sm(g.noise(g.torus(7, 7, 1.9), detail=3), 0.6, 0.8) * 0.3, col, '#e9dab9')
    sand = grains(g, 360, 360, 2.2)                                     # crisp sand grains
    grit = g.noise(g.torus(150, 150, 2.3), detail=2, rough=0.6)
    col = g.shade(col, sand * 0.16 + grit * 0.22 + 0.81)
    sp = g.cells(g.torus(110, 110, 2.4), edge=False)
    prad = sp.r2 * 0.14 + 0.08
    pock = g.sm(sp.r, prad, prad * 0.5) * sp.r1.lt(0.12)
    col = g.mixc(pock * 0.45, col, '#8a6f47')                           # small pocks and dark sand grains
    trowel = g.noise(g.warp(g.torus(9, 3, 2.5), 0.5, g.torus(5, 5, 2.7)), detail=2, rough=0.45)
    g.section('cracks')
    crack = cracks(g, 3.0, 3.0, 3.0, 0.0010, 0.30, g.torus(8, 8, 3.2)) * g.sm(g.noise(g.torus(2.5, 2.5, 3.5), detail=2), 0.46, 0.54)
    hairline = cracks(g, 7.0, 7.0, 3.7, 0.0006, 0.30, g.torus(16, 16, 3.9)) * g.sm(g.noise(g.torus(3.5, 3.5, 4.1), detail=2), 0.55, 0.63)
    col = g.mixc(crack * 0.8, col, '#6b5234'); col = g.mixc(hairline * 0.5, col, '#8a6d44')
    g.section('straw')
    s1 = flecks(g, g.torus(34, 34, 5.0), 0.55, 0.42, 0.045); s2 = flecks(g, g.torus(47, 47, 5.5), 0.45, 0.42, 0.05)
    for s in (s1, s2):
        col = g.mixc(s.mask * 0.8, col, g.ramp(s.q3, [(0.0, '#9c7d48'), (0.3, '#bfa160'), (0.7, '#e2cb8a'), (1.0, '#efe0b0')]))
    straw = s1.mask.max(s2.mask)
    height = trowel * 1.0 + (grit - 0.5) * 0.12 - crack * 1.0 - hairline * 0.4 + straw * 0.2 - pock * 0.25
    rough = 0.90 - straw * 0.15 + (tone - 0.5) * 0.08
    return col, height, rough

MATS = {
    # builder, tile size in metres (w, h), webp quality (100 = lossless), 8-bit steps for normal / roughness / height
    # (coarser steps where the surface is rough and steep, to keep the PNG small), blur in px (height, roughness)
    'bark_maple': dict(fn=m_bark_maple, tile=(0.30, 0.30), webp=96, qn=2, qr=8, qh=2, blur=0.8, rblur=2.0),
    'bark_pine': dict(fn=m_bark_pine, tile=(0.45, 0.45), webp=96, qn=4, qr=8, qh=2, blur=0.8, rblur=2.0),
    'bamboo': dict(fn=m_bamboo, tile=(0.20, 0.20), webp=100, qn=1, qr=2, qh=1, blur=0.8, rblur=1.0),
    'bamboo_dry': dict(fn=m_bamboo_dry, tile=(0.20, 0.20), webp=100, qn=2, qr=4, qh=1, blur=0.8, rblur=1.0),
    'moss': dict(fn=m_moss, tile=(0.50, 0.50), webp=90, qn=6, qr=8, qh=4, blur=1.0, rblur=2.0),
    'gravel': dict(fn=m_gravel, tile=(0.60, 0.60), webp=90, qn=8, qr=8, qh=4, blur=1.0, rblur=2.0),
    'earth': dict(fn=m_earth, tile=(0.60, 0.60), webp=90, qn=4, qr=8, qh=4, blur=1.0, rblur=2.0),
    'granite': dict(fn=m_granite, tile=(0.80, 0.80), webp=90, qn=2, qr=8, qh=2, blur=0.8, rblur=2.0),
    'stone_dark': dict(fn=m_stone_dark, tile=(0.80, 0.80), webp=94, qn=1, qr=2, qh=1, blur=0.8, rblur=1.5),
    'wood': dict(fn=m_wood, tile=(0.60, 0.60), webp=100, qn=2, qr=4, qh=1, blur=0.8, rblur=1.5),
    'pond_bed': dict(fn=m_pond_bed, tile=(0.80, 0.80), webp=90, qn=2, qr=4, qh=2, blur=1.0, rblur=2.0),
    'plaster': dict(fn=m_plaster, tile=(1.00, 1.00), webp=92, qn=2, qr=8, qh=2, blur=0.8, rblur=2.0),
}

# ------------------------------------------------------------------ bake, pack, write
def quant(a, q, centre=0):
    """Round 8-bit values to multiples of q: fewer distinct values, a much smaller PNG."""
    if q <= 1: return a
    return np.clip(np.round((a.astype(np.int32) - centre) / q) * q + centre, 0, 255).astype(np.uint8)

def process(name, spec, albedo, pack):
    tw, th = spec['tile']
    h = gauss_wrap(pack[..., 0] - H_BIAS, spec['blur']); h -= h.mean()               # mm about the mean surface
    rough = np.clip(gauss_wrap(pack[..., 1], spec['rblur']), 0.0, 1.0)
    relief = 2.0 * max(h.max(), -h.min()) * 1.02                                     # mm covered by A = 0..1
    A = 0.5 + h / relief
    sx = tw * 1000.0 / RES; sy = th * 1000.0 / RES                                   # mm per pixel
    dhdx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * sx)                         # wrap-around central differences
    dhdy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * sy)                         # row index grows with v: +Y up
    inv = 1.0 / np.sqrt(dhdx ** 2 + dhdy ** 2 + 1.0)
    data = np.stack([quant(u8(-dhdx * inv * 0.5 + 0.5), spec['qn'], 128), quant(u8(-dhdy * inv * 0.5 + 0.5), spec['qn'], 128),
                     quant(u8(rough), spec['qr']), quant(u8(A), spec['qh'])], -1)
    colour = u8(lin_to_srgb(albedo))
    f_c = os.path.join(OUT, name + '_c.webp'); f_n = os.path.join(OUT, name + '_n.png')
    size_c = save_image(f_c, colour, fmt='WEBP', quality=spec['webp'])
    size_n = save_image(f_n, data, data=True)
    back_n, info_n = load_image(f_n, data=True); back_c, info_c = load_image(f_c)
    assert info_n == (4, 32) and np.array_equal(back_n, data), 'channel-packed PNG did not read back exactly: ' + name
    assert back_c.shape[:2] == (RES, RES)
    back_c = back_c[..., :3]
    slope = np.degrees(np.arctan(np.sqrt(dhdx ** 2 + dhdy ** 2)))
    meta = dict(
        files=dict(c=name + '_c.webp', n=name + '_n.png'),
        tile_metres=[tw, th],
        relief_mm=round(float(relief), 3),                       # height in mm = (A - 0.5) * relief_mm
        height_range_mm=[round(float(h.min()), 3), round(float(h.max()), 3)],
        height_rms_mm=round(float(h.std()), 3),
        normal_strength=1.0,                                     # normals are the true slope of that height over the tile
        mean_slope_deg=round(float(slope.mean()), 2),
        mean_roughness=round(float(back_n[..., 2].mean() / 255.0), 3),
        roughness_range=[round(float(np.percentile(back_n[..., 2], 1) / 255.0), 3), round(float(np.percentile(back_n[..., 2], 99) / 255.0), 3)],
        mean_colour_srgb=[int(v) for v in np.round(lin_to_srgb(srgb_to_lin(back_c / 255.0).reshape(-1, 3).mean(0)) * 255)],
        steps_8bit=dict(normal=spec['qn'], roughness=spec['qr'], height=spec['qh']),
        bytes=dict(c=size_c, n=size_n),
        # [wrap-around difference, largest interior neighbour difference], both as multiples of the mean interior one
        seam=dict(colour=seam(back_c), colour_before_webp=seam(colour), normal=seam(back_n[..., :2]), roughness=seam(back_n[..., 2]), height=seam(back_n[..., 3])),
    )
    preview(name, back_c, back_n)
    return meta

def lit(colour8, data8, az=135.0, el=24.0):
    """Lambert + a little Blinn-Phong from the roughness, viewer straight above, low raking light from the upper left."""
    n = data8[..., :2].astype(np.float64) / 255.0 * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - (n ** 2).sum(-1), 0.0, 1.0))
    a, e = math.radians(az), math.radians(el)
    Lv = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ndl = np.clip(n[..., 0] * Lv[0] + n[..., 1] * Lv[1] + nz * Lv[2], 0.0, None)
    Hv = Lv + np.array([0.0, 0.0, 1.0]); Hv /= np.linalg.norm(Hv)
    ndh = np.clip(n[..., 0] * Hv[0] + n[..., 1] * Hv[1] + nz * Hv[2], 0.0, 1.0)
    r = np.clip(data8[..., 2].astype(np.float64) / 255.0, 0.08, 1.0); al = r * r
    spec = 0.04 * np.minimum((ndh ** (2.0 / (al * al) - 2.0 + 1e-3)) / (al * al * 4.0), 50.0) * (ndl > 0)
    alb = srgb_to_lin(colour8.astype(np.float64) / 255.0)
    out = alb * (0.22 + 0.78 * ndl / math.sin(e))[..., None] * 0.85 + spec[..., None]
    return u8(lin_to_srgb(out))

def preview(name, colour8, data8):
    """tex_<name>_preview.png: 3x3 tiling at half size, albedo | raking light.  tex_<name>_detail.png: 1:1 crops across
    both seams: albedo, lit, height, roughness."""
    shaded = lit(colour8, data8)
    c2 = box_down(srgb_to_lin(colour8 / 255.0), 2); l2 = box_down(srgb_to_lin(shaded / 255.0), 2)
    left = np.tile(u8(lin_to_srgb(c2)), (3, 3, 1)); right = np.tile(u8(lin_to_srgb(l2)), (3, 3, 1))
    gap = np.full((left.shape[0], 12, 3), 255, np.uint8)
    save_image(os.path.join(CACHE, 'tex_%s_preview.png' % name), np.concatenate([left, gap, right], 1))
    k = RES // 2
    def crop(a): return np.roll(a, (k // 2, k // 2), (0, 1))[:k, :k]
    hh = np.repeat(data8[..., 3:4], 3, -1); rr = np.repeat(data8[..., 2:3], 3, -1)
    save_image(os.path.join(CACHE, 'tex_%s_detail.png' % name), np.concatenate([crop(colour8), crop(shaded), crop(hh), crop(rr)], 1))

unknown = [n for n in ONLY if n not in MATS]
assert not unknown, 'unknown material(s): %s; choose from %s' % (unknown, list(MATS))
metas = {}; graphs = {}
for name, spec in MATS.items():
    t = time.time()
    g = Graph(name); col, hgt, rgh = spec['fn'](g); g.finish(col, hgt, rgh); graphs[name] = g
    g.mat['tile_metres'] = spec['tile']
    if ONLY and name not in ONLY: continue
    albedo = bake_emit(g.mat, g.albedo, name + '_albedo'); pack = bake_emit(g.mat, g.pack, name + '_data')
    m = metas[name] = process(name, spec, albedo, pack)
    log('%-11s %3d nodes %5.1fs  c %4d KB  n %4d KB  relief %5.2f mm  rough %.2f  slope %4.1f deg  wrap/interior: colour v %.2f u %.2f  normal v %.2f u %.2f  height v %.2f u %.2f' % (
        name, len(g.nt.nodes), time.time() - t, m['bytes']['c'] // 1024, m['bytes']['n'] // 1024, m['relief_mm'], m['mean_roughness'], m['mean_slope_deg'],
        m['seam']['colour']['v_wrap'][0], m['seam']['colour']['u_wrap'][0], m['seam']['normal']['v_wrap'][0], m['seam']['normal']['u_wrap'][0],
        m['seam']['height']['v_wrap'][0], m['seam']['height']['u_wrap'][0]))

# ------------------------------------------------------------------ materials.json (a partial run keeps the other entries)
jpath = os.path.join(OUT, 'materials.json')
allmeta = {}
if ONLY and os.path.exists(jpath):
    try: allmeta = {k: v for k, v in json.load(open(jpath)).items() if k in MATS}
    except Exception: allmeta = {}
allmeta.update(metas)
allmeta = {k: allmeta[k] for k in MATS if k in allmeta}
with open(jpath, 'w') as f: json.dump(allmeta, f, indent=1)
total = os.path.getsize(jpath) + sum(os.path.getsize(os.path.join(OUT, fn)) for n in MATS for fn in (n + '_c.webp', n + '_n.png') if os.path.exists(os.path.join(OUT, fn)))
log('tex/ total %.2f MB of %.1f MB (%d of %d materials present)' % (total / 2 ** 20, BUDGET_MB, len(allmeta), len(MATS)))
assert total <= BUDGET_MB * 2 ** 20, 'texture budget exceeded: %.2f MB' % (total / 2 ** 20)

# ------------------------------------------------------------------ the .blend: one swatch per material at its real size
bpy.data.objects.remove(RIG)
x = 0.0
for name, spec in MATS.items():
    tw, th = spec['tile']
    me = bpy.data.meshes.new('swatch_' + name)
    me.from_pydata([(0, 0, 0), (tw, 0, 0), (tw, th, 0), (0, th, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name='UVMap')
    for i, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]): uv.data[i].uv = c
    me.materials.append(graphs[name].mat)
    ob = bpy.data.objects.new('swatch_' + name, me); ob.location = (x, 0, 0); scene.collection.objects.link(ob)
    x += tw + 0.1
sun_data = bpy.data.lights.new('raking_sun', 'SUN'); sun_data.energy = 3.0; sun_data.angle = math.radians(2.0)
sun = bpy.data.objects.new('raking_sun', sun_data); sun.rotation_euler = (math.radians(66), 0.0, math.radians(-45)); scene.collection.objects.link(sun)
world = bpy.data.worlds.new('grey_sky'); scene.world = world
if world.node_tree is None: world.use_nodes = True
bgn = next((n for n in world.node_tree.nodes if n.bl_idname == 'ShaderNodeBackground'), None)
if bgn: bgn.inputs[0].default_value = (0.5, 0.55, 0.6, 1.0); bgn.inputs[1].default_value = 0.6
bpy.context.preferences.filepaths.save_version = 0                      # no .blend1 next to it
os.makedirs(os.path.dirname(BLEND), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
log('saved', os.path.relpath(BLEND, ROOT), '%.1f MB' % (os.path.getsize(BLEND) / 2 ** 20), '| done')
