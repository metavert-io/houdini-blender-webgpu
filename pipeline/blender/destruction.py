# Scrubbable destruction — step 1 (Blender): model a Doric temple porch worth destroying.
#   tools/bl pipeline/blender/destruction.py
# Every stone is its own closed, watertight solid (so Houdini can Voronoi-fracture it): stepped platform,
# fluted column drums with entasis, echinus + abacus capitals, architrave with taenia, frieze with triglyphs and
# metopes, mitred cornice, two pediments with raking cornices, roof beams and roof slabs.
# Per-corner colour attribute "Col" (exported as COLOR_0):  R = ambient occlusion (BVH ray bake),
#   G = weathering / grime (rain shelter + ground splash + blotches),  B = per-stone tint.
# Writes  cache/destruction/temple.glb  (Y-up, for Houdini)  and  blend/destruction.blend.
import bpy, bmesh, math, os, random, json, time
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_GLB = os.path.join(ROOT, 'cache', 'destruction', 'temple.glb')
OUT_BLEND = os.path.join(ROOT, 'blend', 'destruction.blend')
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True); os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
random.seed(7)

# ---------------------------------------------------------------- dimensions (metres, Blender Z-up, front = -Y)
S = 2.3                       # column spacing
NX, NY = 6, 3                 # columns along the front / down the side
W, D = (NX - 1) * S, (NY - 1) * S
STEP_H, STEP_T, NSTEP = 0.30, 0.42, 3
Z0 = STEP_H * NSTEP           # top of the platform
R_LO, R_HI = 0.52, 0.405      # shaft radius bottom / top
SHAFT_H, NDRUM, NFLUTE, FSEG = 5.60, 5, 20, 6
ECH_H, ABA_H, ABA_W = 0.28, 0.24, 1.22
Z_ARCH = Z0 + SHAFT_H + ECH_H + ABA_H
ARCH_H, FRIEZE_H, CORN_H = 0.78, 0.82, 0.40
Z_FRIEZE = Z_ARCH + ARCH_H
Z_CORN = Z_FRIEZE + FRIEZE_H
Z_PED = Z_CORN + CORN_H
TA = 0.45                     # half thickness of the entablature
CORN_OUT = 0.96               # cornice overhang (from the beam centre line)
XT = W / 2 + CORN_OUT         # half width of the pediment triangle
PITCH = 0.26                  # roof slope (rise / run)
BEVEL = 0.012
GRID = 0.25                   # tessellation for the vertex-colour bake

parts = []                    # (name, bmesh, smooth)


def loft(name, rings, smooth=False, bevel=True):
    """Closed solid from a stack of closed loops with equal point counts; coincident points are welded."""
    bm = bmesh.new()
    vr = [[bm.verts.new(Vector(p)) for p in r] for r in rings]
    n = len(rings[0])
    for a, b in zip(vr[:-1], vr[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(vr[0][::-1]); bm.faces.new(vr[-1])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel:
        sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(40)]
        bmesh.ops.bevel(bm, geom=sharp, offset=BEVEL, offset_type='OFFSET', segments=1, profile=0.5, affect='EDGES')
    parts.append((name, bm, smooth))
    return bm


def box(name, x0, x1, y0, y1, z0, z1, **kw):
    return loft(name, [[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
                       [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]], **kw)


# ---------------------------------------------------------------- platform (crepidoma): three courses of blocks
def split(a, b, target):
    n = max(1, round((b - a) / target))
    return [a + (b - a) * i / n for i in range(n + 1)]

for k in range(NSTEP):
    ext = 0.85 + STEP_T * (NSTEP - 1 - k)
    hx, hy = W / 2 + ext, D / 2 + ext
    z0, z1 = STEP_H * k, STEP_H * (k + 1)
    xs, ys = split(-hx, hx, 1.35), split(-hy, hy, 1.25)
    c = 0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            edge = i in (0, len(xs) - 2) or j in (0, len(ys) - 2)
            if k < NSTEP - 1 and not edge: continue          # lower courses: perimeter ring only
            box(f'step{k}_{c:03d}', xs[i], xs[i + 1], ys[j], ys[j + 1], z0, z1); c += 1

# ---------------------------------------------------------------- columns
def flute_ring(cx, cy, z, r, flutes=True):
    pts = []
    for k in range(NFLUTE):
        a0, a1 = 2 * math.pi * k / NFLUTE, 2 * math.pi * (k + 1) / NFLUTE
        A = Vector((math.cos(a0), math.sin(a0))) * r; B = Vector((math.cos(a1), math.sin(a1))) * r
        if not flutes:
            for s in range(FSEG): pts.append((cx + A.x + (B.x - A.x) * s / FSEG, cy + A.y + (B.y - A.y) * s / FSEG, z))
            continue
        M = (A + B) / 2; nrm = M.normalized(); tan = (B - A).normalized(); c = (B - A).length
        d = 0.21 * c                                  # flute depth
        rho = (c * c / 4 + d * d) / (2 * d); C = M + nrm * (rho - d); phi0 = math.asin(c / 2 / rho)
        for s in range(FSEG):
            phi = -phi0 + 2 * phi0 * s / FSEG
            p = C + rho * (-nrm * math.cos(phi) + tan * math.sin(phi))
            pts.append((cx + p.x, cy + p.y, z))
    return pts

def shaft_r(t):                                       # entasis: gentle swelling taper
    return R_LO + (R_HI - R_LO) * t + 0.022 * math.sin(math.pi * t)

def circle(cx, cy, z, r, n=NFLUTE * FSEG):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), z) for i in range(n)]

def square(cx, cy, z, h, n=NFLUTE * FSEG):            # square loop with the same point count as a circle
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        c, s = math.cos(a), math.sin(a); m = max(abs(c), abs(s))
        pts.append((cx + h * c / m, cy + h * s / m, z))
    return pts

columns = []
ci = 0
for i in range(NX):
    for j in range(NY):
        if not (i in (0, NX - 1) or j in (0, NY - 1)): continue
        cx, cy = -W / 2 + i * S, -D / 2 + j * S
        columns.append((cx, cy))
        dh = SHAFT_H / NDRUM
        for dr in range(NDRUM):
            za, zb = Z0 + dr * dh, Z0 + (dr + 1) * dh
            rings = []
            for q in range(5):                        # 4 bands per drum
                t = q / 4; z = za + (zb - za) * t
                rings.append(flute_ring(cx, cy, z, shaft_r((z - Z0) / SHAFT_H)))
            # tiny chamfer at the drum joints so they read
            r0, r1 = shaft_r((za - Z0) / SHAFT_H), shaft_r((zb - Z0) / SHAFT_H)
            rings[0] = flute_ring(cx, cy, za + BEVEL, r0); rings.insert(0, flute_ring(cx, cy, za, r0 - BEVEL))
            rings[-1] = flute_ring(cx, cy, zb - BEVEL, r1); rings.append(flute_ring(cx, cy, zb, r1 - BEVEL))
            loft(f'drum_c{ci:02d}_{dr}', rings, smooth=True, bevel=False)
        # capital: necking rings, flaring echinus, then the square abacus
        ze = Z0 + SHAFT_H
        prof = [(R_HI - 0.01, 0.0), (R_HI + 0.012, 0.012), (R_HI + 0.012, 0.04), (R_HI + 0.03, 0.055), (R_HI + 0.03, 0.08),
                (R_HI + 0.075, 0.13), (R_HI + 0.135, 0.19), (ABA_W / 2 - 0.035, 0.245), (ABA_W / 2 - 0.03, ECH_H - 0.008), (ABA_W / 2 - 0.05, ECH_H)]
        loft(f'echinus_c{ci:02d}', [circle(cx, cy, ze + z, r, 60) for r, z in prof], smooth=True, bevel=False)
        box(f'abacus_c{ci:02d}', cx - ABA_W / 2, cx + ABA_W / 2, cy - ABA_W / 2, cy + ABA_W / 2, ze + ECH_H, ze + ECH_H + ABA_H)
        ci += 1

# ---------------------------------------------------------------- entablature: profiles run round the rectangle of beam lines
# side = (origin, along, outward, length); local x in [0, L], profile (u = outward, v = up); ends mitred at 45 degrees
SIDES = {
    'F': (Vector((-W / 2, -D / 2, 0)), Vector((1, 0, 0)), Vector((0, -1, 0)), W),
    'B': (Vector((W / 2, D / 2, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), W),
    'L': (Vector((-W / 2, D / 2, 0)), Vector((0, -1, 0)), Vector((-1, 0, 0)), D),
    'R': (Vector((W / 2, -D / 2, 0)), Vector((0, 1, 0)), Vector((1, 0, 0)), D),
}
UP = Vector((0, 0, 1))

def course(name, profile, z, joints_every=S):
    for sk, (o, along, out, L) in SIDES.items():
        cuts = split(0, L, joints_every)
        for b in range(len(cuts) - 1):
            xa, xb = cuts[b], cuts[b + 1]
            ra, rb = [], []
            for (u, v) in profile:
                x0 = xa - u if b == 0 else xa                 # mitre at the corners
                x1 = xb + u if b == len(cuts) - 2 else xb
                ra.append(o + along * x0 + out * u + UP * (z + v))
                rb.append(o + along * x1 + out * u + UP * (z + v))
            loft(f'{name}_{sk}{b}', [ra, rb])

def on_side(sk, x, u, v):
    o, along, out, L = SIDES[sk]
    return o + along * x + out * u + UP * v

course('architrave', [(-TA, 0), (TA, 0), (TA, ARCH_H - 0.10), (TA + 0.05, ARCH_H - 0.10), (TA + 0.05, ARCH_H), (-TA, ARCH_H)], Z_ARCH)
course('friezeback', [(-TA, 0), (0.30, 0), (0.30, FRIEZE_H), (-TA, FRIEZE_H)], Z_FRIEZE)
course('cornice', [(-TA, 0), (0.50, 0), (0.50, 0.10), (0.84, 0.10), (0.87, 0.06), (0.92, 0.06), (0.92, 0.33), (CORN_OUT, 0.33), (CORN_OUT, CORN_H), (-TA, CORN_H)], Z_CORN)

# triglyphs (grooved blocks) and metopes (plain slabs) on the outer face of the frieze
TW, MU, TU = 0.46, 0.42, 0.47          # triglyph width, metope face, triglyph face (outward distance)
def triglyph(name, sk, xa, xb, ua=0.30):
    w = xb - xa; g = w / 0.46
    prof = [(0, ua, 0), (0, TU - 0.04, 1), (0.04 * g, TU, 0), (0.115 * g, TU, 0), (0.153 * g, TU - 0.04, 1), (0.192 * g, TU, 0),
            (0.268 * g, TU, 0), (0.307 * g, TU - 0.04, 1), (0.345 * g, TU, 0), (0.42 * g, TU, 0), (w, TU - 0.04, 1), (w, ua, 0)]
    zc = FRIEZE_H - 0.11                                     # grooves stop under a plain cap band
    def ring(v, flat, push=0.0):
        return [on_side(sk, xa + x, (TU if (flat and gr) else u) + (push if u > ua else 0), Z_FRIEZE + v) for (x, u, gr) in prof]
    loft(name, [ring(0, False), ring(zc, False), ring(zc, True), ring(zc, True, 0.012), ring(FRIEZE_H, True, 0.012)], bevel=False)

for sk, (o, along, out, L) in SIDES.items():
    n = round(L / (S / 2))
    centres = [L * i / n for i in range(n + 1)]
    spans = []
    for i, c in enumerate(centres):
        if sk in 'FB':                                       # front/back own the corners
            a, b = (c - TW / 2, c + TW / 2)
            if i == 0: a, b = -TU, -TU + TW
            if i == n: a, b = L + TU - TW, L + TU
        else:                                                # sides butt against the front/back corner triglyphs
            a, b = (c - TW / 2, c + TW / 2)
            if i == 0: a, b = -0.30, -0.30 + 0.30
            if i == n: a, b = L, L + 0.30
        spans.append((a, b))
        owner = lambda x: min(max(int(x // S), 0), round(L / S) - 1)     # the backing block this facing stone is pinned to
        triglyph(f'veneer_{sk}{owner((a + b) / 2 - 0.01)}_t{i}', sk, a, b)
    for i in range(n):
        a, b = spans[i][1], spans[i + 1][0]
        ring = lambda v: [on_side(sk, a, 0.30, Z_FRIEZE + v), on_side(sk, b, 0.30, Z_FRIEZE + v), on_side(sk, b, MU, Z_FRIEZE + v), on_side(sk, a, MU, Z_FRIEZE + v)]
        loft(f'veneer_{sk}{owner((a + b) / 2)}_m{i}', [ring(0), ring(FRIEZE_H)])

# ---------------------------------------------------------------- pediments, roof beams, roof slabs
def zslope(x, base=Z_PED): return base + (XT - abs(x)) * PITCH

for sk, sgn in (('F', -1), ('B', 1)):
    yc = sgn * D / 2
    yi, yo = yc - sgn * 0.30, yc + sgn * 0.22               # tympanum wall (inner, outer face)
    cuts = [-XT, -S * 1.5, -S * 0.5, S * 0.5, S * 1.5, XT]
    for b in range(5):
        xa, xb = cuts[b], cuts[b + 1]
        def ring(y):
            pts = [(xa, y, Z_PED), (xb, y, Z_PED), (xb, y, zslope(xb))]
            pts.append((0, y, zslope(0)) if xa < 0 < xb else (xb, y, zslope(xb)))
            pts.append((xa, y, zslope(xa)))
            return pts
        loft(f'tympanum_{sk}{b}', [ring(yi), ring(yo)])
    # raking cornices: three stones per slope, profile (u = outward, v = up from the slope line)
    prof = [(-0.30, 0), (0.52, 0), (0.52, 0.09), (0.86, 0.09), (0.89, 0.05), (0.93, 0.05), (0.93, 0.27), (CORN_OUT + 0.03, 0.27), (CORN_OUT + 0.03, 0.36), (-0.30, 0.36)]
    for side in (-1, 1):
        cuts = [0, XT / 3, 2 * XT / 3, XT]
        for b in range(3):
            xa, xb = side * cuts[b], side * cuts[b + 1]
            ring = lambda x: [(x, yc + sgn * u, zslope(x) + v) for (u, v) in prof]
            loft(f'raking_{sk}{"L" if side < 0 else "R"}{b}', [ring(xa), ring(xb)])

YI = D / 2 - 0.30                                             # inner faces of the two tympana
for bx in (-2 * S, -S, 0, S, 2 * S):                          # roof beams (ridge + purlins) spanning between the pediments
    h, w = 0.36, 0.17
    if bx == 0:
        ring = lambda y: [(-w, y, zslope(w) - h), (w, y, zslope(w) - h), (w, y, zslope(w)), (0, y, zslope(0)), (-w, y, zslope(w))]
    else:
        ring = lambda y: [(bx - w, y, min(zslope(bx - w), zslope(bx + w)) - h), (bx + w, y, min(zslope(bx - w), zslope(bx + w)) - h), (bx + w, y, zslope(bx + w)), (bx - w, y, zslope(bx - w))]
    loft(f'beam_{int(bx * 10):+04d}', [ring(-YI), ring(YI)])

SLAB_T = 0.15
xs = [0, S / 2, S, S * 1.5, S * 2, S * 2.5, XT + 0.06]
for side in (-1, 1):
    for b in range(len(xs) - 1):
        for jy, (ya, yb) in enumerate(((-YI, 0), (0, YI))):
            xa, xb = side * xs[b], side * xs[b + 1]
            ring = lambda y: [(xa, y, zslope(xa)), (xb, y, zslope(xb)), (xb, y, zslope(xb) + SLAB_T), (xa, y, zslope(xa) + SLAB_T)]
            loft(f'roof_{"L" if side < 0 else "R"}{b}{jy}', [ring(ya), ring(yb)])

# ---------------------------------------------------------------- tessellate, build objects
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
coll = bpy.data.collections.new('Temple'); bpy.context.scene.collection.children.link(coll)

def slice_grid(bm, step):
    for ax in range(3):
        lo = min(v.co[ax] for v in bm.verts); hi = max(v.co[ax] for v in bm.verts)
        n = int((hi - lo) / step)
        if n < 1: continue
        nrm = Vector((0, 0, 0)); nrm[ax] = 1
        for k in range(1, n + 1):
            co = Vector((0, 0, 0)); co[ax] = lo + (hi - lo) * k / (n + 1)
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=nrm, dist=1e-5)

mat = bpy.data.materials.new('Pentelic marble'); mat.use_nodes = True
objs = []
t0 = time.time()
for name, bm, smooth in parts:
    if not smooth: slice_grid(bm, GRID)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.normal_update()
    for f in bm.faces: f.smooth = smooth
    if smooth:
        for e in bm.edges:
            e.smooth = len(e.link_faces) == 2 and e.calc_face_angle(0) < math.radians(38)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob); objs.append(ob)
print(f'built {len(objs)} stones, {sum(len(o.data.polygons) for o in objs)} tris in {time.time() - t0:.1f}s')

# ---------------------------------------------------------------- bake AO / weathering / tint into a corner colour attribute
verts, polys, base = [], [], 0
for ob in objs:
    me = ob.data
    verts += [v.co.copy() for v in me.vertices]
    polys += [tuple(base + i for i in p.vertices) for p in me.polygons]
    base += len(me.vertices)
G = 60.0
verts += [Vector((-G, -G, 0)), Vector((G, -G, 0)), Vector((G, G, 0)), Vector((-G, G, 0))]; polys.append((base, base + 1, base + 2, base + 3))
bvh = BVHTree.FromPolygons(verts, polys, epsilon=0.0)

def hemi(n_rays):                                              # cosine-weighted directions about +Z
    out = []
    for i in range(n_rays):
        u, a = (i + 0.5) / n_rays, i * 2.39996323
        r = math.sqrt(u); out.append(Vector((r * math.cos(a), r * math.sin(a), math.sqrt(1 - u))))
    return out
HEMI = hemi(40)
AO_DIST = 2.5
SKY = [Vector((0.35 * math.cos(a), 0.35 * math.sin(a), 1)).normalized() for a in [i * math.pi / 3 for i in range(6)]] + [Vector((0, 0, 1))]

def frame(n):
    t = Vector((1, 0, 0)) if abs(n.x) < 0.8 else Vector((0, 1, 0))
    b = n.cross(t).normalized(); t = b.cross(n)
    return t, b

t0 = time.time(); nsamp = 0
for ob in objs:
    me = ob.data
    col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER')
    tint = random.random()
    cache = {}
    cn = me.corner_normals
    data = [0.0] * (len(me.loops) * 4)
    for li, loop in enumerate(me.loops):
        n = cn[li].vector
        key = (loop.vertex_index, round(n.x, 2), round(n.y, 2), round(n.z, 2))
        c = cache.get(key)
        if c is None:
            p = me.vertices[loop.vertex_index].co; n = Vector(n).normalized()
            o = p + n * 0.006; t, b = frame(n)
            occ = 0.0
            for h in HEMI:
                d = t * h.x + b * h.y + n * h.z
                hit = bvh.ray_cast(o, d, AO_DIST)
                if hit[0] is not None: occ += (1 - hit[3] / AO_DIST) ** 1.5
            ao = 1 - occ / len(HEMI)
            shelter = sum(1 for d in SKY if bvh.ray_cast(o, d, 30.0)[0] is not None) / len(SKY)
            blotch = 0.5 + 0.5 * noise.noise(p * 0.55)
            splash = max(0.0, 1 - p.z / 1.6) ** 2
            grime = min(1.0, max(0.0, 0.62 * shelter * (1 - 0.6 * max(0, n.z)) + 0.42 * (blotch - 0.35) + 0.5 * splash + 0.25 * (1 - ao)))
            c = cache[key] = (ao, grime, tint, 1.0); nsamp += 1
        data[li * 4:li * 4 + 4] = c
    col.data.foreach_set('color', data)
    # Houdini's glTF importer misreads Blender's normalised-uint16 COLOR_0, so the same data also goes out as a
    # float custom attribute (_WEATHER), which it reads correctly.
    wx = me.attributes.new('_WEATHER', 'FLOAT_VECTOR', 'CORNER')
    wx.data.foreach_set('vector', [c for i in range(len(me.loops)) for c in data[i * 4:i * 4 + 3]])
    me.color_attributes.active_color = col; me.color_attributes.render_color_index = 0
print(f'baked AO/weathering at {nsamp} samples in {time.time() - t0:.1f}s')

# ---------------------------------------------------------------- a presentable .blend: marble material, sun, sky, camera, ground
nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'Col'; attr.location = (-900, 200)
sep = nt.nodes.new('ShaderNodeSeparateColor'); sep.location = (-700, 200); nt.links.new(attr.outputs['Color'], sep.inputs['Color'])
ramp = nt.nodes.new('ShaderNodeMix'); ramp.data_type = 'RGBA'; ramp.location = (-450, 250)
ramp.inputs['A'].default_value = (0.82, 0.78, 0.70, 1); ramp.inputs['B'].default_value = (0.36, 0.31, 0.25, 1)
nt.links.new(sep.outputs['Green'], ramp.inputs['Factor'])
mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.location = (-220, 250); mul.inputs['Factor'].default_value = 1
nt.links.new(ramp.outputs['Result'], mul.inputs['A']); nt.links.new(sep.outputs['Red'], mul.inputs['B'])
nt.links.new(mul.outputs['Result'], bsdf.inputs['Base Color']); bsdf.inputs['Roughness'].default_value = 0.62

gm = bpy.data.meshes.new('Ground'); gm.from_pydata([(-80, -80, 0), (80, -80, 0), (80, 80, 0), (-80, 80, 0)], [], [(0, 1, 2, 3)])
gmat = bpy.data.materials.new('Earth'); gmat.use_nodes = True; gmat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.30, 0.25, 0.19, 1)
gm.materials.append(gmat); ground = bpy.data.objects.new('Ground', gm); bpy.context.scene.collection.objects.link(ground)
sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN')); sun.data.energy = 4.5; sun.data.color = (1.0, 0.86, 0.68); sun.data.angle = math.radians(1.5)
sun.rotation_euler = (math.radians(62), 0, math.radians(38)); bpy.context.scene.collection.objects.link(sun)
cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera')); cam.data.lens = 40
cam.location = (-15.5, -21.0, 3.2); bpy.context.scene.collection.objects.link(cam); bpy.context.scene.camera = cam
tgt = bpy.data.objects.new('CameraTarget', None); tgt.location = (0, 0, 5.2); bpy.context.scene.collection.objects.link(tgt)
con = cam.constraints.new('TRACK_TO'); con.target = tgt
world = bpy.data.worlds.new('Sky') if not bpy.data.worlds else bpy.data.worlds[0]; world.use_nodes = True; bpy.context.scene.world = world
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.45, 0.62, 0.90, 1); world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.9
bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = 1600, 900

# ---------------------------------------------------------------- export
bpy.ops.object.select_all(action='DESELECT')
for ob in objs: ob.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.export_scene.gltf(filepath=OUT_GLB, export_format='GLB', use_selection=True, export_yup=True, export_apply=False,
                          export_normals=True, export_texcoords=False, export_materials='NONE',
                          export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True, export_attributes=True)
json.dump({'columns': columns, 'W': W, 'D': D, 'Z0': Z0, 'Z_ARCH': Z_ARCH, 'Z_PED': Z_PED, 'apex': zslope(0) + 0.36, 'stones': len(objs)},
          open(os.path.join(ROOT, 'cache', 'destruction', 'temple.json'), 'w'))
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
print('wrote', OUT_GLB, os.path.getsize(OUT_GLB) // 1024, 'KB;', OUT_BLEND)
