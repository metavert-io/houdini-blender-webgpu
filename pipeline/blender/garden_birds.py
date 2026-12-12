# Japanese garden — small birds, modelled in Blender by script.  Run:  tools/bl pipeline/blender/garden_birds.py [-- preview=<folder>]
#   One mesh, `bird`, shared by two species that differ only in colour (and a little in the bill, done in the page):
#   the Japanese white-eye (mejiro) and the Eurasian tree sparrow (suzume). About 12.5 cm from bill to tail at scale 1.
#
# Axes: Blender is z-up; the page is y-up with the nose toward +z. Everything below is written in the PAGE's axes
# (x across, y up, z forward) and turned to Blender's only when the mesh is made. Custom attributes are not touched by
# the glTF exporter, so the vector ones (_FOLD, _FOLDN) are stored in the page's axes as they stand.
#
# The mesh is in its FLIGHT pose: body level, wings spread. The page's vertex shader makes every other pose from these
# point attributes:
#   _FOLD   vec3   wings: offset to the wing folded against the body. Legs: where the vertex is ON ITS BONE (see below)
#   _FOLDN  vec3   wings: the normal when folded. Legs: the normal in the same bone space
#   _WING   float  0 = not a wing; otherwise sign = side (+x / -x), size = how far out along the span (0.02 root .. 1 tip)
#   _HEAD   float  0..1 = how much the vertex turns with the head (blends down the neck); 2 = the bill
#   _TAIL   float  0 at the tail's root .. 1 at its tip
#   _LEG    float  0 = not a leg; otherwise sign = side, size = the part: 1 shin (knee -> ankle), 2 tarsus (ankle -> foot), 3 toes
#   _FLUFF  float  how far the vertex moves out along its normal when the bird fluffs up (body feathers 1, head 0)
#   _COLA   vec3   colour as a white-eye (linear RGB);  _COLB  vec3  colour as a tree sparrow
# and the pivots it needs travel as custom properties of the object (glTF extras -> userData in three.js):
#   hip, shoulder, neck, tail_base, bill_base, centre (xyz, page axes; shoulder is the +x one), tail_length, and for the
#   legs: leg_root (the +x knee), leg_len (shin, tarsus), leg_pole, foot_h, stance (the +x foot at rest), tuck, tuck_n, tuck_r.
# The origin is the point on the ground between the feet when the bird stands.
#
# Legs are not a stored pose: they are solved. Each leg is two bones from a knee hidden in the flank feathers (it turns
# with the body) to the foot: the feathered shin runs down and back to the ankle, the bare tarsus down and forward to
# the foot, and the ankle always bends backward (LEG_POLE). The page gives each foot a place to stand (a point, the
# surface's normal there, which way the toes point, and how tightly the surface curves under them) and the shader bends
# the leg to it. A shin or tarsus vertex stores (across, across, how far along the bone 0..1); a toe vertex stores its
# place in the flat foot (x across, y above the sole, z forward), and the shader lays the foot on the surface or
# wraps it round a twig. `leg_solve` / `leg_vertices` below are the same arithmetic as birds.js.
#
# Writes web/public/data/garden/birds.glb and blend/garden_birds.blend. With preview=<folder> it also renders posed
# contact sheets there (both species; perched, flying, pecking, fluffed, landing) with the same pose maths as the page.
import bpy, os, sys, math
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
ARGS = dict(a.split('=', 1) for a in (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []) if '=' in a)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
pi = math.pi

def srgb(r, g, b): return tuple((c / 255.0) ** 2.2 for c in (r, g, b))
def lerp(a, b, t): return a + (b - a) * t
def mix3(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))
def sstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

# ---------------------------------------------------------------- pivots (page axes, metres)
HIP = (0.0, 0.026, -0.004)            # the body tips about this line; the legs hang from it
SHOULDER = (0.009, 0.0505, 0.013)     # +x wing; the other is mirrored
NECK = (0.0, 0.0455, 0.025)
TAIL_BASE = (0.0, 0.0418, -0.029)
TAIL_LEN = 0.041
BILL_BASE = (0.0, 0.0465, 0.0476)
CENTRE = (0.0, 0.040, 0.0)            # the body rolls about this
LEG_ROOT = (0.0072, 0.0330, -0.0035)  # the +x knee: inside the flank feathers, turning with the body
LEG_LEN = (0.0145, 0.0160)            # shin (knee -> ankle), tarsus (ankle -> foot joint)
LEG_POLE = (0.0, 0.2, -1.0)           # the way the ankle bends: backward
FOOT_H = 0.0009                       # the foot joint stands this far off what the sole rests on
STANCE = (0.0082, 0.0, 0.0010)        # where the +x foot stands at rest
TUCK = (0.0075, 0.0205, 0.0015)       # in the air: the +x foot joint drawn up under the belly (body space) ...
TUCK_N = (0.0, 0.94, 0.35)            # ... the way its sole's normal points ...
TUCK_R = 0.0035                       # ... and the toes curled as round a twig of this radius
FLAT = 1000.0                         # "radius" of flat ground

# ---------------------------------------------------------------- the body: rings along the spine, bill end first
#        z        yc      rx      r up    r down
STN = np.array([
    ( 0.0488, 0.0466, 0.0028, 0.0028, 0.0028),
    ( 0.0466, 0.0470, 0.0068, 0.0070, 0.0064),
    ( 0.0432, 0.0476, 0.0098, 0.0102, 0.0090),
    ( 0.0390, 0.0480, 0.0116, 0.0120, 0.0108),
    ( 0.0340, 0.0480, 0.0124, 0.0124, 0.0118),
    ( 0.0288, 0.0470, 0.0124, 0.0120, 0.0124),      # nape / throat
    ( 0.0235, 0.0450, 0.0132, 0.0122, 0.0140),
    ( 0.0165, 0.0425, 0.0152, 0.0140, 0.0168),
    ( 0.0075, 0.0405, 0.0170, 0.0162, 0.0188),      # breast
    (-0.0025, 0.0398, 0.0176, 0.0170, 0.0186),
    (-0.0125, 0.0400, 0.0164, 0.0160, 0.0166),
    (-0.0215, 0.0407, 0.0136, 0.0132, 0.0130),
    (-0.0290, 0.0414, 0.0100, 0.0092, 0.0088),      # rump
    (-0.0350, 0.0419, 0.0064, 0.0050, 0.0046),
    (-0.0395, 0.0421, 0.0034, 0.0020, 0.0018),
])
SEG = 16
_zs = STN[::-1, 0]
def station(z): return [float(np.interp(z, _zs, STN[::-1, k])) for k in (1, 2, 3, 4)]
def body_halfwidth(z, y):
    """How far the body reaches sideways at height y, station z (0 outside it)."""
    if z > STN[0, 0] or z < STN[-1, 0]: return 0.0
    yc, rx, ru, rd = station(z); t = (y - yc) / (ru if y >= yc else rd)
    return rx * math.sqrt(max(0.0, 1 - t * t))
head_w = lambda z: sstep(0.019, 0.033, z)
fluff_w = lambda z: sstep(0.032, 0.018, z) * sstep(-0.037, -0.027, z)

# ---------------------------------------------------------------- colours (sRGB 0..255 -> linear)
A = dict(olive=srgb(116, 134, 50), crown=srgb(138, 152, 52), yellow=srgb(226, 204, 58), pale=srgb(222, 216, 202), flank=srgb(188, 166, 140),
         quill=srgb(64, 66, 40), quill_tip=srgb(48, 48, 34), under=srgb(165, 165, 150), ring=srgb(248, 248, 244), lore=srgb(26, 25, 23),
         bill=srgb(44, 44, 50), bill_low=srgb(120, 120, 126), leg=srgb(62, 62, 68), tail=srgb(74, 78, 44), tail_edge=srgb(112, 126, 50))
B = dict(cap=srgb(128, 66, 40), cheek=srgb(236, 232, 224), black=srgb(30, 27, 25), back=srgb(152, 110, 68), streak=srgb(42, 33, 27), rump=srgb(146, 118, 82),
         under=srgb(208, 198, 182), flank=srgb(186, 168, 146), covert=srgb(140, 78, 42), bar=srgb(240, 234, 222), bar2=srgb(204, 174, 128),
         quill=srgb(76, 58, 45), quill_edge=srgb(134, 100, 68), wing_under=srgb(168, 158, 142), bill=srgb(28, 26, 24), leg=srgb(170, 128, 104),
         tail=srgb(84, 62, 46), tail_edge=srgb(142, 112, 82))
EYE = srgb(7, 6, 5)

def col_a_body(z, phi):
    """White-eye. phi: angle round the body from the top (0) to the underside (pi)."""
    top = mix3(A['olive'], A['crown'], sstep(0.030, 0.042, z))
    if z > 0.021: low = A['yellow']                                    # chin, throat, upper breast
    elif z > -0.017: low = mix3(A['flank'], A['pale'], sstep(1.9, 2.6, phi))
    else: low = A['yellow']                                            # under the tail
    if -0.017 < z <= 0.021 and z > 0.012: low = mix3(low, A['yellow'], 0.35)
    edge = 1.83 if z > 0.026 else 1.66                                 # where the green back gives way
    return top if phi < edge else low

def col_b_body(z, phi, column=0):
    """Tree sparrow."""
    if z > 0.0262:                                                     # head
        if phi < 0.95: return B['cap']
        if phi > 2.4 and z > 0.030: return B['black']                  # bib
        return B['cheek']
    if z > 0.0200:                                                     # collar
        if phi < 0.6: return mix3(B['cap'], B['back'], 0.5)
        return B['cheek'] if phi < 2.1 else B['under']
    if phi < 1.5:                                                      # back: brown, streaked black in lines along the body; plain rump
        if z < -0.017: return B['rump']
        return B['streak'] if column % 2 == 1 else B['back']
    if phi < 2.1: return B['flank']
    return B['under']

# ---------------------------------------------------------------- a small mesh builder (page axes)
class Build:
    def __init__(self):
        self.V = []; self.F = []; self.att = {k: [] for k in ('fold', 'wing', 'head', 'tail', 'leg', 'fluff', 'cola', 'colb', 'nrm')}
    def add(self, verts, faces, hint, fold=None, wing=0.0, head=0.0, tail=0.0, leg=0.0, fluff=0.0, cola=None, colb=None, nrm=None):
        """hint: 'closed' (a closed shell, wound consistently: turned outward as a whole) or f(centre) -> the way that face should look."""
        base = len(self.V); n = len(verts); verts = [tuple(map(float, v)) for v in verts]
        faces = [tuple(faces_i) for faces_i in faces]
        def facing(f):
            v = [np.array(verts[i]) for i in f]; out = np.zeros(3)
            for i in range(len(v)): a, b = v[i], v[(i + 1) % len(v)]; out += np.cross(a, b)
            return out
        if hint == 'closed':
            vol = sum(np.dot(np.array(verts[f[0]]), np.cross(np.array(verts[f[i]]), np.array(verts[f[i + 1]]))) for f in faces for i in range(1, len(f) - 1))
            if vol < 0: faces = [f[::-1] for f in faces]
        else:
            faces = [f if np.dot(facing(f), np.array(hint(np.mean([verts[i] for i in f], axis=0)))) >= 0 else f[::-1] for f in faces]
        self.V += verts; self.F += [tuple(base + i for i in f) for f in faces]
        per = lambda v, d: [tuple(x) if hasattr(x, '__len__') else float(x) for x in (v if isinstance(v, list) else [v if v is not None else d] * n)]
        self.att['fold'] += per(fold, (0.0, 0.0, 0.0)); self.att['cola'] += per(cola, (0.5, 0.5, 0.5)); self.att['colb'] += per(colb, (0.5, 0.5, 0.5))
        self.att['nrm'] += per(nrm, (0.0, 0.0, 0.0))                     # zero = work it out from the faces
        for k, v in (('wing', wing), ('head', head), ('tail', tail), ('leg', leg), ('fluff', fluff)): self.att[k] += per(v, 0.0)
        return base
M = Build()

# ---- body
verts, faces, heads, fluffs, ca, cb = [], [], [], [], [], []
for i, (z, yc, rx, ru, rd) in enumerate(STN):
    for j in range(SEG):
        a = 2 * pi * j / SEG; phi = min(a, 2 * pi - a)
        verts.append((rx * math.sin(a), yc + (ru if math.cos(a) >= 0 else rd) * math.cos(a), z))
        heads.append(head_w(z)); fluffs.append(fluff_w(z)); ca.append(col_a_body(z, phi)); cb.append(col_b_body(z, phi, min(j, SEG - j)))
for i in range(len(STN) - 1):
    for j in range(SEG): faces.append((i * SEG + j, i * SEG + (j + 1) % SEG, (i + 1) * SEG + (j + 1) % SEG, (i + 1) * SEG + j))
front, back = len(verts), len(verts) + 1
verts += [(0, STN[0, 1], STN[0, 0] + 0.0006), (0, STN[-1, 1], STN[-1, 0] - 0.0006)]
heads += [1.0, 0.0]; fluffs += [0.0, 0.0]; ca += [ca[0], ca[-1]]; cb += [cb[0], cb[-1]]
for j in range(SEG): faces.append((front, (j + 1) % SEG, j)); faces.append((back, (len(STN) - 1) * SEG + j, (len(STN) - 1) * SEG + (j + 1) % SEG))
body0 = M.add(verts, faces, 'closed', head=heads, fluff=fluffs, cola=ca, colb=cb)
nbody = len(verts); body_faces = list(M.F)

# the body as something to stick markings onto: ray casts give a point, its normal and the body's own colours there
_tris = []
for f in body_faces:
    for k in range(1, len(f) - 1): _tris.append((f[0], f[k], f[k + 1]))
_bvh = BVHTree.FromPolygons([Vector(v) for v in M.V[:nbody]], _tris)
_bn = np.zeros((nbody, 3))
for t in _tris:
    n = np.cross(np.array(M.V[t[1]]) - np.array(M.V[t[0]]), np.array(M.V[t[2]]) - np.array(M.V[t[0]]))
    for i in t: _bn[i] += n
_bn /= np.linalg.norm(_bn, axis=1, keepdims=True)
def on_body(origin, direction, lift=0.0004):
    hit, n, idx, dist = _bvh.ray_cast(Vector(origin), Vector(direction).normalized(), 0.2)
    if hit is None: raise RuntimeError('marking missed the body at %r' % (origin,))
    i0, i1, i2 = _tris[idx]; p0, p1, p2 = (np.array(M.V[i]) for i in (i0, i1, i2)); h = np.array(hit)
    v0, v1, v2 = p1 - p0, p2 - p0, h - p0; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01; b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den; b0 = 1 - b1 - b2
    blend = lambda key: tuple(b0 * np.array(M.att[key][i0]) + b1 * np.array(M.att[key][i1]) + b2 * np.array(M.att[key][i2])) if isinstance(M.att[key][i0], tuple) \
        else float(b0 * M.att[key][i0] + b1 * M.att[key][i1] + b2 * M.att[key][i2])
    sn = b0 * _bn[i0] + b1 * _bn[i1] + b2 * _bn[i2]; sn /= np.linalg.norm(sn)       # the body's own smooth normal there, so a marking is lit like the feathers under it
    return tuple(h + sn * lift), sn, blend('cola'), blend('colb'), blend('head'), blend('fluff')

# ---- bill: a slim, faintly down-curved cone (the page thickens and shortens it for the sparrow)
bv = []; bca = []
for (z, yc, rx, ry) in ((BILL_BASE[2], BILL_BASE[1], 0.0030, 0.0029), (0.0535, 0.0462, 0.0017, 0.0016)):
    for j in range(6):
        a = 2 * pi * j / 6; bv.append((rx * math.sin(a), yc + ry * math.cos(a), z)); bca.append(A['bill'] if math.cos(a) > -0.3 or z > 0.05 else A['bill_low'])
bv.append((0, 0.0454, 0.0595)); bca.append(A['bill'])
bf = [(j, (j + 1) % 6, 6 + (j + 1) % 6, 6 + j) for j in range(6)] + [(6 + j, 6 + (j + 1) % 6, 12) for j in range(6)]
M.add(bv, bf, lambda c: (c[0], c[1] - 0.046, 0.002), head=2.0, cola=bca, colb=B['bill'])

# ---- eyes: beads standing a little proud of the head
EYE_Z, EYE_Y, EYE_R = 0.0402, 0.0493, 0.0020
eye_x = body_halfwidth(EYE_Z, EYE_Y) - 0.0013
for side in (1, -1):
    ev = [(side * (eye_x + EYE_R), EYE_Y, EYE_Z)]; ef = []
    lats = (0.55, 1.15, 1.9)
    for la in lats:
        for j in range(6): a = 2 * pi * j / 6; ev.append((side * (eye_x + EYE_R * math.cos(la)), EYE_Y + EYE_R * math.sin(la) * math.cos(a), EYE_Z + EYE_R * math.sin(la) * math.sin(a)))
    for j in range(6): ef.append((0, 1 + j, 1 + (j + 1) % 6))
    for r in range(len(lats) - 1):
        for j in range(6): ef.append((1 + r * 6 + j, 1 + (r + 1) * 6 + j, 1 + (r + 1) * 6 + (j + 1) % 6, 1 + r * 6 + (j + 1) % 6))
    M.add(ev, ef, lambda c, s=side: (s, 0, 0) if abs(c[0]) > eye_x + EYE_R * 0.8 else (c[0] - s * eye_x, c[1] - EYE_Y, c[2] - EYE_Z), head=1.0, cola=EYE, colb=EYE)

# ---- markings laid on the head: the white-eye's ring, the dark line from eye to bill, the sparrow's cheek spot and bib
for side in (1, -1):
    out = np.array((side * 1.0, 0.12, 0.10)); out /= np.linalg.norm(out)
    fwd = np.array((0.0, 0.0, 1.0)); fwd -= out * (fwd @ out); fwd /= np.linalg.norm(fwd); up = np.cross(fwd, out) * side
    centre = np.array((side * eye_x, EYE_Y, EYE_Z))
    def patch(points, faces, cola=None, colb=None, lift=0.0004):
        vs, c1, c2, hw, fw, ns = [], [], [], [], [], []
        for i, p in enumerate(points):
            pos, n, sa, sb, h, f = on_body(tuple(p + out * 0.02), tuple(-out), lift)
            vs.append(pos); hw.append(max(h, 0.0)); fw.append(f); ns.append(tuple(n))
            c1.append(sa if cola is None or cola[i] is None else cola[i]); c2.append(sb if colb is None or colb[i] is None else colb[i])
        M.add(vs, faces, lambda c: tuple(out), head=hw, fluff=fw, cola=c1, colb=c2, nrm=ns)
    # eye ring: white for the white-eye, broken at the front; for the sparrow only its dark front shows
    NR = 12; pts, cola, colb = [], [], []
    for r in (0.0016, 0.0037):
        for j in range(NR):
            a = 2 * pi * j / NR; pts.append(centre + (fwd * math.cos(a) + up * math.sin(a)) * r)
            front = math.cos(a) > 0.80
            cola.append(A['lore'] if front else A['ring']); colb.append(B['black'] if math.cos(a) > 0.3 else None)
    patch(pts, [(j, (j + 1) % NR, NR + (j + 1) % NR, NR + j) for j in range(NR)], cola, colb, lift=0.0005)
    # the dark line from the eye to the bill
    pts = [centre + fwd * d + up * (w * k - 0.0002) for d, k in ((0.0026, 1.0), (0.0046, 0.8), (0.0066, 0.45)) for w in (0.0011, -0.0011)]
    patch(pts, [(0, 1, 3, 2), (2, 3, 5, 4)], [A['lore']] * 6, [B['black']] * 6, lift=0.0006)
    # cheek spot (sparrow)
    cc = centre + fwd * -0.0062 + up * -0.0052; NR = 10
    pts = [cc] + [cc + (fwd * math.cos(2 * pi * j / NR) * 1.15 + up * math.sin(2 * pi * j / NR)) * 0.0029 for j in range(NR)]
    patch(pts, [(0, 1 + j, 1 + (j + 1) % NR) for j in range(NR)], None, [B['black']] * (NR + 1), lift=0.0005)
# bib (sparrow): chin to upper breast, cast up from below
rows = ((0.0470, 0.0020), (0.0445, 0.0040), (0.0405, 0.0052), (0.0360, 0.0056), (0.0315, 0.0048), (0.0282, 0.0026))
pv, pa, ph, pf, pn = [], [], [], [], []
for z, w in rows:
    for k in (-1, -0.5, 0, 0.5, 1):
        pos, n, sa, sb, h, f = on_body((k * w, 0.0, z), (0, 1, 0), 0.0005); pv.append(pos); pa.append(sa); ph.append(h); pf.append(f); pn.append(tuple(n))
bibf = [(r * 5 + k, r * 5 + k + 1, (r + 1) * 5 + k + 1, (r + 1) * 5 + k) for r in range(len(rows) - 1) for k in range(4)]
M.add(pv, bibf, lambda c: (0, -1, 0.3), head=ph, fluff=pf, cola=pa, colb=B['black'], nrm=pn)

# ---- wings: thin, two skins each. Spread they are a rounded songbird wing; folded, the feathers still point back, the inner
#      wing lies along the top of the flank and the long outer feathers run below it to cross over the rump.
SPAN = 0.085
S_ST = (0.0, 0.14, 0.28, 0.42, 0.56, 0.70, 0.82, 0.92, 1.0)
C_TOP = (0.0, 0.12, 0.22, 0.27, 0.32, 0.42, 0.50, 0.56, 0.75, 1.0)
C_LOW = (0.0, 0.25, 0.5, 0.75, 1.0)
def wing_spread(s, c, side, skin):
    zle = SHOULDER[2] + 0.009 + 0.010 * math.sin(1.25 * pi * s) * (1 - s) ** 0.3 - 0.019 * s ** 3        # the wrist leads; the hand sweeps back
    chord = (0.037 + (0.009 * math.sin(pi * s / 0.85) if s < 0.85 else 0.0)) * math.sqrt(max(1 - s ** 5, 0.02))
    notch = 0.0012 * math.sin(s * 7 * pi) ** 2 * c ** 3 * (1 if s > 0.2 else 0)        # the trailing edge is a row of feather tips
    return (side * (SHOULDER[0] + SPAN * s), SHOULDER[1] + 0.003 * s + 0.0035 * math.sin(pi * c) * (1 - 0.6 * s) + skin * 0.0005, zle - chord * c + notch)
def wing_folded(s, c, side, skin):
    if skin < 0: s, c = lerp(0.08, 0.92, s), lerp(0.08, 0.92, c)                        # the under skin hides behind the upper one
    fz, fy = 0.0205 - 0.008 * (2 * s - 1) ** 2, lerp(0.0535, 0.0335, s ** 0.9)          # where each feather starts: a rounded front edge at the wrist
    rz, ry = lerp(-0.020, -0.044, s ** 1.2), lerp(0.0500, 0.0434, s ** 1.2)             # and where it ends
    k = c ** 0.9; z = lerp(fz, rz, k); y = lerp(fy, ry, k)
    return (side * (max(body_halfwidth(z, y), 0.0022) + 0.0013 + skin * 0.0005), y, z)
def wing_cola(s, c):
    q = mix3(A['quill'], A['quill_tip'], sstep(0.5, 1.0, s) * sstep(0.5, 1.0, c))
    return mix3(A['olive'], q, sstep(0.24, 0.5, c))
def wing_colb(s, c):
    inner = s <= 0.62
    if c <= 0.23: return B['covert']
    if c <= 0.28: return B['black']
    if c <= 0.33: return B['bar'] if inner else B['quill']
    if c <= 0.43: return B['streak']
    if c <= 0.51: return B['bar2'] if inner else B['quill']
    if c <= 0.57: return B['quill']
    return B['quill_edge'] if c < 0.9 else B['quill']
for side in (1, -1):
    for skin, cst in ((1, C_TOP), (-1, C_LOW)):
        wv, fold, wing, c1, c2, wf = [], [], [], [], [], []; nc = len(cst)
        for s in S_ST:
            for c in cst:
                p = wing_spread(s, c, side, skin); q = wing_folded(s, c, side, skin)
                wv.append(p); fold.append(tuple(q[i] - p[i] for i in range(3))); wing.append(side * max(s, 0.02))
                c1.append(wing_cola(s, c) if skin > 0 else mix3(A['under'], A['quill'], 0.5 * c)); c2.append(wing_colb(s, c) if skin > 0 else mix3(B['wing_under'], B['quill'], 0.5 * c))
        for i in range(len(S_ST) - 1):
            for j in range(nc - 1): wf.append((i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j))
        M.add(wv, wf, lambda c, k=skin: (0, k, 0), fold=fold, wing=wing, cola=c1, colb=c2)

# ---- tail: a narrow fan, faintly notched, two skins
T_X = (-1.0, -0.5, 0.0, 0.5, 1.0); T_T = (0.0, 0.3, 0.65, 1.0)
for skin in (1, -1):
    tv, tw, c1, c2, tf = [], [], [], [], []
    for t in T_T:
        for xj in T_X:
            length = TAIL_LEN * (1 - 0.055 * (1 - abs(xj)) - 0.03 * (abs(xj) == 1.0))
            tv.append((xj * (0.0052 + 0.0043 * t), 0.0420 - 0.0015 * t + 0.0008 * (1 - xj * xj) * skin + skin * 0.0005, TAIL_BASE[2] + 0.002 - length * t)); tw.append(t)
            e = abs(xj) == 1.0
            c1.append(mix3(A['tail_edge'] if e else A['tail'], A['under'], 0.45 if skin < 0 else 0.0)); c2.append(mix3(B['tail_edge'] if e else B['tail'], B['wing_under'], 0.45 if skin < 0 else 0.0))
    for i in range(len(T_T) - 1):
        for j in range(len(T_X) - 1): tf.append((i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j))
    M.add(tv, tf, lambda c, k=skin: (0, k, 0), tail=tw, cola=c1, colb=c2)

# ---- legs and feet: solved, not posed (see the top of the file)
def _unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)
def body_xf(p, pitch=0.0, crouch=0.0, roll=0.0, direction=False):
    """A point (or a direction) of the body, tipped about the hips, sunk onto the legs and rolled: as the page does it."""
    p = np.asarray(p, float); c, s_ = math.cos(pitch), math.sin(pitch); h = np.zeros(3) if direction else np.array(HIP); d = p - h
    q = h + np.array((d[0], d[1] * c + d[2] * s_, d[2] * c - d[1] * s_)) - (np.zeros(3) if direction else np.array((0, crouch, 0)))
    c, s_ = math.cos(roll), math.sin(roll); h = np.zeros(3) if direction else np.array(CENTRE); d = q - h
    return h + np.array((d[0] * c - d[1] * s_, d[0] * s_ + d[1] * c, d[2]))
def leg_solve(root, sole, n):
    """Two bones from the knee to the foot joint, which stands FOOT_H off the sole's point along the normal. The ankle bends
    toward LEG_POLE. Out of reach, the foot comes as far as the leg goes. -> ankle, foot joint."""
    l1, l2 = LEG_LEN; v = np.asarray(sole, float) + np.asarray(n, float) * FOOT_H - root; dist = max(np.linalg.norm(v), 1e-9); u = v / dist
    d = min(max(dist, abs(l1 - l2) + 0.0004), (l1 + l2) * 0.985)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    pole = np.array((LEG_POLE[0] * np.sign(root[0]), LEG_POLE[1], LEG_POLE[2])); w = _unit(pole - u * (pole @ u))
    return root + u * a + w * h, root + u * d
def bone_frame(a, b):
    e = _unit(np.asarray(b, float) - a); s1 = _unit(np.cross(e, (1.0, 0.0, 0.0))); return e, s1, np.cross(e, s1)
def foot_frame(n, yaw=0.0):
    n = _unit(n); f = np.array((math.sin(yaw), 0.0, math.cos(yaw))); f = _unit(f - n * (f @ n)); return np.cross(n, f), n, f      # across, up, forward
def leg_vertices(coords, normals, part, root, sole, n, yaw=0.0, radius=FLAT):
    """Leg vertices from their bone coordinates. part: 1 shin, 2 tarsus, 3 toes. -> positions, normals"""
    ankle, joint = leg_solve(root, sole, n); P = np.zeros_like(coords); N = np.zeros_like(coords)
    for k, (a, b) in ((1, (root, ankle)), (2, (ankle, joint))):
        e, s1, s2 = bone_frame(a, b); m = part == k
        P[m] = a + np.outer(coords[m, 2], b - a) + np.outer(coords[m, 0], s1) + np.outer(coords[m, 1], s2)
        N[m] = np.outer(normals[m, 0], s1) + np.outer(normals[m, 1], s2) + np.outer(normals[m, 2], e)
    x, up, f = foot_frame(n, yaw); m = part == 3; c = coords[m]; nn = normals[m]; th = c[:, 2] / radius; ct, st = np.cos(th), np.sin(th)
    base = joint - up * FOOT_H                                          # the sole's point (the foot follows the leg when the place is out of reach)
    P[m] = base + np.outer(c[:, 0], x) + np.outer((radius + c[:, 1]) * ct - radius, up) + np.outer((radius + c[:, 1]) * st, f)
    N[m] = np.outer(nn[:, 0], x) + ct[:, None] * np.outer(nn[:, 1], up) + st[:, None] * np.outer(nn[:, 1], f) + ct[:, None] * np.outer(nn[:, 2], f) - st[:, None] * np.outer(nn[:, 2], up)
    return P, N
LEG_BASE = len(M.V); leg_coord, leg_nrm = [], []
def add_leg_part(side, part, coords, normals, faces, hint, cola, colb):
    """Add leg geometry given in bone coordinates; its stored position is the bird standing at rest on flat ground."""
    coords = np.array(coords, float); normals = np.array(normals, float); root = np.array((side * LEG_ROOT[0], LEG_ROOT[1], LEG_ROOT[2]))
    P, N = leg_vertices(coords, normals, np.full(len(coords), part), root, np.array((side * STANCE[0], STANCE[1], STANCE[2])), np.array((0.0, 1.0, 0.0)))
    M.add([tuple(v) for v in P], faces, hint(P), leg=float(side * part), cola=cola, colb=colb, nrm=[tuple(v) for v in N])
    leg_coord.extend(coords.tolist()); leg_nrm.extend(normals.tolist())
def tube(radii, n=4):
    """A bone as a tapering tube with n sides: rings at t = 0 and 1, closed at the ankle end(s) given."""
    cs, ns = [], []
    for t, r in ((0.0, radii[0]), (1.0, radii[1])):
        for j in range(n): a = 2 * pi * (j + 0.5) / n; cs.append((r * math.cos(a), r * math.sin(a), t)); ns.append((math.cos(a), math.sin(a), 0.0))
    return cs, ns, [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
def away_from_axis(P, n=4):
    a, b = P[:n].mean(axis=0), P[n:2 * n].mean(axis=0); e = _unit(b - a)
    def hint(c):
        c = np.asarray(c); t = (c - a) @ e
        if t < 1e-6: return tuple(-e)
        if t > np.linalg.norm(b - a) - 1e-6: return tuple(e)
        return tuple(c - (a + e * t))
    return hint
TOES = ((0.0, 0.0105, 3), (0.45, 0.0090, 3), (-0.45, 0.0090, 3), (pi, 0.0078, 2))        # angle from straight ahead, length, segments (the last is the hind toe)
for side in (1, -1):
    # the shin: feathered where it leaves the flank, bare at the ankle. Closed at the ankle.
    cs, ns, fs = tube((0.0021, 0.0012)); fs.append((4, 5, 6, 7))
    add_leg_part(side, 1, cs, ns, fs, away_from_axis, [mix3(A['flank'], A['pale'], 0.4)] * 4 + [A['leg']] * 4, [B['flank']] * 4 + [B['leg']] * 4)
    # the tarsus. Closed at the ankle; its lower end is inside the foot.
    cs, ns, fs = tube((0.00095, 0.0008)); fs.append((0, 1, 2, 3))
    add_leg_part(side, 2, cs, ns, fs, away_from_axis, A['leg'], B['leg'])
    # toes: three forward, one back, each a few three-sided segments ending in a claw's point; flat under, ridged above
    for ang, ln, seg in TOES:
        d = np.array((math.sin(ang), 0.0, math.cos(ang))); across = np.array((math.cos(ang), 0.0, -math.sin(ang))); up = np.array((0.0, 1.0, 0.0)); cs, ns, fs = [], [], []
        for j in range(seg):
            t = j / seg; c = d * ln * t; w = lerp(0.0008, 0.0005, t); hgt = lerp(0.0016, 0.0009, t)
            cs += [tuple(c + up * hgt), tuple(c - across * w + up * 0.0001), tuple(c + across * w + up * 0.0001)]
            ns += [(0.0, 1.0, 0.0), tuple(_unit(-across + up * 0.35)), tuple(_unit(across + up * 0.35))]
        cs.append(tuple(d * ln + up * 0.0001)); ns.append(tuple(_unit(d + up * 0.6))); tip = 3 * seg
        for j in range(seg - 1):
            for k in range(3): fs.append((3 * j + k, 3 * j + (k + 1) % 3, 3 * (j + 1) + (k + 1) % 3, 3 * (j + 1) + k))
        for k in range(3): fs.append((3 * (seg - 1) + k, 3 * (seg - 1) + (k + 1) % 3, tip))
        def toe_hint(P, d=d, ln=ln):
            a, b = P[:3].mean(axis=0), P[-1]; e = _unit(b - a)
            return lambda c: tuple(np.asarray(c) - (a + e * ((np.asarray(c) - a) @ e)))
        add_leg_part(side, 3, cs, ns, fs, toe_hint, A['leg'], B['leg'])
LEG_COORD = np.array(leg_coord); LEG_NRM = np.array(leg_nrm)

# ---------------------------------------------------------------- normals of the other pose (area-weighted)
V = np.array(M.V); FOLD = np.array(M.att['fold'])
def vertex_normals(P):
    N = np.zeros_like(P)
    for f in M.F:
        for k in range(1, len(f) - 1):
            n = np.cross(P[f[k]] - P[f[0]], P[f[k + 1]] - P[f[0]])
            for i in (f[0], f[k], f[k + 1]): N[i] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
N0 = vertex_normals(V); FOLDN = vertex_normals(V + FOLD)
_given = np.array(M.att.pop('nrm')); _has = np.linalg.norm(_given, axis=1) > 0.5
N0[_has] = _given[_has]; FOLDN[_has] = _given[_has]
_still = np.linalg.norm(FOLD, axis=1) < 1e-9; FOLDN[_still] = N0[_still]
FOLD[LEG_BASE:LEG_BASE + len(LEG_COORD)] = LEG_COORD; FOLDN[LEG_BASE:LEG_BASE + len(LEG_COORD)] = LEG_NRM      # legs: bone coordinates, not offsets
ATT = {k: np.array(v, dtype=np.float32) for k, v in M.att.items()}

# ---------------------------------------------------------------- to Blender
to_bl = lambda P: np.stack([P[:, 0], -P[:, 2], P[:, 1]], axis=1)
def make_object(name, P, extra=None, normals=None):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in to_bl(P)], [], M.F); me.update()
    for p in me.polygons: p.use_smooth = True
    if normals is not None: me.normals_split_custom_set_from_vertices([tuple(n) for n in to_bl(normals)])
    for key, data in (extra or {}).items():
        d = np.asarray(data, dtype=np.float32); a = me.attributes.new(key, 'FLOAT' if d.ndim == 1 else 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('value' if d.ndim == 1 else 'vector', d.ravel())
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob); return ob
mat = bpy.data.materials.new('feathers'); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes.get('Principled BSDF'); bsdf.inputs['Roughness'].default_value = 0.7
attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = '_COLA'; nt.links.new(attr.outputs['Vector'], bsdf.inputs['Base Color'])
bird = make_object('bird', V, normals=N0, extra={'_FOLD': FOLD, '_FOLDN': FOLDN, '_WING': ATT['wing'], '_HEAD': ATT['head'], '_TAIL': ATT['tail'], '_LEG': ATT['leg'], '_FLUFF': ATT['fluff'],
                               '_COLA': ATT['cola'], '_COLB': ATT['colb']})
bird.data.materials.append(mat)
for k, v in (('hip', HIP), ('shoulder', SHOULDER), ('neck', NECK), ('tail_base', TAIL_BASE), ('bill_base', BILL_BASE), ('centre', CENTRE),
             ('leg_root', LEG_ROOT), ('leg_len', LEG_LEN), ('leg_pole', LEG_POLE), ('stance', STANCE), ('tuck', TUCK), ('tuck_n', TUCK_N)): bird[k] = [float(x) for x in v]
bird['tail_length'] = float(TAIL_LEN); bird['foot_h'] = float(FOOT_H); bird['tuck_r'] = float(TUCK_R)
tris = sum(len(f) - 2 for f in M.F)

for o in scene.objects: o.select_set(o is bird)
out = os.path.join(ROOT, 'web/public/data/garden/birds.glb')
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_materials='EXPORT',
                          export_image_format='NONE', export_attributes=True, export_extras=True, export_normals=True, export_texcoords=False, export_animations=False)
print('wrote', out, os.path.getsize(out), 'bytes;', len(V), 'vertices,', tris, 'triangles')

# ---------------------------------------------------------------- poses: the same arithmetic as the page's vertex shader (birds.js)
def pose(species=0, flap_a=0.0, flap_b=0.0, wing_fold=0.0, leg_ext=0.0, unpitch=0.0, yaw=0.0, nod=0.0, tilt=0.0, tail_pitch=0.0, tail_fan=0.0,
         fluff=0.0, pitch=0.0, roll=0.0, crouch=0.0, scale=1.0, feet=None):
    """leg_ext: 1 = the feet stand (at STANCE on flat ground, or as `feet` says: {side: dict(sole=, n=, yaw=, radius=)}), 0 = drawn up under the belly."""
    P = V.copy(); N = N0.copy(); w = ATT['wing'].astype(float); side = np.sign(w); span = np.abs(w); isw = span > 0
    hw = np.minimum(ATT['head'], 1.0).astype(float); bill = ATT['head'] > 1.5; tl = ATT['tail'].astype(float); leg = ATT['leg'].astype(float)
    P += N0 * (fluff * ATT['fluff'])[:, None]
    d = P - np.array(BILL_BASE); d[:, :2] *= lerp(1.0, 1.5, species); d[:, 2] *= lerp(1.0, 0.8, species); P[bill] = (np.array(BILL_BASE) + d)[bill]
    S = np.stack([side * SHOULDER[0], np.full(len(P), SHOULDER[1]), np.full(len(P), SHOULDER[2])], axis=1); d = P - S
    a = side * (flap_a + flap_b * span * span); ca, sa = np.cos(a), np.sin(a)
    flapped = S + np.stack([d[:, 0] * ca - d[:, 1] * sa, d[:, 0] * sa + d[:, 1] * ca, d[:, 2]], axis=1)
    folded = V + FOLD + np.stack([side * fluff, np.zeros(len(P)), np.zeros(len(P))], axis=1)
    P[isw] = (flapped + (folded - flapped) * wing_fold)[isw]
    nf = np.stack([N[:, 0] * ca - N[:, 1] * sa, N[:, 0] * sa + N[:, 1] * ca, N[:, 2]], axis=1); N[isw] = (nf + (FOLDN - nf) * wing_fold)[isw]
    def rx(v, ang):                                                    # nose up for a positive angle
        c, s = np.cos(ang), np.sin(ang); return np.stack([v[:, 0], v[:, 1] * c + v[:, 2] * s, v[:, 2] * c - v[:, 1] * s], axis=1)
    def ry(v, ang):
        c, s = np.cos(ang), np.sin(ang); return np.stack([v[:, 0] * c + v[:, 2] * s, v[:, 1], v[:, 2] * c - v[:, 0] * s], axis=1)
    def rz(v, ang):
        c, s = np.cos(ang), np.sin(ang); return np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], axis=1)
    head = lambda v: rx(ry(rx(rz(v, tilt * hw), nod * hw), yaw * hw), unpitch * hw)
    P = np.array(NECK) + head(P - np.array(NECK)); N = head(N)
    tb = np.minimum(1.0, tl * 3)
    v = P - np.array(TAIL_BASE); v[:, 0] *= 1 + tail_fan * tl; P = np.array(TAIL_BASE) + rx(v, tail_pitch * tb); N = rx(N, tail_pitch * tb)
    full = np.full(len(P), 1.0)
    Q = np.array(HIP) + rx(P - np.array(HIP), full * pitch); Q[:, 1] -= crouch; N = rx(N, full * pitch)
    Q = np.array(CENTRE) + rz(Q - np.array(CENTRE), full * roll); N = rz(N, full * roll)
    part = np.abs(leg).round().astype(int)                             # legs: each one solved from its knee (which went with the body) to where its foot stands
    for side in (1, -1):
        m = np.sign(leg) == side; root = body_xf((side * LEG_ROOT[0], LEG_ROOT[1], LEG_ROOT[2]), pitch, crouch, roll)
        tn = body_xf(TUCK_N, pitch, 0.0, roll, direction=True); air = body_xf((side * TUCK[0], TUCK[1], TUCK[2]), pitch, crouch, roll) - tn * FOOT_H
        g = dict(sole=(side * STANCE[0], STANCE[1], STANCE[2]), n=(0.0, 1.0, 0.0), yaw=0.0, radius=FLAT); g.update((feet or {}).get(side, {}))
        sole = air + (np.array(g['sole'], float) - air) * leg_ext; n = _unit(tn + (np.array(g['n'], float) - tn) * leg_ext)
        Q[m], N[m] = leg_vertices(FOLD[m].astype(float), FOLDN[m].astype(float), part[m], root, sole, n, g['yaw'] * leg_ext, 1.0 / lerp(1.0 / TUCK_R, 1.0 / g['radius'], leg_ext))
    return Q * scale, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

POSES = [
    ('white-eye perched', dict(species=0, wing_fold=1, leg_ext=1, pitch=0.5, unpitch=-0.41, crouch=0.007, scale=0.94)),
    ('sparrow on the ground, head turned', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.42, unpitch=-0.36, yaw=0.7, tail_pitch=0.14, crouch=0.009, fluff=0.0012, scale=1.12)),
    ('sparrow pecking', dict(species=1, wing_fold=1, leg_ext=1, pitch=-0.5, unpitch=0.125, nod=-0.45, tail_pitch=0.38, crouch=0.012, fluff=0.0012, scale=1.12)),
    ('white-eye fluffed (winter)', dict(species=0, wing_fold=1, leg_ext=1, pitch=0.5, unpitch=-0.41, crouch=0.013, fluff=0.0025, scale=0.94)),
    ('white-eye, wings up', dict(species=0, flap_a=0.95, flap_b=0.35, pitch=0.12, scale=0.94)),
    ('sparrow, wings down', dict(species=1, flap_a=-0.65, flap_b=-0.4, pitch=0.1, fluff=0.0012, scale=1.12)),
    ('sparrow landing', dict(species=1, flap_a=0.5, flap_b=0.2, leg_ext=1, pitch=0.95, unpitch=-0.6, tail_fan=1.0, tail_pitch=-0.5, fluff=0.0012, scale=1.12)),
    ('white-eye gliding', dict(species=0, flap_a=0.08, pitch=0.0, scale=0.94)),
]

os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend/garden_birds.blend'), compress=True)

# ---------------------------------------------------------------- preview sheets (only with preview=<folder>)
if 'preview' in ARGS:
    pdir = ARGS['preview']; os.makedirs(pdir, exist_ok=True)
    scene.render.engine = 'CYCLES'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences; prefs.compute_device_type = 'METAL'; prefs.get_devices()
        for dv in prefs.devices: dv.use = dv.type == 'METAL'
        scene.cycles.device = 'GPU'
    except Exception as ex: print('no Metal, rendering on the CPU', ex)
    scene.cycles.samples = 40; scene.cycles.use_denoising = True; scene.cycles.max_bounces = 3
    scene.render.image_settings.file_format = 'PNG'; scene.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new('w'); scene.world = world; world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.75, 0.82, 0.95, 1); world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.9
    sd = bpy.data.lights.new('sun', 'SUN'); sd.energy = 2.8; sd.angle = math.radians(3); sun = bpy.data.objects.new('sun', sd); scene.collection.objects.link(sun)
    cd = bpy.data.cameras.new('cam'); cd.type = 'ORTHO'; cd.clip_start = 0.01; cd.clip_end = 20; cam = bpy.data.objects.new('cam', cd); scene.collection.objects.link(cam); scene.camera = cam
    gm = bpy.data.materials.new('ground'); gm.use_nodes = True; gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.30, 0.33, 0.28, 1)
    bpy.ops.mesh.primitive_plane_add(size=6); ground = bpy.context.object; ground.data.materials.append(gm)
    pm = {}
    for sp, key in ((0, '_COLA'), (1, '_COLB')):
        m = bpy.data.materials.new('preview' + key); m.use_nodes = True; b = m.node_tree.nodes.get('Principled BSDF'); b.inputs['Roughness'].default_value = 0.75
        at = m.node_tree.nodes.new('ShaderNodeAttribute'); at.attribute_name = key; m.node_tree.links.new(at.outputs['Vector'], b.inputs['Base Color']); pm[sp] = m
    bird.hide_render = True
    bl = lambda v: Vector((v[0], -v[2], v[1]))
    def sheet(name, poses, view, up=(0, 1, 0), spacing=0.21, lift=None, width=1600, height=560, zoom=1.0, target_y=0.05, ground_on=True):
        c = Vector(view).normalized(); fwd = -c; right = fwd.cross(Vector(up)).normalized(); upc = right.cross(fwd)
        made = []; n = len(poses)
        for i, (label, kw) in enumerate(poses):
            kw = dict(kw); twig = kw.pop('twig', None); off = np.array(right) * (i - (n - 1) / 2) * spacing
            if twig:                                                   # perched on a twig of this radius (model units) running across the bird: the toes go round it
                kw['feet'] = {sd: dict(radius=twig) for sd in (1, -1)}; off = off + np.array((0, 0.06, 0)); r = twig * kw.get('scale', 1.0)
                bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=r, depth=0.09, location=bl(Vector(off) + Vector((0, -r, STANCE[2] * kw.get('scale', 1.0)))), rotation=(0, pi / 2, 0))
                tw = bpy.context.object; tw.data.materials.append(gm); made.append(tw)
            P, PN = pose(**kw)
            if kw.get('leg_ext', 0) < 0.5: off = off + np.array((0, 0.10 if lift is None else lift, 0))          # flying birds hang in the air
            ob = make_object('p%d' % i, P + off, {'_COLA': ATT['cola'], '_COLB': ATT['colb']}, normals=PN); ob.data.materials.append(pm[kw.get('species', 0)]); made.append(ob)
        ground.hide_render = not ground_on
        cd.ortho_scale = (n * spacing + 0.04) / zoom; scene.render.resolution_x, scene.render.resolution_y = width, height
        tgt = Vector((0, target_y, 0)); cam.matrix_world = Matrix.Translation(bl(tgt + c * 3)) @ Matrix((bl(right), bl(upc), bl(c))).transposed().to_4x4()
        sun.rotation_euler = bl(Vector((0.35, 0.8, 0.25)) + c * 0.6).normalized().to_track_quat('Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(pdir, name + '.png'); bpy.ops.render.render(write_still=True)
        for ob in made: me = ob.data; bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
        print('rendered', scene.render.filepath, [p[0] for p in poses])
    perched, flying = POSES[:4], POSES[4:]
    only = ARGS.get('only', '').split(',') if ARGS.get('only') else None
    jobs = [
        ('perched_side', perched, (1, 0.12, 0), {}), ('perched_front', perched, (0, 0.12, 1), {}), ('perched_threequarter', perched, (0.75, 0.35, 0.65), {}),
        ('perched_top', perched, (0, 1, 0), dict(up=(0, 0, 1), height=440)), ('perched_back', perched, (-0.6, 0.3, -0.75), {}),
        ('flying_side', flying, (1, 0.12, 0), dict(target_y=0.12)), ('flying_front', flying, (0, 0.12, 1), dict(target_y=0.12)),
        ('flying_top', flying, (0, 1, 0), dict(up=(0, 0, 1), height=440)), ('flying_threequarter', flying, (0.75, 0.45, 0.65), dict(target_y=0.12)),
        ('flying_below', flying, (0.2, -1, 0.3), dict(up=(0, 0, 1), height=440, ground_on=False)),
        ('heads', POSES[:2], (0.9, 0.15, 0.45), dict(spacing=0.085, zoom=1.0, height=760, target_y=0.062)),
        ('reference', [('reference pose (as exported)', dict(species=0)), ('reference pose, sparrow colours', dict(species=1))], (0.75, 0.45, 0.65), dict(target_y=0.11)),
        ('legs_side', [('sparrow standing', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.42, unpitch=-0.36, crouch=0.009, scale=1.12)),
                       ('sparrow standing tall', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.36, unpitch=-0.3, crouch=0.003, scale=1.12)),
                       ('sparrow crouched to spring', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.3, unpitch=-0.25, crouch=0.016, scale=1.12)),
                       ('white-eye on a 5 mm twig', dict(species=0, wing_fold=1, leg_ext=1, pitch=0.5, unpitch=-0.41, crouch=0.007, scale=0.94, twig=0.005)),
                       ('white-eye, legs half drawn up', dict(species=0, flap_a=0.5, flap_b=0.2, leg_ext=0.5, pitch=0.3, scale=0.94)),
                       ('sparrow, legs drawn up', dict(species=1, flap_a=-0.3, flap_b=-0.2, leg_ext=0, pitch=0.1, scale=1.12))], (1, 0.06, 0.12), dict(spacing=0.15, height=620, target_y=0.045)),
        ('legs_front', [('sparrow standing', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.42, unpitch=-0.36, crouch=0.009, scale=1.12)),
                        ('white-eye on a 5 mm twig', dict(species=0, wing_fold=1, leg_ext=1, pitch=0.5, unpitch=-0.41, crouch=0.007, scale=0.94, twig=0.005)),
                        ('white-eye on a 12 mm limb', dict(species=0, wing_fold=1, leg_ext=1, pitch=0.5, unpitch=-0.41, crouch=0.007, scale=0.94, twig=0.012))], (0.25, 0.1, 1), dict(spacing=0.12, height=760, target_y=0.045)),
        ('legs_below', [('sparrow standing', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.42, unpitch=-0.36, crouch=0.009, scale=1.12)),
                        ('sparrow, legs drawn up', dict(species=1, flap_a=0.3, leg_ext=0, pitch=0.1, scale=1.12))], (0.5, -1, 0.3), dict(up=(0, 0, 1), spacing=0.2, height=620, ground_on=False)),
        ('extremes', [('white-eye preening over its shoulder', dict(species=0, wing_fold=0.93, leg_ext=1, pitch=0.5, unpitch=-0.41, yaw=2.15, nod=-0.35, tilt=0.25, crouch=0.004, fluff=0.0015, scale=0.94)),
                      ('sparrow bowing to drink', dict(species=1, wing_fold=1, leg_ext=1, pitch=-0.42, unpitch=0.1, nod=-0.5, tail_pitch=0.45, crouch=0.008, fluff=0.0012, scale=1.12)),
                      ('sparrow swallowing, bill up', dict(species=1, wing_fold=1, leg_ext=1, pitch=0.62, unpitch=-0.5, nod=0.4, crouch=0.004, fluff=0.0012, scale=1.12)),
                      ('white-eye crouched to spring', dict(species=0, wing_fold=0.8, leg_ext=1, pitch=0.36, unpitch=-0.3, tail_pitch=0.3, crouch=0.013, scale=0.94))], (0.8, 0.3, 0.6), {}),
    ]
    for name, poses, view, kw in jobs:
        if only and name not in only: continue
        sheet(name, poses, view, **kw)
