# Japanese garden — the grey heron (aosagi, Ardea cinerea), modelled and rigged in Blender by script.
#   Run:  tools/bl pipeline/blender/garden_heron.py [-- preview=<folder>]
#
# One skinned mesh, `heron`, on an armature of 31 bones. It stands 0.95 m with the neck up, about a metre from bill to tail, 1.8 m
# across the spread wings; about 3,500 triangles. The page (web/src/garden/heron.js) drives every bone itself, every frame: the legs by
# inverse kinematics onto footholds on the pond's bed, the neck by a chain solver, the wings by the stroke of the beat.
#
# Axes: Blender is z-up; the page is y-up with the bill toward +z. Everything below is written in the PAGE's axes (x across,
# y up, z forward; +x is the bird's left) and turned to Blender's only when the mesh and the bones are made. The origin is the
# point on the ground between the feet of the standing bird.
#
# The mesh is in its STANDING pose with the wings SPREAD: body tipped up 38 degrees, neck straight up, legs a little bent.
#   shape key `fold`     every wing vertex moved to where it lies when the wing is folded against the flank (weight 1 = folded;
#                        the wing bones must then be at rest on the body). glTF morph target 0.
#   _COL    vec3         colour (linear RGB)
#   _GLOSS  float        0 feathers, 1 horn (bill, legs, toes), 2 the eye
# Bones (their rest heads are the joints; the page reads them from the skin's inverse bind matrices):
#   body (at the hips) · neck1..neck6, head · tail · wingA/B/C_L|R (upper arm, forearm, hand)
#   thigh/shank/tarsus/foot_L|R and four toes each: toeI (inner), toeM (middle), toeO (outer), toeH (hind), all hinged at the foot joint
# Measurements the page needs that are not joints travel as a JSON string in the object's custom property `rig`
# (glTF extras -> userData.rig): bill tip, eye, sole height, the toes' lengths and bearings, wing span.
#
# Writes web/public/data/garden/heron.glb and blend/garden_heron.blend. With preview=<folder> it also renders the model
# (wings spread and folded) from a few sides.
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector, Matrix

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
def V3(*a): return np.array(a, dtype=float)
def unit(v): return v / max(np.linalg.norm(v), 1e-12)

# ---------------------------------------------------------------- colours (sRGB 0..255 -> linear)
C = dict(
    grey=srgb(112, 122, 138), grey_light=srgb(140, 149, 163), grey_dark=srgb(86, 94, 108), plume=srgb(142, 151, 165), plume_tip=srgb(174, 181, 192),
    slate=srgb(56, 60, 72), slate_tip=srgb(40, 42, 52), quill_base=srgb(98, 106, 120), black=srgb(24, 24, 28), white=srgb(238, 238, 233),
    neck=srgb(226, 226, 222), hindneck=srgb(196, 200, 206), belly=srgb(222, 222, 218), vent=srgb(190, 194, 200), trouser=srgb(206, 208, 208),
    bill=srgb(226, 178, 58), bill_ridge=srgb(150, 118, 60), bill_tip=srgb(196, 150, 60), lore=srgb(176, 172, 84),
    iris=srgb(244, 206, 48), pupil=srgb(6, 6, 6), leg=srgb(156, 138, 84), leg_hi=srgb(178, 156, 88), toe=srgb(120, 104, 68), claw=srgb(34, 30, 26),
    tail=srgb(112, 122, 136), tail_tip=srgb(82, 88, 102))

# ---------------------------------------------------------------- the plan of the bird (page axes, metres)
PITCH0 = math.radians(38.0)                                   # how far the standing body is tipped up
U = V3(0.0, math.sin(PITCH0), math.cos(PITCH0))               # along the body, toward the breast
WD = V3(0.0, math.cos(PITCH0), -math.sin(PITCH0))             # the body's dorsal side
HIP_C = V3(0.0, 0.450, -0.020)                                # midway between the hip joints: the body turns about it
def T(x, u, w): return HIP_C + V3(x, 0, 0) + U * u + WD * w   # body-local (across, along, dorsal) -> page

#   u        wc      rx      r up    r down       (rings across the body's axis, rump first)
TORSO = np.array([
    (-0.150, 0.004, 0.012, 0.012, 0.012),
    (-0.132, 0.004, 0.032, 0.030, 0.030),
    (-0.100, 0.004, 0.048, 0.044, 0.046),
    (-0.055, 0.004, 0.061, 0.055, 0.061),
    (-0.005, 0.004, 0.070, 0.063, 0.073),
    ( 0.050, 0.004, 0.075, 0.067, 0.081),
    ( 0.105, 0.005, 0.075, 0.067, 0.083),      # the breast is deepest here
    ( 0.165, 0.007, 0.068, 0.062, 0.078),
])
def torso_at(u): return [float(np.interp(u, TORSO[:, 0], TORSO[:, k])) for k in (1, 2, 3, 4)]
def body_halfwidth(u, w):
    """How far the body reaches sideways at (u along, w dorsal)."""
    wc, rx, ru, rd = torso_at(min(max(u, TORSO[0, 0]), TORSO[-1, 0])); t = (w - wc) / (ru if w >= wc else rd)
    return rx * math.sqrt(max(0.0, 1 - t * t))
def back_height(u, x):
    """The body's upper surface (w) at (u along, x across)."""
    wc, rx, ru, rd = torso_at(min(max(u, TORSO[0, 0]), TORSO[-1, 0])); t = min(abs(x) / rx, 0.98)
    return wc + ru * math.sqrt(1 - t * t)

NECK_UP = math.radians(80.0)
ND = V3(0.0, math.sin(NECK_UP), math.cos(NECK_UP))            # the neck's rest direction
NSEG, NNECK = 0.055, 6                                        # six neck bones of 5.5 cm
J = [T(0, 0.200, 0.012) + ND * (NSEG * k) for k in range(NNECK + 1)]      # neck joints; J[6] is where the skull sits
HF = V3(0.0, -math.sin(math.radians(4.0)), math.cos(math.radians(4.0)))   # along the bill
HV = V3(0.0, HF[2], -HF[1])                                   # the head's up
HC = J[NNECK] + HV * 0.016 + HF * 0.020                       # centre of the skull
def Hd(x, h, v): return HC + V3(x, 0, 0) + HF * h + HV * v    # head-local (across, along the bill, up) -> page
BILL_TIP = Hd(0, 0.178, -0.0062)
EYE = (0.0178, 0.0245, 0.0050)                                # head-local, +x side

LEG_X = 0.046
def leg_joints(side):
    return dict(hip=V3(side * 0.042, 0.450, -0.020), knee=V3(side * LEG_X, 0.405, 0.052), ankle=V3(side * LEG_X, 0.195, -0.012), foot=V3(side * LEG_X, 0.020, 0.010))
SOLE = 0.020                                                  # the foot joint stands this far above the sole
#        name     bearing from straight ahead (degrees, + = away from the other foot), length
TOES = (('toeI', -31.0, 0.072), ('toeM', 4.0, 0.094), ('toeO', 37.0, 0.080), ('toeH', 172.0, 0.046))

SH = V3(0.058, 0.165, 0.048)                                  # shoulder joint, body-local, +x side
SPAN = 0.84                                                   # shoulder to wing tip
def le(s): return SH[1] + 0.020 + 0.065 * math.sin(1.2 * pi * s) * (1 - s) ** 0.3 - 0.12 * s ** 3      # leading edge: the wrist leads, the hand sweeps back
def chord(s): return 0.245 + (0.035 * math.sin(pi * s / 0.85) if s < 0.85 else 0.0)
def camber(s, c): return 0.024 * math.sin(pi * min(max(c, 0.0), 1.0) ** 0.8) * (1 - 0.5 * s)
def dihedral(s): return 0.020 * s - 0.05 * s * s
def wing_pt(s, c, lift=0.0):
    """A point of the spread wing (+x side, body-local): s 0..1 along the span, c 0..1 from the leading to the trailing edge."""
    return V3(SH[0] + SPAN * s, le(s) - chord(s) * c, SH[2] + dihedral(s) + camber(s, c) + lift)
ELBOW = wing_pt(0.19, 0.30); WRIST = wing_pt(0.44, 0.10); HAND_END = wing_pt(0.64, 0.16)
def wing_folded(s, c, lift=0.0):
    """Where the same point lies with the wing folded (+x side, body-local): every feather points back along the flank; the inner
    wing lies along the top of it, the wrist makes the bulge at the front, the long outer feathers run along the lower edge to
    cross over the tail."""
    s = min(max(s, 0.0), 1.0); c = min(max(c, 0.0), 1.0)
    fu = 0.128 + 0.060 * (1 - (2 * s - 1) ** 2) ** 0.8; fw = lerp(0.060, -0.052, s ** 0.9)
    ru = lerp(-0.095, -0.275, s ** 1.1); rw = lerp(0.046, -0.030, s ** 1.3)
    k = c ** 0.9; u = lerp(fu, ru, k); w = lerp(fw, rw, k)
    floor = lerp(0.034, 0.011, sstep(-0.08, -0.27, u))                                    # behind the body the two wings close over the tail
    return V3(max(body_halfwidth(u, w), floor) + lift, u, w)
def wing_w(s):
    """Skin weights along the span."""
    a = sstep(0.14, 0.24, s); b = sstep(0.39, 0.49, s)
    return {'wingA': (1 - a), 'wingB': a * (1 - b), 'wingC': b}

# ---------------------------------------------------------------- a small mesh builder (page axes)
class Build:
    def __init__(self): self.V = []; self.F = []; self.col = []; self.gloss = []; self.w = []; self.fold = []
    def add(self, verts, faces, col, wts, gloss=0.0, fold=None, hint='closed'):
        """hint: 'closed' (a closed shell, turned outward as a whole), f(centre) -> the way that face should look, or None (as given)."""
        base = len(self.V); n = len(verts); verts = [np.asarray(v, dtype=float) for v in verts]; faces = [tuple(f) for f in faces]
        def facing(f):
            out = np.zeros(3)
            for i in range(len(f)): out += np.cross(verts[f[i]], verts[f[(i + 1) % len(f)]])
            return out
        if hint == 'closed':
            vol = sum(np.dot(verts[f[0]], np.cross(verts[f[i]], verts[f[i + 1]])) for f in faces for i in range(1, len(f) - 1))
            if vol < 0: faces = [f[::-1] for f in faces]
        elif callable(hint):
            faces = [f if np.dot(facing(f), np.asarray(hint(np.mean([verts[i] for i in f], axis=0)))) >= 0 else f[::-1] for f in faces]
        per = lambda v: list(v) if isinstance(v, list) else [v] * n
        self.V += verts; self.F += [tuple(base + i for i in f) for f in faces]
        self.col += per(col); self.gloss += per(gloss); self.w += per(wts); self.fold += (list(fold) if fold is not None else [None] * n)
        return base
M = Build()

def egg_ring(c, t, rx, ru, rd, sides):
    """A ring round c across the tangent t (which lies in the y-z plane): rx to the sides, ru on the dorsal side, rd on the ventral."""
    d = V3(0.0, t[2], -t[1]); out = []
    for j in range(sides):
        a = 2 * pi * j / sides; cs = math.cos(a)
        out.append(c + V3(rx * math.sin(a), 0, 0) + d * ((ru if cs >= 0 else rd) * cs))
    return out
def loft_faces(nr, sides, cap0=None, cap1=None):
    f = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(nr - 1) for j in range(sides)]
    if cap0 is not None: f += [(cap0, (j + 1) % sides, j) for j in range(sides)]
    if cap1 is not None: f += [(cap1, (nr - 1) * sides + j, (nr - 1) * sides + (j + 1) % sides) for j in range(sides)]
    return f
def tangents(cs):
    return [unit(cs[min(i + 1, len(cs) - 1)] - cs[max(i - 1, 0)]) for i in range(len(cs))]

# ---------------------------------------------------------------- body and neck: one skin from the rump to the nape
SIDES = 16
def neck_radii(s):
    S = (0.050, 0.100, 0.150, 0.200, 0.260, 0.310, 0.350)
    return [float(np.interp(s, S, k)) for k in ((0.034, 0.027, 0.0225, 0.0205, 0.0195, 0.0190, 0.0180), (0.032, 0.026, 0.0220, 0.0200, 0.0190, 0.0190, 0.0180), (0.040, 0.031, 0.0250, 0.0220, 0.0205, 0.0200, 0.0190))]
def neck_w(s):
    """Skin weights at s metres up the neck: half and half at a joint, all one bone at the middle of it."""
    if s <= 0: return {'body': 1.0}
    f = s / NSEG; i = min(int(f), NNECK - 1); fr = f - i; names = ['body'] + ['neck%d' % k for k in range(1, NNECK + 1)] + ['head']
    own = names[i + 1]
    if fr < 0.5: a = 0.5 + 0.5 * sstep(0.0, 0.5, fr); return {own: a, names[i]: 1 - a}
    a = 0.5 + 0.5 * sstep(1.0, 0.5, fr); return {own: a, names[i + 2]: 1 - a}
tube = []                                                     # centre, radii, and where on the bird: u along the body or s up the neck
for (u, wc, rx, ru, rd) in TORSO: tube.append(dict(c=T(0, u, wc), r=(rx, ru, rd), u=u, s=-1.0))
A0 = T(0, TORSO[-1, 0], TORSO[-1, 1]); B0 = J[0] + ND * 0.050
_den = U[1] * ND[2] - U[2] * ND[1]; _a = ((B0 - A0)[1] * ND[2] - (B0 - A0)[2] * ND[1]) / _den; X0 = A0 + U * _a      # where the body's axis meets the neck's line
r0 = TORSO[-1, 2:5]; r1 = np.array(neck_radii(0.050))
for t, kb in ((0.25, (0.90, 0.88, 0.97)), (0.5, (0.74, 0.72, 0.84)), (0.75, (0.60, 0.59, 0.66))):
    c = A0 * (1 - t) ** 2 + X0 * 2 * t * (1 - t) + B0 * t * t                              # the bend from back to neck: the breast stays full under it
    tube.append(dict(c=c, r=tuple(max(r0[k] * kb[k], r1[k]) for k in range(3)), u=TORSO[-1, 0] + 0.03 * t, s=0.050 * t * t))
s = 0.050
while s < NSEG * NNECK + 0.021: tube.append(dict(c=J[0] + ND * s, r=tuple(neck_radii(s)), u=9.0, s=s)); s += NSEG / 4
tans = tangents([st['c'] for st in tube])
for st, tn in zip(tube[:len(TORSO)], tans): st['t'] = U
for st, tn in zip(tube[len(TORSO):], tans[len(TORSO):]): st['t'] = tn

def col_tube(st, phi, j, i):
    u, s = st['u'], st['s']
    if s < 0.012:                                                      # the body
        if phi < 1.32: return C['grey']
        if phi < 2.02: return C['black'] if -0.01 < u else C['vent']   # the black flank, mostly under the folded wing
        if u < -0.09: return C['vent']
        return C['belly']
    streak = phi > 2.55 and 0.06 < s < 0.30 and ((j == SIDES // 2) == (i % 2 == 0))      # broken black lines down the front of the neck
    if streak: return C['black']
    if phi < 1.0: return mix3(C['grey'], C['hindneck'], sstep(0.02, 0.09, s)) if s < 0.12 else mix3(C['hindneck'], C['neck'], sstep(0.12, 0.26, s))
    return mix3(C['belly'], C['neck'], sstep(0.0, 0.08, s))
verts, cols, wts = [], [], []
for i, st in enumerate(tube):
    ring = egg_ring(st['c'], st['t'], *st['r'], SIDES)
    for j, p in enumerate(ring):
        a = 2 * pi * j / SIDES; verts.append(p); cols.append(col_tube(st, min(a, 2 * pi - a), j, i)); wts.append(neck_w(st['s']))
n_rings = len(tube); cap0, cap1 = len(verts), len(verts) + 1
verts += [tube[0]['c'] - U * 0.006, tube[-1]['c'] + ND * 0.004]; cols += [C['vent'], C['neck']]; wts += [{'body': 1.0}, {'head': 1.0}]
M.add(verts, loft_faces(n_rings, SIDES, cap0, cap1), cols, wts)
tube_verts = verts

# ---------------------------------------------------------------- head and bill
HS = 18
#   h (along the bill)  vc      rx      r up    r down
HEAD = [(-0.0400, 0.0040, 0.0050, 0.0050, 0.0050), (-0.0345, 0.0034, 0.0130, 0.0138, 0.0128), (-0.0230, 0.0022, 0.0182, 0.0198, 0.0184),
        (-0.0090, 0.0010, 0.0208, 0.0224, 0.0208), (0.0050, 0.0000, 0.0214, 0.0226, 0.0210), (0.0190, -0.0010, 0.0200, 0.0206, 0.0196),
        (0.0330, -0.0020, 0.0170, 0.0172, 0.0172), (0.0450, -0.0030, 0.0136, 0.0138, 0.0142), (0.0560, -0.0038, 0.0108, 0.0116, 0.0122),
        (0.0850, -0.0046, 0.0086, 0.0096, 0.0098), (0.1200, -0.0054, 0.0060, 0.0068, 0.0066), (0.1520, -0.0060, 0.0034, 0.0040, 0.0037)]
BILL_FROM = 8                                                 # index of the first station that is bill
def col_head(h, phi):
    if h >= 0.056:                                                     # bill: yellow, a darker ridge, a duller tip
        c = C['bill_ridge'] if phi < 0.45 else C['bill']
        return mix3(c, C['bill_tip'], sstep(0.11, 0.17, h))
    if h > 0.034: return C['lore'] if 0.7 < phi < 2.2 else C['white']  # bare skin between eye and bill
    if h < -0.030: return C['black'] if phi < 1.35 else C['white']    # the two stripes meet on the nape
    lo = lerp(0.38, 0.62, sstep(-0.02, 0.03, h)); hi = lerp(1.30, 0.98, sstep(-0.02, 0.03, h))
    return C['black'] if lo < phi < hi and h < 0.030 else C['white']  # black from above the eye to the nape; white crown, face and throat
verts, cols, gl = [], [], []
for i, (h, vc, rx, ru, rd) in enumerate(HEAD):
    for j, p in enumerate(egg_ring(Hd(0, h, vc), HF, rx, ru, rd, HS)):
        a = 2 * pi * j / HS; verts.append(p); cols.append(col_head(h, min(a, 2 * pi - a))); gl.append(1.0 if i >= BILL_FROM else 0.0)
cap0, cap1 = len(verts), len(verts) + 1
verts += [Hd(0, -0.0425, 0.0042), BILL_TIP]; cols += [C['black'], C['bill_tip']]; gl += [0.0, 1.0]
M.add(verts, loft_faces(len(HEAD), HS, cap0, cap1), cols, {'head': 1.0}, gloss=gl)
for side in (1, -1):                                                   # eyes: a yellow bead with a black pupil
    ex, eh, ev = EYE; R = 0.0060; ES = 10; c0 = Hd(side * (ex - 0.0030), eh, ev)
    ev_, ec = [c0 + V3(side * R, 0, 0)], [C['pupil']]
    for la, col in ((0.42, C['pupil']), (0.62, C['iris']), (1.05, C['iris']), (1.45, C['iris'])):
        for j in range(ES): a = 2 * pi * j / ES; ev_.append(c0 + V3(side * R * math.cos(la), 0, 0) + HV * (R * math.sin(la) * math.cos(a)) + HF * (R * math.sin(la) * math.sin(a))); ec.append(col)
    ef = [(0, 1 + j, 1 + (j + 1) % ES) for j in range(ES)] + [(1 + r * ES + j, 1 + (r + 1) * ES + j, 1 + (r + 1) * ES + (j + 1) % ES, 1 + r * ES + (j + 1) % ES) for r in range(3) for j in range(ES)]
    M.add(ev_, ef, ec, {'head': 1.0}, gloss=2.0, hint=lambda c, k=side, o=c0: c - o + V3(k * 0.002, 0, 0))
def ribbon(points, widths, across, col, wts, tip=True, gloss=0.0, fold=None, hint=None, tilt=0.0, up=None):
    """A flat feather along `points`: two edges half `widths` apart along `across` (a direction, or one per point), ending in a point.
    tilt lifts one edge and drops the other (along `up`) so neighbours overlap like slats."""
    vs = []; n = len(points); last = n - 1 if tip else n
    for i in range(last):
        a = unit(np.asarray(across[i] if isinstance(across, list) else across, dtype=float)); lift = (np.asarray(up, dtype=float) * (tilt * widths[i]) if up is not None else 0.0)
        vs += [points[i] - a * widths[i] - lift, points[i] + a * widths[i] + lift]
    fs = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(last - 1)]
    if tip: vs.append(points[-1]); fs.append((2 * (last - 1), 2 * (last - 1) + 1, 2 * last))
    cs = col if isinstance(col, list) else [col] * len(vs); ws = wts if isinstance(wts, list) else [wts] * len(vs)
    return M.add(vs, fs, cs, ws, gloss=gloss, fold=fold, hint=hint), len(vs)
for side in (1, -1):                                                   # the two long black plumes from the nape
    pts = [Hd(side * 0.004, -0.036, 0.008), Hd(side * 0.006, -0.066, 0.004), Hd(side * 0.008, -0.100, -0.008), Hd(side * 0.009, -0.134, -0.026)]
    ribbon(pts, [0.0034, 0.0030, 0.0022], V3(1, 0, 0), C['black'], {'head': 1.0}, hint=lambda c: HV)

# ---------------------------------------------------------------- plumes on the body
for side in (1, -1):                                                   # long pale plumes from the shoulders, lying over the back and the top of the folded wing
    for i in range(5):
        x0, x1 = 0.010 + 0.012 * i, 0.016 + 0.016 * i; u0, u1 = 0.150 - 0.012 * i, -0.040 - 0.020 * i - 0.012 * (i % 2)
        pts, acr = [], []
        for k, t in enumerate((0.0, 0.3, 0.62, 0.86, 1.0)):
            x = lerp(x0, x1, t); u = lerp(u0, u1, t)
            pts.append(T(side * x, u, back_height(u, x * 0.8) + 0.004 + 0.012 * math.sin(pi * t) ** 0.7 - 0.012 * t * t)); acr.append(V3(1, 0, 0))
        ribbon(pts, [0.0042, 0.0054, 0.0050, 0.0032], acr, [mix3(C['plume'], C['plume_tip'], t) for t in (0, 0, 0.3, 0.3, 0.62, 0.62, 0.86, 0.86, 1.0)], {'body': 1.0}, hint=lambda c: WD)
ring_of = lambda i: tube_verts[i * SIDES:(i + 1) * SIDES]
r_top = len(TORSO) + 4                                                 # long white plumes hanging from the base of the neck over the breast
for n, j in enumerate((5, 6, 7, 8, 9, 10, 11)):
    rows = [r_top + (n % 2), r_top - 1, r_top - 3, r_top - 4 - (n % 2)]; pts, acr, ws = [], [], []
    for k, i in enumerate(rows):
        st = tube[i]; p = ring_of(i)[j]; out = unit(p - st['c']); pts.append(p + out * (0.003 + 0.006 * math.sin(pi * k / 3.4)))
        acr.append(unit(ring_of(i)[(j + 1) % SIDES] - ring_of(i)[j - 1])); ws.append(neck_w(st['s'] * 0.5))
    end = pts[-1] + unit(pts[-1] - pts[-2]) * 0.022 - unit(pts[-1] - tube[rows[-1]]['c']) * 0.002; pts.append(end)
    wl = [w for w in ws[:4] for _ in (0, 1)] + [{'body': 1.0}]
    ribbon(pts, [0.0050, 0.0064, 0.0058, 0.0036], acr + [acr[-1]], [mix3(C['neck'], C['white'], k / 8) for k in range(9)], wl, hint=lambda c, o=tube[rows[1]]['c']: c - o)

# ---------------------------------------------------------------- tail
tv, tc, tw = [], [], []
for t in (0.0, 0.35, 0.7, 1.0):
    for xj in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tv.append(T(xj * (0.026 + 0.020 * t), -0.112 - 0.140 * t * (1 - 0.05 * abs(xj)), 0.016 - 0.022 * t + 0.004 * (1 - xj * xj)))
        tc.append(mix3(C['tail'], C['tail_tip'], t)); tw.append({'tail': 1.0} if t > 0 else {'tail': 0.5, 'body': 0.5})
M.add(tv, [(i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j) for i in range(3) for j in range(4)], tc, tw, hint=lambda c: WD)

# ---------------------------------------------------------------- wings: a sheet of coverts over a fan of flight feathers
S_COV = (-0.03, 0.03, 0.09, 0.15, 0.21, 0.27, 0.33, 0.39, 0.45, 0.50, 0.55, 0.60, 0.66)
C_COV = (0.0, 0.035, 0.10, 0.19, 0.29, 0.40, 0.50)
N_SEC, N_PRI = 13, 10
def sf_of(s): return s if s <= 0.45 else 0.45 + (s - 0.45) * (0.55 / 0.21)       # the hand's coverts lie over all ten primaries
def col_covert(s, c):
    base = mix3(C['grey_dark'], C['grey'], sstep(0.0, 0.12, c)); base = mix3(base, C['grey_light'], sstep(0.30, 0.50, c))
    if 0.385 < s < 0.53 and c < 0.14: return C['white'] if c < 0.02 and 0.40 < s < 0.52 else C['black']      # the black bend of the wing, white on its edge
    return base
for side in (1, -1):
    mir = lambda p: T(side * p[0], p[1], p[2])
    names = lambda w: {k + ('_L' if side > 0 else '_R'): v for k, v in w.items() if v > 1e-4}
    # coverts
    wv, wf, wc_, ww, wfold = [], [], [], [], []
    for i, s in enumerate(S_COV):
        cmax = lerp(1.0, 0.55, sstep(0.45, 0.66, s))
        for k, c in enumerate(C_COV):
            edge = min(1.0, k / 1.5, (i + 0.4) / 1.4)                    # the front and inner edges tuck down onto the body and the feathers
            wv.append(mir(wing_pt(s, c * cmax, 0.0045 * edge))); wfold.append(mir(wing_folded(sf_of(s), c, lerp(-0.002, 0.0075, edge))))
            wc_.append(col_covert(s, c)); ww.append(names(wing_w(s)))
    nc = len(C_COV)
    wf = [(i * nc + k, i * nc + k + 1, (i + 1) * nc + k + 1, (i + 1) * nc + k) for i in range(len(S_COV) - 1) for k in range(nc - 1)]
    M.add(wv, wf, wc_, ww, fold=wfold, hint=lambda c: WD)
    # flight feathers: secondaries along the forearm and upper arm, primaries fanned from the hand
    feathers = []
    for k in range(N_SEC):
        sb = 0.012 + 0.0345 * k; feathers.append(dict(base=wing_pt(sb, 0.36), tip=wing_pt(sb + 0.012, 1.0), hw=0.0345 * SPAN * 0.62, sf=0.02 + 0.41 * k / (N_SEC - 1), ds=0.41 / (N_SEC - 1) * 0.62,
                                                      sw=sb, tertial=k < 3, slot=0.0))
    for j in range(N_PRI):
        f = j / (N_PRI - 1); ang = math.radians(lerp(10.0, 82.0, f ** 0.9)); R = lerp(0.275, 0.470, f ** 0.75)
        sb = 0.455 + 0.019 * j; base = wing_pt(sb, lerp(0.30, 0.14, f)); tip = V3(WRIST[0] + R * math.sin(ang), WRIST[1] - R * math.cos(ang), 0.0)
        s_t = (tip[0] - SH[0]) / SPAN; tip[2] = SH[2] + dihedral(s_t) - 0.006
        feathers.append(dict(base=base, tip=tip, hw=lerp(0.030, 0.019, sstep(0.45, 0.8, f)), sf=0.47 + 0.53 * f, ds=0.53 / (N_PRI - 1) * 0.62, sw=0.6, tertial=False, slot=sstep(0.45, 0.8, f)))
    for ft in feathers:
        b, tp = ft['base'], ft['tip']; axis = unit(V3(tp[0] - b[0], tp[1] - b[1], 0)); acr = V3(axis[1], -axis[0], 0.0); L = np.linalg.norm(tp - b)
        pts, wd, cs, fold = [], [], [], []
        rows = ((0.0, 0.34, 0.75), (0.30, 0.56, 1.0), (0.62, 0.78, 1.0 - 0.25 * ft['slot']), (0.88, 0.94, 0.62 - 0.2 * ft['slot']), (1.0, 1.0, 0.0))
        for t, cf, wk in rows:
            p = b + (tp - b) * t; sp = (p[0] - SH[0]) / SPAN
            p[2] = lerp(b[2] - 0.0035, tp[2], t) + 0.012 * math.sin(pi * t) * (1 - sp)                  # a little arched along its length
            pts.append(p); wd.append(ft['hw'] * wk)
            q = mix3(C['quill_base'], C['slate'], sstep(0.0, 0.5, t)); q = mix3(q, C['slate_tip'], sstep(0.6, 1.0, t))
            if ft['tertial']: q = mix3(C['grey'], C['grey_dark'], t)
            cs.append(q)
        vs, fl = [], []
        for i, (t, cf, wk) in enumerate(rows[:-1]):
            for sg in (-1, 1):
                vs.append(mir(pts[i] + acr * (sg * wd[i]) + V3(0, 0, -sg * 0.10 * wd[i])))               # slats: each feather's outer edge dips under its neighbour
                fl.append(mir(wing_folded(ft['sf'] + sg * ft['ds'] * wk, cf, 0.0035 - sg * 0.0012)))
        vs.append(mir(pts[-1])); fl.append(mir(wing_folded(ft['sf'], 1.0, 0.0035)))
        fs = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(rows) - 2)] + [(2 * (len(rows) - 2), 2 * (len(rows) - 2) + 1, 2 * (len(rows) - 1))]
        cl = [c for c in cs[:-1] for _ in (0, 1)] + [cs[-1]]
        M.add(vs, fs, cl, names(wing_w(ft['sw'])), fold=fl, hint=lambda c: WD)

# ---------------------------------------------------------------- legs: feathered shank, the knob of the ankle, the long bare tarsus, four toes
def tube_seg(points, radii, sides, cols, wts, gloss=1.0, squash=1.0, up=None):
    pts = [np.asarray(p, dtype=float) for p in points]; tn = tangents(pts); vs, cl, wl = [], [], []
    for i, (p, r) in enumerate(zip(pts, radii)):
        a0 = unit(np.cross(tn[i], up if up is not None else (V3(1, 0, 0) if abs(tn[i][0]) < 0.9 else V3(0, 0, 1)))); b0 = np.cross(tn[i], a0)
        for j in range(sides):
            a = 2 * pi * j / sides; vs.append(p + (a0 * math.cos(a) + b0 * math.sin(a) * squash) * r)
            cl.append(cols[i] if isinstance(cols, list) else cols); wl.append(wts[i] if isinstance(wts, list) else wts)
    c0, c1 = len(vs), len(vs) + 1; vs += [pts[0] - tn[0] * radii[0] * 0.5, pts[-1] + tn[-1] * radii[-1] * 0.8]
    cl += [cl[0], cl[-1]]; wl += [wl[0], wl[-1]]
    M.add(vs, loft_faces(len(pts), sides, c0, c1), cl, wl, gloss=gloss)
LS = 8
for side in (1, -1):
    sx = '_L' if side > 0 else '_R'; jt = leg_joints(side); K, A, F = jt['knee'], jt['ankle'], jt['foot']
    d1 = unit(A - K); d2 = unit(F - A); L1 = np.linalg.norm(A - K)
    pts = [K - d1 * 0.02, K + d1 * 0.03, K + d1 * 0.075, K + d1 * 0.105, K + d1 * 0.125, A - d1 * 0.022, A - d1 * 0.010, A - d1 * 0.002, A + d2 * 0.008]
    rad = [0.0255, 0.0235, 0.0185, 0.0120, 0.0082, 0.0068, 0.0086, 0.0102, 0.0090]
    cl = [C['trouser'], C['trouser'], C['trouser'], C['trouser'], C['leg_hi'], C['leg_hi'], C['leg'], C['leg'], C['leg']]
    gl = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    for g0, g1 in ((0, 4), (3, 9)):                                    # (feathers, then bare leg: two pieces so the feathers end in a clean edge)
        tube_seg(pts[g0:g1], rad[g0:g1], LS, cl[g0:g1], {'shank' + sx: 1.0}, gloss=gl[g0 + 1])
    tube_seg([A + d2 * 0.002, A + d2 * 0.020, A + d2 * 0.06, F - d2 * 0.05, F - d2 * 0.012, F + d2 * 0.002], [0.0086, 0.0064, 0.0058, 0.0056, 0.0062, 0.0082], LS,
             [C['leg'], C['leg'], C['leg'], C['leg'], C['leg'], C['toe']], {'tarsus' + sx: 1.0})
    tube_seg([F + V3(0, 0.006, 0), F - V3(0, 0.004, 0), F - V3(0, 0.012, 0)], [0.0072, 0.0086, 0.0060], LS, C['toe'], {'foot' + sx: 1.0})
    for name, bearing, length in TOES:
        a = math.radians(bearing) * side; d = V3(math.sin(a), 0, math.cos(a))
        tp = [F + d * 0.004 - V3(0, 0.010, 0), F + d * 0.26 * length - V3(0, SOLE - 0.0050, 0), F + d * 0.60 * length - V3(0, SOLE - 0.0042, 0), F + d * 0.90 * length - V3(0, SOLE - 0.0034, 0),
              F + d * length - V3(0, SOLE - 0.0016, 0)]
        tube_seg(tp, [0.0056, 0.0050, 0.0042, 0.0032, 0.0012], 6, [C['toe'], C['toe'], C['toe'], C['toe'], C['claw']], {name + sx: 1.0}, squash=0.82, up=V3(0, 1, 0))

# ---------------------------------------------------------------- the skeleton
BONES = [('body', None, HIP_C, HIP_C + U * 0.15)]
for k in range(NNECK): BONES.append(('neck%d' % (k + 1), 'body' if k == 0 else 'neck%d' % k, J[k], J[k + 1]))
BONES.append(('head', 'neck%d' % NNECK, J[NNECK], J[NNECK] + HF * 0.08))
BONES.append(('tail', 'body', T(0, -0.115, 0.010), T(0, -0.200, 0.0)))
for side in (1, -1):
    sx = '_L' if side > 0 else '_R'; jt = leg_joints(side)
    BONES += [('thigh' + sx, 'body', jt['hip'], jt['knee']), ('shank' + sx, 'thigh' + sx, jt['knee'], jt['ankle']), ('tarsus' + sx, 'shank' + sx, jt['ankle'], jt['foot']),
              ('foot' + sx, 'tarsus' + sx, jt['foot'], jt['foot'] + V3(0, 0, 0.03))]
    for name, bearing, length in TOES:
        a = math.radians(bearing) * side; BONES.append((name + sx, 'foot' + sx, jt['foot'], jt['foot'] + V3(math.sin(a), 0, math.cos(a)) * length))
    m = lambda p: T(side * p[0], p[1], p[2])
    BONES += [('wingA' + sx, 'body', m(SH), m(ELBOW)), ('wingB' + sx, 'wingA' + sx, m(ELBOW), m(WRIST)), ('wingC' + sx, 'wingB' + sx, m(WRIST), m(HAND_END))]

# ---------------------------------------------------------------- to Blender
to_bl = lambda p: (float(p[0]), float(-p[2]), float(p[1]))
V = np.array(M.V); tris = sum(len(f) - 2 for f in M.F)
me = bpy.data.meshes.new('heron'); me.from_pydata([to_bl(p) for p in V], [], M.F); me.update()
for p in me.polygons: p.use_smooth = True
a = me.attributes.new('_COL', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.array(M.col, dtype=np.float32).ravel())
a = me.attributes.new('_GLOSS', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.array(M.gloss, dtype=np.float32))
heron = bpy.data.objects.new('heron', me); scene.collection.objects.link(heron)
mat = bpy.data.materials.new('heron'); mat.use_nodes = True; mat.use_backface_culling = False
nt = mat.node_tree; bsdf = nt.nodes.get('Principled BSDF'); bsdf.inputs['Roughness'].default_value = 0.7
attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = '_COL'; nt.links.new(attr.outputs['Vector'], bsdf.inputs['Base Color'])
me.materials.append(mat)
heron.shape_key_add(name='Basis'); key = heron.shape_key_add(name='fold'); key.value = 0.0
for i, f in enumerate(M.fold):
    if f is not None: key.data[i].co = to_bl(f)
bone_names = [b[0] for b in BONES]
for name in bone_names: heron.vertex_groups.new(name=name)
for i, w in enumerate(M.w):
    tot = sum(w.values())
    for name, x in w.items():
        if x > 1e-4: heron.vertex_groups[name].add([i], x / tot, 'REPLACE')
arm = bpy.data.armatures.new('heron_rig'); rig = bpy.data.objects.new('heron_rig', arm); scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
for name, parent, head, tail in BONES:
    eb = arm.edit_bones.new(name); eb.head = to_bl(head); eb.tail = to_bl(tail); eb.use_connect = False
    if parent: eb.parent = arm.edit_bones[parent]
bpy.ops.object.mode_set(mode='OBJECT')
heron.parent = rig; mod = heron.modifiers.new('rig', 'ARMATURE'); mod.object = rig
heron['rig'] = json.dumps(dict(
    pitch0=PITCH0, sole=SOLE, neck_seg=NSEG, bill_tip=[float(x) for x in BILL_TIP], head_centre=[float(x) for x in HC], eye=[float(x) for x in Hd(*EYE)],
    toes={n: [b, l] for n, b, l in TOES}, span=SPAN + SH[0], shoulder=[float(x) for x in T(*SH)], wing_tip=[float(x) for x in T(SH[0] + SPAN, le(1.0) + 0.115, SH[2] - 0.03)],
    tail_tip=[float(x) for x in T(0, -0.252, -0.006)], height=float(max(V[:, 1]))))

for o in scene.objects: o.select_set(o in (heron, rig))
out = os.path.join(ROOT, 'web/public/data/garden/heron.glb')
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_materials='EXPORT',
                          export_image_format='NONE', export_attributes=True, export_extras=True, export_normals=True, export_texcoords=False, export_animations=False,
                          export_skins=True, export_morph=True, export_morph_normal=True, export_all_influences=False)
print('wrote', out, os.path.getsize(out), 'bytes;', len(V), 'vertices,', tris, 'triangles,', len(BONES), 'bones; stands', round(float(max(V[:, 1])), 3), 'm')

os.makedirs(os.path.join(ROOT, 'blend'), exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blend/garden_heron.blend'), compress=True)

# ---------------------------------------------------------------- preview sheets (only with preview=<folder>)
if 'preview' in ARGS:
    pdir = ARGS['preview']; os.makedirs(pdir, exist_ok=True)
    scene.render.engine = 'CYCLES'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences; prefs.compute_device_type = 'METAL'; prefs.get_devices()
        for dv in prefs.devices: dv.use = dv.type == 'METAL'
        scene.cycles.device = 'GPU'
    except Exception as ex: print('no Metal, rendering on the CPU', ex)
    scene.cycles.samples = 48; scene.cycles.use_denoising = True; scene.cycles.max_bounces = 3
    scene.render.image_settings.file_format = 'PNG'; scene.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new('w'); scene.world = world; world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.75, 0.82, 0.95, 1); world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.9
    sd = bpy.data.lights.new('sun', 'SUN'); sd.energy = 2.6; sd.angle = math.radians(4); sun = bpy.data.objects.new('sun', sd); scene.collection.objects.link(sun)
    cd = bpy.data.cameras.new('cam'); cd.type = 'ORTHO'; cd.clip_start = 0.01; cd.clip_end = 30; cam = bpy.data.objects.new('cam', cd); scene.collection.objects.link(cam); scene.camera = cam
    gm = bpy.data.materials.new('ground'); gm.use_nodes = True; gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.22, 0.26, 0.22, 1)
    bpy.ops.mesh.primitive_plane_add(size=8); ground = bpy.context.object; ground.data.materials.append(gm)
    bl = lambda v: Vector((v[0], -v[2], v[1]))
    def shot(name, view, fold, scale=1.25, target=(0, 0.5, 0.0), up=(0, 1, 0), res=(1100, 1100)):
        key.value = fold; c = Vector(view).normalized(); fwd = -c; right = fwd.cross(Vector(up)).normalized(); upc = right.cross(fwd)
        cd.ortho_scale = scale; scene.render.resolution_x, scene.render.resolution_y = res
        cam.matrix_world = Matrix.Translation(bl(Vector(target) + c * 6)) @ Matrix((bl(right), bl(upc), bl(c))).transposed().to_4x4()
        sun.rotation_euler = bl(Vector((0.35, 0.8, 0.25)) + c * 0.6).normalized().to_track_quat('Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(pdir, name + '.png'); bpy.ops.render.render(write_still=True); print('rendered', scene.render.filepath)
    only = ARGS.get('only', '').split(',') if ARGS.get('only') else None
    for name, view, fold, kw in (
            ('folded_side', (1, 0.1, 0.0), 1.0, {}), ('folded_threequarter', (0.7, 0.3, 0.7), 1.0, {}), ('folded_back', (-0.6, 0.35, -0.7), 1.0, {}), ('folded_front', (0, 0.1, 1), 1.0, {}),
            ('head', (1, 0.1, 0.25), 1.0, dict(scale=0.34, target=(0, 0.93, 0.26))), ('feet', (0.8, 0.5, 0.6), 1.0, dict(scale=0.4, target=(0, 0.06, 0.02))),
            ('spread_top', (0, 1, 0.0), 0.0, dict(scale=2.0, up=(0, 0, 1), target=(0, 0.5, 0.05))), ('spread_threequarter', (0.6, 0.5, 0.7), 0.0, dict(scale=2.1)),
            ('spread_below', (0.2, -1, 0.3), 0.0, dict(scale=2.0, up=(0, 0, 1)))):
        if only and name not in only: continue
        ground.hide_render = name == 'spread_below'; shot(name, view, fold, **kw)
    key.value = 0.0
