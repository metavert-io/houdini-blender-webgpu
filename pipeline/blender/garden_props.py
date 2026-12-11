# Japanese garden — the man-made things, modelled by script.
# Run:  tools/bl pipeline/blender/garden_props.py [-- --only lantern,koi] [-- --no-preview] [-- --views] [-- --faces]
#
# Builds every prop around its own origin (centre of its footprint on the ground, front toward the viewer), bakes
# ambient occlusion into the vertex colour `Col` (each prop alone on a ground plane), and writes
#   web/public/data/garden/props.glb    one named node per prop, y up, material slots named for the page's shaders
#   web/public/data/garden/props.json   triangles, bounding boxes, child transforms, pivots and notes per prop
#   cache/garden/props_<name>.png       previews, plus props_sheet.png (lit) and props_sheet_ao.png (the bake alone)
#   blend/garden_props.blend            the props in a row, one collection each
# The plan's axes are three.js (x east, y up, z south); Blender is z up, so (x, y, z) there is (x, -z, y) here and
# "front" (+z on the page) is -Y in this file.
import bpy, sys, os, json, math, time, random, struct
import numpy as np
from mathutils import Vector, Matrix, noise

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import garden_layout as plan

OUT = os.path.join(ROOT, 'web/public/data/garden')
CACHE = os.path.join(ROOT, 'cache/garden')
BLEND = os.path.join(ROOT, 'blend/garden_props.blend')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS and ARGS.index(name) + 1 < len(ARGS) else default
ONLY = arg('--only').split(',') if arg('--only') else None        # build a few props only (nothing is exported)
VIEWS = '--views' in ARGS                                         # extra front / side / top previews while modelling
FACES = '--faces' in ARGS                                         # paint back faces magenta in the previews
NO_PREVIEW = '--no-preview' in ARGS
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)

TAU = 2 * math.pi
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
def lerp(a, b, t): return a + (b - a) * t
def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def smooth(t): t = clamp(t); return t * t * (3 - 2 * t)
def fbm(p, f=1.0, seed=0, octaves=4):                 # fractal noise, about -1..1
    return noise.fractal(Vector(p) * f + Vector((seed * 31.7, seed * 17.1, seed * 5.3)), 1.0, 2.0, octaves)
def vnoise(p, f=1.0, seed=0):                         # vector noise, each component about -1..1 (noise.noise_vector is seeded from the clock)
    q = Vector(p) * f + Vector((seed * 13.1, seed * 7.7, seed * 23.9))
    return Vector((noise.noise(q), noise.noise(q + Vector((31.4, 15.9, 26.5))), noise.noise(q + Vector((-27.1, 82.8, 18.2))))) * 1.6
def curve(xs, ys):                                    # smooth curve through points (cubic Hermite)
    xs = np.array(xs, float); ys = np.array(ys, float); d = np.gradient(ys, xs)
    def f(x):
        x = min(max(x, xs[0]), xs[-1]); i = int(min(np.searchsorted(xs, x, 'right') - 1, len(xs) - 2))
        h = xs[i + 1] - xs[i]; t = (x - xs[i]) / h
        return float((2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h * d[i] + (-2 * t**3 + 3 * t**2) * ys[i + 1] + (t**3 - t**2) * h * d[i + 1])
    return f
def bezier(p0, p1, p2, p3, t):
    u = 1 - t
    return tuple(u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d for a, b, c, d in zip(p0, p1, p2, p3))

# ------------------------------------------------------------------ geometry bag
class Geo:
    """Polygons under construction. Vertices shared between faces shade smoothly; parts that do not share vertices
    meet in a hard edge. Faces without UVs get a box projection in metres when the mesh is made."""
    def __init__(self):
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.a = {}                                   # per-vertex extras: 'fin', 'ao' (forced occlusion), 'tint' (rgb)
    def vert(self, p):
        self.v.append(Vector(p)); return len(self.v) - 1
    def face(self, idx, mat, uv=None):
        self.f.append(tuple(idx)); self.m.append(mat); self.uv.append([tuple(t) for t in uv] if uv else None)
    def quads(self, I, mat, uv=None, wrap=False, flip=False, skip=None):
        rows, cols = len(I), len(I[0])
        for i in range(rows - 1):
            for j in range(cols if wrap else cols - 1):
                if skip and skip(i, j): continue
                j1 = (j + 1) % cols
                q = [I[i][j], I[i][j1], I[i + 1][j1], I[i + 1][j]]
                t = [uv[i][j], uv[i][j + 1], uv[i + 1][j + 1], uv[i + 1][j]] if uv else [None] * 4
                keep = [k for k in range(4) if q[k] != q[k - 1]]
                if len(keep) < 3: continue
                q = [q[k] for k in keep]; t = [t[k] for k in keep]
                if flip: q.reverse(); t.reverse()
                self.face(q, mat, t if uv else None)
    def grid(self, P, mat, uv=None, wrap=False, flip=False, skip=None):
        I = [[self.vert(p) for p in row] for row in P]
        self.quads(I, mat, uv, wrap, flip, skip); return I
    def add(self, g, M=None):
        b = len(self.v)
        for p in g.v: self.v.append(M @ p if M else p.copy())
        for f, m, t in zip(g.f, g.m, g.uv): self.f.append(tuple(i + b for i in f)); self.m.append(m); self.uv.append(t)
        for k, d in g.a.items(): self.a.setdefault(k, {}).update({i + b: x for i, x in d.items()})
        return self
    def xf(self, M): self.v = [M @ p for p in self.v]; return self
    def move(self, x=0.0, y=0.0, z=0.0): return self.xf(Matrix.Translation((x, y, z)))
    def rot(self, axis, deg): return self.xf(Matrix.Rotation(math.radians(deg), 4, axis))
    def scale(self, x=1.0, y=1.0, z=1.0): return self.xf(Matrix.Diagonal((x, y, z, 1)))
    def tag(self, name, value, idx=None):
        d = self.a.setdefault(name, {})
        for i in (range(len(self.v)) if idx is None else idx): d[i] = value
        return self
    def tris(self): return sum(len(f) - 2 for f in self.f)
    def P(self): return np.array([tuple(p) for p in self.v], np.float64).reshape(-1, 3)
    def fnormals(self):                               # area-weighted face normals (Newell)
        P = self.P(); N = np.zeros((len(self.f), 3))
        for k, f in enumerate(self.f):
            p = P[list(f)]; q = np.roll(p, -1, 0)
            N[k] = ((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(), ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(), ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()
        return N * 0.5
    def vnormals(self):                               # face-area-weighted vertex normals
        FN = self.fnormals(); N = np.zeros((len(self.v), 3))
        for k, f in enumerate(self.f): N[list(f)] += FN[k]
        return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-20)
    def push(self, fn):                               # move every vertex along its normal by fn(p, n)
        N = self.vnormals()
        self.v = [p + Vector(N[i]) * fn(p, Vector(N[i])) for i, p in enumerate(self.v)]; return self
    def warp(self, fn): self.v = [Vector(fn(p)) for p in self.v]; return self
    def flip(self):
        self.f = [f[::-1] for f in self.f]; self.uv = [t[::-1] if t else None for t in self.uv]; return self
    def two_sided(self, gap=0.0004):                  # give a thin sheet a back: the same faces again, turned over, a hair behind
        g = Geo(); g.add(self); N = g.vnormals(); g.v = [p - Vector(N[i]) * gap for i, p in enumerate(g.v)]; g.flip(); return self.add(g)
    def outward(self):                                # closed (or nearly closed) shells: make the faces look outward
        P = self.P(); c = P.mean(0); vol = 0.0
        for f in self.f:
            p = P[list(f)] - c
            for k in range(1, len(f) - 1): vol += np.dot(p[0], np.cross(p[k], p[k + 1]))
        return self.flip() if vol < 0 else self
    def uv_grain(self, g=X, off=(0.0, 0.0)):          # v runs along the grain (metres), u across it
        g = Vector(g).normalized(); FN = self.fnormals()
        a = g.orthogonal().normalized(); b = g.cross(a)
        for k, f in enumerate(self.f):
            n = Vector(FN[k]); n = n.normalized() if n.length > 1e-12 else Z
            if abs(n.dot(g)) > 0.85: self.uv[k] = [(self.v[i].dot(a) + off[0], self.v[i].dot(b) + off[1]) for i in f]
            else:
                t = g.cross(n).normalized()
                self.uv[k] = [(self.v[i].dot(t) + off[0], self.v[i].dot(g) + off[1]) for i in f]
        return self

def rbox(sx, sy, sz, r=0.008, seg=(1, 1, 1), mat='wood', skip=()):
    """A box centred on the origin whose edges are rounded over radius r (two facets), one shared-vertex shell.
    seg = cells along each axis between the rounded edges; skip = sides to leave open, e.g. (2, 0) is the bottom."""
    h = (sx / 2, sy / 2, sz / 2); ax = []
    for a in range(3):
        hi = h[a] - r
        ax.append([-h[a]] + [lerp(-hi, hi, k / seg[a]) for k in range(seg[a] + 1)] + [h[a]])
    g = Geo(); ids = {}
    def vid(i, j, k):
        if (i, j, k) not in ids:
            p = Vector((ax[0][i], ax[1][j], ax[2][k]))
            q = Vector([clamp(p[a], -h[a] + r, h[a] - r) for a in range(3)]); d = p - q
            ids[(i, j, k)] = g.vert(q + d.normalized() * r if d.length > 1e-9 else p)
        return ids[(i, j, k)]
    n = [len(a) for a in ax]
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for side in (0, n[a] - 1):
            if (a, 0 if side == 0 else 1) in skip: continue
            for i in range(n[b] - 1):
                for j in range(n[c] - 1):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        idx = [0, 0, 0]; idx[a] = side; idx[b] = i + di; idx[c] = j + dj; quad.append(vid(*idx))
                    g.face(quad[::-1] if side == 0 else quad, mat)
    return g

def beam(sx, sy, sz, grain=X, r=0.005, seg=(1, 1, 1), mat='wood', rng=None, skip=()):
    """a planed timber: rounded box with the wood grain running along `grain` and a random place in the texture"""
    g = rbox(sx, sy, sz, r, seg, mat, skip)
    return g.uv_grain(grain, (rng.random() * 3, rng.random() * 3) if rng else (0, 0))

def stone(sx, sy, sz, r, seg, seed, lump=0.02, rough=0.004, flat_top=0.0, mat='granite', skip=((2, 0),), cuts=5, taper=0.10, wob=0.09, shave=0.80):
    """A natural stone from a rounded box: an uneven outline, sides leaning in toward the top, a few flat cleavage
    faces shaved off the sides, lumps along the normals, finer chisel marks, optionally a flatter top."""
    g = rbox(sx, sy, sz, r, seg, mat, skip); rng = random.Random(seed); ph = [rng.uniform(0, TAU) for k in range(3)]
    def shape(p):
        a = math.atan2(p.y / sy, p.x / sx); k = 1 + wob * (0.6 * math.sin(2 * a + ph[0]) + 0.4 * math.sin(3 * a + ph[1]) + 0.25 * math.sin(5 * a + ph[2]))
        t = 1 - taper * (p.z / sz + 0.5)
        return Vector((p.x * k * t, p.y * k * t, p.z))
    g.warp(shape)
    for c in range(cuts):
        a = rng.uniform(0, TAU); n = Vector((math.cos(a), math.sin(a), rng.uniform(-0.15, 0.45))).normalized()
        d = max(p.dot(n) for p in g.v) * rng.uniform(shave, 0.5 + shave / 2)
        g.warp(lambda p: p - n * max(0.0, p.dot(n) - d) * 0.85)
    def f(p, n):
        k = 1.0 - flat_top * smooth((n.z - 0.5) / 0.4)
        return (lump * fbm(p, 2.6 / max(sx, sy, sz), seed, 3) + rough * fbm(p, 14.0, seed + 5, 3)) * k
    return g.push(f)

def lathe(prof, n, mat, r_uv=None):
    """turn a profile [(r, z)...] round the z axis; r = 0 at either end closes it with a point"""
    g = Geo(); I = []; uv = []; s = 0.0; ru = r_uv or max(r for r, z in prof)
    for k, (r, z) in enumerate(prof):
        if k: s += math.hypot(r - prof[k - 1][0], z - prof[k - 1][1])
        if r <= 1e-7: i = g.vert((0, 0, z)); I.append([i] * n)
        else: I.append([g.vert((r * math.cos(TAU * j / n), r * math.sin(TAU * j / n), z)) for j in range(n)])
        uv.append([(j / n * TAU * ru, s) for j in range(n + 1)])
    g.quads(I, mat, uv, wrap=True); return g

def tube(path, rad, n=6, mat='cord', caps=True):
    """a round rod along a path (parallel-transport frames)"""
    P = [Vector(p) for p in path]; m = len(P)
    T = [(P[min(i + 1, m - 1)] - P[max(i - 1, 0)]).normalized() for i in range(m)]
    ref = Z if abs(T[0].z) < 0.9 else X
    N = (ref - T[0] * ref.dot(T[0])).normalized(); rows = []; uv = []; s = 0.0
    for i in range(m):
        if i: N = (N - T[i] * N.dot(T[i])).normalized(); s += (P[i] - P[i - 1]).length
        B = T[i].cross(N); r = rad[i] if hasattr(rad, '__len__') else rad
        rows.append([P[i] + (N * math.cos(TAU * j / n) + B * math.sin(TAU * j / n)) * r for j in range(n)])
        uv.append([(j / n * TAU * (rad[0] if hasattr(rad, '__len__') else rad), s) for j in range(n + 1)])
    g = Geo(); I = g.grid(rows, mat, uv, wrap=True)
    if caps:
        c0, c1 = g.vert(P[0]), g.vert(P[-1])
        g.quads([[c0] * n, I[0]], mat, wrap=True); g.quads([I[-1], [c1] * n], mat, wrap=True)
    return g

def poly_ring(n, R, z, mids=(0.5,), e=0.012, rot=0.0, shape=None):
    """One ring of a regular n-gon with corner radius R at height z, its corners rounded over a length e.
    Per side: the rounded corner, the end of its fillet, the points at `mids`, the start of the next fillet.
    shape(p, w) may move a point; w is 1 at a corner and 0 in the middle of a side."""
    C = [Vector((R * math.cos(rot + TAU * s / n), R * math.sin(rot + TAU * s / n), z)) for s in range(n)]
    f = min(e / max((C[1] - C[0]).length, 1e-9), 0.3); k = 1 / (1 + math.sin(math.pi * (n - 2) / n / 2))
    pts = []
    for s in range(n):
        c, nx, pv = C[s], C[(s + 1) % n], C[s - 1]
        a, b = c.lerp(nx, f), c.lerp(pv, f)
        row = [(c + ((a + b) / 2 - c) * k, 1.0), (a, 1 - 2 * f)] + [(c.lerp(nx, t), abs(2 * t - 1)) for t in mids] + [(c.lerp(nx, 1 - f), 1 - 2 * f)]
        pts += [shape(p, w) if shape else p for p, w in row]
    return pts

def prism(n, prof, mat, mids=(0.5,), e=0.012, rot=0.0, shape=None):
    """loft rounded n-gon rings up a profile [(R, z)...]; R = 0 closes an end with a point. One smooth shell."""
    g = Geo(); I = []
    for R, z in prof:
        if R <= 1e-7: i = g.vert((0, 0, z)); I.append([i] * (n * (3 + len(mids))))
        else: I.append([g.vert(p) for p in poly_ring(n, R, z, mids, e, rot, (lambda p, w, R=R, z=z: shape(p, w, R, z)) if shape else None)])
    g.quads(I, mat, wrap=True); return g

def bamboo(L, r, n=12, nodes=(), mat='bamboo', taper=0.0, ridge=0.075, top='node', bottom=None, cut=0.0, cut_dir=0.0,
           wall=0.16, bore=0.1, extra=0.3, rng=None):
    """A bamboo culm along +z from 0 to L, radius r, with a raised ring at each node height.
    top: 'node' closed just above a node (a shallow dish), 'bore' open with the hollow showing, None left open.
    cut: tangent of a diagonal cut at the top; cut_dir: azimuth (radians) of the long lip, which stays at L.
    UVs: u round the culm in metres, v along it in metres."""
    g = Geo(); low = L - 2 * r * cut
    zs = [(0.0, 1.0)]
    for zn in sorted(nodes):
        zs += [(zn - 0.009, 1.0), (zn, 1.0 + ridge), (zn + 0.008, 0.975)]
    zs = [(z, k) for z, k in zs if z == 0.0 or 0.004 < z < low - 0.004] + [(L, 1.0)]
    rings = [zs[0]]
    for a, b in zip(zs, zs[1:]):
        gap = (min(b[0], low) - a[0]); k = int(gap / extra)
        rings += [(a[0] + gap * i / (k + 1), 1.0) for i in range(1, k + 1)] + [b]
    u0, v0 = (rng.random() * 2, rng.random() * 2) if rng else (0.0, 0.0)
    def ring(z, rad, top_ring=False):
        out = []
        for j in range(n):
            a = TAU * j / n
            out.append((rad * math.cos(a), rad * math.sin(a), z - (cut * r * (1 - math.cos(a - cut_dir)) if top_ring else 0.0)))
        return out
    R = lambda z: r * (1 - taper * z / L)
    rows = [ring(z, R(z) * k, z == L) for z, k in rings]
    uv = [[(u0 + j / n * TAU * r, v0 + z) for j in range(n + 1)] for z, k in rings]
    g.grid(rows, mat, uv, wrap=True)
    rt = R(L); w = rt * wall
    uvc = lambda rad: [(u0 + rad * math.cos(TAU * j / n), v0 + rad * math.sin(TAU * j / n)) for j in range(n + 1)]
    if top:
        g.grid([ring(L, rt, True), ring(L, rt - w, True)], mat, [uvc(rt), uvc(rt - w)], wrap=True)                  # the cut rim
        if top == 'node':
            I = g.grid([ring(L, rt - w, True), ring(L - 0.006, rt - w - 0.002, True)], mat, wrap=True)
            c = g.vert((0, 0, L - 0.007 - cut * r)); g.quads([I[1], [c] * n], mat, wrap=True)
        else:
            b0 = len(g.v)
            I = g.grid([ring(L, rt - w, True), ring(low - bore, rt - w)], mat, wrap=True)
            c = g.vert((0, 0, low - bore)); g.quads([I[1], [c] * n], mat, wrap=True)
            g.tag('ao', 0.06, range(b0 + n, len(g.v)))
    if bottom == 'flat':
        I = g.grid([ring(0.0, R(0))], mat); c = g.vert((0, 0, 0)); g.quads([[c] * n, I[0]], mat, wrap=True)
    return g

def cord_band(R, turns=3, cr=0.004, n=8):
    """a few turns of black cord wound round a pole of radius R about the z axis, centred on z = 0"""
    prof = []
    for t in range(turns):
        zc = (t - (turns - 1) / 2) * 2 * cr
        prof += [(R + cr * 0.15, zc - cr), (R + cr * 1.5, zc)]
    prof.append((R + cr * 0.15, (turns - 1) * cr + cr))
    return lathe(prof, n, 'cord')

def knot(size=0.009, tails=0.045, rng=None, droop=0.6):
    """a cord knot at the origin facing -y, with two loose ends"""
    g = lathe([(0, -size), (size * 0.8, -size * 0.5), (size, 0), (size * 0.8, size * 0.5), (0, size)], 6, 'cord').scale(1.0, 0.8, 1.0)
    for sgn in (-1, 1):
        a = sgn * (0.5 + (rng.random() * 0.3 if rng else 0.1))
        d = Vector((math.sin(a), -0.35, math.cos(a) * (1 - droop) - droop * 0.4)).normalized()
        p1 = d * tails * 0.5; p2 = p1 + (d + Vector((0, -0.1, -droop))).normalized() * tails * 0.5
        g.add(tube([Vector((0, 0, 0)), p1, p2], [size * 0.42, size * 0.38, size * 0.3], 4, 'cord'))
    return g

# ------------------------------------------------------------------ 1. lantern (yukimi-doro)
def build_lantern():
    G = Geo(); rot = math.radians(-90)                 # the hexagon has a corner toward the front (-Y)
    # four arched legs, splayed on the diagonals, rectangular in section
    P0, P1, P2, P3 = (0.085, 0.322), (0.275, 0.350), (0.288, 0.155), (0.338, 0.0)
    def rrect(w, h, e=0.011):                          # rounded rectangle, 12 points, counter-clockwise in (a, b)
        out = []; k = 1 / (1 + math.sin(math.pi / 4))
        C = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        for s in range(4):
            c, nx, pv = Vector(C[s]), Vector(C[(s + 1) % 4]), Vector(C[s - 1])
            a = c + (nx - c).normalized() * e; b = c + (pv - c).normalized() * e
            out += [b, c + ((a + b) / 2 - c) * k, a]
        return out
    for q in range(4):
        psi = math.radians(45 + 90 * q + (1.5, -1.0, 0.8, -1.4)[q]); er = Vector((math.cos(psi), math.sin(psi), 0)); et = Vector((-er.y, er.x, 0))
        rows = []; N = 13
        for i in range(N):
            t = i / (N - 1); r, z = bezier(P0, P1, P2, P3, t); r2, z2 = bezier(P0, P1, P2, P3, min(t + 0.01, 1.0)); r1, z1 = bezier(P0, P1, P2, P3, max(t - 0.01, 0.0))
            T = (er * (r2 - r1) + Z * (z2 - z1)).normalized(); Nn = et.cross(T)
            th = lerp(0.086, 0.058, smooth(t / 0.6)) + 0.012 * smooth((t - 0.75) / 0.25)
            w = lerp(0.118, 0.086, smooth(t / 0.5)) + 0.010 * smooth((t - 0.75) / 0.25)
            ring = [er * r + Z * z + et * a + Nn * b for a, b in rrect(w, th)]
            if i == N - 1: ring = [p + T * ((0.0 - p.z) / T.z) for p in ring]          # the foot is cut level with the ground
            rows.append(ring)
        leg = Geo(); I = leg.grid(rows, 'granite', wrap=True)
        c0 = leg.vert(er * P0[0] + Z * P0[1]); c1 = leg.vert(er * P3[0]); leg.quads([[c0] * 12, I[0]], 'granite', wrap=True); leg.quads([I[-1], [c1] * 12], 'granite', wrap=True)
        G.add(leg.outward())
    # the boss the legs grow from, and the hexagonal middle platform (chudai) with its chamfered underside
    G.add(lathe([(0, 0.276), (0.088, 0.276), (0.106, 0.284), (0.114, 0.300), (0.126, 0.362), (0, 0.362)], 20, 'granite'))
    G.add(prism(6, [(0, 0.356), (0.150, 0.356), (0.212, 0.392), (0.232, 0.397), (0.238, 0.404), (0.238, 0.427), (0.233, 0.434), (0, 0.434)],
                'granite', mids=(0.25, 0.5, 0.75), e=0.012, rot=rot))
    # fire box: hexagonal wall with six openings
    Rf, zb, zt, wall = 0.158, 0.432, 0.606, 0.030
    side = Rf; apo = Rf * math.cos(math.pi / 6)        # side length of a hexagon equals its corner radius
    ww, w0, w1, ch = 0.088, zb + 0.036, zt - 0.028, 0.005
    tw0, tw1 = 0.5 - ww / 2 / side, 0.5 + ww / 2 / side; tc = ch / side
    mids = (tw0 - tc, tw1 + tc); cols = 3 + len(mids)  # per side: corner, fillet, window left, window right, fillet
    zr = [zb, w0 - ch, w1 + ch, zt]
    box = Geo(); I = [[box.vert(p) for p in poly_ring(6, Rf, z, mids, 0.010, rot)] for z in zr]
    box.quads(I, 'granite', wrap=True, skip=lambda i, j: i == 1 and j % cols == 2)
    Ri = (apo - wall) / math.cos(math.pi / 6)
    for s in range(6):
        a0, a1 = rot + TAU * s / 6, rot + TAU * (s + 1) / 6
        c0 = Vector((Rf * math.cos(a0), Rf * math.sin(a0), 0)); c1 = Vector((Rf * math.cos(a1), Rf * math.sin(a1), 0))
        nrm = ((c0 + c1) / 2).normalized()
        at = lambda t, z, d: c0.lerp(c1, t) - nrm * d + Z * z
        outer = [I[1][s * cols + 2], I[1][s * cols + 3], I[2][s * cols + 3], I[2][s * cols + 2]]                  # the hole in the wall
        inner = [box.vert(at(t, z, ch)) for t, z in ((tw0, w0), (tw1, w0), (tw1, w1), (tw0, w1))]                # chamfered edge
        for k in range(4): box.face([outer[k], outer[(k + 1) % 4], inner[(k + 1) % 4], inner[k]], 'granite')
        cs = [(tw0, w0), (tw1, w0), (tw1, w1), (tw0, w1)]
        for k in range(4):                                                                                       # the reveal through the wall
            (ta, za), (tb, zb2) = cs[k], cs[(k + 1) % 4]
            box.grid([[at(ta, za, ch), at(ta, za, wall)], [at(tb, zb2, ch), at(tb, zb2, wall)]], 'granite', flip=True)
        i0, i1 = Vector((Ri * math.cos(a0), Ri * math.sin(a0), 0)), Vector((Ri * math.cos(a1), Ri * math.sin(a1), 0))
        ins = lambda t: (i0 + (c0.lerp(c1, t) - nrm * wall - i0).dot((i1 - i0).normalized()) * (i1 - i0).normalized())
        xs = [i0, ins(tw0), ins(tw1), i1]
        box.grid([[x + Z * z for x in xs] for z in (zb, w0, w1, zt)], 'granite', flip=True, skip=lambda i, j: i == 1 and j == 1)   # inside of the wall
    G.add(box)
    # the broad low roof (kasa): concave slopes, upturned corners, a thick eave, slightly hollow sides in plan
    Rk, z_eave, z_peak, z_under = 0.452, 0.646, 0.750, 0.603
    def top(p, w, R, z):
        s = R / Rk; q = Vector((p.x, p.y, 0)) * (1 - 0.035 * (1 - w * w) * s)
        q = q.lerp(q.normalized() * R * 0.94, 1 - smooth((s - 0.14) / 0.22))                      # round where it meets the finial
        zz = z_eave + (z_peak - z_eave) * (1 - s) ** 1.75 + 0.034 * s ** 2.6 * w ** 2.4 + 0.006 * smooth((w - 0.8) / 0.2) * smooth((s - 0.2) / 0.25) * (1 - 0.5 * smooth((s - 0.85) / 0.15))
        return Vector((q.x, q.y, zz + z))
    def under(p, w, R, z):
        s = R / Rk; q = Vector((p.x, p.y, 0)) * (1 - 0.035 * (1 - w * w) * s)
        thick = 0.043 + 0.010 * w * w
        zb_ = z_eave + 0.034 * s ** 2.6 * w ** 2.4 - thick
        return Vector((q.x, q.y, lerp(z_under, zb_, smooth((s - 0.33) / 0.67) ** 1.3) + z))
    mk = (0.07, 0.17, 0.3, 0.5, 0.7, 0.83, 0.93); nk = 6 * (3 + len(mk))
    roof = Geo(); I = []
    for s in (0.10, 0.165, 0.26, 0.37, 0.49, 0.61, 0.73, 0.84, 0.93, 0.985):
        I.append([roof.vert(p) for p in poly_ring(6, Rk * s, 0.0, mk, 0.013 * s, rot, lambda p, w, R=Rk * s: top(p, w, R, 0.0))])
    I.append([roof.vert(p) for p in poly_ring(6, Rk, 0.0, mk, 0.013, rot, lambda p, w: top(p, w, Rk, -0.009))])               # rounded eave, top
    I.append([roof.vert(p) for p in poly_ring(6, Rk - 0.003, 0.0, mk, 0.013, rot, lambda p, w: under(p, w, Rk, 0.010))])     # eave face
    I.append([roof.vert(p) for p in poly_ring(6, Rk - 0.014, 0.0, mk, 0.013, rot, lambda p, w: under(p, w, Rk - 0.014, 0.0))])
    for s in (0.86, 0.68, 0.5, 0.34):
        I.append([roof.vert(p) for p in poly_ring(6, Rk * s, 0.0, mk, 0.013 * s, rot, lambda p, w, R=Rk * s: under(p, w, R, 0.0))])
    c0 = roof.vert((0, 0, z_peak)); c1 = roof.vert((0, 0, z_under))
    roof.quads([[c0] * nk] + I + [[c1] * nk], 'granite', wrap=True)
    G.add(roof.outward())
    # collar and lotus-bud finial (hoju)
    G.add(lathe([(0.070, 0.714), (0.064, 0.744), (0.054, 0.756), (0.050, 0.762), (0.056, 0.768), (0.059, 0.774), (0.054, 0.780), (0.036, 0.785),
                 (0.032, 0.789), (0.041, 0.795), (0.048, 0.803), (0.050, 0.811), (0.046, 0.820), (0.036, 0.829), (0.022, 0.838), (0.011, 0.845), (0.004, 0.850), (0, 0.852)], 14, 'granite'))
    # hand-carved: nothing quite straight, nothing quite flat
    G.warp(lambda p: p + vnoise(p, 5.0, 1) * 0.0035 + vnoise(p, 16.0, 2) * 0.0016 + vnoise(p, 45.0, 3) * 0.0007)
    # paper in four of the six openings (the two at the sides stay open)
    for s in range(6):
        if s in (1, 4): continue
        a0, a1 = rot + TAU * s / 6, rot + TAU * (s + 1) / 6
        c0 = Vector((Rf * math.cos(a0), Rf * math.sin(a0), 0)); c1 = Vector((Rf * math.cos(a1), Rf * math.sin(a1), 0)); nrm = ((c0 + c1) / 2).normalized()
        at = lambda t, z: c0.lerp(c1, t) - nrm * 0.016 + Z * z
        e = 0.006 / side
        I = G.grid([[at(tw0 - e, w0 - 0.006), at(tw1 + e, w0 - 0.006)], [at(tw0 - e, w1 + 0.006), at(tw1 + e, w1 + 0.006)]], 'paper', [[(0, 0), (1, 0)], [(0, 1), (1, 1)]])
        G.tag('ao', 0.85, I[0] + I[1])                                               # its corners sit inside the stone: a plain value, not a baked one
        bk = lambda t, z: at(t, z) - nrm * 0.003                                     # and its back, seen through the open sides
        I = G.grid([[bk(tw0 - e, w0 - 0.006), bk(tw1 + e, w0 - 0.006)], [bk(tw0 - e, w1 + 0.006), bk(tw1 + e, w1 + 0.006)]], 'paper', [[(0, 0), (1, 0)], [(0, 1), (1, 1)]], flip=True)
        G.tag('ao', 0.5, I[0] + I[1])
    return dict(geo=G, ao_dist=0.4, extra=dict(firebox_centre=[0, round((zb + zt) / 2, 3), 0], firebox_inner_radius=round(apo - wall, 3)), notes='yukimi-doro, 0.85 tall, roof 0.9 across its corners. A corner of the hexagon faces +z; the two openings facing +x and -x are open, '
                'the other four hold a recessed `paper` panel each: a flat quad facing out and one facing in (own vertices, UV 0..1).')

# ------------------------------------------------------------------ 2. bridge of two offset slabs
def build_bridge():
    G = Geo(); W, T, L = plan.BRIDGE['width'], plan.BRIDGE['thick'], 2.05
    for k, (cx, cy, yaw) in enumerate(((W / 4, -L / 2 - 0.006, 0.5), (-W / 4, L / 2 + 0.006, -0.7))):
        g = rbox(W, L, T, r=0.028, seg=(6, 20, 2), mat='granite')
        def outline(p, k=k):                            # hewn, not sawn: the long edges wander and the ends are out of square
            sx, sy = (1 if p.x > 0 else -1), (1 if p.y > 0 else -1)
            ex = smooth((abs(p.x) - W * 0.2) / (W * 0.25)); ey = smooth((abs(p.y) - L * 0.40) / (L * 0.09))
            dx = 0.016 * fbm((sx * 3.0, p.y, k * 3.1), 1.9, 30 + k, 3) + 0.007 * fbm((sx * 3.0, p.y, k + 0.5), 8.0, 31 + k, 2)
            dy = 0.018 * fbm((p.x, sy * 3.0, k * 2.3), 3.5, 32 + k, 2) + 0.05 * (p.x / W) * (0.5 if (k + (sy > 0)) % 2 else -0.4)
            return Vector((p.x + dx * ex, p.y + dy * ey, p.z))
        g.warp(outline)
        def f(p, n, k=k):
            side = 1 - abs(n.z)
            d = side * (0.007 * fbm(p, 9.0, 20 + k, 3) + 0.004 * fbm((p.x, p.y, p.z * 6), 5.0, 21 + k, 2) - 0.003)       # chisel marks on the sides and ends
            if n.z > 0.5: d += -0.008 * (1 - (2 * p.x / W) ** 2) * (0.5 + 0.5 * math.cos(p.y / L * 2.4)) + 0.003 * fbm(p, 3.0, 40 + k, 2) - 0.002   # worn hollow along the walking line
            if n.z < -0.5: d += 0.010 * fbm(p, 5.0, 50 + k, 3)
            return d
        g.push(f)
        G.add(g.rot(Z, yaw).move(cx, cy, -T / 2 - (0.0 if k == 0 else 0.005)))
    top = max(p.z for p in G.v); G.move(0, 0, -top)
    pier = stone(0.70, 0.50, 0.60, 0.05, (5, 4, 4), 61, lump=0.016, rough=0.006, flat_top=0.9, cuts=3, taper=-0.12, wob=0.05, skip=(), shave=0.95)
    G.add(pier.move(0, 0, -T - 0.004 - max(p.z for p in pier.v)))
    return dict(geo=G, ao_dist=0.6, ground=-T - 0.60, notes='two slabs 2.05 x %.2f x %.2f end to end along z, the +z one shifted +x and the -z one -x by a quarter width each; '
                'origin on the joint at the top surface (the highest point of the slabs is y = 0, the worn middle about 1 cm lower); the pier stands under the joint and reaches y = %.2f' % (W, T, min(p.z for p in G.v)))

# ------------------------------------------------------------------ 3. water basin (tsukubai) with spout and ladle
def build_basin():
    G = Geo(); rng = random.Random(3); n = 44; rim = 0.380
    Rout = lambda a: 0.262 * (1 + 0.08 * math.sin(a * 2 + 0.6) + 0.06 * math.sin(a * 3 + 2.1) + 0.03 * math.sin(a * 5 + 4.0)) / math.hypot(math.cos(a), math.sin(a) / 0.9)
    hollow = [(0.0, rim - 0.090), (0.055, rim - 0.0895), (0.100, rim - 0.085), (0.128, rim - 0.070), (0.143, rim - 0.045), (0.149, rim - 0.018), (0.151, rim - 0.006), (0.157, rim + 0.001), (0.170, rim + 0.002)]
    outer = [(0.45, rim + 0.001, 0.15), (0.72, rim - 0.008, 0.5), (0.90, rim - 0.035, 1.0), (1.03, rim - 0.085, 1.0), (1.07, rim - 0.150, 1.0), (1.09, 0.150, 1.0), (1.085, 0.075, 1.0), (1.06, 0.02, 1.0), (1.03, -0.03, 1.0)]
    g = Geo(); I = []
    for r, z in hollow:
        I.append([g.vert((0, 0, z))] * n if r == 0 else [g.vert((r * math.cos(TAU * j / n), r * math.sin(TAU * j / n), z)) for j in range(n)])
    for f, z, k in outer:
        row = []
        for j in range(n):
            a = TAU * j / n; rr = lerp(0.172, max(Rout(a), 0.20), f); p = Vector((rr * math.cos(a), rr * math.sin(a), z))
            d = Vector((math.cos(a), math.sin(a), 0.35 if z > 0.3 else 0.0)).normalized()
            p += d * k * (0.026 * fbm(p, 4.0, 7, 3) + 0.006 * fbm(p, 15.0, 8, 3))
            p.z += (0.006 * fbm(p, 5.0, 9, 2) + 0.006 * p.x / 0.25) * (1.0 if z > 0.3 else 0.0) * min(k * 3, 1.0)
            row.append(g.vert(p))
        I.append(row)
    g.quads(I, 'granite', wrap=True, flip=True)
    for a_, t_ in ((0.5, 0.90), (2.4, 0.93), (3.9, 0.88), (5.3, 0.92)):                     # a few flatter faces, as a boulder has
        n_ = Vector((math.cos(a_), math.sin(a_), 0.25)).normalized(); d_ = max(p.dot(n_) for p in g.v) * t_
        g.warp(lambda p: p - n_ * max(0.0, p.dot(n_) - d_) * 0.8)
    g.warp(lambda p: p + vnoise(p, 30.0, 4) * 0.0012 * smooth((math.hypot(p.x, p.y) - 0.15) / 0.03))
    G.add(g)
    # kakei: an upright culm behind the basin, a thinner pipe through it ending over the hollow
    py, pr = 0.405, 0.035; sz, sr, tilt = 0.640, 0.0175, 4.0
    G.add(bamboo(0.75 + 0.06, pr, 14, nodes=(0.11, 0.33, 0.56, 0.80), top='node', rng=rng).move(0, py, -0.06))
    tip_y = 0.012; slen = (py + pr + 0.055 - tip_y) / math.cos(math.radians(tilt))
    sp = bamboo(slen, sr, 10, nodes=(0.035, 0.215, 0.39), top='bore', cut=1.0, cut_dir=math.radians(90), bore=0.09, bottom='flat', rng=rng, ridge=0.07)
    M = Matrix.Translation((0, py + pr + 0.055, sz + (py + pr + 0.055 - tip_y) * math.tan(math.radians(tilt)))) @ Matrix.Rotation(math.radians(90 + tilt), 4, X)
    G.add(sp, M)                                                                    # +z of the pipe now runs toward -y, dipping 4 degrees
    tip = M @ Vector((0, -sr, slen - 2 * sr)); tip_top = M @ Vector((0, sr, slen))
    jz = (M @ Vector((0, 0, pr + 0.055))).z                                          # where the pipe passes through the upright
    for dz in (-0.032, 0.032): G.add(cord_band(pr * 1.01, 3, 0.0038, 10).move(0, py, jz + dz))
    G.add(knot(0.009, 0.06, rng).move(0.0, py - pr - 0.005, jz - 0.034))
    # hishaku: the cup upside-down on the rim, the handle across the hollow to the far rim
    L = Geo(); cr, chh = 0.035, 0.062
    L.add(bamboo(chh, cr, 14, nodes=(chh - 0.012,), top=None, mat='bamboo', ridge=0.04, extra=1.0, rng=rng))
    L.add(lathe([(cr, chh), (cr * 0.9, chh + 0.002), (0, chh + 0.0025)], 14, 'bamboo'))                      # the closed end, now on top
    L.add(lathe([(cr, 0.0), (cr - 0.004, 0.0), (cr - 0.004, 0.012)], 14, 'bamboo').flip())                   # wall thickness at the mouth
    hl, drop = 0.40, 5.2
    h = beam(hl, 0.012, 0.0065, X, 0.002, (4, 1, 1), 'bamboo', rng).move(hl / 2 - cr + 0.004, 0, 0).rot(Y, drop).move(0, 0, chh * 0.52)
    L.add(h)
    L.rot(Z, 188).move(0.186, -0.045, rim + 0.003)
    G.add(L)
    return dict(geo=G, ao_dist=0.45,
                empties={'basin_spout_tip': tip, 'basin_water': Vector((0, 0, rim - 0.02))},
                notes='granite boulder 0.55 across, 0.38 tall, hollow 0.30 across and 0.09 deep centred on the origin; rim at y = %.3f, water level 0.02 below it; '
                      'the spout pipe dips 4 degrees toward +z and its mouth is cut diagonally (basin_spout_tip = lower lip of the mouth)' % rim)

# ------------------------------------------------------------------ 4. deer scarer (shishi-odoshi)
def build_deer_scarer():
    G = Geo(); rng = random.Random(4)
    PIV, REST, DUMP = 0.25, 38.0, -24.0                # pivot height; arm angles about +x (open end up at rest)
    for sx in (-0.09, 0.09):
        G.add(bamboo(0.60 + 0.06, 0.025, 10, nodes=(0.115 + 0.2 * sx, 0.385 + 0.25 * sx, 0.648), mat='bamboo_dry', top='node', rng=rng).rot(Z, rng.random() * 360).move(sx, 0, -0.06))
        G.add(cord_band(0.0255, 2, 0.003, 8).move(sx, 0, PIV - 0.022)); G.add(cord_band(0.0255, 2, 0.003, 8).move(sx, 0, PIV + 0.022))
    G.add(tube([(-0.135, 0, PIV), (0.135, 0, PIV)], 0.0065, 8, 'bamboo_dry'))                                 # the cross-pin
    # the rocking arm, modelled level about its pivot: closed end toward the front (-Y), open end toward the back
    A = Geo(); ar = 0.030
    arm = bamboo(0.60, ar, 14, nodes=(0.014, 0.225, 0.43), mat='bamboo_dry', top='bore', cut=1.15, cut_dir=math.radians(90), bore=0.10, rng=rng)
    arm.add(lathe([(0, -0.001), (ar * 0.6, -0.002), (ar * 0.93, 0.0), (ar, 0.004)], 14, 'bamboo_dry'))    # the node closing the striking end
    A.add(arm.rot(X, -90).move(0, -0.20, 0))
    # the striking stone under the closed end, and where things are when the arm rests
    c, s = math.cos(math.radians(REST)), math.sin(math.radians(REST))
    rest = lambda y, z: Vector((0, y * c - z * s, PIV + y * s + z * c))
    strike = rest(-0.20, -ar)
    st = stone(0.38, 0.30, 0.14, 0.035, (4, 3, 1), 71, lump=0.014, rough=0.004, flat_top=0.95, mat='stone_dark', cuts=6, taper=0.16, wob=0.12)
    top_z = max(p.z for p in st.v)
    G.add(st.rot(Z, 12).move(0.01, strike.y - 0.045, strike.z - top_z - 0.001))
    mouth = rest(0.40 - ar * 1.15, 0.0)
    # feed: an upright culm behind, a thin pipe through it ending 0.12 above the raised mouth
    fy, fr, sr, tilt = 0.80, 0.030, 0.0165, 5.0
    ftip = Vector((0, mouth.y + 0.035, mouth.z + 0.12 + sr))
    G.add(bamboo(0.86 + 0.06, fr, 12, nodes=(0.14, 0.40, 0.63, 0.905), top='node', rng=rng).move(0, fy, -0.06))
    slen = (fy + fr + 0.05 - ftip.y) / math.cos(math.radians(tilt))
    M = Matrix.Translation((0, fy + fr + 0.05, ftip.z + (fy + fr + 0.05 - ftip.y) * math.tan(math.radians(tilt)))) @ Matrix.Rotation(math.radians(90 + tilt), 4, X)
    G.add(bamboo(slen, sr, 10, nodes=(0.03, 0.24, 0.45), top='bore', cut=1.0, cut_dir=math.radians(90), bore=0.08, bottom='flat', rng=rng, ridge=0.07), M)
    feed = M @ Vector((0, -sr, slen - 2 * sr)); jz = (M @ Vector((0, 0, 0.05 + fr))).z
    for dz in (-0.029, 0.029): G.add(cord_band(fr * 1.01, 3, 0.0036, 10).move(0, fy, jz + dz))
    G.add(knot(0.008, 0.05, rng).move(0, fy - fr - 0.004, jz - 0.02))
    return dict(geo=G, ao_dist=0.35,
                children={'deer_scarer_arm': dict(geo=A, location=Vector((0, 0, PIV)), rotation_x=math.radians(REST))},
                empties={'deer_scarer_feed_tip': feed},
                notes='posts 0.18 apart on x. deer_scarer_arm: origin on the pivot axis (local x), tube along local z with the node-closed striking end at z = +0.20 '
                      'and the diagonally cut open end at z = -0.40; exported at its rest rotation about x (open end up, closed end on the stone). The page animates rotation.x.',
                extra=dict(pivot=[0, PIV, 0], pivot_axis=[1, 0, 0], arm_rest_rotation_x=math.radians(REST), arm_dump_rotation_x=math.radians(DUMP),
                           arm_open_end_local=[0, 0, -0.40], arm_closed_end_local=[0, 0, 0.20],
                           arm_mouth_at_rest=[round(mouth.x, 4), round(mouth.z, 4), round(-mouth.y, 4)],
                           strike_point=[round(strike.x, 4), round(strike.z, 4), round(-strike.y, 4)]))

# ------------------------------------------------------------------ 5. fence panel (kenninji-gaki)
def build_fence():
    G = Geo(); rng = random.Random(5); Wd, H, pr = 1.80, 1.75, 0.045
    x0, x1 = pr - 0.004, Wd - pr + 0.004; ns = 42; pitch = (x1 - x0) / ns
    xs = [x0]
    for k in range(ns): xs.append(xs[-1] + pitch * (1 + 0.16 * (rng.random() - 0.5)))
    xs = [x0 + (x - x0) * (x1 - x0) / (xs[-1] - x0) for x in xs]
    zrow = (-0.08, 0.09, H - 0.085, H - 0.035)       # below ground, clear of the first rail, just under the cap, inside the cap
    for k in range(ns):                                 # split-bamboo slats: flat arcs of four facets, edge to edge
        a, b = xs[k], xs[k + 1]; w = b - a; d = 0.010 + 0.005 * rng.random(); y0 = 0.003 * (rng.random() - 0.5); lean = 0.0015 * (rng.random() - 0.5)
        u0, v0 = rng.random() * 3, rng.random() * 3; rows = []; uv = []
        for z in zrow:
            xo = lean * z / H
            rows.append([(a + xo, y0, z), (a + w * 0.2 + xo, y0 - d * 0.72, z), (a + w * 0.5 + xo, y0 - d, z), (a + w * 0.8 + xo, y0 - d * 0.72, z), (b + xo, y0, z)])
            uv.append([(u0 + t * w * 1.15, v0 + z) for t in (0, 0.25, 0.5, 0.75, 1.0)])
        I = G.grid(rows, 'bamboo_dry', uv); G.tag('ao', 0.4, I[-1])
    G.grid([[(x1, 0.004, -0.08), (x0, 0.004, -0.08)], [(x1, 0.004, H - 0.035), (x0, 0.004, H - 0.035)]], 'bamboo_dry')     # closes the back
    def half_round(L, r, nseg, nf, rng):                # split culm along +x, round side toward -y
        g = Geo(); rows = []; uv = []; u0, v0 = rng.random() * 3, rng.random() * 3
        for i in range(nseg + 1):
            x = L * i / nseg
            rows.append([(x, -r * math.sin(math.pi * j / nf), -r * math.cos(math.pi * j / nf)) for j in range(nf + 1)])
            uv.append([(u0 + math.pi * r * j / nf, v0 + x) for j in range(nf + 1)])
        g.grid(rows, 'bamboo_dry', uv, flip=True)
        return g
    rails = (0.20, 0.62, 1.04, 1.46)
    for k, z in enumerate(rails):                       # four rails across the front, tied with cord
        rr = 0.021 + 0.002 * rng.random(); tiltz = 0.004 * (rng.random() - 0.5)
        G.add(half_round(x1 - x0 + 0.012, rr, 4, 4, rng).rot(Y, math.degrees(-tiltz / Wd)).move(x0 - 0.006, -0.012, z))
        for i in range(5):
            x = 0.20 + 0.35 * i + 0.03 * (rng.random() - 0.5) + (0.09 if k % 2 else 0.0)
            kn = Geo(); loop = [(-0.004 + 0.008 * t, -(rr + 0.002) * math.sin(a), -(rr + 0.002) * math.cos(a)) for a in (0.15, 1.0, math.pi / 2, math.pi - 1.0, math.pi - 0.15) for t in (0, 1)]
            kn.grid([loop[0::2], loop[1::2]], 'cord', flip=True)
            kn.add(lathe([(0, -0.008), (0.0075, 0.0), (0, 0.008)], 4, 'cord').rot(X, 90).move(0, -rr - 0.004, 0.002))
            for sgn in (-1, 1):
                tx = sgn * (0.016 + 0.01 * rng.random()); tz = 0.026 + 0.012 * rng.random()
                kn.grid([[(0, -rr - 0.006, 0.004), (sgn * 0.004, -rr - 0.007, 0.0)], [(tx, -rr - 0.011, tz), (tx + sgn * 0.004, -rr - 0.010, tz - 0.004)]], 'cord', flip=sgn < 0)
            G.add(kn.move(x, -0.012, z))
    cap = Geo(); rc = 0.040; u0 = rng.random()                                       # split-bamboo cap rail astride the top
    rows = [[(x, rc * math.sin(a) * 0.92, rc * math.cos(a)) for a in [math.radians(t) for t in (-100, -66, -33, 0, 33, 66, 100)]] for x in (0.0, 0.45, 0.9, 1.35, x1 - x0 + 0.01)]
    cap.grid(rows, 'bamboo_dry', [[(u0 + math.radians(t + 100) * rc, r[0][0]) for t in (-100, -66, -33, 0, 33, 66, 100)] for r in rows], flip=True)
    for x in (0.34, 0.86, 1.38):
        loop = [(x - x0 + 0.005 * t - 0.0025, (rc + 0.0025) * math.sin(a) * 0.92, (rc + 0.0025) * math.cos(a)) for a in [math.radians(q) for q in (-100, -50, 0, 50, 100)] for t in (-1, 1)]
        cap.grid([loop[0::2], loop[1::2]], 'cord', flip=True)
        cap.add(knot(0.008, 0.05, rng, droop=0.15).move(x - x0, -rc * 0.80, rc * 0.55))
    G.add(cap.move(x0 - 0.005, 0.0, H - rc))
    G.add(bamboo(1.90 + 0.08, pr, 10, nodes=(0.21, 0.56, 0.93, 1.30, 1.66, 1.966), mat='bamboo_dry', top='node', rng=rng, extra=0.5).move(0, 0, -0.08))   # post at the left edge
    return dict(geo=G, ao_dist=0.4, extra=dict(module_width=Wd, height=H, post_height=1.90, post_radius=pr), notes='module 1.80 wide; the post is centred on x = 0 (the next module\'s post closes this one at x = 1.80), slats and post run 0.08 below the origin '
                'so uneven ground does not show a gap; rails, knots and the cap face +z; a flat quad closes the back')

# ------------------------------------------------------------------ 6. veranda (engawa)
def build_veranda():
    G = Geo(); rng = random.Random(6); V = plan.VERANDA
    xa, xb, depth, top = V['xmin'], V['xmax'], V['depth'], V['height']; Lx = xb - xa; xm = (xa + xb) / 2
    edge_d, edge_h, bt = 0.14, 0.15, 0.032
    # the edge beam along the garden side
    G.add(beam(Lx, edge_d, edge_h, X, 0.007, (16, 1, 1), 'wood', rng).move(xm, -edge_d / 2, top - edge_h / 2))
    # boards along x: separate planks, butt joints staggered, each a little high, low or tilted
    rows_n = 18; bw = (depth - edge_d) / rows_n; gap = 0.004; zb = top - bt
    for r in range(rows_n):
        ya = -edge_d - r * bw - gap / 2; yb = ya - bw + gap
        x = xa; first = True
        while x < xb - 1e-6:
            ln = rng.uniform(2.6, 4.4) * (rng.uniform(0.3, 0.9) if first else 1.0); first = False
            xe = min(x + ln, xb)
            if xb - xe < 0.9: xe = xb
            dz = rng.uniform(-0.0016, 0.0012); tilt = rng.uniform(-0.004, 0.004); c = 0.003
            prof = [(ya, zb), (ya, top - c), (ya - c, top), (yb + c, top), (yb, top - c), (yb, zb)]
            nseg = max(2, int(round((xe - x) / 1.1))); xs = [lerp(x + 0.001, xe - 0.001, i / nseg) for i in range(nseg + 1)]
            b = Geo(); ph = rng.random() * 10
            zz = lambda xx, y, z: z + (dz + tilt * (y - (ya + yb) / 2) + 0.0008 * math.sin(xx * 1.7 + ph) if z > zb else 0.0)
            I = b.grid([[(xx, y, zz(xx, y, z)) for xx in xs] for y, z in prof], 'wood', flip=True)
            b.tag('ao', 0.05, I[0] + I[-1])
            b.face([b.vert((xs[0], y, zz(xs[0], y, z))) for y, z in prof][::-1], 'wood'); b.face([b.vert((xs[-1], y, zz(xs[-1], y, z))) for y, z in prof], 'wood')
            b.tag('ao', 0.05, [len(b.v) - 12, len(b.v) - 7, len(b.v) - 6, len(b.v) - 1])
            G.add(b.uv_grain(X, (rng.random() * 4, rng.random() * 4)))
            x = xe
    # under the boards: darkness seen through the gaps, and the underside of the floor
    g = Geo(); g.grid([[(xa, -depth, zb + 0.001), (xb, -depth, zb + 0.001)], [(xa, -edge_d, zb + 0.001), (xb, -edge_d, zb + 0.001)]], 'wood'); G.add(g.tag('ao', 0.03).uv_grain(X))
    g = Geo(); g.grid([[(lerp(xa, xb, i / 8), lerp(-edge_d, -depth, j / 3), zb - 0.004) for i in range(9)] for j in range(4)], 'wood'); G.add(g.uv_grain(X))
    g = Geo(); g.grid([[(lerp(xa, xb, i / 8), -depth, z) for i in range(9)] for z in (zb, 0.25, -0.05)], 'stone_dark'); G.add(g)               # the house's footing behind
    # short posts on foundation stones under the edge, a bearer and posts further in
    def footing(x, y, seed, big=True):
        s = stone(0.34 if big else 0.28, 0.30 if big else 0.26, 0.20, 0.07, (2, 2, 1) if big else (1, 1, 1), seed, lump=0.022, rough=0.004, flat_top=0.7)
        G.add(s.rot(Z, rng.random() * 360).move(x, y, 0.10 - max(p.z for p in s.v)))
    tall = (xa + 0.06, 1.0, xb - 0.06)
    for k, x in enumerate((-4.25, -2.5, -0.75, 2.75, 4.5, 6.25)):
        G.add(beam(0.11, 0.11, top - edge_h - 0.10 + 0.004, Z, 0.005, (1, 1, 2), 'wood', rng).move(x, -edge_d / 2, (top - edge_h + 0.10) / 2)); footing(x, -edge_d / 2, 80 + k)
    G.add(beam(Lx - 0.1, 0.10, 0.11, X, 0.005, (8, 1, 1), 'wood', rng).move(xm, -1.70, zb - 0.004 - 0.055))
    for k, x in enumerate((-5.5, -2.2, 1.0, 4.3, 7.5)):
        G.add(beam(0.10, 0.10, zb - 0.114 - 0.09, Z, 0.005, (1, 1, 1), 'wood', rng).move(x, -1.70, (zb - 0.114 + 0.09) / 2)); footing(x, -1.70, 90 + k, False)
    # three slender posts from their stones to the eave beam
    for k, x in enumerate(tall):
        G.add(beam(0.12, 0.12, 2.50 - 0.10 + 0.002, Z, 0.006, (1, 1, 9), 'wood', rng).move(x, -edge_d / 2, (2.50 + 0.10) / 2)); footing(x, -edge_d / 2, 100 + k)
    eo = 0.22                                           # how far the eave runs past the deck at each end
    G.add(beam(Lx + 2 * eo, 0.13, 0.25, X, 0.007, (16, 1, 1), 'wood', rng).move(xm, -edge_d / 2, 2.625))
    # the eave from below: rafters, sheathing boards, a lip board, and the first course of tiles
    tanp = 0.27; pitch = math.atan(tanp); cp, sp = math.cos(pitch), math.sin(pitch)
    ts = Vector((0, cp, -sp)); nsl = Vector((0, sp, cp))                      # down the slope toward the garden; out of the roof
    zr = lambda y: 2.50 + (0.90 - y) * tanp                                   # underside of the rafters
    base = lambda y: Vector((0, y, zr(y)))
    rw, rh, yt = 0.048, 0.062, 0.80; nraf = 33; stations = (yt, 0.03, -0.17, -1.65, -depth)
    xr = [lerp(xa - eo + 0.04, xb + eo - 0.04, k / (nraf - 1)) for k in range(nraf)]
    for x in xr:
        c = 0.004; prof = [(-rw / 2, rh), (-rw / 2, c), (-rw / 2 + c, 0), (rw / 2 - c, 0), (rw / 2, c), (rw / 2, rh)]
        r = Geo(); r.grid([[base(y) + X * (x + a) + nsl * d for y in stations] for a, d in prof], 'wood', flip=True)
        r.face([r.vert(base(yt) + X * (x + a) + nsl * d) for a, d in prof][::-1], 'wood')
        G.add(r.uv_grain(ts, (rng.random() * 4, rng.random() * 4)))
    sh = Geo(); cols = [xa - eo]
    for a, b in zip(xr, xr[1:]): cols += [a, (a + b) / 2]
    cols += [xr[-1], xb + eo]
    sh.grid([[base(y) + X * x + nsl * rh for x in cols] for y in (yt + 0.02,) + stations[1:]], 'wood')
    G.add(sh.uv_grain(X, (0.3, 0.7)))
    lip = beam(Lx + 2 * eo, 0.11, 0.036, X, 0.004, (16, 1, 1), 'wood', rng)                                                # lip board on the rafter ends
    Mr = Matrix.Rotation(-pitch, 4, X)
    G.add(lip.xf(Matrix.Translation(base(0.857) + X * xm + nsl * (rh + 0.018) - ts * 0.055) @ Mr))
    tb = rh + 0.036 + 0.004                                                    # tiles sit on the lip board
    y_front = 0.860; tp = 0.265; nt = int(round((Lx + 2 * eo) / tp)); tp = (Lx + 2 * eo) / nt
    wave = [(0.0, 0.013), (0.17, 0.002), (0.40, 0.001), (0.60, 0.015), (0.73, 0.043), (0.88, 0.041)]
    tiles = Geo(); top_rows = [[], []]
    front = base(y_front); back = base(-depth)
    for k in range(nt + 1):
        for u, hgt in (wave if k < nt else wave[:1]):
            x = xa - eo + (k + u) * tp
            top_rows[0].append(front + X * x + nsl * (tb + 0.018 + hgt)); top_rows[1].append(back + X * x + nsl * (tb + 0.018 + hgt))
    tiles.grid(top_rows, 'rooftile', flip=True)
    for k in range(nt):                                                         # eave-end tiles: a pendant under each pan, a disc on each roll
        xk = xa - eo + k * tp
        pan = wave + [(1.0, wave[0][1])]
        tiles.grid([[front + X * (xk + u * tp) + nsl * (tb + 0.018 + h) + ts * 0.002 for u, h in pan], [front + X * (xk + u * tp) + nsl * (tb - 0.030 + 0.004 * math.sin(u * 5.2)) + ts * 0.004 for u, h in pan]], 'rooftile')
        cx = xk + 0.80 * tp; cz = tb + 0.018; rd = 0.046
        ctr = front + X * cx + nsl * cz + ts * 0.014; ring = [front + X * (cx + rd * math.cos(a)) + nsl * (cz + rd * math.sin(a)) + ts * 0.003 for a in [TAU * j / 8 for j in range(8)]]
        I = tiles.grid([ring], 'rooftile'); c = tiles.vert(ctr); tiles.quads([I[0], [c] * 8], 'rooftile', wrap=True, flip=True)
    tiles.grid([[front + X * (xa - eo) + nsl * tb, front + X * (xb + eo) + nsl * tb], [front - ts * 0.06 + X * (xa - eo) + nsl * tb, front - ts * 0.06 + X * (xb + eo) + nsl * tb]], 'rooftile')   # under the overhang
    G.add(tiles)
    sl = (y_front + depth) / cp; mid = base((y_front - depth) / 2)                 # barge boards close the roof at each end
    for sgn, x in ((-1, xa - eo - 0.013), (1, xb + eo + 0.013)):
        bb = beam(sl + 0.02, 0.026, tb + 0.05, X, 0.004, (4, 1, 1), 'wood', rng)
        Mb = Matrix((( 0, 1, 0, 0), (-ts.y, 0, nsl.y, 0), (-ts.z, 0, nsl.z, 0), (0, 0, 0, 1)))
        G.add(bb.xf(Matrix.Translation(mid + X * x + nsl * ((tb + 0.05) / 2 - 0.012)) @ Mb))
    # the stepping-off stone (kutsunugi-ishi)
    ks = stone(1.40, 0.68, 0.36, 0.08, (10, 5, 2), 113, lump=0.034, rough=0.006, flat_top=0.93, cuts=9, taper=0.17, wob=0.11, shave=0.74)
    G.add(ks.move(1.0, 0.40, 0.30 - max(p.z for p in ks.v)))
    return dict(geo=G, ao_dist=1.4, notes='origin at plan x = 0 on the ground at the deck\'s garden-side edge; deck x %.1f..%.1f, z 0..%.1f, top at y = %.2f; posts at x = %.2f, %.2f, %.2f '
                '(the end ones set in by half their width); eave beam y 2.50..2.75; rafter undersides run from y = 2.53 at their tips (z = -0.80, tiles to -0.90) up to y = %.2f over the back of the deck '
                'at 15 degrees, so the roof covers the whole deck; a dark footing wall closes the space under the back of the deck' % (xa, xb, depth, top, tall[0], tall[1], tall[2], zr(-depth)),
                extra=dict(deck=dict(xmin=xa, xmax=xb, zmin=0.0, zmax=depth, top=top), posts_x=list(tall), eave_lip=dict(z=-0.90, y_underside=round(zr(0.86), 3)), roof_pitch_deg=round(math.degrees(pitch), 2),
                           step_stone=dict(x=1.0, z=-0.40, top=0.30, size=[1.3, 0.30, 0.6])))

# ------------------------------------------------------------------ 7. koi
def build_koi():
    G = Geo(); L, Lb = 0.55, 0.440; zn = L / 2          # three.js axes here: nose at z = +L/2; converted at the end
    S = [0.0, 0.03, 0.08, 0.15, 0.24, 0.36, 0.50, 0.64, 0.78, 0.90, 1.0]
    hh = curve(S, [0.005, 0.024, 0.037, 0.048, 0.057, 0.062, 0.057, 0.046, 0.033, 0.025, 0.022])
    hw = curve(S, [0.005, 0.021, 0.032, 0.041, 0.047, 0.049, 0.043, 0.031, 0.019, 0.011, 0.0065])
    cy = curve(S, [-0.010, -0.007, -0.003, 0.0, 0.001, 0.0, 0.0, 0.002, 0.004, 0.005, 0.005])
    n = 18; rings = 28
    def sect(s, th):
        c, sn = math.cos(th), math.sin(th)
        x = hw(s) * sn * (1 - 0.16 * max(0.0, -c) ** 2 + 0.05 * max(0.0, c) * abs(sn))
        y = cy(s) - hh(s) * c * (1.0 if c > 0 else 1.0)
        gill = 1 + 0.035 * math.exp(-((s - 0.215) / 0.012) ** 2) * abs(sn) ** 0.5 - 0.02 * math.exp(-((s - 0.245) / 0.012) ** 2) * abs(sn) ** 0.5
        return Vector((x * gill, cy(s) + (y - cy(s)) * (1 + (gill - 1) * 0.5), zn - s * Lb))
    ss = [0.012 + (1 - 0.012) * (i / (rings - 1)) ** 1.08 for i in range(rings)]
    body = Geo(); I = [[body.vert((0, cy(0) - 0.001, zn))] * n]; uv = [[(0.0, j / n) for j in range(n + 1)]]
    for s in ss:
        I.append([body.vert(sect(s, TAU * j / n)) for j in range(n)]); uv.append([(s * Lb / L, j / n) for j in range(n + 1)])
    I.append([body.vert((0, cy(1), zn - Lb - 0.004))] * n); uv.append([((Lb + 0.004) / L, j / n) for j in range(n + 1)])
    body.quads(I, 'koi', uv, wrap=True, flip=True)
    G.add(body)
    def fin(P, v):                                       # a thin sheet; u continues the body's, v is where it is rooted
        g = Geo(); g.grid(P, 'koi', [[((zn - p.z) / L, v) for p in row] for row in P]); return g.tag('fin', 1.0)
    # tail: forked, lobes rounded, in the median plane
    zr = zn - Lb + 0.022; root = Vector((0, cy(1.0), zr)); nb, na = 11, 5
    lobe = lambda b: (0.60 + 0.40 * abs(b) ** 1.25) * (1 - 0.30 * smooth((abs(b) - 0.72) / 0.28) ** 2)
    ang = lambda b: math.radians(41) * b + math.radians(2)
    D = (L / 2 + zr) / max(lobe(b) * math.cos(ang(b)) for b in [k / 50 - 1 for k in range(101)])
    rows = []
    for a in range(na):
        t = a / (na - 1); row = []
        for k in range(nb):
            b = 2 * k / (nb - 1) - 1; d = D * lobe(b) * t ** 0.92
            y0 = b * hh(0.96) * 0.9 * (1 - t) ** 1.5
            row.append(Vector((0.0025 * math.sin(b * 2.6) * t, root.y + y0 + math.sin(ang(b)) * d, zr - math.cos(ang(b)) * d)))
        rows.append(row)
    tail = Geo(); tail.grid(rows, 'koi', [[((zn - p.z) / L, 0.5 * k / (nb - 1)) for k, p in enumerate(row)] for row in rows]); G.add(tail.tag('fin', 1.0))
    # dorsal: long, tallest toward the front, sweeping back
    cols = 10; s0, s1 = 0.355, 0.735; rows = [[], [], []]
    for k in range(cols):
        q = k / (cols - 1); s = lerp(s0, s1, q)
        h = 0.034 * ((q / 0.16) ** 0.6 if q < 0.16 else 1 - 0.66 * ((q - 0.16) / 0.84) ** 0.75)
        basep = Vector((0, cy(s) + hh(s) - 0.004, zn - s * Lb))
        for a in range(3):
            t = a / 2
            rows[a].append(basep + Vector((0.002 * math.sin(q * 9) * t, (h + 0.004) * t, -(0.020 + 0.012 * q) * t ** 1.3)))
    G.add(fin(rows, 0.5))
    # anal fin
    rows = [[], [], []]
    for k in range(4):
        q = k / 3; s = lerp(0.725, 0.815, q); h = 0.034 * (1 - q) ** 0.7 * (0.35 + 0.65 * min(1.0, q * 4 + 0.5))
        basep = Vector((0, cy(s) - hh(s) + 0.004, zn - s * Lb))
        for a in range(3): rows[a].append(basep + Vector((0, -(h + 0.004) * a / 2, -0.018 * (a / 2) ** 1.2)))
    G.add(fin(rows, 0.0).flip())
    # paired fins: broad rounded fans, pectorals low behind the gill covers, pelvics under the belly
    def fan(s, th, lead, trail, length, root_w, cols=5, rows_n=4, v=0.2):
        out = []
        for sgn in (1, -1):
            base = sect(s, th if sgn > 0 else TAU - th); base.x -= sgn * 0.003
            a = Vector((lead[0] * sgn, lead[1], lead[2])).normalized(); b = Vector((trail[0] * sgn, trail[1], trail[2])).normalized()
            P = []
            for r in range(rows_n):
                t = r / (rows_n - 1); row = []
                for c in range(cols):
                    q = c / (cols - 1); d = a.slerp(b, q); ln = length * (0.72 + 0.28 * math.sin(math.pi * q ** 0.8)) * (1 - 0.25 * q)
                    p = base + Vector((0, 0, -root_w * q)) * (1 - t) + d * ln * t ** 0.9
                    p.y -= 0.004 * math.sin(math.pi * t) * (1 - q)
                    row.append(p)
                P.append(row)
            g = fin(P, v if sgn > 0 else 1 - v)
            out.append(g if sgn > 0 else g.flip())
        return out
    for g in fan(0.262, math.radians(58), (0.92, -0.22, -0.32), (0.34, -0.20, -0.92), 0.100, 0.018, 7, 4, 0.16): G.add(g)
    for g in fan(0.53, math.radians(24), (0.62, -0.62, -0.48), (0.10, -0.34, -0.94), 0.050, 0.012, 4, 3, 0.07): G.add(g)
    # eyes (dark through the vertex colour) and two short barbels
    for sgn in (1, -1):
        th = math.radians(108); s = 0.088; c = sect(s, th if sgn > 0 else TAU - th)
        nrm = (sect(s, (th if sgn > 0 else TAU - th)) - Vector((0, cy(s), zn - s * Lb))).normalized(); nrm = (nrm + Vector((0, 0, 0.35))).normalized()
        a = nrm.orthogonal().normalized(); b = nrm.cross(a); e = Geo(); R = 0.0085
        I = [[e.vert(c + (a * math.cos(TAU * j / 8) + b * math.sin(TAU * j / 8)) * R * k + nrm * h) for j in range(8)] for k, h in ((1.0, -0.001), (0.72, 0.0026), (0.38, 0.0042))]
        cc = e.vert(c + nrm * 0.0047); e.quads(I + [[cc] * 8], 'koi', [[(s * Lb / L, 0.3 if sgn > 0 else 0.7)] * 9] * 4, wrap=True)
        e.tag('ao', 0.55, I[0]); e.tag('ao', 0.04, I[1] + I[2] + [cc]); G.add(e)
        m = sect(0.02, math.radians(40) if sgn > 0 else TAU - math.radians(40))
        bb = tube([m, m + Vector((sgn * 0.006, -0.008, -0.004)), m + Vector((sgn * 0.009, -0.016, -0.012))], [0.0016, 0.0013, 0.0006], 3, 'koi', caps=False)
        bb.uv = [[(0.02, 0.1 if sgn > 0 else 0.9)] * len(f) for f in bb.f]; G.add(bb)
    G.xf(Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))))               # three.js (x, y, z) -> Blender (x, -z, y)
    return dict(geo=G, ao_dist=0.12, ground=None, weighted=False, double_sided=True,
                notes='0.55 long, nose at z = +0.275, tail tip at z = -0.275, origin mid-length on the body axis; %d rings along the body. UV u = (0.275 - z) / 0.55 for every vertex; '
                      'v round the body (0.5 dorsal line, 0/1 belly seam); a fin keeps the v of its root (tail: 0.5 top edge to 0 bottom edge). _FIN = 1 on fins (single sheets: draw double-sided), 0 on the body, '
                      'eyes and barbels. The eyes are small domes darkened through Col.' % (rings + 2))

# ------------------------------------------------------------------ 8. water lily: pad and flower
def build_lily_pad():
    G = Geo(); R = 0.11; n = 36; notch = math.radians(9)
    rr = (0.10, 0.30, 0.52, 0.72, 0.88, 0.97, 1.0)
    c = G.vert((0, 0, 0.0030)); I = [[c] * (n + 1)]
    for f in rr:
        row = []
        for j in range(n + 1):
            q = j / n; a = -math.pi / 2 + notch + (TAU - 2 * notch) * q          # the notch opens toward the front (-Y)
            edge = min(q, 1 - q) * n                                              # columns from the notch
            rad = R * f * (1 + 0.022 * math.sin(3 * a + 1.0) * f + 0.014 * math.sin(7 * a + 2.0) * f) * (1 - 0.10 * f * f * max(0.0, 1 - edge / 2.2) ** 2)
            vein = 0.0017 * (1 if j % 2 == 0 else -1) * max(0.0, math.sin(math.pi * min(f * 1.15, 1.0))) ** 0.8
            z = 0.0030 + vein - 0.0012 * f + 0.0045 * f ** 5 + 0.0020 * f ** 3 * math.sin(5 * a + 0.7) + 0.0012 * f ** 3 * math.sin(11 * a)
            row.append(G.vert((rad * math.cos(a), rad * math.sin(a), max(z, 0.0012))))
        I.append(row)
    G.quads(I, 'lily', flip=True)
    D = 2 * R
    G.uv = [[(G.v[i].x / D + 0.5, G.v[i].y / D + 0.5) for i in f] for f in G.f]
    return dict(geo=G, ao_dist=0.05, ground=None, weighted=False, notes='0.22 across, single sheet facing up, 1 to 7 mm above the origin plane (water level); radial notch toward +z; UV = (x, -z) / 0.22 + 0.5')

def build_lily_flower():
    G = Geo(); rng = random.Random(8)
    def petal(length, width, elev, curl, r0, z0, cup, twist):
        rows = []; na = 5; cs = (-1.0, -0.5, 0.0, 0.5, 1.0)
        for i in range(na):
            t = i / (na - 1); w = width * (math.sin(math.pi * min(t * 0.60 + 0.10, 1.0)) ** 0.75) * (1 - t ** 4.0) + 0.0002
            r, z = r0, z0                                 # integrate the midrib: it leaves at `elev` and curls upward
            for k in range(20):
                a = math.radians(elev + curl * (t * (k + 0.5) / 20) ** 1.4)
                r += length * t / 20 * math.cos(a); z += length * t / 20 * math.sin(a)
            a = math.radians(elev + curl * t ** 1.4); up = Vector((-math.sin(a), 0, math.cos(a)))
            rows.append([Vector((r, c * w / 2, z)) + up * (cup * w * c * c * (1 - 0.6 * t)) for c in cs])
        g = Geo(); I = [[g.vert(p) for p in row] for row in rows[:-1]]; tipv = g.vert(rows[-1][2]); I.append([tipv] * len(cs))
        g.quads(I, 'flower', [[(0.5 + c * 0.5 * (1 - i / (na - 1)), i / (na - 1)) for c in cs] for i in range(na)], flip=True)
        return g.rot(X, twist)
    whorls = ((9, 0.057, 0.026, 10, 22, 0.006, 0.004, 0.40, 0.0), (9, 0.049, 0.023, 30, 24, 0.007, 0.007, 0.45, 0.5), (7, 0.037, 0.018, 50, 24, 0.010, 0.010, 0.50, 0.25))
    for cnt, ln, wd, el, cu, r0, z0, cup, ph in whorls:
        for k in range(cnt):
            a = 360.0 * (k + ph) / cnt + rng.uniform(-5, 5)
            G.add(petal(ln * rng.uniform(0.93, 1.05), wd, el + rng.uniform(-4, 4), cu, r0, z0, cup, rng.uniform(-6, 6)).rot(Z, a))
    # the yellow heart: a low dome with a ring of stamens
    c = lathe([(0.0125, 0.008), (0.0120, 0.016), (0.0075, 0.021), (0, 0.022)], 8, 'flower')
    for k in range(11):
        a = TAU * k / 11; d = Vector((math.cos(a), math.sin(a), 0)); b = d * 0.0105 + Z * 0.015; tip = d * (0.0150 + 0.002 * rng.random()) + Z * (0.0255 + 0.003 * rng.random())
        c.add(tube([b, tip], [0.0026, 0.0011], 3, 'flower', caps=False))
    G.add(c.tag('tint', (1.0, 0.74, 0.10)))
    G.add(lathe([(0, 0.0), (0.012, 0.003), (0.011, 0.009)], 8, 'flower').tag('tint', (0.75, 0.80, 0.45)))           # the base under the petals
    return dict(geo=G, ao_dist=0.05, ground=None, weighted=False, double_sided=True, ao_floor=0.45,
                notes='0.11 across, origin at its base; 25 pointed petals in three whorls, single sheets whose upper side faces the heart (draw double-sided); Col carries the yellow of the heart (and occlusion on the petals)')

# ------------------------------------------------------------------ 9. stone post
def build_stone_post():
    prof = [(0.127 * 1.03, -0.03), (0.127 * 1.015, 0.03), (0.127, 0.22), (0.127 * 0.985, 0.462), (0.118, 0.476), (0.062, 0.520), (0.018, 0.546), (0, 0.550)]
    g = prism(4, prof, 'granite', mids=(0.33, 0.67), e=0.016, rot=math.radians(45))
    g.warp(lambda p: p + vnoise(p, 7.0, 12) * 0.004 + vnoise(p, 22.0, 13) * 0.0018 + Vector((0.012 * p.z / 0.55, -0.006 * p.z / 0.55, 0)))
    return dict(geo=g, ao_dist=0.4, notes='0.18 square, 0.55 tall, pyramidal top; leans a touch; runs 0.03 below the origin')

# ------------------------------------------------------------------ the list
PROPS = [('lantern', build_lantern, 9000), ('bridge', build_bridge, 3000), ('basin', build_basin, 6000), ('deer_scarer', build_deer_scarer, 4000),
         ('fence_panel', build_fence, 2500), ('veranda', build_veranda, 14000), ('koi', build_koi, 1800), ('lily_pad', build_lily_pad, 500),
         ('lily_flower', build_lily_flower, 900), ('stone_post', build_stone_post, 300)]
MATS = dict(   # name: (placeholder colour, roughness, metallic, single-sided)
    granite=((0.43, 0.42, 0.40), 0.85, 0, True), stone_dark=((0.14, 0.14, 0.15), 0.8, 0, True), wood=((0.36, 0.22, 0.12), 0.7, 0, True),
    bamboo=((0.30, 0.42, 0.14), 0.45, 0, True), bamboo_dry=((0.62, 0.49, 0.27), 0.55, 0, True), cord=((0.025, 0.022, 0.02), 0.9, 0, True),
    plaster=((0.85, 0.82, 0.75), 0.9, 0, True), rooftile=((0.10, 0.11, 0.125), 0.45, 0, True), paper=((0.95, 0.86, 0.66), 0.9, 0, True),
    copper=((0.72, 0.43, 0.25), 0.4, 1, True), koi=((0.92, 0.42, 0.14), 0.35, 0, False), lily=((0.13, 0.33, 0.10), 0.4, 0, False),
    flower=((0.97, 0.80, 0.86), 0.5, 0, False))

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.seed = 0; scene.cycles.use_animated_seed = False
world = bpy.data.worlds.new('daylight'); scene.world = world
col_props = bpy.data.collections.new('props'); scene.collection.children.link(col_props)
col_stage = bpy.data.collections.new('stage'); scene.collection.children.link(col_stage)

def sock(sockets, ident):                               # Mix nodes have several sockets of the same name: pick by identifier
    return next(x for x in sockets if x.identifier == ident)
def principled(m, rgb, rough, metal=0.0):
    m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); o.location = (300, 0)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled'); b.location = (0, 0)
    b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    nt.links.new(b.outputs['BSDF'], o.inputs['Surface']); return b

def material(name):
    m = bpy.data.materials.get(name)
    if m: return m
    rgb, rough, metal, single = MATS[name]
    m = bpy.data.materials.new(name); m.use_backface_culling = single; m.diffuse_color = (*rgb, 1)
    principled(m, rgb, rough, metal); return m

def make_object(name, g, coll, weighted=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in g.v], [], g.f)
    used = [m for m in MATS if m in set(g.m)]; slot = {m: i for i, m in enumerate(used)}
    for m in used: me.materials.append(material(m))
    me.polygons.foreach_set('material_index', [slot[m] for m in g.m])
    me.polygons.foreach_set('use_smooth', [True] * len(g.f))
    FN = g.fnormals(); uvs = []
    for k, f in enumerate(g.f):
        if g.uv[k]: uvs += [c for t in g.uv[k] for c in t]; continue
        a = int(np.argmax(np.abs(FN[k]))); b, c = ((1, 2), (0, 2), (0, 1))[a]               # box projection, metres
        for i in f: uvs += [g.v[i][b], g.v[i][c]]
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uvs)
    me.update()
    if weighted: me.normals_split_custom_set_from_vertices(g.vnormals().tolist())
    if 'fin' in g.a:
        fin = np.zeros(len(g.v), np.float32)
        for i, x in g.a['fin'].items(): fin[i] = x
        me.attributes.new('_FIN', 'FLOAT', 'POINT').data.foreach_set('value', fin)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    return ob

ground = bpy.data.objects.new('ground', bpy.data.meshes.new('ground')); col_stage.objects.link(ground)
ground.data.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
ground.data.materials.append(bpy.data.materials.new('stage_ground'))

def show_only(obs, ground_z):
    for o in scene.objects: o.hide_render = o not in obs and o is not ground and o.type == 'MESH'
    ground.hide_render = ground_z is None
    if ground_z is not None: ground.location = (0, 0, ground_z)

def bake_ao(ob, g, dist, floor=0.0):
    """Cycles ambient occlusion per face corner, averaged to the vertices without the corners that are buried
    (inside another part, or under the ground): those take the value of their neighbours instead."""
    me = ob.data
    tmp = me.color_attributes.new('bake', 'FLOAT_COLOR', 'CORNER'); me.color_attributes.active_color = tmp
    world.light_settings.distance = dist
    for o in scene.objects: o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.bake(type='AO')
    nv = len(me.vertices)
    c = np.empty(len(me.loops) * 4, np.float32); tmp.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, 0].astype(np.float64)
    vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
    live = c > 0.004
    n = np.bincount(vi, live, nv); ao = np.where(n > 0, np.bincount(vi, c * live, nv) / np.maximum(n, 1), -1.0)
    e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get('vertices', e); e = e.reshape(-1, 2)
    for it in range(16):
        bad = ao < 0
        if not bad.any(): break
        acc = np.zeros(nv); cnt = np.zeros(nv)
        for a, b in ((e[:, 0], e[:, 1]), (e[:, 1], e[:, 0])):
            m = bad[a] & ~bad[b]; np.add.at(acc, a[m], ao[b[m]]); np.add.at(cnt, a[m], 1)
        upd = bad & (cnt > 0); ao[upd] = acc[upd] / cnt[upd] * 0.92
    ao[ao < 0] = 0.3
    ao = floor + (1 - floor) * np.clip(ao, 0, 1)
    rgb = np.repeat(ao[:, None], 3, 1)
    for i, x in g.a.get('ao', {}).items(): rgb[i] = x
    for i, t in g.a.get('tint', {}).items(): rgb[i] *= t
    me.color_attributes.remove(tmp)
    col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    col.data.foreach_set('color', np.concatenate([rgb, np.ones((nv, 1))], 1).astype(np.float32).ravel())
    me.color_attributes.active_color = col; me.color_attributes.render_color_index = me.color_attributes.find('Col')
    return float(ao.min()), float(ao.mean())

# ------------------------------------------------------------------ build and bake
scene.cycles.device = 'CPU'; scene.cycles.samples = 96
scene.render.bake.target = 'VERTEX_COLORS'
built = []
for name, fn, budget in PROPS:
    if ONLY and name not in ONLY: continue
    d = fn(); g = d['geo']
    coll = bpy.data.collections.new(name); col_props.children.link(coll)
    ob = make_object(name, g, coll, d.get('weighted', True)); d['object'] = ob; d['budget'] = budget; d['name'] = name
    kids = []
    for cname, cd in d.get('children', {}).items():
        co = make_object(cname, cd['geo'], coll, d.get('weighted', True)); co.parent = ob
        co.location = cd['location']; co.rotation_euler = (cd.get('rotation_x', 0.0), 0, 0); cd['object'] = co; kids.append(co)
    for ename, p in d.get('empties', {}).items():
        e = bpy.data.objects.new(ename, None); e.empty_display_type = 'PLAIN_AXES'; e.empty_display_size = 0.05; coll.objects.link(e); e.parent = ob; e.location = p
    bpy.context.view_layer.update()
    show_only([ob] + kids, d.get('ground', 0.0))
    stats = [bake_ao(ob, g, d['ao_dist'], d.get('ao_floor', 0.0))]
    for cname, cd in d.get('children', {}).items(): stats.append(bake_ao(cd['object'], cd['geo'], d['ao_dist']))
    d['tris'] = g.tris() + sum(cd['geo'].tris() for cd in d.get('children', {}).values())
    log('%-12s %5d tris (budget %5d)  %5d verts  ao min %.2f mean %.2f' % (name, d['tris'], budget, len(g.v), stats[0][0], stats[0][1]))
    built.append(d)
over = [d['name'] for d in built if d['tris'] > d['budget']]
if over: raise SystemExit('over the triangle budget: ' + ', '.join(over))

# ------------------------------------------------------------------ export
GLTF_ARGS = dict(export_format='GLB', use_selection=True, export_yup=True, export_apply=False,
                 export_materials='EXPORT', export_image_format='NONE',
                 export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True,
                 export_attributes=True, export_normals=True, export_texcoords=True, export_tangents=False,
                 export_animations=False, export_skins=False, export_morph=False, export_cameras=False, export_lights=False, export_extras=False)
def yup(p): return [round(p[0], 5) + 0.0, round(p[2], 5) + 0.0, round(-p[1], 5) + 0.0]            # Blender -> exported axes
def bbox(obs):
    P = np.concatenate([np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices]) for o in obs])
    lo, hi = P.min(0), P.max(0)
    return dict(min=[round(lo[0], 4), round(lo[2], 4), round(-hi[1], 4)], max=[round(hi[0], 4), round(hi[2], 4), round(-lo[1], 4)])
if not ONLY:
    os.makedirs(OUT, exist_ok=True)
    sel = set(col_props.all_objects)
    for o in scene.objects: o.hide_render = False; o.select_set(o in sel)
    glb = os.path.join(OUT, 'props.glb')
    bpy.ops.export_scene.gltf(filepath=glb, **GLTF_ARGS)
    data = open(glb, 'rb').read(); jl = struct.unpack('<I', data[12:16])[0]; gj = json.loads(data[20:20 + jl])
    info = dict(file='props.glb', bytes=len(data), units='metres', axes='x east, y up, z south (toward the viewer); every prop is modelled round its own origin, front toward +z',
                vertex_colour='COLOR_0 = ambient occlusion baked per prop (white where open), linear', uv='TEXCOORD_0 in metres: v along the grain for wood and along the culm for bamboo; box projection on stone',
                materials=sorted({m for d in built for m in d['geo'].m} | {m for d in built for cd in d.get('children', {}).values() for m in cd['geo'].m}),
                materials_unused=[m for m in MATS if not any(m in d['geo'].m for d in built)], materials_double_sided=[m for m in MATS if not MATS[m][3]], gltf_export=GLTF_ARGS, blender=bpy.app.version_string, props=[])
    for d in built:
        ob = d['object']; kids = [c['object'] for c in d.get('children', {}).values()]
        e = dict(name=d['name'], triangles=d['tris'], budget=d['budget'], vertices=len(ob.data.vertices) + sum(len(k.data.vertices) for k in kids), bbox=bbox([ob] + kids),
                 materials=[m.name for m in ob.data.materials], double_sided=bool(d.get('double_sided', False)), children=[], notes=d['notes'])
        for cname, cd in d.get('children', {}).items():
            e['children'].append(dict(name=cname, type='mesh', triangles=cd['geo'].tris(), position=yup(cd['location']), rotation_xyz=[round(cd.get('rotation_x', 0.0), 6), 0, 0],
                                      materials=[m.name for m in cd['object'].data.materials]))
        for ename, p in d.get('empties', {}).items(): e['children'].append(dict(name=ename, type='empty', position=yup(p), rotation_xyz=[0, 0, 0]))
        e.update(d.get('extra', {})); info['props'].append(e)
    json.dump(info, open(os.path.join(OUT, 'props.json'), 'w'), indent=1)
    log('wrote props.glb %d bytes (%d nodes, %d meshes, %d materials), props.json' % (len(data), len(gj['nodes']), len(gj['meshes']), len(gj['materials'])))

# ------------------------------------------------------------------ previews
def dress_materials():
    """placeholder looks for the previews and the .blend: slot colour x the baked vertex colour, a little surface noise"""
    for name in MATS:
        m = bpy.data.materials.get(name)
        if not m: continue
        nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); rgb = MATS[name][0]; koi = name == 'koi'
        at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'Col'; at.location = (-700, 100)
        tc = nt.nodes.new('ShaderNodeTexCoord'); tc.location = (-1100, -200)
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.location = (-900, -200); nz.inputs['Scale'].default_value = {'granite': 70, 'stone_dark': 45, 'koi': 9, 'rooftile': 30}.get(name, 25); nz.inputs['Detail'].default_value = 6
        nt.links.new(tc.outputs['Object'], nz.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeMapRange'); ramp.location = (-700, -200)
        ramp.inputs['From Min'].default_value = 0.47 if koi else 0.3; ramp.inputs['From Max'].default_value = 0.53 if koi else 0.7
        nt.links.new(nz.outputs[0], ramp.inputs['Value'])
        base = nt.nodes.new('ShaderNodeMix'); base.data_type = 'RGBA'; base.location = (-450, 250)
        sock(base.inputs, 'A_Color').default_value = (0.93, 0.92, 0.88, 1) if koi else (*[c * 0.82 for c in rgb], 1)
        sock(base.inputs, 'B_Color').default_value = (*[min(c * 1.12, 1) for c in rgb], 1)
        nt.links.new(ramp.outputs['Result'], sock(base.inputs, 'Factor_Float'))
        mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.location = (-230, 150); sock(mix.inputs, 'Factor_Float').default_value = 0.85
        nt.links.new(sock(base.outputs, 'Result_Color'), sock(mix.inputs, 'A_Color')); nt.links.new(at.outputs['Color'], sock(mix.inputs, 'B_Color'))
        nt.links.new(sock(mix.outputs, 'Result_Color'), b.inputs['Base Color'])
        if name == 'paper': b.inputs['Emission Color'].default_value = (1.0, 0.75, 0.4, 1); b.inputs['Emission Strength'].default_value = 0.35
        if name in ('granite', 'stone_dark'):
            bump = nt.nodes.new('ShaderNodeBump'); bump.location = (-230, -250); bump.inputs['Strength'].default_value = 0.2; bump.inputs['Distance'].default_value = 0.003
            nt.links.new(nz.outputs[0], bump.inputs['Height']); nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
        if FACES:
            geo = nt.nodes.new('ShaderNodeNewGeometry'); em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (1, 0, 1, 1); ms = nt.nodes.new('ShaderNodeMixShader')
            nt.links.new(geo.outputs['Backfacing'], ms.inputs[0]); nt.links.new(b.outputs['BSDF'], ms.inputs[1]); nt.links.new(em.outputs['Emission'], ms.inputs[2])
            nt.links.new(ms.outputs['Shader'], next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface'])
    principled(ground.data.materials[0], (0.42, 0.44, 0.40), 0.9)

def setup_stage():
    world.use_nodes = True; nt = world.node_tree; nt.nodes.clear()
    bg = nt.nodes.new('ShaderNodeBackground'); bg.inputs['Color'].default_value = (0.78, 0.86, 1.0, 1); bg.inputs['Strength'].default_value = 0.75
    nt.links.new(bg.outputs[0], nt.nodes.new('ShaderNodeOutputWorld').inputs['Surface'])
    sd = bpy.data.lights.new('sun', 'SUN'); sd.energy = 2.6; sd.angle = math.radians(4); sd.color = (1.0, 0.96, 0.9)
    sun = bpy.data.objects.new('sun', sd); col_stage.objects.link(sun)
    cd = bpy.data.cameras.new('camera'); cd.lens = 70; cd.clip_start = 0.01; cd.clip_end = 200
    cam = bpy.data.objects.new('camera', cd); col_stage.objects.link(cam); scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000; scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'; scene.view_settings.view_transform = 'Standard'; scene.view_settings.look = 'None'
    scene.render.film_transparent = False
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'METAL'; prefs.get_devices()
        for dv in prefs.devices: dv.use = dv.type == 'METAL'
        scene.cycles.device = 'GPU'
    except Exception as ex: log('no Metal, rendering on the CPU', ex)
    scene.cycles.samples = 48; scene.cycles.use_denoising = True; scene.cycles.max_bounces = 4; scene.render.use_persistent_data = True
    scene.render.use_stamp = True; scene.render.use_stamp_note = True; scene.render.stamp_font_size = 26; scene.render.use_stamp_labels = False
    for k in ('date', 'time', 'render_time', 'frame', 'frame_range', 'memory', 'hostname', 'camera', 'lens', 'scene', 'marker', 'filename', 'sequencer_strip'):
        if hasattr(scene.render, 'use_stamp_' + k): setattr(scene.render, 'use_stamp_' + k, False)
    scene.render.stamp_background = (0, 0, 0, 0.55); scene.render.stamp_foreground = (1, 1, 1, 1)
    return sun, cam

def aim(cam, sun, lo, hi, view, sun_dir, pad=1.06):
    lo, hi = Vector(lo), Vector(hi); c = (lo + hi) / 2
    fwd = -Vector(view).normalized(); right = fwd.cross(Z).normalized(); upv = right.cross(fwd)
    asp = scene.render.resolution_x / scene.render.resolution_y
    hx = math.atan(36 / 2 / cam.data.lens); hy = math.atan(math.tan(hx) / asp); D = 0.0
    for i in range(8):
        p = Vector((hi.x if i & 1 else lo.x, hi.y if i & 2 else lo.y, hi.z if i & 4 else lo.z)) - c
        D = max(D, abs(p.dot(right)) / math.tan(hx) - p.dot(fwd), abs(p.dot(upv)) / math.tan(hy) - p.dot(fwd))
    cam.location = c - fwd * D * pad; cam.rotation_euler = (-fwd).to_track_quat('Z', 'Y').to_euler()
    sun.rotation_euler = Vector(sun_dir).normalized().to_track_quat('Z', 'Y').to_euler()

VIEW = dict(veranda=((-0.62, 1.0, 0.26), (-0.45, 0.75, 0.8)), koi=((0.8, -0.75, 0.75), (-0.4, -0.5, 0.9)), lily_pad=((0.5, -1.0, 0.9), (-0.5, -0.4, 0.8)),
            lily_flower=((0.5, -1.0, 0.62), (-0.5, -0.4, 0.8)), bridge=((0.85, -1.0, 0.5), (-0.6, -0.5, 0.7)), fence_panel=((0.5, -1.0, 0.25), (-0.6, -0.7, 0.75)))
def render(path, note):
    scene.render.filepath = path; scene.render.stamp_note_text = note
    bpy.ops.render.render(write_still=True)

def load_px(path):
    im = bpy.data.images.load(path); w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1]
def save_px(a, path):
    im = bpy.data.images.new('sheet', a.shape[1], a.shape[0]); im.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel())
    im.filepath_raw = path; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
def sheet(paths, out, cols=4):
    tiles = []
    for p in paths:
        a = load_px(p); h, w = a.shape[:2]; tiles.append(a.reshape(h // 2, 2, w // 2, 2, 4).mean((1, 3)) if w > 800 else a)
    th, tw = tiles[0].shape[:2]; rows = -(-len(tiles) // cols)
    S = np.zeros((rows * th, cols * tw, 4), np.float32); S[..., :3] = 0.1; S[..., 3] = 1
    for k, t in enumerate(tiles): S[(k // cols) * th:(k // cols + 1) * th, (k % cols) * tw:(k % cols + 1) * tw] = t
    save_px(S, out)

if not NO_PREVIEW:
    os.makedirs(CACHE, exist_ok=True)
    pdir = CACHE if not ONLY else (arg('--out') or CACHE)
    dress_materials(); sun, cam = setup_stage(); shots = []; ao_shots = []
    for d in built:
        ob = d['object']; kids = [c['object'] for c in d.get('children', {}).values()]; name = d['name']
        gz = d.get('ground', 0.0)
        show_only([ob] + kids, gz if gz is not None else (-0.12 if name == 'koi' else -0.004))
        bb = bbox([ob] + kids); lo = Vector((bb['min'][0], -bb['max'][2], max(bb['min'][1], gz if gz is not None else -1))); hi = Vector((bb['max'][0], -bb['min'][2], bb['max'][1]))
        view, sdir = VIEW.get(name, ((0.72, -1.0, 0.42), (-0.55, -0.6, 0.8)))
        aim(cam, sun, lo, hi, view, sdir)
        p = os.path.join(pdir, 'props_%s.png' % name); render(p, '%s   %d triangles' % (name, d['tris'])); shots.append(p)
        if name == 'veranda':                             # and as the viewer has it: standing on the deck, looking out
            cam.data.lens = 17; cam.location = (2.6, -2.7, 0.52 + 1.25); cam.rotation_euler = Vector((0.22, -1.0, 0.10)).to_track_quat('Z', 'Y').to_euler()
            p = os.path.join(pdir, 'props_veranda_view.png'); render(p, 'veranda, from the deck'); shots.append(p); cam.data.lens = 70
        if VIEWS:
            for vn, v in (('front', (0, -1, 0.05)), ('side', (1, 0, 0.05)), ('top', (0.001, -0.02, 1)), ('back', (-0.5, 1, 0.5)), ('low', (0.6, -1.0, 0.05))):
                aim(cam, sun, lo, hi, v, sdir); render(os.path.join(pdir, 'props_%s_%s.png' % (name, vn)), '%s %s' % (name, vn))
    log('rendered %d previews' % len(shots))
    if True:
        # the bake on its own: every material becomes its vertex colour, no lights
        for m in bpy.data.materials:
            if m.name not in MATS: continue
            nt = m.node_tree; at = next(n for n in nt.nodes if n.type == 'ATTRIBUTE'); em = nt.nodes.new('ShaderNodeEmission'); em.name = 'ao_view'
            nt.links.new(at.outputs['Color'], em.inputs['Color']); out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); m['_surface'] = out.inputs['Surface'].links[0].from_node.name
            nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
        scene.cycles.samples = 8; sun.hide_render = True; scene.render.resolution_percentage = 50; scene.render.stamp_font_size = 13
        bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND'); sky = tuple(bg.inputs['Color'].default_value); bg.inputs['Color'].default_value = (0.10, 0.11, 0.13, 1)
        for d in built:
            ob = d['object']; kids = [c['object'] for c in d.get('children', {}).values()]; name = d['name']
            show_only([ob] + kids, None)
            bb = bbox([ob] + kids); lo = Vector((bb['min'][0], -bb['max'][2], bb['min'][1])); hi = Vector((bb['max'][0], -bb['min'][2], bb['max'][1]))
            view, sdir = VIEW.get(name, ((0.72, -1.0, 0.42), (-0.55, -0.6, 0.8))); aim(cam, sun, lo, hi, view, sdir)
            p = os.path.join(pdir, 'props_%s_ao.png' % name); render(p, '%s   Col (baked occlusion)' % name); ao_shots.append(p)
        sheet(ao_shots, os.path.join(pdir, 'props_sheet_ao.png'))
        for p in ao_shots: os.remove(p)
        for m in bpy.data.materials:
            if m.name not in MATS: continue
            nt = m.node_tree; out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); nt.links.new(nt.nodes[m['_surface']].outputs[0], out.inputs['Surface'])
            nt.nodes.remove(nt.nodes['ao_view']); del m['_surface']
        sun.hide_render = False; scene.cycles.samples = 48; scene.render.resolution_percentage = 100; scene.render.stamp_font_size = 26; bg.inputs['Color'].default_value = sky
        log('occlusion sheet')

# ------------------------------------------------------------------ the props in a row: one picture for scale, and the .blend
if not ONLY:
    for o in scene.objects: o.hide_render = False
    ground.location = (0, 0, 0)
    x = 0.0; row = []
    for d in built:
        ob = d['object']; bb = bbox([ob] + [c['object'] for c in d.get('children', {}).values()])
        if d['name'] == 'veranda': ob.location = (0, -7.0, 0); continue
        ob.location = (x - bb['min'][0], 0, {'koi': 0.12, 'bridge': -bb['min'][1]}.get(d['name'], 0.0)); x += bb['max'][0] - bb['min'][0] + 0.45; row.append(ob)
    if not NO_PREVIEW:
        man = bpy.data.objects.new('scale_1.7m', bpy.data.meshes.new('scale_1.7m')); col_stage.objects.link(man)          # a stand-in person
        g = rbox(0.42, 0.24, 1.70, 0.08, (1, 1, 3)); man.data.from_pydata([tuple(q) for q in g.v], [], g.f); man.data.materials.append(ground.data.materials[0])
        man.location = (x + 0.2, 0, 0.85); bpy.context.view_layer.update()
        built[[d['name'] for d in built].index('veranda')]['object'].hide_render = True
        aim(cam, sun, (0, -0.6, 0), (x + 0.5, 0.6, 1.9), (0.25, -1.0, 0.28), (-0.55, -0.6, 0.8), pad=1.0)
        p = os.path.join(CACHE, 'props_lineup.png'); render(p, 'all at one scale, beside a 1.7 m figure'); shots.append(p)
        built[[d['name'] for d in built].index('veranda')]['object'].hide_render = False
if not NO_PREVIEW:
    sheet(shots, os.path.join(pdir, 'props_sheet.png')); log('contact sheet')
if not ONLY:
    os.makedirs(os.path.dirname(BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
    log('saved', BLEND)
log('done')
