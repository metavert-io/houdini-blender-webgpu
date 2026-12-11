# Japanese garden — foliage texture atlases (Blender side).
#   tools/bl pipeline/blender/garden_atlas.py [-- --only maple,pine] [-- --fast] [-- --gpu]
#
# Every leaf, needle and twig is modelled as real geometry (outlines from formulas, veins in the mesh, bent and tilted
# in 3D), arranged into sprays by rules with seeded randomness, and photographed straight down the card normal with an
# orthographic camera. Three renders per atlas with override materials give every channel:
#   pass A  emission (shade, leaf id, wood)            + coverage in alpha
#   pass N  emission (normal x, normal y) + white-sky occlusion in blue
#   pass T  see-through count of leaf layers and wood  (for thickness)
# Output per atlas (web/public/data/garden/tex):
#   <name>_a.png  RGBA, straight alpha: R shading detail, G per-leaf id, B wood mask, A coverage
#   <name>_b.png  RGB: normal x, y (n*0.5+0.5; x right, y up, z to the viewer), B thickness (1 = one thin blade)
#   atlas.json    sizes, grid, metres per cell, where the stem is, coverage per cell
# Cherry, petal, azalea_flower and cedar (levels=3) carry three levels in B: 0 leaf blade or needle, 0.5 petal, 1 wood
# (the wood channel of the vertices holds 0.5 on petals; their pass T counts only what is above 0.75 as wood).
# Cherry: top row blossom, bottom row leaf; the page picks the column per card and the row by season.
# Cells are numbered left to right, top to bottom. The stem starts at the bottom-centre of the cell, on the 3% margin.
# Maple, pine and azalea cells are steered into a coverage range (TARGET): a quick silhouette render, then any cell
# outside its range is rebuilt one step richer or sparser. All geometry is always built (it takes seconds), so the
# .blend is complete even with --only; --only limits the rendering and keeps the other entries of atlas.json.
# --fast renders at half size into cache/garden/atlas_fast and never touches the web folder or the .blend.
# Units in the .blend: 1 unit = 1 cm. Saves blend/garden_atlas.blend (one collection and camera per atlas, one object
# per cell with its origin at the stem); previews go to cache/garden/atlas_<name>_preview.png and _detail.png.
import bpy, sys, os, json, math, time, zlib, struct
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
TEX = os.path.join(ROOT, 'web/public/data/garden/tex')
CACHE = os.path.join(ROOT, 'cache/garden')
TMP = os.path.join(CACHE, 'atlas_tmp')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ONLY = set(ARGS[ARGS.index('--only') + 1].split(',')) if '--only' in ARGS else None
FAST = '--fast' in ARGS                      # half resolution, fewer samples, written to cache/garden/atlas_fast: for judging shapes quickly
if FAST: TEX = os.path.join(CACHE, 'atlas_fast')
GPU = '--gpu' in ARGS                        # Metal: quicker, but two runs differ by one step in a few thousand texels; the CPU repeats exactly
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)

MARGIN = 0.03                                # empty border inside every cell, as a fraction of the cell
SPP = 48 if FAST else 160                    # samples per pixel (Blackman-Harris 1.5 px filter)
TAU_K = 1.0 / 32.0                           # the see-through pass adds this much per unit of leaf thickness
PI = math.pi
PHI = 0.6180339887498949

# name: pixels, grid, cell size in cm, seed, leaf palette for the preview (linear rgb at id 0 and id 1)
ATLASES = {
    'maple':      dict(size=(2048, 2048), grid=(2, 2), cell=(30.0, 30.0), seed=101, pal=((0.50, 0.035, 0.02), (0.92, 0.22, 0.03))),
    'maple_leaf': dict(size=(1024, 1024), grid=(2, 2), cell=(7.0, 7.0), seed=202, pal=((0.50, 0.035, 0.02), (0.92, 0.22, 0.03))),
    'pine':       dict(size=(2048, 2048), grid=(2, 2), cell=(16.0, 16.0), seed=303, pal=((0.030, 0.085, 0.030), (0.085, 0.190, 0.050))),
    'bamboo':     dict(size=(1024, 1024), grid=(2, 2), cell=(24.0, 24.0), seed=404, pal=((0.10, 0.21, 0.035), (0.30, 0.43, 0.08))),
    'azalea':     dict(size=(1024, 1024), grid=(2, 2), cell=(9.0, 9.0), seed=505, pal=((0.030, 0.105, 0.028), (0.095, 0.230, 0.050))),
    'fern':       dict(size=(2048, 1024), grid=(4, 1), cell=(14.0, 56.0), seed=606, pal=((0.10, 0.20, 0.12), (0.30, 0.40, 0.30))),
    # the atlases below have three levels in B (levels=3): 0 leaf blade or needle, 0.5 petal, 1 wood; petal_pal tints the petal texels of the preview
    'cherry':        dict(size=(2048, 2048), grid=(2, 2), cell=(30.0, 30.0), seed=707, pal=((0.060, 0.170, 0.030), (0.200, 0.360, 0.070)), levels=3, ao_gain=0.5,
                          petal_pal=((0.95, 0.62, 0.70), (1.0, 0.90, 0.92)), notes=dict(rows='top = blossom, bottom = leaf')),
    'petal':         dict(size=(512, 512), grid=(2, 2), cell=(2.0, 2.0), seed=808, pal=((0.060, 0.170, 0.030), (0.200, 0.360, 0.070)), levels=3,
                          petal_pal=((0.95, 0.62, 0.70), (1.0, 0.90, 0.92))),
    'azalea_flower': dict(size=(1024, 1024), grid=(2, 2), cell=(9.0, 9.0), seed=909, pal=((0.030, 0.105, 0.028), (0.095, 0.230, 0.050)), levels=3,
                          petal_pal=((0.85, 0.12, 0.35), (1.0, 0.45, 0.60))),
    'cedar':         dict(size=(1024, 1024), grid=(2, 2), cell=(60.0, 60.0), seed=1010, pal=((0.022, 0.075, 0.030), (0.070, 0.165, 0.050)), levels=3, ao_gain=0.55, ao_pow=1.3, soft=(3, 1.8)),
    # winter: the same kinds of spray with every leaf and flower gone, only twigs and buds (the page shows these on a spray whose leaves have fallen)
    'maple_bare':    dict(size=(2048, 2048), grid=(2, 2), cell=(30.0, 30.0), seed=1111, pal=((0.50, 0.035, 0.02), (0.92, 0.22, 0.03)), ao_gain=0.4),
    'cherry_bare':   dict(size=(2048, 2048), grid=(2, 2), cell=(30.0, 30.0), seed=1212, pal=((0.060, 0.170, 0.030), (0.200, 0.360, 0.070)), levels=3, ao_gain=0.4,
                          petal_pal=((0.95, 0.62, 0.70), (1.0, 0.90, 0.92)), notes=dict(rows='top = flower twigs (spurs with fat buds), bottom = leaf twigs')),
}
B_LEVELS = '0 leaf, 0.5 petal, 1 wood'
PETAL = 0.5                                  # what petals carry in the wood channel of a three-level atlas
PETAL_GAIN = 1.38                            # the page multiplies the blossom colour by R * this
WOOD_RGB = (0.22, 0.16, 0.11)
TARGET = {'maple': (0.47, 0.58), 'pine': (0.36, 0.48), 'azalea': (0.66, 0.74)}   # coverage each cell is steered into
# what each cell holds (goes into atlas.json); a cell whose stem is not at the bottom-centre says so with 'stem' and 'stem_uv'
CELLS = {
    'maple': ['broad upright spray', 'spray leaning and sweeping to the right', 'forked spray with two leaders', 'open spray arching to the right'],
    'maple_leaf': ['seven lobes, classic', 'seven lobes, narrow and deeply cut', 'five lobes, broad', 'seven lobes, irregular, more curled'],
    'pine': ['upright tuft, side view', 'upright tuft leaning right, side view',
             dict(what='the same kind of tuft seen from directly above (starburst)', stem='cell centre: the shoot points at the viewer', stem_uv=[0.5, 0.5]),
             'longer, sparser side shoot'],
    'bamboo': ['twig with one branch', 'twig with two branches', 'twig whose branch forks again', 'leaning twig with one long branch'],
    'azalea': ['shoots ending in whorls of leaves, clipped-shrub surface'] * 4,
    'fern': ['frond, 17 pairs of pinnae', 'frond, 15 pairs, tip bending left', 'frond, 20 pairs, nearly straight', 'frond, 14 pairs, tip bending right'],
    'cherry': ['blossom: upright twig with three side twigs', 'blossom: twig leaning right, forked into two leaders',
               'leaf: upright twig with a side shoot to the left', 'leaf: twig arching right with a side shoot'],
    'petal': ['broad, shallow notch', 'narrower, deep notch, one side curled', 'round, barely notched, cupped', 'lopsided, wavy edge'],
    'azalea_flower': ['three flowers', 'two large flowers and two buds', 'three flowers, one turned aside', 'three flowers and a bud'],
    'cedar': ['upright plume', 'plume leaning right', 'forked plume with two leaders', 'broad plume leaning left, longer drooping tips'],
    'maple_bare': ['bare twig, broad and upright', 'bare twig leaning and sweeping to the right', 'bare forked twig with two leaders', 'bare open twig arching to the right'],
    'cherry_bare': ['bare flower twig with three side twigs, bud clusters on spurs', 'bare flower twig leaning right, forked',
                    'bare twig with a side shoot to the left', 'bare twig arching right with a side shoot'],
}

# ====================================================================== small maths
def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def rad(d): return d * PI / 180.0
def heading(th, el=0.0):
    """Unit vector: th clockwise from 'up the image' (+y), el toward the viewer (+z)."""
    return np.array([math.sin(th) * math.cos(el), math.cos(th) * math.cos(el), math.sin(el)])
def rot_axis(axis, ang):
    x, y, z = unit(np.asarray(axis, float)); c, s = math.cos(ang), math.sin(ang); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
def leaf_matrix(th, tilt=0.0, tilt_az=0.0):
    """Leaf frame -> cell: local +y turned to heading th in the card plane, then tipped by tilt about an in-plane axis."""
    c, s = math.cos(th), math.sin(th)
    M = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    return rot_axis((math.cos(tilt_az), math.sin(tilt_az), 0), tilt) @ M
def cell_box(cw, ch, pad=0.04): return (-cw / 2 + MARGIN * cw + pad, cw / 2 - MARGIN * cw - pad, MARGIN * ch + pad, ch - MARGIN * ch - pad)
class Ids:
    """Leaf ids spread evenly over 0..1 (golden-ratio sequence), one per leaf or needle bundle."""
    def __init__(s, off): s.k, s.off = 0, off
    def next(s): s.k += 1; return float((s.off + s.k * PHI) % 1.0)

# ====================================================================== geometry accumulator and primitives
CH = dict(shade=0.72, leaf_id=0.0, wood=0.0, tau=1.0, tube=0.0)   # per-vertex channels and their defaults
class Geo:
    """One spray: vertices, quads and the per-vertex channels the passes read.
       shade: R value before occlusion; leaf_id: G; wood: B; tau: optical thickness of one layer; tube: 1 on closed tubes."""
    def __init__(s): s.co, s.quads, s.at, s.n = [], [], {k: [] for k in CH}, 0
    def add(s, co, quads, **at):
        co = np.asarray(co, np.float32).reshape(-1, 3); n = len(co)
        s.co.append(co); s.quads.append(np.asarray(quads, np.int64).reshape(-1, 4) + s.n)
        for k, dflt in CH.items():
            v = np.asarray(at.get(k, dflt), np.float32)
            s.at[k].append(np.broadcast_to(v, (n,)).copy() if v.ndim == 0 else v.reshape(n))
        s.n += n
    def grid(s, P, wrap=False, **at):
        """P (rows, columns, 3). wrap closes the columns into a tube. Faces look along +normal (tubes: outward)."""
        nu, nv = P.shape[:2]; i = np.arange(nu * nv).reshape(nu, nv); a, d = i[:-1], i[1:]
        if wrap: b, c = np.roll(a, -1, 1), np.roll(d, -1, 1)
        else: a, d, b, c = a[:, :-1], d[:, :-1], a[:, 1:], d[:, 1:]
        full = {}
        for k, v in at.items():
            v = np.asarray(v, np.float32)
            full[k] = v if v.ndim == 0 else np.broadcast_to(v[:, None] if v.ndim == 1 else v, (nu, nv)).ravel()
        s.add(P.reshape(-1, 3), np.stack([a, b, c, d], -1), **full)
    def mark(s): return (len(s.co), s.n)
    def rollback(s, mk):
        del s.co[mk[0]:]; del s.quads[mk[0]:]
        for k in CH: del s.at[k][mk[0]:]
        s.n = mk[1]
    def fits(s, mk, box):
        p = np.concatenate(s.co[mk[0]:]); lo, hi = p.min(0), p.max(0)
        return lo[0] >= box[0] and hi[0] <= box[1] and lo[1] >= box[2] and hi[1] <= box[3]

def ring(n): a = np.arange(n) * 2 * PI / n; return np.stack([np.cos(a), np.sin(a)], -1)
NEEDLE = np.array([[1, 0], [0.74, 0.60], [0, 0.88], [-0.74, 0.60], [-1, 0], [0, -0.22]])   # half-round needle section

def tube(geo, C, r, sides=8, profile=None, twist=None, ref=None, bump=None, **at):
    """Tube along the points C with radius r per point; ends closed. profile: section outline (counter-clockwise)."""
    C = np.asarray(C, float); n = len(C); r = np.broadcast_to(np.asarray(r, float), (n,))
    T = unit(np.gradient(C, axis=0))
    if ref is None: ref = np.eye(3)[np.argmin(np.abs(T.mean(0)))]
    N1 = unit(ref - (T @ ref)[:, None] * T); N2 = np.cross(T, N1)
    if twist is not None:
        c, s = np.cos(twist)[:, None], np.sin(twist)[:, None]; N1, N2 = N1 * c + N2 * s, N2 * c - N1 * s
    pr = ring(sides) if profile is None else np.asarray(profile, float)
    R = r[:, None] * (np.ones((n, len(pr))) if bump is None else bump)
    P = C[:, None] + R[..., None] * (pr[None, :, 0, None] * N1[:, None] + pr[None, :, 1, None] * N2[:, None])
    P = np.concatenate([np.repeat(C[:1, None], len(pr), 1), P, np.repeat(C[-1:, None], len(pr), 1)])
    pad = lambda v: v if np.ndim(v) == 0 else np.concatenate([v[:1], v, v[-1:]])
    geo.grid(P, wrap=True, tube=1.0, **{k: pad(np.asarray(v, float)) for k, v in at.items()})

def bud(geo, base, d, L, R, sides=10, scales=0.0, **at):
    """Spindle-shaped bud from base along d. scales > 0 adds overlapping-scale relief and a little shade variation."""
    n = 14; s = np.linspace(0, 1, n); d = unit(np.asarray(d, float))
    r = R * np.sin(PI * np.clip(0.18 + 0.82 * s, 0, 1)) ** 0.75 * (1 - 0.35 * s) / 0.83
    a = np.arange(sides) * 2 * PI / sides
    bmp = 1 + scales * np.cos(a[None] * 3 + s[:, None] * 17.0) * np.sin(PI * s)[:, None] if scales else None
    shade = at.pop('shade', 0.6)
    tube(geo, np.asarray(base, float) + s[:, None] * L * d, r, sides, bump=bmp, shade=shade * (1 - 0.10 * scales * 10 * (0.5 + 0.5 * np.cos(s * 17.0))), **at)

def ribbon(origin, th0, el0, L, s, arc=0.0, droop=0.0, pa=1.0, pd=1.6):
    """Centreline of a blade. th: heading in the card plane; el: elevation toward the viewer; arc and droop are the
       turns (radians) reached at the tip. s: stations 0..1. Returns points and tangents."""
    th = th0 + arc * s ** pa; el = el0 + droop * s ** pd
    T = np.stack([np.sin(th) * np.cos(el), np.cos(th) * np.cos(el), np.sin(el)], -1)
    d = np.diff(s)[:, None] * L * 0.5 * (T[:-1] + T[1:])
    return np.asarray(origin, float) + np.concatenate([np.zeros((1, 3)), np.cumsum(d, 0)]), T

def sweep(C, T, roll, Y, Z, shear=0.0):
    """Blade surface: Y (rows, cols) signed distance across, Z height along the blade normal, shear leans rows forward."""
    up = np.array([0, 0, 1.0]); N0 = unit(up - (T @ up)[:, None] * T); S0 = np.cross(T, N0)
    roll = np.broadcast_to(np.asarray(roll, float), (len(C),)); c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    S, N = S0 * c - N0 * s, N0 * c + S0 * s
    return C[:, None] + S[:, None] * Y[..., None] + N[:, None] * Z[..., None] + T[:, None] * (shear * np.abs(Y))[..., None]

def columns(fr, wl, wr, delta):
    """Column layout of a blade: fractions fr (ascending, last = 1) of the half-width on each side, a midrib column and
       two columns delta either side of it. Returns Y (rows, cols) and the nominal position v in -1..1 of each column."""
    fr = np.asarray(fr, float); dl = np.minimum(delta, 0.5 * fr[0] * np.minimum(wl, wr))
    Y = np.concatenate([-wl[:, None] * fr[::-1][None], -dl[:, None], np.zeros((len(wl), 1)), dl[:, None], wr[:, None] * fr[None]], 1)
    v = np.concatenate([-fr[::-1], [-0.5 * fr[0]], [0.0], [0.5 * fr[0]], fr])
    return Y, v

# ====================================================================== Japanese maple (Acer palmatum)
def maple_blade(rng, width, nl=7, p0=0.30, rpt=6, fr=(0.30, 0.64, 1.0), st=None):
    """A flat palmate blade in its own frame (cm): petiole junction at the origin, middle lobe along +y.
       Each lobe is a strip from the junction to its tip. Rows are chevrons that follow the side veins, so every tooth
       gets a vein and the teeth point forward; between two lobes the strips meet on the bisector out to the sinus.
       Returns [(P (rows, cols, 3) with vein relief in z, midrib weight, side-vein weight)] per lobe."""
    st = st or {}
    c = st.get('shear', 0.9)                                         # cot of the side-vein angle
    if nl == 7:
        a = [rng.uniform(36, 43), rng.uniform(77, 90), rng.uniform(124, 137)]; l = [rng.uniform(.90, .97), rng.uniform(.68, .80), rng.uniform(.38, .50)]
    else:
        a = [rng.uniform(42, 50), rng.uniform(90, 104)]; l = [rng.uniform(.86, .95), rng.uniform(.54, .68)]
    a = np.radians(a) * st.get('spread', 1.0)
    jit = st.get('jitter', 1.0)
    th = np.concatenate([-a[::-1], [0], a]) + rng.normal(0, rad(2.0) * jit, nl)
    Ls = np.concatenate([l[::-1], [1], l]) * (1 + rng.normal(0, 0.035 * jit, nl))
    Ls = Ls * width / (np.max(Ls * np.sin(th)) - np.min(Ls * np.sin(th)))                  # tip to tip = the stated width
    Wk = Ls * st.get('slender', rng.uniform(0.150, 0.185)) * (1 + 0.5 * (1 - Ls / Ls.max()))   # half-width of each lobe
    cut = st.get('cut', rng.uniform(0.24, 0.31))                     # sinus distance / lobe length (cut 2/3 .. 3/4 deep)
    alpha = np.diff(th) / 2
    ds = np.array([cut * rng.uniform(0.93, 1.07) * (1.45 if nl == 7 and k in (0, nl - 2) else 1.0) * min(Ls[k], Ls[k + 1]) for k in range(nl - 1)])
    a_out = (2 * PI - (th[-1] - th[0])) / 2 - rad(7)                 # the open notch where the petiole joins
    acum, kk = st.get('acum', rng.uniform(1.8, 2.3)), 0.14           # long drawn-out tips
    A0 = st.get('tooth', 0.085) * width / 6.0                        # tooth depth
    d0, g_m, g_s, bul = 0.034, 0.012, 0.006, 0.011                   # midrib half-width; groove depths; quilting between veins
    fold = st.get('fold', rng.uniform(0.08, 0.2))                    # each lobe keeled along its midrib
    out = []
    for k in range(nl):
        L = Ls[k]; sides = {}
        for sg in (-1, 1):
            nb = k + sg
            al, d = (alpha[min(k, nb)], ds[min(k, nb)]) if 0 <= nb < nl else (a_out, 0.0)
            den = math.cos(al) - c * math.sin(al)
            ksec, u_s, w_s = (math.sin(al) / den, d * den, d * math.sin(al)) if den > 0.08 else (1e9, 0.0, 0.0)
            W = max(Wk[k] * rng.uniform(0.93, 1.07), w_s / 0.8)
            # widest point (before the shear): far enough out that the margin leaves the sinus as a narrow V
            sides[sg] = (ksec, u_s, w_s, W, min(max(0.30 * L, u_s + (W - w_s) * 0.5 * PI / (0.62 * ksec)), 0.5 * L))
        u_m = 0.5 * (sides[-1][4] + sides[1][4])
        us = [0.012]
        while True:                                                  # rows: a fixed number per tooth, teeth finer toward the tip
            u = us[-1]; e = 1.0 if u < u_m else math.cos(0.5 * PI * min((u - u_m) / (L - u_m), 1.0))
            du = p0 * width / 6.0 * (0.5 + 0.5 * e) / rpt
            if u + du >= L - 0.4 * du: break
            us.append(u + du)
        us = np.array(us + [L]); nu = len(us)
        def side(sg, shift):
            ksec, u_s, w_s, W, um = sides[sg]
            rise = w_s + (W - w_s) * np.sin(0.5 * PI * np.clip((us - u_s) / (um - u_s), 0, 1))
            t2 = np.clip((us - um) / (L - um), 0, 1); env = rise * ((1 - kk) * np.cos(0.5 * PI * t2) ** acum + kk * (1 - t2) ** 0.7)
            i = np.arange(nu) + shift; s = (i % rpt + 1) / rpt
            tooth = np.where(s <= 0.5, 1.3 * s, 0.45 + (s - 0.5) * 1.1)                     # a small tooth, then the main one
            amp = np.minimum(A0 * rng.uniform(0.6, 1.2, nu // rpt + 2)[i // rpt], 0.45 * env) * sstep(u_s, u_s + 0.10 * L, us)
            w = np.maximum(np.minimum(env - amp * (1 - tooth), ksec * us), 0.003)   # never quite zero: a collapsed row has no normal
            return w, ((i % rpt) == rpt - 1) * (us > 0.04 * L) * 1.0, s
        wl, vl, sl = side(-1, rpt // 2); wr, vr, sr = side(1, 0)
        Y, v = columns(fr, wl, wr, d0 * width / 6.0 * (1 - 0.7 * us / L))
        left = (v < 0)[None]; av = np.abs(v)[None]; mid = (v == 0)[None] * 1.0
        veinS = np.where(left, vl[:, None], vr[:, None]) * (1 - 0.55 * av) * (1 - mid)
        veinM = mid * (1 - 0.45 * us / L)[:, None]
        ph = np.where(left, sl[:, None], sr[:, None])
        Z = (bul * np.sin(PI * ph) * 4 * av * (1 - av) - g_s * veinS * (1 - av ** 2) - g_m * veinM) * width / 6.0 + fold * np.abs(Y) * sstep(0, 0.8, us)[:, None]
        X = us[:, None] + c * np.abs(Y)
        ax, pp = np.array([math.sin(th[k]), math.cos(th[k])]), np.array([math.cos(th[k]), -math.sin(th[k])])
        out.append((np.stack([X * ax[0] + Y * pp[0], X * ax[1] + Y * pp[1], Z], -1), veinM, veinS))
    return out

def maple_leaf(geo, rng, origin, th, width, lid, nl=7, tilt=0.0, tilt_az=0.0, curl=None, **kw):
    """One leaf: the flat blade, bent as a whole (cupping, droop toward the tips, a slow wave), then set in place."""
    lobes = maple_blade(rng, width, nl, **kw); R = width / 2
    cx, cy = rng.uniform(-0.10, 0.14), rng.uniform(-0.12, 0.08); wv = rng.uniform(0.02, 0.06); f1, f2 = rng.uniform(0, 6.28, 2)
    curl = rng.uniform(-0.03, 0.22) if curl is None else curl; cdir = rng.uniform(0, 6.28)
    M = leaf_matrix(th, tilt, tilt_az)
    for P, veinM, veinS in lobes:
        P = P.copy(); X, Y = P[..., 0], P[..., 1]; r = np.hypot(X, Y)
        P[..., 2] += (cx * X * X + cy * (Y - 0.3 * R) ** 2) / R + wv * R * np.sin(2.1 * X / R + f1) * np.sin(1.8 * Y / R + f2) \
            - curl * (1 + 0.6 * np.cos(np.arctan2(X, Y) - cdir)) * np.maximum(r - 0.5 * R, 0) ** 2 / R
        geo.grid(P @ M.T + origin, shade=0.72 + 0.11 * veinM + 0.085 * veinS, leaf_id=lid, tau=1 + 0.8 * veinM + 0.3 * veinS)

def petiole(geo, rng, p0, p1, d0, lid, r0=0.046, r1=0.032, woody=0.18):
    """Leaf stalk from p0 (leaving along d0) to p1: woody at the base, leaf-coloured above."""
    s = np.linspace(0, 1, 12)[:, None]; pc = p0 + d0 * 0.45 * np.linalg.norm(p1 - p0)
    C = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * pc + s ** 2 * p1; s = s[:, 0]
    wood = 1 - sstep(woody * 0.5, woody * 1.5, s)
    tube(geo, C, r0 + (r1 - r0) * s + 0.02 * (1 - sstep(0, 0.12, s)), 6, wood=wood, shade=0.74 - 0.14 * wood, leaf_id=lid, tau=3.0)

def box_reach(box, p, th):
    """Distance from p along heading th (in the card plane) to the inner edge of the cell."""
    d = heading(th); t = 1e9
    for i in (0, 1):
        if d[i] > 1e-6: t = min(t, (box[2 * i + 1] - p[i]) / d[i])
        elif d[i] < -1e-6: t = min(t, (box[2 * i] - p[i]) / d[i])
    return t

# four sprays: lean, bend and length of the main twig; number of nodes; from where up the nodes carry leaves instead of
# side shoots; vigour of the left and right side shoots; fork = the twig ends in two leaders (angle, length)
MAPLE_SPRAYS = [
    dict(lean=-4, bend=14, L=19.5, nodes=6, leafy=0.60, vig=(1.0, 1.0)),
    dict(lean=15, bend=-36, L=20.5, nodes=7, leafy=0.60, vig=(0.86, 1.12)),
    dict(lean=3, bend=6, L=10.5, nodes=3, leafy=2.0, vig=(1.0, 0.9), fork=(25, 14.0)),
    dict(lean=-13, bend=42, L=21.0, nodes=7, leafy=0.62, vig=(1.1, 1.0)),
]

def maple_spray(geo, rng, cw, ch, v, rich=0, bare=False):
    """A twig from the bottom-centre. Its older nodes carry opposite side shoots, the younger ones opposite pairs of
       leaves, and every shoot ends in a pair; leaves sit on 2-3 cm petioles and settle into a mosaic."""
    box = cell_box(cw, ch); ids = Ids(rng.random()); sp = MAPLE_SPRAYS[v]; laid = []
    K = 2.4 if bare else 1.0                                          # bare twigs are drawn stout: they stand for the finer ones too, and must survive at a distance
    def leaf(node, th_twig, side, ang, z):
        if bare: return
        width = rng.uniform(min(5.0 + 0.2 * max(rich, 0), 6.0), 6.5); best = None
        for _ in range(14):                                           # candidate poses: the one overlapping its neighbours least wins
            a = ang + rad(rng.uniform(-16, 16)); Lp = rng.uniform(2.0, 3.0); hd = th_twig + side * a
            bh = hd + side * rad(rng.uniform(-16, 22)); end = node[:2] + Lp * heading(hd)[:2]
            ctr = end + 0.27 * width * heading(bh)[:2]; r = 0.45 * width
            cost = sum(max(0.0, r + q[2] - math.hypot(ctr[0] - q[0], ctr[1] - q[1])) ** 2 for q in laid)
            far = 0.60 * width; cost += 30 * (max(0, box[0] - ctr[0] + far) + max(0, ctr[0] + far - box[1]) + max(0, box[2] - ctr[1] + far * 0.8) + max(0, ctr[1] + far * 1.15 - box[3])) ** 2
            if best is None or cost < best[0]: best = (cost, hd, bh, Lp, end, ctr, r)
        _, hd, bh, Lp, end, ctr, r = best
        tilt = min(abs(rng.normal(0, rad(11))), rad(25)); lid = ids.next(); mk = geo.mark()
        o = np.array([end[0], end[1], z])
        maple_leaf(geo, rng, o, bh, width, lid, 5 if rng.random() < 0.2 else 7, tilt, rng.uniform(0, 2 * PI))
        if not geo.fits(mk, box): geo.rollback(mk); return
        petiole(geo, rng, node, o, heading(hd, 0.15), lid); laid.append((ctr[0], ctr[1], r))
    def shoot(p0, th0, L, bend, r0, r1, level):
        n = 28; s = np.linspace(0, 1, n)
        C, T = ribbon(p0, th0, rng.uniform(-0.02, 0.05), L, s, arc=bend, pa=1.3)
        at = lambda q: (np.array([np.interp(q, s, C[:, i]) for i in range(3)]), th0 + bend * q ** 1.3)
        if level == 0: nn = max(2, sp['nodes'] + rich); qs = 0.07 + 0.93 * (np.arange(nn) / nn) ** 0.92
        else: qs = np.array([0.30, 0.56, 0.80] if L > 8.0 else [0.42, 0.76] if L > 5.0 else [0.6])
        swell = sum(np.exp(-((s - q) * L / 0.22) ** 2) for q in qs)
        tube(geo, C, (r0 + (r1 - r0) * s) * (1 + 0.28 * swell) * K, 8, wood=1.0, shade=0.60 + 0.06 * np.sin(s * L * 9.0) - 0.08 * swell, tau=0.0)
        for j, q in enumerate(qs):
            p, t = at(q)
            for side in ((-1, 1) if j % 2 else (1, -1)):
                if level == 0 and q < sp['leafy']:                    # an opposite pair of side shoots, each a small spray of its own
                    th_s = t + side * rad(74 - 30 * q + rng.uniform(-6, 6)); bd = -side * rad(rng.uniform(4, 24))
                    Ls = min(11.0, box_reach(box, p, th_s + 0.5 * bd) - (1.6 if bare else 5.2)) * sp['vig'][(side + 1) // 2] * rng.uniform(0.9, 1.0)
                    if Ls > 3.0: shoot(p, th_s, Ls, bd, 0.062, 0.036, 1); continue
                if bare and level < 2 and rng.random() < (0.75 if level == 0 else 0.5):          # where summer had a leaf, winter shows the short shoot it grew on
                    th_s = t + side * rad(rng.uniform(38, 64)); Ls = min(rng.uniform(2.6, 6.0) if level == 0 else rng.uniform(1.6, 3.0), box_reach(box, p, th_s) - 1.0)
                    if Ls > 1.4: shoot(p, th_s, Ls, -side * rad(rng.uniform(0, 22)), 0.046, 0.028, 2); continue
                leaf(p, t, side, rad(rng.uniform(52, 76) if j % 2 == 0 else rng.uniform(40, 62)), rng.uniform(0.2, 2.4))
                bud(geo, p + 0.05 * heading(t + side * 1.2), heading(t + side * 0.6, 0.2), 0.22 * (1.5 if bare else 1), 0.045 * (1.35 if bare else 1), 6, wood=1.0, shade=0.5, tau=0.0)
        p, t = at(1.0)
        if level == 0 and 'fork' in sp:                               # two leaders
            for side in (-1, 1): shoot(p, t + side * rad(sp['fork'][0] + rng.uniform(-4, 4)), sp['fork'][1] * rng.uniform(0.92, 1.04), -side * rad(rng.uniform(6, 16)), 0.085, 0.045, 2 if not bare else 1)
            return
        for side in (-1, 1): leaf(p, t, side, rad(rng.uniform(16, 32)), rng.uniform(0.8, 2.8))   # terminal pair and the bud between
        if bare:                                                      # a maple twig ends in a pair of buds
            for side in (-1, 1): bud(geo, p, heading(t + side * 0.32, 0.1), 0.44, 0.07, 6, wood=1.0, shade=0.5, tau=0.0)
        else: bud(geo, p, heading(t, 0.1), 0.30, 0.05, 6, wood=1.0, shade=0.5, tau=0.0)
    shoot(np.array([0.0, MARGIN * ch + 0.02, 0.0]), rad(sp['lean']), sp['L'], rad(sp['bend']), 0.115, 0.058, 0)

def maple_single(geo, rng, cw, ch, v, rich=0):
    """One leaf face-on for falling and floating leaves; four shape variants. The leaf is built once to measure it,
       then again at the size that fills about 85% of the cell, with the petiole stub showing below the basal lobes."""
    st = [dict(), dict(slender=0.132, cut=0.21, acum=2.5, spread=1.03, tooth=0.10), dict(slender=0.215, cut=0.33, acum=1.7, tooth=0.075),
          dict(jitter=2.6, slender=0.16, cut=0.26, tooth=0.095)][v]
    nl = 5 if v == 2 else 7; lid = [0.18, 0.62, 0.40, 0.86][v]; box = cell_box(cw, ch); seed = int(rng.integers(1 << 30))
    def leaf(g, width, yj):
        r = np.random.default_rng(seed); o = np.array([0.0, yj, 0.25])
        maple_leaf(g, r, o, rad(r.uniform(-3, 3)), width, lid, nl, rad(r.uniform(2, 7)), r.uniform(0, 2 * PI),
                   curl=[0.16, 0.26, 0.10, 0.32][v], p0=0.26, rpt=8, fr=(0.2, 0.4, 0.6, 0.8, 1.0), st=st)
        return r, o
    probe = Geo(); leaf(probe, 5.0, 0.0); q = np.concatenate(probe.co); lo, hi = q.min(0), q.max(0); stub = 0.5
    k = min(0.85 * cw / (hi[0] - lo[0]), box[1] / max(-lo[0], hi[0]), (box[3] - box[2] - stub) / (hi[1] - lo[1]))
    r, o = leaf(geo, 5.0 * k, box[2] + stub - lo[1] * k)
    petiole(geo, r, np.array([r.uniform(-0.1, 0.1), MARGIN * ch + 0.03, 0.0]), o, heading(0.0, 0.1), lid, 0.05, 0.042, woody=0.16)

# ====================================================================== Japanese black pine (Pinus thunbergii)
def pine_needle(geo, rng, p0, d, L, w, ref, lid):
    """A stiff half-round needle: slightly bowed and twisted, sharp at the tip."""
    s = np.concatenate([np.linspace(0, 0.94, 10), [0.975, 1.0]]); n = len(s)
    e1 = unit(np.cross(d, ref)); e2 = np.cross(d, e1); k1, k2 = rng.normal(0, 0.06), rng.normal(0, 0.08)
    D = unit(d[None] + (s[:, None] * k1) * e1 + (s[:, None] ** 2 * k2) * e2)
    C = p0 + np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (D[:-1] + D[1:]) * np.diff(s)[:, None] * L, 0)])
    r = 0.5 * w * (1 - 0.14 * s) * np.clip((1 - s) / 0.045, 0.2, 1) ** 0.75
    tube(geo, C, r, profile=NEEDLE, twist=rng.uniform(0.7, 2.6) * rng.choice([-1, 1]) * s, ref=ref, shade=0.655 + 0.085 * sstep(0, 0.4, s), leaf_id=lid, tau=1.0)

PINE = [   # shoot length, lean, bend, fascicles, needle length, spread from the axis at the bottom and the top of the tuft, bud length
    dict(view='side', Ls=3.4, lean=-3, bend=0.00, nf=90, L0=11.4, spread=(104, 10), pw=1.0, zone=0.42, bud=2.0, r=0.30),
    dict(view='side', Ls=3.0, lean=6, bend=0.04, nf=86, L0=11.2, spread=(102, 13), pw=1.0, zone=0.36, bud=1.7, r=0.29),
    dict(view='top', Ls=3.2, lean=0, bend=0.00, nf=90, L0=9.8, spread=(98, 38), pw=1.5, zone=0.40, bud=1.8, r=0.30),
    dict(view='side', Ls=8.2, lean=-9, bend=0.16, nf=74, L0=9.2, spread=(76, 20), pw=1.0, zone=0.28, bud=1.3, r=0.21),
]

def pine_tuft(geo, rng, cw, ch, v, rich=0):
    """A shoot clothed in needle pairs (fascicles) in a spiral, each pair in its papery sheath, around the white candle.
       Built along +y; the top view turns the same tuft to face the camera from the cell centre."""
    sp = PINE[v]; box = cell_box(cw, ch); ids = Ids(rng.random()); top = sp['view'] == 'top'
    if top: M = rot_axis((1, 0, 0), PI / 2); O = np.array([0.0, ch / 2, -sp['Ls'] - 0.4])
    else: M = rot_axis((0, 0, 1), -rad(sp['lean'])); O = np.array([0.0, MARGIN * ch + 0.08, 0.0])
    Ls, rs = sp['Ls'], sp['r']
    s = np.linspace(0, 1, 16); A = np.stack([sp['bend'] * Ls * s ** 2, Ls * s, 0 * s], -1); At = unit(np.gradient(A, axis=0))
    a = np.arange(10) * 2 * PI / 10
    scales = 1 + 0.07 * np.cos(a[None] * 5 + s[:, None] * Ls * 9.0) * np.cos(s[:, None] * Ls * 7.0)
    tube(geo, O + A @ M.T, rs * (1 - 0.1 * s), 10, bump=scales, wood=1.0, shade=0.50 + 0.10 * np.cos(s * Ls * 7.0), tau=0.0)
    tip, tdir = O + A[-1] @ M.T, At[-1] @ M.T
    bud(geo, tip - 0.1 * tdir, tdir, sp['bud'], rs * 1.02, 12, scales=0.05, wood=1.0, shade=0.97, tau=0.0)       # the candle
    cand = tip[None] + np.linspace(0.1, 1.0, 8)[:, None] * sp['bud'] * tdir
    for k in range(3):                                                # smaller buds in a ring at its foot
        az = k * 2.1 + rng.uniform(0, 1); side = (math.cos(az) * np.array([1.0, 0, 0]) + math.sin(az) * np.array([0, 0, 1.0])) @ M.T
        bud(geo, tip + 0.2 * side, unit(tdir + 0.45 * side), sp['bud'] * rng.uniform(0.38, 0.5), rs * 0.52, 8, scales=0.04, wood=1.0, shade=0.93, tau=0.0)
    flat = 1.0 if top else 0.42                                       # side views: fewer needles pointing straight at the viewer
    nf = min(90, sp['nf'] + 6 * rich); over = max(0, rich - (90 - sp['nf']) // 6); s0 = sp['spread'][0] + 2 * over
    for i in range(nf):
        f = (i + 0.5) / nf; q = sp['zone'] + (1 - sp['zone']) * f ** 0.85
        c, t = np.array([np.interp(q, s, A[:, j]) for j in range(3)]), unit(np.array([np.interp(q, s, At[:, j]) for j in range(3)]))
        az = i * 2.39996 + rng.uniform(-0.25, 0.25); th = rad(s0 + (sp['spread'][1] - s0) * f ** sp['pw'] + rng.normal(0, 5))
        radial = np.array([math.cos(az), 0.0, math.sin(az)])
        d = unit(math.cos(th) * t + math.sin(th) * radial * np.array([1, 1, flat]))
        p = O + (c + rs * 0.9 * radial) @ M.T; dw = d @ M.T
        L = min(sp['L0'] + 0.4 * over, 12.0) * rng.uniform(0.9, 1.06); hx = math.hypot(dw[0], dw[1])
        if hx > 1e-3: L = min(L, box_reach(box, p, math.atan2(dw[0], dw[1])) / hx * rng.uniform(0.88, 0.985))
        if not top:                                                   # keep the candle in view: few needles cross in front of it
            pts = p[None] + np.linspace(0, 1, 14)[:, None] * L * dw
            near = np.min(np.hypot(pts[:, None, 0] - cand[None, :, 0], pts[:, None, 1] - cand[None, :, 1]), 1) < 0.30
            if np.any(near & (pts[:, 2] > 0)) and rng.random() < 0.85: continue
        if L < 5.5 or not (box[0] < p[0] < box[1] and box[2] < p[1] < box[3]): continue
        lid = ids.next(); Lh = rng.uniform(0.6, 0.95); wn = rng.uniform(0.140, 0.160) * min(1 + 0.05 * over, 1.2)
        b = unit(np.cross(dw, rng.normal(size=3))); e = np.cross(b, dw); half = rad(rng.uniform(2.5, 6.5))
        for a in range(5):
            mk = geo.mark()
            tube(geo, p + np.linspace(0, 1, 4)[:, None] * Lh * dw, np.array([0.088, 0.086, 0.078, 0.066]), 6, wood=1.0, shade=np.array([0.46, 0.52, 0.60, 0.66]), tau=0.0)
            for sg in (-1, 1):                                        # the two needles of the pair, flat faces together
                dn = unit(dw * math.cos(half) + sg * e * math.sin(half))
                pine_needle(geo, rng, p + 0.25 * Lh * dw + sg * 0.035 * e, dn, L * 0.93 ** a * rng.uniform(0.97, 1.0), wn, sg * np.cross(e, dn), lid)
            if geo.fits(mk, box): break
            geo.rollback(mk)

# ====================================================================== bamboo (Phyllostachys)
def bamboo_leaf(geo, rng, p0, th, L, W, lid, side, arc_k=1.0):
    """Lanceolate blade: rounded base on a short stalk, long tapering tip, parallel veins, keeled, drooping toward the tip."""
    nu = 50; s = np.linspace(0, 1, nu); t = (s - 0.26) / 0.74
    C, T = ribbon(p0, th, rad(rng.uniform(2, 14)), L, s, side * rad(rng.uniform(12, 40)) * arc_k, -rad(rng.uniform(22, 50)), 1.7, 1.8)
    f = np.where(s < 0.26, np.sin(0.5 * PI * np.clip(s / 0.26, 0, 1)) ** 0.62, 0.86 * np.cos(0.5 * PI * np.clip(t, 0, 1)) ** 1.5 + 0.14 * (1 - np.clip(t, 0, 1)))
    w = np.maximum(0.5 * W * f, np.where(s < 0.02, 0.035, 0.004))
    Y, v = columns((1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0), w, w, np.full(nu, 0.035))
    av = np.abs(v)[None]; veinM = (v == 0)[None] * np.ones((nu, 1)); veinS = (np.isclose(av, 2 / 6) | np.isclose(av, 4 / 6)) * np.ones((nu, 1))
    Z = rng.uniform(0.08, 0.2) * np.abs(Y) - rng.uniform(0.0, 0.25) * Y * Y / W - 0.006 * veinS - 0.012 * veinM
    P = sweep(C, T, rad(rng.uniform(-22, 22)) + rad(rng.uniform(-30, 30)) * s, Y, Z)
    geo.grid(P, shade=0.72 + 0.11 * veinM + 0.07 * veinS, leaf_id=lid, tau=1 + 0.7 * veinM + 0.25 * veinS)

BAMBOO = [   # main twig lean and length; leaves at its tip; branches (position, side, angle, length, leaves, [branch of the branch])
    dict(lean=-5, L=9.0, n=5, br=[(0.45, -1, 44, 4.6, 4)]),
    dict(lean=6, L=8.4, n=4, br=[(0.36, 1, 46, 4.4, 3), (0.70, -1, 40, 3.6, 4)]),
    dict(lean=-2, L=9.6, n=6, br=[(0.40, 1, 44, 5.2, 3, (0.55, -1, 38, 3.0, 3))]),
    dict(lean=11, L=7.6, n=5, br=[(0.55, -1, 50, 5.4, 5)]),
]

def bamboo_spray(geo, rng, cw, ch, v, rich=0):
    """A wiry twig with a kink at every node, branching once or twice; each tip carries a fan of leaves."""
    sp = BAMBOO[v]; box = cell_box(cw, ch); ids = Ids(rng.random())
    def fan(tip, th, n, back):
        for k in range(n):
            t = k / max(n - 1, 1); side = (1 if k % 2 else -1) * (1 if rng.random() < 0.5 or k else 1)
            ang0 = rad(rng.uniform(-9, 9)) if k == n - 1 else side * rad(68 - 46 * t + rng.uniform(-8, 8))
            L0 = float(np.clip((8.4 + 3.2 * t ** 0.7) * rng.uniform(0.95, 1.05), 8.0, 12.0)); base = tip - (1 - t) * back * heading(th)
            lid = ids.next()
            for a in range(9):                                        # a leaf that would leave the cell turns toward the room above
                hd, L = (th + ang0) * 0.84 ** a + (rad(rng.uniform(-7, 7)) if a else 0.0), max(8.0, L0 * 0.96 ** a); W = float(np.clip(L * rng.uniform(0.118, 0.140), 1.0, 1.6)); mk = geo.mark()
                st = base + np.linspace(0, 1, 4)[:, None] * 0.42 * heading(hd, 0.12)
                tube(geo, st, np.array([0.05, 0.042, 0.040, 0.040]), 6, wood=np.array([1.0, 0.5, 0.0, 0.0]), shade=0.74, leaf_id=lid, tau=3.0)
                bamboo_leaf(geo, rng, st[-1], hd, L, W, lid, (side if k < n - 1 else rng.choice([-1, 1])) * (1 if a < 3 else -1), 0.7 ** a)
                if geo.fits(mk, box): break
                geo.rollback(mk)
    def twig(p0, th0, L, r0, r1, n, branches):
        nn = max(2, int(round(L / 3.2))); m = 8 * nn + 1; s = np.linspace(0, 1, m)
        kink = np.cumsum(np.concatenate([[0], rng.uniform(4, 9, nn - 1) * np.where(np.arange(nn - 1) % 2, -1, 1)]))    # a zigzag from node to node
        th = th0 + rad(kink)[np.minimum((s * nn).astype(int), nn - 1)]
        Tn = np.stack([np.sin(th), np.cos(th), 0.02 * np.ones(m)], -1); C = p0 + np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (Tn[:-1] + Tn[1:]) * L / (m - 1), 0)])
        node = sum(np.exp(-((s - j / nn) * L / 0.16) ** 2) for j in range(1, nn + 1))
        tube(geo, C, (r0 + (r1 - r0) * s) * (1 + 0.4 * node), 7, wood=1.0, shade=0.70 + 0.14 * node, tau=0.0)
        for q, side, ang, Lb, nb, *sub in branches:
            i = int(round(q * nn)) * 8; i = min(max(i, 8), m - 1)
            twig(C[i], th[i] + side * rad(ang + rng.uniform(-5, 5)), Lb * rng.uniform(0.92, 1.05), r1 * 1.05, r1 * 0.85, nb, sub)
        fan(C[-1], th[-1], n, min(2.0, 0.3 * L))
    twig(np.array([0.0, MARGIN * ch + 0.02, 0.0]), rad(sp['lean']), sp['L'] * rng.uniform(0.96, 1.03), 0.078, 0.050, sp['n'], sp['br'])

# ====================================================================== satsuki azalea
def azalea_leaf(geo, rng, p0, th, el, L, W, lid):
    """Small elliptic-lanceolate leaf: convex and a little recurved, impressed midrib, faint side veins, entire margin."""
    nu = 24; s = np.linspace(0, 1, nu)
    C, T = ribbon(p0, th, el, L, s, rad(rng.uniform(-10, 10)), -rad(rng.uniform(14, 42)), 1.0, 1.5)
    w = np.maximum(0.5 * W * np.sin(PI * s ** 1.12) ** 0.85, np.where(s < 0.06, 0.03, 0.004))
    Y, v = columns((0.42, 0.76, 1.0), w, w, np.full(nu, 0.022))
    av = np.abs(v)[None]; veinM = (v == 0)[None] * np.ones((nu, 1)); veinS = ((np.arange(nu) % 4 == 2) * (s > 0.1) * (s < 0.9))[:, None] * (1 - av) * (v != 0)[None]
    Z = -rng.uniform(0.18, 0.42) * Y * Y / W - 0.008 * veinM - 0.004 * veinS
    P = sweep(C, T, rad(rng.uniform(-14, 14)), Y, Z, shear=0.35)
    geo.grid(P, shade=0.72 + 0.10 * veinM + 0.05 * veinS, leaf_id=lid, tau=1 + 0.7 * veinM + 0.2 * veinS)

def azalea_shoots(geo, rng, cw, ch, v, rich=0):
    """The surface of a clipped shrub: a main shoot from the bottom-centre ending in a whorl of leaves that faces the
       viewer, and shorter side shoots with whorls of their own set further back, filling the cell."""
    box = cell_box(cw, ch); ids = Ids(rng.random())
    def whorl(c, tx, ty, n, Lmax):
        axis = unit(np.array([tx, ty, 1.0])); ex = unit(np.cross([0, 1.0, 0], axis)); ey = np.cross(axis, ex); a0 = rng.uniform(0, 6.28)
        for k in range(n):
            f = k / n; az = a0 + k * 2.39996 + rng.uniform(-0.2, 0.2); el = rad(6 + 58 * f ** 1.5 + rng.uniform(-5, 5))
            d = math.cos(el) * (math.cos(az) * ex + math.sin(az) * ey) + math.sin(el) * axis
            th, e = math.atan2(d[0], d[1]), math.asin(float(np.clip(d[2], -1, 1)))
            L0 = float(np.clip(Lmax * (1 - 0.36 * f ** 1.4) * rng.uniform(0.92, 1.06), 2.0, 3.5)); p = c + 0.10 * (math.cos(az) * ex + math.sin(az) * ey) + 0.035 * k * axis
            lid = ids.next()
            for a in range(8):                                        # a leaf that would leave the cell stands up toward the viewer
                L = max(2.0, L0 * 0.93 ** a); W = float(np.clip(L * rng.uniform(0.28, 0.35), 0.7, 1.2)); mk = geo.mark()
                st = p + np.linspace(0, 1, 3)[:, None] * 0.22 * d
                tube(geo, st, np.array([0.034, 0.030, 0.030]), 5, wood=np.array([0.8, 0.2, 0.0]), shade=0.70, leaf_id=lid, tau=3.0)
                azalea_leaf(geo, rng, st[-1], th, min(e + 0.17 * a, 1.25), L, W, lid)
                if geo.fits(mk, box): break
                geo.rollback(mk)
        bud(geo, c + 0.03 * n * axis - 0.1 * axis, axis, 0.5, 0.11, 7, scales=0.03, wood=1.0, shade=0.80, tau=0.0)
    def stem(p0, p1, r0, r1):
        s = np.linspace(0, 1, 14)[:, None]; pc = 0.5 * (p0 + p1) + np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.4), -0.3])
        tube(geo, (1 - s) ** 2 * p0 + 2 * s * (1 - s) * pc + s ** 2 * p1, r0 + (r1 - r0) * s[:, 0], 7, wood=1.0, shade=0.52 + 0.08 * np.sin(s[:, 0] * 20), tau=0.0)
    base = np.array([0.0, MARGIN * ch + 0.12, -0.6])
    main = np.array([rng.uniform(-0.7, 0.7), ch * rng.uniform(0.50, 0.58), 0.0]); cs = [main]
    for k in range([9, 9, 9, 10][v] + rich):                                  # side whorls: each as far as possible from those already placed
        cand = np.stack([rng.uniform(box[0] + 1.0, box[1] - 1.0, 80), rng.uniform(box[2] + 1.1, box[3] - 1.0, 80)], -1)
        dmin = np.min([np.hypot(cand[:, 0] - c[0], cand[:, 1] - c[1]) for c in cs], 0)
        j = int(np.argmax(dmin)); cs.append(np.array([cand[j, 0], cand[j, 1], -rng.uniform(0.7, 2.0)]))
    fork = base + (main - base) * rng.uniform(0.25, 0.4)
    for c in cs[1:]:
        stem(fork + (c - fork) * 0.0, c, 0.07, 0.05); whorl(c, rng.uniform(-0.35, 0.35) + 0.08 * (c[0] - main[0]), rng.uniform(-0.3, 0.3) + 0.08 * (c[1] - main[1]), int(rng.integers(9, 14)), rng.uniform(2.6, 3.3))
    stem(base, fork, 0.11, 0.095); stem(fork, main, 0.095, 0.07)
    whorl(main, rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.25), int(rng.integers(12, 15)), 3.45)

# ====================================================================== Japanese painted fern (Athyrium niponicum)
def fern_pinna(geo, rng, p0, th, el, L, lid, arc, droop, roll, paint=1.0):
    """One pinna: a strip cut almost to its midrib into forward-leaning, toothed lobes (the pinnules), tapering to a
       point. The blade is lightest along the midrib and greener toward the tips of the lobes."""
    rl = 12; nl = max(3, int(round(L / 0.50))); nu = nl * rl + 1; i = np.arange(nu); t = i / (nu - 1)
    C, T = ribbon(p0, th, el, L, t, arc, droop, 1.2, 1.5)
    Wp = L * rng.uniform(0.200, 0.230) + 0.16
    env = Wp * np.sin(0.5 * PI * np.clip(t / 0.10, 0, 1)) ** 0.6 * (1 - t ** 1.7) ** 0.9
    ph = (i % rl) / rl; prof = np.sin(PI * ph) ** 0.5 * (1 - 0.15 * (i % 3 == 1))            # a lobe, with small teeth
    cut = 0.14 + 0.5 * t ** 1.6                                         # lobes merge toward the tip of the pinna
    w = np.maximum(env * (cut + (1 - cut) * prof), 0.006)
    Y, v = columns((0.32, 0.66, 1.0), w * rng.uniform(0.92, 1.0), w, np.full(nu, 0.022))
    av = np.abs(v)[None]; mid = (v == 0)[None] * np.ones((nu, 1))
    glow = np.exp(-(av * w[:, None] / (0.55 * Wp)) ** 2) * (1 - 0.3 * t[:, None])
    Z = 0.12 * np.abs(Y) + 0.012 * np.sin(PI * ph)[:, None] * 4 * av * (1 - av) - 0.008 * mid - 0.10 * Y * Y / Wp
    P = sweep(C, T, roll, Y, Z, shear=0.38)
    geo.grid(P, shade=0.615 + 0.30 * paint * glow + 0.04 * mid, leaf_id=lid, tau=1 + 0.6 * mid)

FERN = [   # pairs of pinnae, lean, sideways bend toward the tip, rise at the base, how far the tip arches away
    dict(pairs=17, lean=-2, bend=14, el0=8, droop=-34), dict(pairs=15, lean=3, bend=-20, el0=12, droop=-44),
    dict(pairs=20, lean=0, bend=8, el0=6, droop=-28), dict(pairs=14, lean=-4, bend=24, el0=10, droop=-40),
]

def fern_frond(geo, rng, cw, ch, v, rich=0):
    """One frond: stipe and rachis up the middle, pinnae in near-opposite pairs, longest a third of the way up."""
    sp = FERN[v]; box = cell_box(cw, ch, 0.06); ids = Ids(rng.random())
    s = np.linspace(0, 1, 90); p0 = np.array([0.0, MARGIN * ch + 0.02, 0.0])
    path = lambda L: ribbon(p0, rad(sp['lean']), rad(sp['el0']), L, s, rad(sp['bend']), rad(sp['droop']), 2.6, 1.5)
    C, T = path(1.0); L = (box[3] - box[2] - 0.5) / (C[-1, 1] - C[0, 1]); C, T = path(L)
    th_r = rad(sp['lean']) + rad(sp['bend']) * s ** 2.6; el_r = rad(sp['el0']) + rad(sp['droop']) * s ** 1.5
    at = lambda q: (np.array([np.interp(q, s, C[:, i]) for i in range(3)]), float(np.interp(q, s, th_r)), float(np.interp(q, s, el_r)))
    tube(geo, C, 0.03 + 0.15 * (1 - s) ** 0.8, 8, wood=1.0, shade=0.50 + 0.12 * s, tau=0.0)
    n = sp['pairs']; sb, st = 0.085 + 0.02 * rng.random(), 0.935
    Lmax = min(6.8, (box[1] - box[0]) / 2 + 0.3)
    for k in range(n):
        f = k / (n - 1); gap = (st - sb) * (1 - (1 - (k + 1) / (n - 1)) ** 1.22 - (1 - (1 - f) ** 1.22)) if k < n - 1 else 0.01
        for side in (-1, 1):
            q = sb + (st - sb) * (1 - (1 - f) ** 1.22) + (0.42 * gap if side * (1 if v % 2 else -1) > 0 else 0.0)
            p, th, el = at(min(q, st)); a = rad(80 - 22 * f + rng.uniform(-4, 4))
            L0 = Lmax * float(np.interp(q, [sb, 0.20, 0.33, 0.55, 0.80, st], [0.58, 0.90, 1.0, 0.84, 0.52, 0.20])) * rng.uniform(0.95, 1.03)
            for t in range(6):
                Lp = L0 * 0.94 ** t; lid = ids.next(); mk = geo.mark()
                fern_pinna(geo, rng, p + np.array([0, 0, 0.05]), th + side * a, el - rad(rng.uniform(2, 10)), Lp, lid, -side * rad(rng.uniform(8, 20)), -rad(rng.uniform(4, 22)), side * rad(rng.uniform(-6, 14)))
                if geo.fits(mk, box): break
                geo.rollback(mk)
    p, th, el = at(st)                                                # the tip of the frond: one last pinna along the rachis
    fern_pinna(geo, rng, p, th, el, (1 - st) * L - 0.1, ids.next(), 0.0, -0.1, 0.0)

# ====================================================================== flowers: shared pieces (three-level atlases)
def frame(axis, spin=0.0):
    """Flower frame -> cell, as columns: local +z is the way the flower faces, spin turns it about that axis."""
    a = unit(np.asarray(axis, float)); ref = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.95 else np.array([0.0, 0.0, -1.0])
    ex = unit(np.cross(ref, a)); ey = np.cross(a, ex); c, s = math.cos(spin), math.sin(spin)
    return np.stack([ex * c + ey * s, ey * c - ex * s, a], 1)
def bezier(p0, p1, p2, p3, s):
    s = np.asarray(s, float)[:, None]; return (1 - s) ** 3 * p0 + 3 * s * (1 - s) ** 2 * p1 + 3 * s * s * (1 - s) * p2 + s ** 3 * p3
def leaf_stalk(geo, p0, p1, d0, lid, r=0.05):
    """Leaf-coloured stalk from p0 (leaving along d0) to p1; one level all the way, unlike petiole()."""
    s = np.linspace(0, 1, 10)[:, None]; pc = p0 + d0 * 0.45 * np.linalg.norm(p1 - p0)
    tube(geo, (1 - s) ** 2 * p0 + 2 * s * (1 - s) * pc + s ** 2 * p1, r, 6, shade=0.70, leaf_id=lid, tau=3.0)

# ====================================================================== Yoshino cherry (Prunus x yedoensis)
def petal_mesh(rng, L, asp=0.86, notch=0.11, cup=0.3, hollow=0.25, wave=0.02, skew=0.0, ridge=0.0, nr=9, nc=21):
    """A cherry petal in its own frame (cm): base at the origin, tip along +y, upper face +z. A fan of rows from the
       base: broad and rounded, widest just past the middle, a small notch at the tip, cupped along and across.
       Returns P (rows, cols, 3) and the coordinates of the rows t (0 base .. 1 edge) and columns u (-1 .. 1 across)."""
    t = np.linspace(0, 1, nr); u = np.linspace(-0.97, 0.97, nc); phi = rad(62.0) * u
    p = float(np.interp(asp, [0.66, 0.745, 0.856, 0.985], [1.3, 0.95, 0.65, 0.42]))       # outline exponent for the wanted width / length
    rim = L * np.cos(0.5 * PI * np.abs(u)) ** p * (1 - notch * np.exp(-np.abs(phi / 0.11) ** 1.6)) * (1 + skew * u * (1 - u * u) * 2.6)
    foot = 0.02 * L / np.cos(phi)                                    # the base is a short straight edge, not a point
    r = foot[None] + t[:, None] * (rim - foot)[None]; X, Y = r * np.sin(phi)[None], r * np.cos(phi)[None]; f1 = rng.uniform(0, 6.28)
    Z = cup * (X * X + Y * Y) / L + hollow * X * X / L + wave * L * np.sin(2.6 * PI * u + f1)[None] * (t ** 2)[:, None] \
        - ridge * L * (np.cos(u * 6.5 * PI) ** 8)[None] * np.sin(PI * t)[:, None]
    return np.stack([X, Y, Z], -1), t, u
def petal_shade(t, u, vein=0.0, lo=0.56, hi=0.86):
    """R over a petal: lo at the base (the deeper pink heart of the flower) rising to hi over the blade; fine veins."""
    return lo + (hi - lo) * sstep(0.04, 0.62, t)[:, None] - vein * (np.cos(u * 6.5 * PI) ** 8)[None] * (1 - 0.7 * t)[:, None]
def petal_tau(t): return 1 + 0.6 * (1 - sstep(0.0, 0.5, t))        # a petal is thicker toward its base

def cherry_flower(geo, rng, c, axis, D, lid):
    """An open blossom facing along axis; c is the mouth of the calyx cup. Five petals, each rolled so that it lies over
       the next, the dark eye, a tuft of stamens, and behind them the calyx cup with its five sepals (wood level)."""
    M = frame(axis, rng.uniform(0, 2 * PI)); roll = rng.choice([-1, 1]) * rad(rng.uniform(7, 14)); cup = rng.uniform(0.16, 0.40); ez = np.array([0.0, 0.0, 1.0])
    for k in range(5):
        P, t, u = petal_mesh(rng, 0.5 * D * rng.uniform(0.92, 1.03) - 0.06, rng.uniform(0.82, 0.92), rng.uniform(0.07, 0.15), cup * rng.uniform(0.8, 1.2),
                             rng.uniform(0.1, 0.4), rng.uniform(0.01, 0.035), rng.uniform(-0.05, 0.05))
        P = (P @ rot_axis((0, 1, 0), roll).T + np.array([0.0, 0.06, 0.0])) @ rot_axis((0, 0, 1), k * 2 * PI / 5 + rng.normal(0, 0.07)).T
        geo.grid(P @ M.T + c, shade=petal_shade(t, u), leaf_id=lid, wood=PETAL, tau=petal_tau(t))
    a = ring(10); rr, zz = np.array([0.03, 0.12, 0.21]), np.array([-0.07, -0.03, 0.035])               # the eye
    P = np.stack([rr[:, None] * a[None, :, 0], rr[:, None] * a[None, :, 1], zz[:, None] * np.ones((1, 10))], -1)
    geo.grid(P @ M.T + c, wrap=True, shade=np.array([0.36, 0.42, 0.50]), leaf_id=lid, wood=PETAL, tau=2.0)
    s = np.array([0.0, 0.5, 0.92, 1.0, 1.07, 1.13])[:, None]
    for j in range(int(rng.integers(20, 27))):                        # stamens: a fine filament and a pale anther
        az = j * 2.39996 + rng.uniform(-0.3, 0.3); rd = np.array([math.cos(az), math.sin(az), 0.0]); sp = rad(rng.uniform(6, 40)); Lf = rng.uniform(0.5, 0.9)
        C = rng.uniform(0.04, 0.15) * rd + s * Lf * (math.cos(sp) * ez + math.sin(sp) * rd) - 0.10 * Lf * np.sin(PI * np.clip(s, 0, 1)) * rd
        tube(geo, C @ M.T + c, np.array([0.020, 0.016, 0.015, 0.040, 0.045, 0.030]), 4, shade=np.array([0.70, 0.84, 0.88, 1.0, 1.0, 1.0]), leaf_id=lid, wood=PETAL, tau=0.0)
    h = 0.5; zc = np.array([-h, -0.72 * h, -0.45 * h, -0.24 * h])[:, None] * ez                       # the calyx cup; it ends under the eye
    tube(geo, zc @ M.T + c, np.array([0.05, 0.10, 0.125, 0.12]), 7, wood=1.0, shade=np.array([0.50, 0.56, 0.60, 0.58]), leaf_id=lid, tau=0.0)
    t = np.linspace(0, 1, 4); w = 0.115 * (1 - t) ** 0.8 + 0.008
    for k in range(5):                                                # sepals: between the petals, behind them
        P = np.stack([w[:, None] * np.array([-1.0, 0.0, 1.0])[None], (0.09 + 0.40 * t)[:, None] * np.ones((1, 3)), (-0.035 - 0.14 * t ** 1.5)[:, None] * np.ones((1, 3))], -1)
        geo.grid(P @ rot_axis((0, 0, 1), (k + 0.5) * 2 * PI / 5).T @ M.T + c, shade=0.60, leaf_id=lid, wood=1.0, tau=0.0)

def cherry_bud(geo, rng, b, d, lid):
    """An unopened blossom: the ovoid of furled petals in its calyx."""
    tube(geo, b + np.linspace(-0.42, 0.0, 4)[:, None] * d, np.array([0.05, 0.10, 0.12, 0.13]), 7, wood=1.0, shade=0.56, leaf_id=lid, tau=0.0)
    bud(geo, b - 0.10 * d, d, rng.uniform(0.95, 1.2), rng.uniform(0.25, 0.30), 9, wood=PETAL, shade=0.66, leaf_id=lid, tau=3.0)
    bud(geo, b - 0.12 * d, d, 0.55, 0.215, 7, wood=1.0, shade=0.58, leaf_id=lid, tau=0.0)

def cherry_leaf(geo, rng, p0, th, el, L, W, lid, side):
    """Ovate blade with a drawn-out tip. The rows lean forward along the side veins (8 to 10 pairs, alternating left
       and right), two sharp forward-pointing teeth to a vein; quilted between the veins, lightly keeled."""
    nv = int(rng.integers(8, 11)); rpv = 6; nu = nv * rpv + 8; i = np.arange(nu); s = i / (nu - 1.0); sm = rng.uniform(0.33, 0.40)
    C, T = ribbon(p0, th, el, L, s, side * rad(rng.uniform(-12, 14)), -rad(rng.uniform(8, 30)), 1.3, 1.6)
    t2 = np.clip((s - sm) / (1 - sm), 0, 1)
    env = 0.5 * W * np.where(s < sm, np.sin(0.5 * PI * np.clip(s / sm, 0, 1)) ** 0.72, 0.86 * np.cos(0.5 * PI * t2) ** 1.55 + 0.14 * (1 - t2))
    def half(shift):
        j = i + shift; tooth = np.array([0.30, 0.68, 1.0])[j % 3]
        amp = np.minimum(0.042 * W * rng.uniform(0.7, 1.25, nu // 3 + 3)[j // 3], 0.42 * env) * sstep(0.03, 0.10, s)
        return np.maximum(env - amp * (1 - tooth), 0.004), ((j % rpv) == rpv - 1) * (s > 0.05) * (s < 0.93) * 1.0, ((j % rpv) + 1.0) / rpv
    wl, vl, pl = half(3); wr, vr, pr = half(0)
    Y, v = columns((0.24, 0.48, 0.72, 0.90, 1.0), wl, wr, 0.040 * (1 - 0.7 * s))
    left = (v < 0)[None]; av = np.abs(v)[None]; mid = (v == 0)[None] * np.ones((nu, 1))
    veinS = np.where(left, vl[:, None], vr[:, None]) * (1 - 0.5 * av) * (v != 0)[None]; veinM = mid * (1 - 0.4 * s)[:, None]
    ph = np.where(left, pl[:, None], pr[:, None])
    Z = 0.022 * np.sin(PI * ph) * 4 * av * (1 - av) - 0.014 * veinS * (1 - av ** 2) - 0.024 * veinM + rng.uniform(0.05, 0.16) * np.abs(Y) - rng.uniform(0.0, 0.10) * Y * Y / W
    P = sweep(C, T, rad(rng.uniform(-20, 20)) + rad(rng.uniform(-14, 14)) * s, Y, Z, shear=0.8)
    geo.grid(P, shade=0.72 + 0.11 * veinM + 0.08 * veinS, leaf_id=lid, tau=1 + 0.8 * veinM + 0.3 * veinS)

CHERRY = [   # lean, bend and length of the twig; side twigs (position, side, angle, length, bend); fork = it ends in two leaders (angle, length)
    dict(lean=-5, bend=14, L=24.5, side=[(0.15, -1, 56, 14.5, -12), (0.30, 1, 52, 14.0, 14), (0.52, -1, 46, 10.0, -10), (0.68, 1, 44, 8.0, 8)]),
    dict(lean=13, bend=-26, L=17.0, side=[(0.30, 1, 50, 13.0, 18), (0.42, -1, 58, 14.0, -18), (0.74, 1, 56, 8.5, 10)], fork=(24, 9.5)),
    dict(lean=4, bend=-12, L=20.5, side=[(0.24, -1, 62, 10.5, -14), (0.42, 1, 58, 10.0, 12), (0.66, -1, 48, 6.5, -8)]),
    dict(lean=-11, bend=26, L=19.0, side=[(0.20, -1, 58, 9.5, -16), (0.34, 1, 62, 10.5, 14), (0.60, -1, 50, 7.0, -10)]),
]

def cherry_spray(geo, rng, cw, ch, v, rich=0, bare=False):
    """Cells 0 and 1: a dark twig in bloom, an umbel of blossoms on thin stalks at every node. Cells 2 and 3: the same
       kind of twig in leaf, one leaf to a node on alternate sides. Flowers and leaves settle where they overlap least."""
    sp = CHERRY[v]; box = cell_box(cw, ch); ids = Ids(rng.random()); laid = []; bloom = v < 2
    K = 2.0 if bare else 1.0                                          # see maple_spray
    def umbel(p, hd, n):
        o = p + rng.uniform(0.25, 0.5) * (2.2 if bare else 1) * heading(hd, rng.uniform(0.1, 0.7))
        tube(geo, np.stack([p, 0.5 * (p + o), o]), np.array([0.075, 0.065, 0.06]) * K, 6, wood=1.0, shade=0.44, tau=0.0)       # the spur
        for k in range(3): bud(geo, o - 0.08 * heading(hd), heading(hd + rad(rng.uniform(-70, 70)), rng.uniform(0.0, 0.9)), 0.30 * (1.6 if bare else 1), 0.07 * (1.45 if bare else 1), 6, wood=1.0, shade=0.50, tau=0.0)
        if bare: return                                               # winter: the spur and its cluster of fat flower buds
        for k in range(n):
            kind = int(rng.choice(4, p=[0.48, 0.31, 0.12, 0.09]))    # face-on, three-quarter, side-on, from behind
            closed = rng.random() < 0.09; D = rng.uniform(3.0, 3.5); best = None
            for _ in range(12):                                       # candidate poses: the one overlapping its neighbours least wins
                ph = hd + rad(rng.uniform(-85, 85)); Lp = rng.uniform(1.7, 2.3)
                if kind == 3: pe, ax = -rad(rng.uniform(5, 30)), heading(ph + rad(rng.uniform(-40, 40)), -rad(rng.uniform(30, 65)))
                elif kind == 2: pe, ax = rad(rng.uniform(0, 30)), heading(ph + rad(rng.uniform(-25, 25)), rad(rng.uniform(2, 22)))
                elif kind == 1: pe, ax = rad(rng.uniform(10, 45)), heading(ph + rad(rng.uniform(-30, 30)), rad(rng.uniform(32, 58)))
                else: pe, ax = rad(rng.uniform(20, 60)), unit(np.array([0.0, 0.0, 1.0]) + rng.uniform(0, 0.35) * heading(ph + rad(rng.uniform(-60, 60))))
                b = o + Lp * heading(ph, pe); c = b + 0.5 * ax; rp = 0.3 if closed else 0.5 * D * (0.5 + 0.5 * abs(ax[2])); ctr = c[:2] + (0.0 if closed else 0.12 * D) * ax[:2]
                cost = sum(max(0.0, 0.8 * (rp + q[2]) - math.hypot(ctr[0] - q[0], ctr[1] - q[1])) ** 2 for q in laid)
                far = rp + 0.3; cost += 30 * (max(0, box[0] - ctr[0] + far) + max(0, ctr[0] + far - box[1]) + max(0, box[2] - ctr[1] + far) + max(0, ctr[1] + far - box[3])) ** 2
                if best is None or cost < best[0]: best = (cost, ph, pe, Lp, ax, b, c, ctr, rp)
            _, ph, pe, Lp, ax, b, c, ctr, rp = best; lid = ids.next(); mk = geo.mark()
            if closed: Lp *= 0.75; b = o + Lp * heading(ph, pe); ax = unit(heading(ph, pe) + 0.4 * ax)
            tube(geo, bezier(o, o + 0.5 * Lp * heading(ph, pe), b - 0.6 * ax, b, np.linspace(0, 1, 9)), 0.024, 5, wood=1.0, shade=0.52, tau=0.0)
            if closed: cherry_bud(geo, rng, b, ax, lid)
            else: cherry_flower(geo, rng, c, ax, D, lid)
            if not geo.fits(mk, box): geo.rollback(mk); continue
            laid.append((ctr[0], ctr[1], rp))
    def leaf(node, t, sd):
        if bare: return
        best = None
        for _ in range(16):
            hd = t + (sd * rad(rng.uniform(38, 112)) if sd else rad(rng.uniform(-14, 14))); Lp = rng.uniform(1.6, 2.3)
            bh = hd + (sd if sd else rng.choice([-1, 1])) * rad(rng.uniform(-24, 14)); L = rng.uniform(8.4, 11.0); k = rng.uniform(0.48, 0.55)
            end = node[:2] + Lp * heading(hd)[:2]; d = heading(bh)[:2]
            pts = [(end + f * L * d, r * k * L) for f, r in ((0.22, 0.40), (0.48, 0.44), (0.74, 0.28), (1.0, 0.06))]
            cost = sum(max(0.0, r + q[2] - math.hypot(c[0] - q[0], c[1] - q[1])) ** 2 for c, r in pts for q in laid)
            cost += 30 * sum(max(0, box[0] - c[0] + r) + max(0, c[0] + r - box[1]) + max(0, box[2] - c[1] + r) + max(0, c[1] + r - box[3]) for c, r in pts) ** 2
            if best is None or cost < best[0]: best = (cost, hd, bh, Lp, L, k, end, pts)
        _, hd, bh, Lp, L, k, end, pts = best; lid = ids.next(); o = np.array([end[0], end[1], rng.uniform(0.2, 2.4)])
        for a in range(7):                                            # a leaf that would leave the cell is made shorter, down to 8 cm
            La = max(8.0, L * 0.95 ** a); mk = geo.mark()
            cherry_leaf(geo, rng, o, bh, rng.uniform(-0.06, 0.2), La, min(k * La, 6.0), lid, sd or 1)
            if geo.fits(mk, box): break
            geo.rollback(mk)
        else: return
        leaf_stalk(geo, node, o, heading(hd, 0.15), lid); laid.extend((c[0], c[1], r) for c, r in pts)
    def twig(p0, th0, L, bend, r0, r1, level, side=(), fork=None):
        L = min(L, box_reach(box, p0, th0 + 0.6 * bend) - (1.0 if bare else 2.6 if bloom else 4.0))      # room for the flowers or leaves at its tip
        if L < 2.5: return
        n = max(10, int(L * 1.5)); s = np.linspace(0, 1, n)
        C, T = ribbon(p0, th0, rng.uniform(-0.03, 0.04), L, s, arc=bend, pa=1.3)
        at = lambda q: (np.array([np.interp(q, s, C[:, i]) for i in range(3)]), th0 + bend * q ** 1.3)
        qs = np.arange(2.6 if level == 0 else 1.5, L - 0.8, sp.get('gap', 1.7 if bloom else 1.2) - 0.1 * rich); qs = (qs + rng.uniform(-0.3, 0.3, len(qs))) / L
        swell = sum(np.exp(-((s - q) * L / 0.22) ** 2) for q in qs) + 0 * s
        tube(geo, C, (r0 + (r1 - r0) * s) * (1 + 0.3 * swell) * (K if level else 1.0 + 0.5 * (K - 1)), 8, wood=1.0, shade=0.46 + 0.04 * np.sin(s * L * 8.0) - 0.05 * swell, tau=0.0)
        for q, sd, ang, Ls, bd in side:
            p, t = at(q); twig(p, t + sd * rad(ang), Ls, rad(bd), max(0.72 * (r0 + (r1 - r0) * q), 0.08), 0.055, level + 1)
        for j, q in enumerate(qs):
            p, t = at(q); sd = 1 if (j + level) % 2 else -1
            if bloom: umbel(p, t + sd * rad(rng.uniform(35, 95)), int(rng.integers(3, 6)))
            elif bare and level < 3 and rng.random() < 0.45: twig(p, t + sd * rad(rng.uniform(40, 66)), rng.uniform(2.6, 5.5), -sd * rad(rng.uniform(0, 16)), 0.06, 0.04, 3)      # a short shoot
            else: leaf(p, t, sd); bud(geo, p + 0.05 * heading(t + sd * 1.2), heading(t + sd * 0.6, 0.2), 0.34 * (1.5 if bare else 1), 0.06 * (1.4 if bare else 1), 6, wood=1.0, shade=0.5, tau=0.0)
        p, t = at(1.0)
        if fork:
            for sd in (-1, 1): twig(p, t + sd * rad(fork[0] + rng.uniform(-4, 4)), fork[1] * rng.uniform(0.94, 1.04), -sd * rad(rng.uniform(6, 16)), r1 * 1.05, 0.055, level + 1)
            return
        if bloom: umbel(p, t, 5)
        else: leaf(p, t, 0); bud(geo, p, heading(t, 0.1), 0.5 * (1.7 if bare else 1), 0.075 * (1.7 if bare else 1), 7, scales=0.03, wood=1.0, shade=0.5, tau=0.0)
    twig(np.array([0.0, MARGIN * ch + 0.07, 0.0]), rad(sp['lean']), sp['L'], rad(sp['bend']), 0.20, 0.075, 0, sp['side'], sp.get('fork'))

PETALS = [   # width / length, notch depth, cupping, hollow across, edge wave, lopsidedness; then lean, tilt back and roll in degrees
    dict(asp=0.88, notch=0.10, cup=0.10, hollow=0.20, wave=0.015, skew=0.02, lean=-3, tilt=6, roll=4),
    dict(asp=0.80, notch=0.17, cup=0.18, hollow=0.55, wave=0.030, skew=-0.04, lean=5, tilt=10, roll=-16),
    dict(asp=0.93, notch=0.07, cup=0.34, hollow=0.35, wave=0.010, skew=0.02, lean=2, tilt=12, roll=6),
    dict(asp=0.85, notch=0.13, cup=0.14, hollow=0.10, wave=0.060, skew=0.07, lean=-6, tilt=4, roll=10),
]

def petal_single(geo, rng, cw, ch, v, rich=0):
    """One cherry petal face-on for falling and floating petals, its base at the bottom-centre, 80% of the cell high."""
    st = PETALS[v]; lid = [0.18, 0.62, 0.40, 0.86][v]
    P, t, u = petal_mesh(rng, 1.0, st['asp'], st['notch'], st['cup'], st['hollow'], st['wave'], st['skew'], ridge=0.004, nr=40, nc=81)
    P = P @ (leaf_matrix(rad(st['lean']), rad(st['tilt']), 0.0) @ rot_axis((0, 1, 0), rad(st['roll']))).T
    q = P.reshape(-1, 3); lo, hi = q.min(0), q.max(0); foot = P[0].mean(0)
    P = (P - np.array([foot[0], lo[1], lo[2]])) * min(0.80 * ch / (hi[1] - lo[1]), 0.84 * cw / (hi[0] - lo[0])) + np.array([0.0, MARGIN * ch + 0.03, 0.1])
    geo.grid(P, shade=petal_shade(t, u, 0.035), leaf_id=lid, wood=PETAL, tau=petal_tau(t))

# ====================================================================== satsuki azalea in flower
def azalea_flower(geo, rng, c, axis, D, lid, spin=0.0):
    """One open flower facing along axis; c is the centre of its mouth. The corolla is one surface: a funnel whose rim
       is cut into five rounded, ruffled lobes; the upper lobe carries the patch of darker speckles (lower R). Five long
       curved stamens and a longer style reach out of the throat along the lower side and turn up at their tips."""
    M = frame(axis, spin); nr, nc = 28, 160; R0 = 0.5 * D; depth = 0.42 * D
    rho = np.linspace(0, 1, nr)[:, None]; phi = (np.arange(nc) * 2 * PI / nc)[None]
    k = np.round((phi - PI / 2) / (2 * PI / 5)); u = (phi - PI / 2 - k * 2 * PI / 5) / (PI / 5); upper = (k.astype(int) % 5) == 0     # u: -1..1 across each lobe
    f = rng.uniform(0, 6.28, 6)
    rim = R0 * (1 - 0.30 * np.abs(u) ** 3.2) * (0.97 + 0.03 * np.sin(phi + f[0]) + 0.02 * np.sin(2 * phi + f[1]) + 0.012 * np.sin(13 * phi + f[2]))
    r = rim * rho ** 1.5 + 0.10 * (1 - rho) * np.minimum(rho / 0.06, 1.0) + 0.003                   # closed at the foot: the throat is petal all the way down
    ruffle = np.sin(4.5 * PI * u + f[3] + 1.7 * k) + 0.5 * np.sin(9.3 * PI * u + f[4] + 2.3 * k)
    Z = -depth * (1 - rho) ** 1.7 - 0.05 * D * rho ** 5 + 0.030 * D * rho ** 3 * ruffle - 0.022 * D * rho ** 2 * np.exp(-(u / 0.10) ** 2)
    P = np.stack([r * np.cos(phi), r * np.sin(phi), Z], -1)
    patch = (np.exp(-(u / 0.62) ** 4) * upper + 0.25 * np.exp(-((np.abs(u) - 1) / 0.35) ** 2) * (np.abs(np.sin(phi) - 0.6) < 0.45) * ~upper) * sstep(0.28, 0.40, rho) * (1 - sstep(0.60, 0.80, rho))
    speck = (rng.random((nr, nc)) < 0.42) * 1.0
    shade = (0.60 + 0.21 * sstep(0.22, 0.68, rho) - 0.035 * np.exp(-(u / 0.05) ** 2) * rho) * (1 - patch * (0.10 + 0.34 * speck))
    geo.grid(P @ M.T + c, wrap=True, shade=shade, leaf_id=lid, wood=PETAL, tau=1 + 0.5 * (1 - sstep(0.2, 0.6, rho[:, 0])))
    s = np.concatenate([np.linspace(0, 0.93, 10), [0.95, 0.975, 1.0]]); g = D / 4.5
    for j in range(6):                                                # five stamens, then the style
        style = j == 5; x = (rng.uniform(-0.12, 0.12) if style else (j - 2) * 0.30 * rng.uniform(0.8, 1.2)) * g; up = rng.uniform(0.9, 1.1)
        tip = np.array([1.05 * x, -0.85 * g, 1.90 * g]) if style else np.array([1.1 * x, -0.72 * g * up, rng.uniform(1.05, 1.40) * g])
        C = bezier(np.array([0.03 * (j - 2.5), 0.0, -0.8 * depth]), np.array([0.3 * x, -0.5 * g, -0.5 * g]), tip + np.array([-0.1 * x, -0.55 * g, -0.50 * g]), tip, s)
        if style: tube(geo, C @ M.T + c, np.array([0.027] * 10 + [0.040, 0.060, 0.045]), 5, shade=np.array([0.88] * 10 + [0.62, 0.48, 0.48]), leaf_id=lid, wood=PETAL, tau=0.0)
        else: tube(geo, C @ M.T + c, np.array([0.021] * 10 + [0.050, 0.058, 0.045]), 5, shade=np.array([0.92] * 10 + [0.42, 0.36, 0.36]), leaf_id=lid, wood=PETAL, tau=0.0)

BLOOM = [   # flowers (x, y, height of the mouth in the cell, cm; width; tilt away from the viewer and its direction, degrees); leafy shoots in the gaps; buds
    dict(flowers=[(-1.75, 6.15, 3.3, 4.6, 14, -40), (1.75, 5.45, 2.2, 4.8, 16, 60), (-0.45, 2.80, 4.4, 4.7, 12, 170)], whorls=7, buds=0),
    dict(flowers=[(-1.45, 5.90, 2.2, 5.0, 12, -30), (1.50, 3.20, 3.4, 5.0, 15, 120)], whorls=8, buds=2),
    dict(flowers=[(1.75, 6.20, 3.4, 4.6, 12, 30), (-1.85, 4.95, 2.0, 4.4, 30, -75), (0.95, 2.75, 4.5, 4.7, 14, 150)], whorls=7, buds=0),
    dict(flowers=[(0.85, 6.20, 2.2, 4.8, 10, 10), (-1.55, 4.00, 4.4, 4.6, 20, -110), (1.35, 2.75, 3.3, 4.5, 16, 140)], whorls=7, buds=1),
]

def azalea_bloom(geo, rng, cw, ch, v, rich=0):
    """The azalea shoot in flower: built like azalea_shoots (a stem from the bottom-centre, whorls of small leaves),
       but two or three shoots end in an open flower held above a flatter rosette; leafy shoots fill the gaps."""
    box = cell_box(cw, ch); ids = Ids(rng.random()); sp = BLOOM[v]
    def pokes(mk):
        """True if anything added since mk comes up through the corolla of a flower (tips: whorl, mouth, axis, width)."""
        p = np.concatenate(geo.co[mk[0]:]).astype(float)
        for w, c, ax, D in tips:
            q = (p - c) @ frame(ax); d = np.hypot(q[:, 0], q[:, 1]) / (0.5 * D)
            if np.any((d < 0.97) & (q[:, 2] > -0.42 * D * (1 - np.minimum(d, 1.0) ** (1 / 1.5)) ** 1.7 - 0.15)): return True
        return False
    def whorl(c, tx, ty, n, Lmax, elmax=58.0, tip=True, stand=0.17):
        axis = unit(np.array([tx, ty, 1.0])); ex = unit(np.cross([0, 1.0, 0], axis)); ey = np.cross(axis, ex); a0 = rng.uniform(0, 6.28)
        for k in range(n):
            f = k / n; az = a0 + k * 2.39996 + rng.uniform(-0.2, 0.2); el = rad(6 + elmax * f ** 1.5 + rng.uniform(-5, 5))
            d = math.cos(el) * (math.cos(az) * ex + math.sin(az) * ey) + math.sin(el) * axis
            th, e = math.atan2(d[0], d[1]), math.asin(float(np.clip(d[2], -1, 1)))
            L0 = float(np.clip(Lmax * (1 - 0.36 * f ** 1.4) * rng.uniform(0.92, 1.06), 2.0, 3.5)); p = c + 0.10 * (math.cos(az) * ex + math.sin(az) * ey) + 0.035 * k * axis
            lid = ids.next(); eo = 0.0
            for a in range(8):                                        # a leaf that would leave the cell is made shorter and stands up toward the viewer; one that would come up through a flower lies flatter
                L = max(2.0, L0 * 0.93 ** a); W = float(np.clip(L * rng.uniform(0.28, 0.35), 0.7, 1.2)); mk = geo.mark()
                st = p + np.linspace(0, 1, 3)[:, None] * 0.22 * d
                tube(geo, st, np.array([0.034, 0.030, 0.030]), 5, shade=0.70, leaf_id=lid, tau=3.0)
                azalea_leaf(geo, rng, st[-1], th, float(np.clip(e + eo, -0.35, 1.25)), L, W, lid)
                poke = pokes(mk)
                if geo.fits(mk, box) and not poke: break
                geo.rollback(mk); eo += -0.22 if poke else stand
        if tip: bud(geo, c + 0.03 * n * axis - 0.1 * axis, axis, 0.5, 0.11, 7, scales=0.03, wood=1.0, shade=0.80, tau=0.0)
        return axis
    def stem(p0, p1, r0, r1):
        s = np.linspace(0, 1, 14)[:, None]; pc = 0.5 * (p0 + p1) + np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.4), -0.3])
        tube(geo, (1 - s) ** 2 * p0 + 2 * s * (1 - s) * pc + s ** 2 * p1, r0 + (r1 - r0) * s[:, 0], 7, wood=1.0, shade=0.52 + 0.08 * np.sin(s[:, 0] * 20), tau=0.0)
    base = np.array([0.0, MARGIN * ch + 0.12, -0.6]); tips = []
    for fx, fy, fz, D, tilt, taz in sp['flowers']:                  # the shoot of each flower ends below it, at the height of the others
        ax = unit(math.sin(rad(tilt)) * heading(rad(taz)) + np.array([0.0, 0.0, math.cos(rad(tilt))])); c = np.array([fx, fy, fz]); w = c - ax * (0.42 * D + 0.8); w[2] = -0.4
        tips.append((w, c, ax, D))
    main = tips[0][0]; fork = base + (main - base) * rng.uniform(0.25, 0.4); cs = [t[0] for t in tips]
    for k in range(sp['whorls'] + rich):                              # leafy shoots: each as far as possible from what is already placed
        cand = np.stack([rng.uniform(box[0] + 1.0, box[1] - 1.0, 80), rng.uniform(box[2] + 1.1, box[3] - 1.0, 80)], -1)
        dmin = np.min([np.hypot(cand[:, 0] - c[0], cand[:, 1] - c[1]) for c in cs], 0)
        j = int(np.argmax(dmin)); cs.append(np.array([cand[j, 0], cand[j, 1], -rng.uniform(0.7, 2.0)]))
    for i, c in enumerate(cs[len(tips):]):
        stem(fork, c, 0.07, 0.05); budded = i < sp['buds']
        axis = whorl(c, rng.uniform(-0.35, 0.35) + 0.08 * (c[0] - main[0]), rng.uniform(-0.3, 0.3) + 0.08 * (c[1] - main[1]), int(rng.integers(9, 14)), rng.uniform(2.6, 3.3), tip=not budded)
        if budded:                                                    # a flower bud about to open: pointed, petal-coloured, in its small calyx
            lid = ids.next()
            for a in range(6):
                d = unit(axis + 0.9 * heading(rng.uniform(0, 2 * PI))); mk = geo.mark()
                bud(geo, c + 0.1 * axis, d, rng.uniform(1.8, 2.2), 0.30, 10, wood=PETAL, shade=0.64, leaf_id=lid, tau=3.0)
                bud(geo, c + 0.05 * axis, d, 0.7, 0.21, 7, wood=1.0, shade=0.62, leaf_id=lid, tau=0.0)
                if geo.fits(mk, box) and not pokes(mk): break
                geo.rollback(mk)
    stem(base, fork, 0.11, 0.095)
    for w, c, ax, D in tips:
        stem(fork, w, 0.095, 0.07); whorl(w, 0.5 * ax[0], 0.5 * ax[1], int(rng.integers(11, 15)), 3.4, elmax=26.0, tip=False, stand=0.0)
        tube(geo, w + np.linspace(0, 1, 5)[:, None] * (c - ax * 0.43 * D - w), np.array([0.07, 0.06, 0.06, 0.08, 0.10]), 6, wood=1.0, shade=0.60, tau=0.0)   # stalk and calyx
        lid = ids.next(); spin = rad(rng.uniform(-14, 14))
        for a in range(6):                                            # a flower that would leave the cell is made a little smaller
            mk = geo.mark(); azalea_flower(geo, rng, c, ax, D * 0.97 ** a, lid, spin)
            if geo.fits(mk, box): break
            geo.rollback(mk)

# ====================================================================== Japanese cedar (Cryptomeria japonica)
def cedar_rope(geo, rng, C, T, lid, r0=0.20, per_cm=8.0, lmax=1.35, fresh=0.0, woody=0.0):
    """One branchlet along the points C: a green core clothed in awl-shaped needles in a spiral, each leaving the shoot
       forward and curving back toward it; shorter at both ends of the shoot. All needles of a branchlet are built in
       one batch, each as a three-sided spike along the chord of its curve (they are a texel or two wide in the atlas).
       woody: the first part of the core is bare wood (older branches)."""
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1); arc = np.concatenate([[0.0], np.cumsum(seg)]); Lr = arc[-1]; sq = arc / Lr
    kw = int(np.searchsorted(sq, woody)) if woody > 0 else 0
    if kw >= 2: tube(geo, C[:kw + 1], (r0 * (1.5 - 0.5 * sq))[:kw + 1], 6, wood=1.0, shade=0.50 + 0.06 * np.sin(arc[:kw + 1] * 5.0), tau=0.0)
    if len(C) - kw >= 2: tube(geo, C[kw:], (r0 * (1 - 0.5 * sq))[kw:], 5, shade=(0.58 + 0.06 * sq)[kw:] + fresh, leaf_id=lid, tau=2.0)
    m = max(10, int(Lr * per_cm)); q = (np.arange(m) + rng.uniform(0.15, 0.85, m)) / m; q = q[q > 0.6 * woody]; m = len(q)
    base = np.stack([np.interp(q, sq, C[:, i]) for i in range(3)], -1); t = unit(np.stack([np.interp(q, sq, T[:, i]) for i in range(3)], -1))
    az = np.arange(m) * 2.39996 + rng.uniform(-0.4, 0.4, m)
    e1 = unit(np.cross(t, [0.0, 0.0, 1.0])); e2 = np.cross(t, e1); radial = np.cos(az)[:, None] * e1 + np.sin(az)[:, None] * e2
    keep = radial[:, 2] > -0.35; q, base, t, radial = q[keep], base[keep], t[keep], radial[keep]; m = len(q)       # those behind the shoot are never seen
    Ln = np.clip(lmax * (0.50 + 0.50 * np.sin(PI * q ** 0.7) ** 0.6) * rng.uniform(0.8, 1.1, m), 0.6, 1.5)
    th0 = rad(rng.uniform(24, 42, m)); th1 = np.maximum(th0 - rad(rng.uniform(18, 32, m)), -0.08)
    sk = np.array([0.0, 0.5, 1.0]); th = th0[:, None] + (th1 - th0)[:, None] * sk[None]              # the curve of the needle; drawn as its chord
    D = np.cos(th)[..., None] * t[:, None] + np.sin(th)[..., None] * radial[:, None]
    foot = base + 0.8 * r0 * radial; tip = foot + np.sum(np.diff(sk)[None, :, None] * Ln[:, None, None] * 0.5 * (D[:, :-1] + D[:, 1:]), 1)
    tang = np.cross(t, radial); nrm = np.cross(unit(tip - foot), tang)
    w = rng.uniform(0.125, 0.150, m)[:, None] * np.array([1.0, 0.10])[None]; a = np.arange(3) * 2 * PI / 3
    P = np.stack([foot, tip], 1)[:, :, None] + w[..., None, None] * (np.cos(a)[None, None, :, None] * tang[:, None, None] + np.sin(a)[None, None, :, None] * nrm[:, None, None])
    idx = np.arange(m * 6).reshape(m, 2, 3); nx = np.roll(idx, -1, 2)
    shade = 0.63 + fresh + rng.uniform(-0.04, 0.04, m)[:, None] + 0.13 * np.array([0.0, 1.0])[None]
    geo.add(P.reshape(-1, 3), np.stack([idx[:, :-1], nx[:, :-1], nx[:, 1:], idx[:, 1:]], -1).reshape(-1, 4), shade=np.repeat(shade, 3, 1).ravel(), leaf_id=lid, tau=1.0, tube=1.0)

CEDAR = [   # lean, bend and length of the branch; angle of the side branches at its base and top; how far the tips droop (degrees); fork = two leaders
    dict(lean=-3, bend=8, L=47.0, spread=(92, 42), droop=42, dens=3),
    dict(lean=10, bend=-18, L=46.0, spread=(88, 44), droop=50, dens=3),
    dict(lean=2, bend=4, L=22.0, spread=(94, 46), droop=44, fork=(24, 27.0), dens=0),
    dict(lean=-8, bend=20, L=45.0, spread=(96, 46), droop=62, dens=3),
]

def cedar_plume(geo, rng, cw, ch, v, rich=0):
    """A branch from the bottom-centre with side branches on alternate sides, every one carrying rope-like branchlets
       which carry shorter ones; all of them turn downward toward their tips. One leaf id per branchlet, shared with
       the short ones it carries."""
    sp = CEDAR[v]; box = cell_box(cw, ch, 1.2); ids = Ids(rng.random()); rich = rich + sp['dens']
    inside = lambda C, pad: bool(np.all((C[:, 0] > box[0] + pad) & (C[:, 0] < box[1] - pad) & (C[:, 1] > box[2]) & (C[:, 1] < box[3] - pad)))
    def rope(p0, th, el, L, level, lid=None):
        sg = (1 if math.sin(th) >= 0 else -1) if abs(math.sin(th)) > 0.12 else rng.choice([-1, 1])
        dr = rad(sp['droop'] * rng.uniform(0.6, 1.3)) * (1.0 if level < 3 else 0.6); eld = rad(rng.uniform(-14, 8)); up = rad(rng.uniform(8, 28) if level == 1 else rng.uniform(0, 14))
        edge = rng.uniform(0.0, 3.0)                                  # how near the cell edge this one may come: a ragged outline, not a clipped one
        for a in range(9):                                            # a branchlet that would leave the cell is made shorter
            s = np.linspace(0, 1, max(5, int(L / 0.7) + 2)); ths = th + sg * ((up + dr) * s ** 2.6 - up * s ** 0.8); els = el + eld * s ** 1.5      # sweeps up, then droops
            T = np.stack([np.sin(ths) * np.cos(els), np.cos(ths) * np.cos(els), np.sin(els)], -1)
            C = p0 + np.concatenate([np.zeros((1, 3)), np.cumsum(np.diff(s)[:, None] * L * 0.5 * (T[:-1] + T[1:]), 0)])
            if inside(C[1:], edge): break
            L *= 0.8
        else: return
        if L < 1.8: return
        lid = ids.next() if lid is None else lid                      # the shortest branchlets share the id of the one that carries them
        cedar_rope(geo, rng, C, T, lid, r0=0.24 - 0.02 * level, fresh=0.03 * (level - 2), woody=0.15 if level == 1 else 0.0)
        if level >= 3: return
        d = 1.2 if level == 1 else 1.5; j = int(rng.integers(2))
        while d < L - 1.0:
            q = d / L; p = np.array([np.interp(q, s, C[:, i]) for i in range(3)]); side = 1 if j % 2 else -1
            Lc = ((6.5 + 7.0 * (1 - q)) if level == 1 else (3.2 + 3.5 * (1 - q))) * rng.uniform(0.7, 1.2)
            rope(p, float(np.interp(q, s, ths)) + side * rad(rng.uniform(24, 52)), float(np.interp(q, s, els)) + rad(rng.uniform(-25, 25)), Lc, level + 1, lid if level == 2 else None)
            d += ((1.8 if level == 1 else 2.0) - 0.1 * rich) * rng.uniform(0.7, 1.3); j += 1
    def branch(p0, th0, L, bend, r0, r1, bare):
        """The main branch (or a leader): bare wood below, clothed like a branchlet toward its tip; side branches all along."""
        s = np.linspace(0, 1, 40); C, T = ribbon(p0, th0, 0.0, L, s, bend, 0.0, 1.4, 1.0); kb = int(bare * 39)
        tube(geo, C[:kb + 1], (r0 + (r1 - r0) * s)[:kb + 1], 8, wood=1.0, shade=(0.50 + 0.06 * np.sin(s * L * 2.2))[:kb + 1], tau=0.0)
        if kb < 37: cedar_rope(geo, rng, C[kb:], T[kb:], ids.next(), r0=r1)
        d = 3.0; j = int(rng.integers(2))
        while d < L - 1.0:
            q = d / L; p = np.array([np.interp(q, s, C[:, i]) for i in range(3)]); side = 1 if j % 2 else -1; tq = th0 + bend * q ** 1.4
            a = sp['spread'][0] + (sp['spread'][1] - sp['spread'][0]) * q + rng.uniform(-13, 13)
            rope(p, tq + side * rad(a), rad(rng.uniform(-20, 20)), 26.0 * (1 - 0.45 * q ** 1.6) * rng.uniform(0.72, 1.1), 1)
            if d > 6.0: rope(p + np.array([0.0, 0.0, 0.3]), tq - side * rad(rng.uniform(6, 34)), rad(rng.uniform(14, 42)), rng.uniform(7.0, 13.0), 2)    # one lying over the branch, toward the viewer
            d += (1.9 - 0.1 * rich) * rng.uniform(0.72, 1.25); j += 1
        return C[-1], th0 + bend
    tip, th = branch(np.array([0.0, MARGIN * ch + 0.18, 0.0]), rad(sp['lean']), sp['L'], rad(sp['bend']), 0.50, 0.24 if 'fork' not in sp else 0.34, 0.55 if 'fork' not in sp else 1.0)
    if 'fork' in sp:
        for side in (-1, 1): branch(tip, th + side * rad(sp['fork'][0] + rng.uniform(-3, 3)), sp['fork'][1] * rng.uniform(0.95, 1.05), -side * rad(rng.uniform(4, 12)), 0.34, 0.2, 0.45)

# ====================================================================== scene, materials, passes
def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene; scene.name = 'garden_atlas'
    scene.unit_settings.system = 'METRIC'; scene.unit_settings.scale_length = 0.01; scene.unit_settings.length_unit = 'CENTIMETERS'
    scene.render.engine = 'CYCLES'
    cy = scene.cycles; cy.device = 'CPU'; cy.seed = 7; cy.use_animated_seed = False
    if GPU:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'METAL'; prefs.get_devices()
        for d in prefs.devices: d.use = d.type == 'METAL'
        cy.device = 'GPU'
    cy.use_adaptive_sampling = False; cy.use_denoising = False
    cy.max_bounces = 1; cy.diffuse_bounces = 1; cy.glossy_bounces = cy.transmission_bounces = cy.volume_bounces = 0; cy.transparent_max_bounces = 64
    cy.pixel_filter_type = 'BLACKMAN_HARRIS'; cy.filter_width = 1.5; cy.sample_clamp_direct = 0; cy.sample_clamp_indirect = 0
    r = scene.render; r.film_transparent = True; r.dither_intensity = 0; r.resolution_percentage = 100; r.use_persistent_data = False
    scene.view_settings.view_transform = 'Standard'; scene.view_settings.look = 'None'; scene.view_settings.exposure = 0; scene.view_settings.gamma = 1
    ims = r.image_settings; ims.media_type = 'IMAGE'; ims.file_format = 'OPEN_EXR'; ims.color_mode = 'RGBA'; ims.color_depth = '32'; ims.exr_codec = 'ZIP'
    world = bpy.data.worlds.new('white_sky'); scene.world = world                  # 5.x: node tree is there from the start
    world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); world.node_tree.nodes['Background'].inputs[1].default_value = 1.0
    world.cycles.sampling_method = 'NONE'                          # the sky is only reached by the bounce ray: plain cosine occlusion
    world.cycles_visibility.camera = False
    return scene

def new_mat(name):
    m = bpy.data.materials.new(name); m.use_fake_user = True; nt = m.node_tree
    for nd in list(nt.nodes): nt.nodes.remove(nd)
    return m, nt.nodes, nt.links
def n_attr(N, name):
    a = N.new('ShaderNodeAttribute'); a.attribute_type = 'GEOMETRY'; a.attribute_name = name; a.label = name; return a.outputs['Fac']
def n_math(N, L, op, a, b=None, c=None):
    m = N.new('ShaderNodeMath'); m.operation = op
    for i, v in enumerate((a, b, c)):
        if v is None: continue
        if isinstance(v, (int, float)): m.inputs[i].default_value = v
        else: L.new(v, m.inputs[i])
    return m.outputs[0]

def pass_materials():
    # A: the three painted channels, exactly as stored on the vertices
    mA, N, L = new_mat('pass_A_shade_id_wood'); out = N.new('ShaderNodeOutputMaterial'); em = N.new('ShaderNodeEmission'); cb = N.new('ShaderNodeCombineXYZ')
    for i, k in enumerate(('shade', 'leaf_id', 'wood')): L.new(n_attr(N, k), cb.inputs[i])
    L.new(cb.outputs[0], em.inputs['Color']); L.new(em.outputs[0], out.inputs['Surface'])
    # N: the surface normal seen by the camera (camera axes = world axes) in red and green; blue is a diffuse surface
    #    under a plain white sky, i.e. how open each point is to the viewer's side
    mN, N, L = new_mat('pass_N_normal_occlusion'); out = N.new('ShaderNodeOutputMaterial'); em = N.new('ShaderNodeEmission'); cb = N.new('ShaderNodeCombineXYZ')
    g = N.new('ShaderNodeNewGeometry'); sep = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Normal'], sep.inputs[0])
    for i in range(2): L.new(n_math(N, L, 'MULTIPLY_ADD', sep.outputs[i], 0.5, 0.5), cb.inputs[i])
    L.new(cb.outputs[0], em.inputs['Color'])
    df = N.new('ShaderNodeBsdfDiffuse'); df.inputs['Color'].default_value = (0, 0, 1, 1); add = N.new('ShaderNodeAddShader')
    L.new(em.outputs[0], add.inputs[0]); L.new(df.outputs[0], add.inputs[1]); L.new(add.outputs[0], out.inputs['Surface'])
    # T: everything see-through; each layer adds its thickness (red: leaf tissue, green: wood). Tubes count once (front faces).
    mT, N, L = new_mat('pass_T_layers'); out = N.new('ShaderNodeOutputMaterial'); em = N.new('ShaderNodeEmission'); cb = N.new('ShaderNodeCombineXYZ')
    g = N.new('ShaderNodeNewGeometry'); once = n_math(N, L, 'SUBTRACT', 1.0, n_math(N, L, 'MULTIPLY', n_attr(N, 'tube'), g.outputs['Backfacing']))
    wood = n_attr(N, 'wood')
    L.new(n_math(N, L, 'MULTIPLY', n_math(N, L, 'MULTIPLY', n_attr(N, 'tau'), n_math(N, L, 'SUBTRACT', 1.0, wood)), n_math(N, L, 'MULTIPLY', once, TAU_K)), cb.inputs[0])
    L.new(n_math(N, L, 'MULTIPLY', wood, n_math(N, L, 'MULTIPLY', once, TAU_K)), cb.inputs[1])
    tr = N.new('ShaderNodeBsdfTransparent'); add = N.new('ShaderNodeAddShader')
    L.new(cb.outputs[0], em.inputs['Color']); L.new(em.outputs[0], add.inputs[0]); L.new(tr.outputs[0], add.inputs[1]); L.new(add.outputs[0], out.inputs['Surface'])
    return mA, mN, mT

def pass_material_T3():
    """Pass T for the three-level atlases: petals (0.5 in the wood channel) count as tissue, only wood above 0.75 as wood."""
    mT, N, L = new_mat('pass_T_layers_three_levels'); out = N.new('ShaderNodeOutputMaterial'); em = N.new('ShaderNodeEmission'); cb = N.new('ShaderNodeCombineXYZ')
    g = N.new('ShaderNodeNewGeometry'); once = n_math(N, L, 'SUBTRACT', 1.0, n_math(N, L, 'MULTIPLY', n_attr(N, 'tube'), g.outputs['Backfacing']))
    wood = n_math(N, L, 'GREATER_THAN', n_attr(N, 'wood'), 0.75)
    L.new(n_math(N, L, 'MULTIPLY', n_math(N, L, 'MULTIPLY', n_attr(N, 'tau'), n_math(N, L, 'SUBTRACT', 1.0, wood)), n_math(N, L, 'MULTIPLY', once, TAU_K)), cb.inputs[0])
    L.new(n_math(N, L, 'MULTIPLY', wood, n_math(N, L, 'MULTIPLY', once, TAU_K)), cb.inputs[1])
    tr = N.new('ShaderNodeBsdfTransparent'); add = N.new('ShaderNodeAddShader')
    L.new(cb.outputs[0], em.inputs['Color']); L.new(em.outputs[0], add.inputs[0]); L.new(tr.outputs[0], add.inputs[1]); L.new(add.outputs[0], out.inputs['Surface'])
    return mT

def look_material(name, pal):
    """What the garden shader does with the channels, as an ordinary material, so the .blend shows coloured leaves."""
    m, N, L = new_mat('leaf_' + name); out = N.new('ShaderNodeOutputMaterial'); bs = N.new('ShaderNodeBsdfPrincipled')
    mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.inputs['A'].default_value = (*pal[0], 1); mix.inputs['B'].default_value = (*pal[1], 1)
    L.new(n_attr(N, 'leaf_id'), mix.inputs['Factor'])
    mw = N.new('ShaderNodeMix'); mw.data_type = 'RGBA'; mw.inputs['B'].default_value = (*WOOD_RGB, 1)
    L.new(n_attr(N, 'wood'), mw.inputs['Factor']); L.new(mix.outputs['Result'], mw.inputs['A'])
    sc = N.new('ShaderNodeVectorMath'); sc.operation = 'SCALE'; L.new(mw.outputs['Result'], sc.inputs[0]); L.new(n_math(N, L, 'MULTIPLY', n_attr(N, 'shade'), 1.35), sc.inputs['Scale'])
    L.new(sc.outputs[0], bs.inputs['Base Color']); bs.inputs['Roughness'].default_value = 0.55
    L.new(bs.outputs[0], out.inputs['Surface']); return m

def look_material3(name, pal, petal_pal):
    """The same for a three-level atlas: leaf colour below 0.25 in the wood channel, blossom colour up to 0.75, bark above."""
    m, N, L = new_mat('leaf_' + name); out = N.new('ShaderNodeOutputMaterial'); bs = N.new('ShaderNodeBsdfPrincipled'); wood = n_attr(N, 'wood'); cols = []
    for a, b in (pal, petal_pal or pal):
        mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.inputs['A'].default_value = (*a, 1); mix.inputs['B'].default_value = (*b, 1)
        L.new(n_attr(N, 'leaf_id'), mix.inputs['Factor']); cols.append(mix.outputs['Result'])
    mp = N.new('ShaderNodeMix'); mp.data_type = 'RGBA'; L.new(n_math(N, L, 'GREATER_THAN', wood, 0.25), mp.inputs['Factor']); L.new(cols[0], mp.inputs['A']); L.new(cols[1], mp.inputs['B'])
    mw = N.new('ShaderNodeMix'); mw.data_type = 'RGBA'; mw.inputs['B'].default_value = (*WOOD_RGB, 1)
    L.new(n_math(N, L, 'GREATER_THAN', wood, 0.75), mw.inputs['Factor']); L.new(mp.outputs['Result'], mw.inputs['A'])
    sc = N.new('ShaderNodeVectorMath'); sc.operation = 'SCALE'; L.new(mw.outputs['Result'], sc.inputs[0]); L.new(n_math(N, L, 'MULTIPLY', n_attr(N, 'shade'), 1.35), sc.inputs['Scale'])
    L.new(sc.outputs[0], bs.inputs['Base Color']); bs.inputs['Roughness'].default_value = 0.55
    L.new(bs.outputs[0], out.inputs['Surface']); return m

def to_object(name, geo, coll, loc, mat):
    co = np.concatenate(geo.co); q = np.concatenate(geo.quads).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
    me.loops.add(q.size); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.add(len(q)); me.polygons.foreach_set('loop_start', np.arange(len(q), dtype=np.int32) * 4); me.polygons.foreach_set('loop_total', np.full(len(q), 4, np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(q), bool)); me.update()
    for k in CH: me.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.concatenate(geo.at[k]))
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob); ob.location = loc
    return ob

def render_pass(scene, tag, mat, W, H, spp, quiet=False):
    bpy.context.view_layer.material_override = mat; scene.cycles.samples = spp
    scene.render.resolution_x, scene.render.resolution_y = W, H
    path = os.path.join(TMP, tag + '.exr'); scene.render.filepath = path
    t = time.time(); bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False); px = np.empty(W * H * 4, np.float32); img.pixels.foreach_get(px)
    bpy.data.images.remove(img); os.remove(path)
    if not quiet: log('   pass', tag, '%dx%d' % (W, H), spp, 'spp', '%.1fs' % (time.time() - t))
    return px.reshape(H, W, 4)[::-1].copy()                          # row 0 = top of the image

# ====================================================================== from passes to textures
def smooth_within(x, w, key, r=3, sigma=1.7, tol=0.004):
    """Gaussian smoothing that only mixes texels of the same leaf (same key) and weighs them by coverage w: takes the
       sampling noise out of the occlusion without softening the shadow line where one leaf lies over another."""
    num = np.zeros_like(x); den = np.zeros_like(x)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            m = np.roll(w, (dy, dx), (0, 1)) * (np.abs(np.roll(key, (dy, dx), (0, 1)) - key) < tol) * math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
            num += m * np.roll(x, (dy, dx), (0, 1)); den += m
    return num / np.maximum(den, 1e-6)

def fill_outward(img, w):
    """Push-pull dilation: every texel without coverage takes the average of the covered texels in the smallest
       power-of-two block around it that has any, so edge colours reach all the way across the empty parts and no mip
       level ever picks up black. (Flat blocks, not gradients: they cost almost nothing in the PNG.)"""
    lv = [(img * w[..., None], w)]
    while max(lv[-1][1].shape) > 1:
        c, ww = lv[-1]; h, wd = ww.shape; fy, fx = (2 if h > 1 else 1), (2 if wd > 1 else 1)
        lv.append((c.reshape(h // fy, fy, wd // fx, fx, -1).sum((1, 3)), ww.reshape(h // fy, fy, wd // fx, fx).sum((1, 3))))
    c, ww = lv[-1]; cur = c / np.maximum(ww, 1e-9)[..., None]
    for c, ww in reversed(lv[:-1]):
        h, wd = ww.shape
        up = np.repeat(np.repeat(cur, h // cur.shape[0], 0), wd // cur.shape[1], 1)
        cur = np.where((ww > 0)[..., None], c / np.maximum(ww, 1e-9)[..., None], up)
    return cur

def box_sum(m, k):
    c = np.cumsum(np.cumsum(np.pad(m.astype(np.int32), ((k + 1, k), (k + 1, k))), 0), 1); n = 2 * k + 1
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
def despeckle(alpha):
    """Drop tiny islands of coverage (texels over 0.5 with nothing else around them) that an alpha test would show as specks."""
    m = alpha > 0.5; bad = np.zeros_like(m)
    for k in (2, 3, 5):
        bad |= m & ((box_sum(m, k) - box_sum(m, k - 1)) == 0) & (box_sum(m, k - 1) <= (k * k))
    alpha = alpha.copy(); alpha[bad] *= 0.5
    return alpha, int(bad.sum())

def png_bytes(a):
    """8-bit PNG (RGB or RGBA, straight alpha) with per-row adaptive filtering."""
    h, w, c = a.shape; x = a.astype(np.int16)
    L = np.zeros_like(x); L[:, 1:] = x[:, :-1]; U = np.zeros_like(x); U[1:] = x[:-1]; UL = np.zeros_like(x); UL[1:, 1:] = x[:-1, :-1]
    p = L + U - UL; pa, pb, pc = np.abs(p - L), np.abs(p - U), np.abs(p - UL)
    paeth = np.where((pa <= pb) & (pa <= pc), L, np.where(pb <= pc, U, UL))
    cands = [x, x - L, x - U, x - ((L + U) >> 1), x - paeth]
    cost = np.stack([np.abs(((d + 128) & 255) - 128).reshape(h, -1).sum(1) for d in cands])
    best = cost.argmin(0); rows = np.empty((h, 1 + w * c), np.uint8); rows[:, 0] = best
    for f, d in enumerate(cands):
        sel = best == f
        if sel.any(): rows[sel, 1:] = (d[sel] & 255).astype(np.uint8).reshape(-1, w * c)
    def chunk(tag, data): return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6 if c == 4 else 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows.tobytes(), 9)) + chunk(b'IEND', b'')

def save_png(path, a):
    with open(path, 'wb') as f: f.write(png_bytes(a))
    # read it back through Blender as channel-packed data and make sure every texel survived, transparent ones included
    img = bpy.data.images.load(path, check_existing=False); img.alpha_mode = 'CHANNEL_PACKED'; img.colorspace_settings.name = 'Non-Color'
    h, w, c = a.shape; px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); bpy.data.images.remove(img)
    back = (px.reshape(h, w, 4)[::-1, :, :c] * 255 + 0.5).astype(np.uint8)
    if not np.array_equal(back, a): raise RuntimeError('%s did not read back as written (max difference %d)' % (path, np.abs(back.astype(int) - a).max()))
    return os.path.getsize(path)

def srgb(x): x = np.clip(x, 0, 1); return np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def box_down(a, fy, fx):
    h, w = a.shape[:2]; return a.reshape(h // fy, fy, w // fx, fx, -1).mean((1, 3))

def shaded_view(a8, pal, petal_pal=None):
    """What the garden shader draws: tint(G) * R * 1.35 on leaves, bark brown on wood, alpha-tested at 0.5, on mid grey.
       Three-level atlases (petal_pal given): B runs leaf 0, petal 0.5 (blossom tint(G) * R * 1.38), wood 1."""
    f = a8.astype(np.float32) / 255; R, G, B, A = f[..., 0:1], f[..., 1:2], f[..., 2:3], f[..., 3:4]
    leafc = (np.array(pal[0]) * (1 - G) + np.array(pal[1]) * G) * R * 1.35; woodc = np.array(WOOD_RGB) * R * 1.35
    if petal_pal is None: return np.where(A > 0.5, srgb(leafc * (1 - B) + woodc * B), 0.5)
    petc = (np.array(petal_pal[0]) * (1 - G) + np.array(petal_pal[1]) * G) * R * PETAL_GAIN; k1, k2 = np.clip(B * 2, 0, 1), np.clip(B * 2 - 1, 0, 1)
    return np.where(A > 0.5, srgb((leafc * (1 - k1) + petc * k1) * (1 - k2) + woodc * k2), 0.5)

def write_preview(name, spec, a8, b8):
    H, W = a8.shape[:2]; PS = 1024; fy, fx = max(H // PS, 1), max(W // PS, 1)
    if H < PS: a8, b8 = np.repeat(a8, PS // H, 0), np.repeat(b8, PS // H, 0)      # fern: show the cells at their true shape
    if W < PS: a8, b8 = np.repeat(a8, PS // W, 1), np.repeat(b8, PS // W, 1); W = a8.shape[1]      # small atlases (petal): enlarged to the usual sheet
    pp = spec.get('petal_pal') if spec.get('levels') == 3 else None; pp = pp or (spec['pal'] if spec.get('levels') == 3 else None)
    left = box_down(shaded_view(a8, spec['pal'], pp), max(a8.shape[0] // PS, 1), fx)
    f = b8.astype(np.float32) / 255; al = a8[..., 3:4] > 127
    nx, ny = f[..., 0] * 2 - 1, f[..., 1] * 2 - 1; nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    nrm = np.where(al, np.stack([f[..., 0], f[..., 1], nz * 0.5 + 0.5], -1), (0.5, 0.5, 1.0))
    thick = np.where(al, f[..., 2:3].repeat(3, -1), (0.12, 0.12, 0.2))
    raw = a8[..., :3].astype(np.float32) / 255; alpha = (a8[..., 3:4].astype(np.float32) / 255).repeat(3, -1)
    sm = lambda x: box_down(x, 2 * max(a8.shape[0] // PS, 1), 2 * fx)
    right = np.concatenate([np.concatenate([sm(nrm), sm(thick)], 1), np.concatenate([sm(raw), sm(alpha)], 1)], 0)
    out = (np.clip(np.concatenate([left, right], 1), 0, 1) * 255 + 0.5).astype(np.uint8)
    with open(os.path.join(CACHE, 'atlas_%s_preview.png' % name), 'wb') as fh: fh.write(png_bytes(out))
    cy, cx = a8.shape[0] // spec['grid'][1], W // spec['grid'][0]                 # one cell at full size, to check the fine detail
    det = np.concatenate([shaded_view(a8[:cy, :cx], spec['pal'], pp), nrm[:cy, :cx]], 1)
    with open(os.path.join(CACHE, 'atlas_%s_detail.png' % name), 'wb') as fh: fh.write(png_bytes((np.clip(det, 0, 1) * 255 + 0.5).astype(np.uint8)))

def make_textures(name, spec, A, Nn, Tt):
    W, H = spec['size']
    if A.shape[0] != H:                                              # fern: rendered with square pixels, stored at half height
        A, Nn, Tt = (x.reshape(H, x.shape[0] // H, W, 4).mean(1) for x in (A, Nn, Tt))
    alpha = np.clip(A[..., 3], 0, 1); inv = 1 / np.maximum(alpha, 1e-5)
    shade, lid, wood = (np.clip(A[..., i] * inv, 0, 1) for i in range(3))
    an = 1 / np.maximum(Nn[..., 3], 1e-5); nx, ny, occ = (Nn[..., i] * an for i in range(3))
    tau, wcount = Tt[..., 0] * inv / TAU_K, Tt[..., 1] * inv / TAU_K
    if spec.get('soft'):                                             # needle-fine foliage seen from afar (cedar): normals and thickness per branchlet, not per needle
        nx, ny, tau = (smooth_within(x, alpha, np.zeros_like(alpha), *spec['soft'], tol=1.0) for x in (nx, ny, tau))
    occ = np.clip(smooth_within(np.clip(occ, 0, 1), alpha, lid + 2 * wood), 0, 1)  # sky visibility 0..1, noise taken out leaf by leaf
    R = shade * (1 - spec.get('ao_gain', 0.8) * (1 - occ) ** spec.get('ao_pow', 1.0))
    three = spec.get('levels') == 3                                              # B: 0 leaf, 0.5 petal, 1 wood; only the upper half is wood
    woodm = np.clip(wood * 2 - 1, 0, 1) if three else wood
    below = np.clip(wcount - woodm, 0, 1)                                         # wood behind the visible surface
    T = (1 - woodm) * np.exp(-0.6 * np.clip(tau - 1, 0, None)) * (1 - 0.5 * below)
    alpha, specks = despeckle(alpha)
    valid = (alpha >= 0.06).astype(np.float32)
    full = fill_outward(np.stack([R, lid, wood, nx * 0.5 + 0.5, ny * 0.5 + 0.5, T], -1), valid * alpha)
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    a8 = u8(np.concatenate([full[..., :3], alpha[..., None]], -1)); b8 = u8(full[..., 3:])
    sa = save_png(os.path.join(TEX, name + '_a.png'), a8); sb = save_png(os.path.join(TEX, name + '_b.png'), b8)
    cols, rows = spec['grid']; cy, cx = H // rows, W // cols
    cov = [float((a8[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx, 3] > 127).mean()) for r in range(rows) for c in range(cols)]
    edge = max(int((a8[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx, 3][m] > 0).sum()) for r in range(rows) for c in range(cols)
               for m in [np.pad(np.zeros((cy - 2 * int(MARGIN * cy) + 2, cx - 2 * int(MARGIN * cx) + 2), bool), ((int(MARGIN * cy) - 1,) * 2, (int(MARGIN * cx) - 1,) * 2), constant_values=True)])
    black = int(((a8[..., :3].max(-1) == 0) | (b8.max(-1) == 0)).sum())                # texels the dilation failed to reach
    if black: log('   WARNING: %d texels of %s are still black' % (black, name))
    blade = (a8[..., 3] > 250) & (a8[..., 2] < 8)
    log('   %s: a %.2f MB, b %.2f MB; coverage %s; specks removed %d; texels inside the margin %d; R on blades median %.3f; thickness median %.3f'
        % (name, sa / 1e6, sb / 1e6, ' '.join('%.3f' % c for c in cov), specks, edge, np.median(a8[..., 0][blade]) / 255 if blade.any() else 0, np.median(b8[..., 2][blade]) / 255 if blade.any() else 0))
    write_preview(name, spec, a8, b8)
    extra = {}
    if three:
        pet = (a8[..., 3] > 127) & (np.abs(a8[..., 2].astype(int) - 128) < 48); wd = (a8[..., 3] > 127) & (a8[..., 2] > 176); solid = a8[..., 3] > 250
        pcov = [float(pet[r * cy:(r + 1) * cy, c * cx:(c + 1) * cx].mean()) for r in range(rows) for c in range(cols)]
        clean = solid & (box_sum(pet, 2) == 25); Rp = a8[..., 0][clean] / 255 if clean.any() else np.zeros(1)
        mixed = solid & ~(a8[..., 2] < 4) & ~(np.abs(a8[..., 2].astype(int) - 128) < 3) & ~(a8[..., 2] > 251)
        log('   %s: petal coverage %s; wood coverage %.3f; R on petals 10%% %.3f median %.3f 90%% %.3f; texels between two B levels %.2f%% of the solid ones'
            % (name, ' '.join('%.3f' % c for c in pcov), wd.mean(), *np.percentile(Rp, (10, 50, 90)), 100.0 * mixed.sum() / max(solid.sum(), 1)))
        extra = dict(b_levels=B_LEVELS, petal_coverage=[round(c, 4) for c in pcov])
        if spec.get('notes'): extra['notes'] = spec['notes']
    cells = []
    for i, c in enumerate(CELLS[name]):
        d = dict(what=c, stem='bottom-centre', stem_uv=[0.5, MARGIN]) if isinstance(c, str) else dict(c)
        d['coverage'] = round(cov[i], 4); cells.append(d)
    return dict(files=[name + '_a.png', name + '_b.png'], width=W, height=H, cols=cols, rows=rows, cell_metres=[spec['cell'][0] / 100, spec['cell'][1] / 100],
                stem='bottom-centre' if all(c['stem'] == 'bottom-centre' for c in cells) else 'bottom-centre except where a cell says otherwise (see cells)',
                stem_uv=[0.5, MARGIN], coverage=[round(c, 4) for c in cov], cells=cells, bytes=[sa, sb], **extra)

# ====================================================================== build
BUILDERS = {'maple': maple_spray, 'maple_leaf': maple_single, 'pine': pine_tuft, 'bamboo': bamboo_spray, 'azalea': azalea_shoots, 'fern': fern_frond,
            'cherry': cherry_spray, 'petal': petal_single, 'azalea_flower': azalea_bloom, 'cedar': cedar_plume,
            'maple_bare': lambda *a: maple_spray(*a, bare=True), 'cherry_bare': lambda *a: cherry_spray(*a, bare=True)}

def main():
    for d in (TEX, CACHE, TMP, os.path.join(ROOT, 'blend')): os.makedirs(d, exist_ok=True)
    scene = setup_scene(); mA, mN, mT = pass_materials(); mT3 = pass_material_T3()
    todo = [n for n in ATLASES if n in BUILDERS and (ONLY is None or n in ONLY)]
    x0 = 0.0; made = {}
    for name in [n for n in ATLASES if n in BUILDERS]:
        spec = ATLASES[name]; cols, rows = spec['grid']; cw, ch = spec['cell']
        coll = bpy.data.collections.new(name); scene.collection.children.link(coll)
        look = look_material3(name, spec['pal'], spec.get('petal_pal')) if spec.get('levels') == 3 else look_material(name, spec['pal'])
        def build(i, rich):
            geo = Geo(); BUILDERS[name](geo, np.random.default_rng([spec['seed'], i, rich + 100]), cw, ch, i, rich)
            return to_object('%s_%d' % (name, i), geo, coll, (x0 + (i % cols + 0.5) * cw, rows * ch / 2 - (i // cols + 1) * ch, 0.0), look)
        obs = [build(i, 0) for i in range(cols * rows)]
        cam_d = bpy.data.cameras.new('cam_' + name); cam_d.type = 'ORTHO'; cam_d.ortho_scale = max(cols * cw, rows * ch); cam_d.clip_start = 1; cam_d.clip_end = 400
        cam = bpy.data.objects.new('cam_' + name, cam_d); coll.objects.link(cam); cam.location = (x0 + cols * cw / 2, 0.0, 100.0)
        made[name] = (coll, cam, obs); rich = [0] * len(obs)
        if name in TARGET:
            # Steer the coverage: photograph the silhouettes, and rebuild any cell outside its range one step richer or
            # sparser (more or fewer leaves; each step has its own seed) until every cell is in range.
            lo, hi = TARGET[name]; W, H = spec['size']; seen = [dict() for _ in obs]; done = [False] * len(obs)
            for o2 in scene.objects: o2.hide_render = o2.type == 'MESH' and o2.name not in coll.objects
            scene.camera = cam
            for it in range(8):
                al = render_pass(scene, name + '_cover', mA, W, int(round(W * rows * ch / (cols * cw))), 12, quiet=True)[..., 3]
                cy, cx = al.shape[0] // rows, al.shape[1] // cols
                for i in range(len(obs)):
                    if done[i]: continue
                    cov = float((al[(i // cols) * cy:(i // cols + 1) * cy, (i % cols) * cx:(i % cols + 1) * cx] > 0.5).mean()); seen[i][rich[i]] = cov
                    nxt = rich[i] + (1 if cov < lo else -1)
                    if lo <= cov <= hi: done[i] = True; continue
                    if nxt in seen[i] or it == 7:                     # stepping back and forth: keep the closest
                        nxt = min(seen[i], key=lambda k: abs(seen[i][k] - 0.5 * (lo + hi))); done[i] = True
                    if nxt != rich[i]:
                        me = obs[i].data; bpy.data.objects.remove(obs[i]); bpy.data.meshes.remove(me); rich[i] = nxt; obs[i] = build(i, nxt)
                if all(done): break
            log('   coverage steered to %.2f..%.2f: richness' % (lo, hi), rich, 'after', it + 1, 'looks')
        x0 += cols * cw + 10.0
        log('built', name, '%d cells, %d vertices' % (len(obs), sum(len(o.data.vertices) for o in obs)))
    meta_path = os.path.join(TEX, 'atlas.json')
    meta = json.load(open(meta_path)) if ONLY and os.path.exists(meta_path) else {}
    meta.setdefault('atlases', {})
    for name in todo:
        spec = ATLASES[name]; W, H = spec['size']; cols, rows = spec['grid']; cw, ch = spec['cell']
        RW = W // 2 if FAST else W; RH = int(round(RW * rows * ch / (cols * cw)))               # square pixels on the render
        for n2, (coll, cam, obs) in made.items():
            for o in obs: o.hide_render = n2 != name
        scene.camera = made[name][1]
        log('rendering', name)
        A = render_pass(scene, name + '_A', mA, RW, RH, SPP); Nn = render_pass(scene, name + '_N', mN, RW, RH, SPP * 2); Tt = render_pass(scene, name + '_T', mT3 if spec.get('levels') == 3 else mT, RW, RH, SPP)
        s2 = dict(spec, size=(RW, H // 2 if FAST else H))
        entry = make_textures(name, s2, A, Nn, Tt)
        meta['atlases'][name] = entry
    meta['about'] = dict(
        a='RGBA 8-bit, straight alpha. R shading detail (multiply the leaf colour by R*1.35; about 0.72 on a flat blade, veins lighter, shaded places darker; wood carries its own grey). '
          'G leaf id, one value per leaf or needle bundle. B wood mask. A coverage.',
        b='RGB 8-bit. R,G tangent-space normal x,y as n*0.5+0.5 (x image right, y image up, z toward the viewer; rebuild z). B thickness: 1 one thin blade, lower where leaves overlap, 0 on wood.',
        cells='numbered left to right, top to bottom: cell i is column i % cols, row floor(i / cols) from the top',
        margin=MARGIN, stem='stem_uv is where the stem starts inside its cell: u from the left, v up from the cell bottom, as fractions of the cell. Bottom-centre stems start on the margin line.',
        wood='where B is 1 the pixel is wood and R is its grey: bark and twigs up to about 0.7, the silvery pine buds (candles) 0.9 and above',
        coverage='fraction of the texels of a cell with A above 0.5',
        dilation='RGB of both files is filled outward from the silhouettes across all empty texels', blender=bpy.app.version_string,
        b_levels='atlases with a b_levels entry (cherry, petal, azalea_flower, cedar) carry three levels in B of the a file: 0 leaf blade or needle, 0.5 petal '
                 '(everything that takes the blossom colour: petals, stamens, unopened buds; multiply the blossom colour by R*%.2f), 1 wood (twigs, flower stalks, calyx, bud scales). '
                 'Thickness in the b file is 0 on wood only. G is one value per whole flower as well as per leaf; in cedar one per branchlet (with the short ones it carries). '
                 'petal_coverage is the fraction of the texels of a cell that are petal.' % PETAL_GAIN)
    json.dump(meta, open(meta_path, 'w'), indent=1)
    bpy.context.view_layer.material_override = None
    for coll, cam, obs in made.values():
        for o in obs: o.hide_render = False
    scene.camera = made[next(iter(made))][1]
    try: os.rmdir(TMP)
    except OSError: pass
    bp = os.path.join(ROOT, 'blend/garden_atlas.blend')
    if not FAST:
        bpy.context.preferences.filepaths.save_version = 0           # no .blend1 copy beside it
        bpy.ops.wm.save_as_mainfile(filepath=bp, compress=True); log('saved blend/garden_atlas.blend', os.path.getsize(bp) // 1024, 'KB')
    mine = ['atlas.json'] + [n + e for n in ATLASES for e in ('_a.png', '_b.png')]
    sizes = {f: os.path.getsize(os.path.join(TEX, f)) for f in mine if os.path.exists(os.path.join(TEX, f))}
    log('tex', sizes, 'total %.2f MB' % (sum(sizes.values()) / 1e6))

main()
