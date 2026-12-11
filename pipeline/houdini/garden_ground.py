# Japanese garden — what grows and lies on the ground: fern clumps by the rocks, irises in the shallows, tufts of
# hakone and mondo grass along the paths, lily pads on the quiet water, and the leaves the maples have dropped.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
import garden_layout as L

FRONDS = '''// a fern clump: fronds leave the crown in a ring, rise, then arch over under their own weight
int n = int(lerp(ch("fronds_min"), ch("fronds_max"), rand(@ptnum + 1.0)));
float a0 = rand(@ptnum + 2.0) * 6.2832;
float ground = volumesample(1, "height", @P);
for (int k = 0; k < n; k++) {
    float a = a0 + 6.2832 * (k + rand(set(@ptnum, k, 3.0)) * 0.7) / n;
    float rise = radians(lerp(38.0, 72.0, rand(set(@ptnum, k, 5.0))));       // inner fronds stand up, outer ones lie out
    vector out = set(cos(a), 0, sin(a));
    vector axis = normalize(out * cos(rise) + set(0, sin(rise), 0));
    vector nrm = normalize(set(0, cos(rise), 0) - out * sin(rise));          // the frond's upper face
    int pt = addpoint(0, set(@P.x, ground + 0.01, @P.z) + out * 0.02);
    setpointgroup(0, "spray", pt, 1);
    setpointattrib(0, "axis", pt, axis); setpointattrib(0, "N", pt, nrm); setpointattrib(0, "hull", pt, normalize(nrm + {0, 0.5, 0}));
    float sz = f@scale * lerp(ch("length_min"), ch("length_max"), rand(set(@ptnum, k, 7.0)));
    setpointattrib(0, "size", pt, sz);
    setpointattrib(0, "variant", pt, int(rand(set(@ptnum, k, 9.0)) * 4));
    float tnt = rand(set(@ptnum, k, 11.0));
    setpointattrib(0, "tint", pt, tnt);
    setpointattrib(0, "path", pt, 1.2); setpointattrib(0, "height", pt, 0.1); setpointattrib(0, "depth", pt, 0.3);
}
removepoint(0, @ptnum);'''

BLADES = '''// a tuft of blades. kind 0 = iris (upright sword fans), 1 = hakone grass (soft, arching one way), 2 = mondo grass (low, dark)
int kind = int(f@kind);
int n = kind == 0 ? 9 : (kind == 1 ? 38 : 26);
float H = (kind == 0 ? 0.62 : (kind == 1 ? 0.34 : 0.15)) * f@scale;
float W = kind == 0 ? 0.026 : (kind == 1 ? 0.011 : 0.006);
float ground = max(volumesample(1, "height", @P), kind == 0 ? -0.12 : -10);
vector c = set(@P.x, ground - 0.01, @P.z);
float comb = rand(@ptnum + 1.0) * 6.2832;                    // hakone grass all leans one way, like combed hair
int SEG = kind == 0 ? 3 : 4;
for (int k = 0; k < n; k++) {
    float r1 = rand(set(@ptnum, k, 1.0)), r2 = rand(set(@ptnum, k, 2.0)), r3 = rand(set(@ptnum, k, 3.0)), r4 = rand(set(@ptnum, k, 4.0));
    float a = kind == 1 ? comb + (r1 - 0.5) * 2.4 : r1 * 6.2832;
    vector out = set(cos(a), 0, sin(a));
    float h = H * lerp(0.6, 1.0, r2);
    float arch = kind == 0 ? lerp(0.03, 0.22, r3 * r3) : (kind == 1 ? lerp(0.75, 1.25, r3) : lerp(0.5, 1.1, r3));   // how far the tip travels outward, in blade lengths
    vector side = cross(out, {0, 1, 0}) * (kind == 0 ? 1.0 : 1.0);
    if (kind == 0) side = normalize(side * 0.3 + out * (r4 > 0.5 ? 0.95 : -0.95));       // iris leaves lie in the fan's plane
    vector base = c + out * (kind == 0 ? 0.02 : 0.045 * f@scale) * r4 + side * (kind == 0 ? (k - n / 2.0) * 0.012 : 0.0);
    int prev[] = {};
    for (int s = 0; s <= SEG; s++) {
        float t = float(s) / SEG;
        vector p = base + set(0, h * (t - 0.35 * arch * t * t), 0) + out * h * arch * t * t * 0.7;
        float w = W * (kind == 0 ? (1 - pow(t, 2.2)) : sin(3.14159 * pow(t * 0.92 + 0.08, 0.7))) * f@scale;
        int a0 = addpoint(0, p - side * w), b0 = addpoint(0, p + side * w);
        int ab[] = {}; append(ab, a0); append(ab, b0);
        foreach (int q; ab) {
            setpointattrib(0, "uv", q, set(q == a0 ? 0.0 : 1.0, t, 0));
            setpointattrib(0, "tint", q, r2); setpointattrib(0, "kind", q, float(kind));
            setpointattrib(0, "path", q, t * (kind == 0 ? 1.3 : 2.0)); setpointattrib(0, "height", q, h * t);
            setpointgroup(0, "blade", q, 1);
        }
        if (len(prev)) { addprim(0, "poly", prev[0], prev[1], b0); addprim(0, "poly", prev[0], b0, a0); }
        prev = array(a0, b0);
    }
}
removepoint(0, @ptnum);'''

SASA = '''// dwarf bamboo (kumazasa): a low thicket of leafy shoots leaning out from the middle of each patch
int n = int(lerp(9, 15, rand(@ptnum + 1.0)));
float ground = volumesample(1, "height", @P);
for (int k = 0; k < n; k++) {
    float a = 6.2832 * rand(set(@ptnum, k, 1.0)), r = 0.22 * f@scale * sqrt(rand(set(@ptnum, k, 2.0)));
    vector out = set(cos(a), 0, sin(a));
    float rise = radians(lerp(40.0, 80.0, rand(set(@ptnum, k, 3.0))));
    vector axis = normalize(out * cos(rise) + set(0, sin(rise), 0));
    vector nrm = normalize(set(0, cos(rise), 0) - out * sin(rise) + set(rand(set(@ptnum, k, 4.0)) - 0.5, 0, rand(set(@ptnum, k, 5.0)) - 0.5) * 0.6);
    nrm = normalize(nrm - axis * dot(nrm, axis));
    int pt = addpoint(0, set(@P.x, ground - 0.01, @P.z) + out * r);
    setpointgroup(0, "spray", pt, 1);
    setpointattrib(0, "axis", pt, axis); setpointattrib(0, "N", pt, nrm); setpointattrib(0, "hull", pt, normalize(nrm + {0, 0.8, 0}));
    setpointattrib(0, "size", pt, f@scale * lerp(0.30, 0.46, rand(set(@ptnum, k, 6.0))));
    setpointattrib(0, "variant", pt, int(rand(set(@ptnum, k, 7.0)) * 4));
    float tnt = rand(set(@ptnum, k, 8.0));
    setpointattrib(0, "tint", pt, tnt);
    setpointattrib(0, "path", pt, 1.4); setpointattrib(0, "height", pt, 0.15); setpointattrib(0, "depth", pt, 0.28);
}
removepoint(0, @ptnum);'''

DROP = '''// leaves let go from the sprays and come to rest: on the moss, the stones' feet, or the water
if (rand(@ptnum + ch("seed")) > ch("fraction")) { removepoint(0, @ptnum); return; }
vector2 j = set(rand(@ptnum + 1.0) - 0.5, rand(@ptnum + 2.0) - 0.5) * ch("drift") * 2;
@P.x += j.x + ch("wind_x") * rand(@ptnum + 3.0); @P.z += j.y + ch("wind_z") * rand(@ptnum + 3.0);
float ground = volumesample(1, "height", @P);
f@shore = volumesample(1, "shore", @P);
i@onwater = ground < -0.01;
@P.y = max(ground, 0.0) + 0.012;
vector g = volumegradient(1, "height", @P);
vector n = i@onwater ? {0, 1, 0} : normalize(set(-g.x, 1, -g.z) + set(rand(@ptnum + 4.0) - 0.5, 0, rand(@ptnum + 5.0) - 0.5) * 0.7);
p@orient = qmultiply(dihedral({0, 1, 0}, n), quaternion(rand(@ptnum + 6.0) * 6.2832, {0, 1, 0}));
f@size = lerp(ch("size_min"), ch("size_max"), rand(@ptnum + 7.0));
i@variant = int(rand(@ptnum + 8.0) * 4);
f@tint = rand(@ptnum + 9.0); f@tree = ch("tree");'''


def build():
    ground, shore = ground_sampler()
    T = np.load(cache_path('terrain.npz'))
    geo = container('ground_cover', (0.3, 0.5, 0.25))
    node = maker(geo)
    terrain = node('file', 'terrain_layers', file=hip_rel('terrain.bgeo.sc'))
    rng = np.random.default_rng(12)
    C = L.COURT
    def free(x, z, min_shore=0.35):
        if shore(x, z) < min_shore: return False
        if C['xmin'] - 0.3 < x < C['xmax'] + 0.3 and C['zmin'] - 0.3 < z < C['zmax'] + 0.3: return False
        if not (L.GARDEN['xmin'] + 0.5 < x < L.GARDEN['xmax'] - 0.5 and L.GARDEN['zmin'] + 0.5 < z < L.GARDEN['zmax'] - 1.2): return False
        return True

    # ---------------------------------------------------------------- where small plants like to grow
    G = L.GARDEN
    paths = [np.array(p) for p in (L.PATH_MAIN, L.PATH_FAR, L.PATH_BEACH)]
    def seg_dist(x, z, pts):
        d = 1e9
        for i in range(len(pts) - 1):
            ax, az = pts[i][0], pts[i][-1]; bx, bz = pts[i + 1][0], pts[i + 1][-1]; ex, ez = bx - ax, bz - az
            t = min(1, max(0, ((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez + 1e-9))); d = min(d, math.hypot(x - ax - ex * t, z - az - ez * t))
        return d
    def band(d, lo, hi): return 1.0 if d < lo else max(0.0, 1 - (d - lo) / (hi - lo))
    path_d = lambda x, z: min(seg_dist(x, z, p) for p in paths)
    rock_w = lambda x, z: max(band(math.hypot(x - r[0], z - r[1]) - r[2] * 0.5, 0.3, 0.9) for r in L.ROCKS)
    fence_w = lambda x, z: band(min(x - G['xmin'], G['xmax'] - x, z - G['zmin']), 0.9, 2.2)
    trees = [L.PINE, L.MAPLE_A, L.MAPLE_B, L.CHERRY]
    shade_w = lambda x, z: max(band(math.hypot(x - t['x'], z - t['z']), 1.4, 3.2) for t in trees)
    stream_w = lambda x, z: band(abs(seg_dist(x, z, L.STREAM) - 0.95), 0.3, 0.8)
    taken = [(r[0], r[1]) for r in L.ROCKS] + [(a[0], a[1]) for a in L.AZALEAS] + [(t['x'], t['z']) for t in trees]
    def scatter(n, weight, min_d, tries=9000, min_shore=0.3, keep_off_path=0.55):
        out = []
        for _ in range(tries):
            if len(out) >= n: break
            x, z = rng.uniform(G['xmin'] + 0.6, G['xmax'] - 0.6), rng.uniform(G['zmin'] + 0.6, G['zmax'] - 0.9)
            if not free(x, z, min_shore) or path_d(x, z) < keep_off_path or rng.random() > weight(x, z): continue
            if any((x - a) ** 2 + (z - b) ** 2 < min_d ** 2 for a, b in taken + out): continue
            out.append((x, z))
        taken.extend(out); return out

    # ---------------------------------------------------------------- ferns: shade, the lee of rocks, the fence line, the stream
    ferns = [(x, 0, z, rng.uniform(0.8, 1.3)) for x, z in scatter(150, lambda x, z: min(1, 0.95 * rock_w(x, z) + 0.75 * fence_w(x, z) + 0.6 * shade_w(x, z) + stream_w(x, z) + 0.02), 0.5)]
    fern_plan = points_node(node, 'fern_clumps', ferns, ['scale'])
    fronds = wrangle(node, 'fern_fronds', [fern_plan, terrain], FRONDS, fronds_min=7, fronds_max=12, length_min=0.38, length_max=0.62)
    out_ferns = node('null', 'OUT_fern_fronds', fronds)

    # ---------------------------------------------------------------- dwarf bamboo along the fences and under the groves
    sasa = [(x, 0, z, rng.uniform(0.85, 1.35)) for x, z in scatter(95, lambda x, z: min(1, 1.1 * fence_w(x, z) + 0.25 * shade_w(x, z)), 0.5)]
    sasa_plan = points_node(node, 'dwarf_bamboo_patches', sasa, ['scale'])
    sasa_out = node('null', 'OUT_dwarf_bamboo', wrangle(node, 'dwarf_bamboo', [sasa_plan, terrain], SASA))

    # ---------------------------------------------------------------- blades: iris, hakone grass, mondo grass
    tufts = []
    pond = np.array(L.POND)
    for i in range(len(pond)):                                                  # irises stand in the shallows all round the pond, thickest in the quiet bays
        a, b = pond[i], pond[(i + 1) % len(pond)]
        for t in rng.uniform(0, 1, 4 if i in (15, 16, 17, 18, 0, 1, 9, 10) else 2):
            x, z = a + (b - a) * t + rng.uniform(-0.2, 0.2, 2)
            sd = shore(x, z)
            if -0.45 < sd < 0.2 and math.hypot(x - L.BEACH['x'], z - L.BEACH['z']) > L.BEACH['r'] * 0.8 and not (abs(x - 1.0) < 1.1 and abs(z) < 2.6):
                tufts.append((x, 0, z, 0.0, rng.uniform(0.8, 1.25)))
    for pts in (L.PATH_MAIN, L.PATH_FAR, L.PATH_BEACH):                         # mondo grass edges the stepping stones
        p = np.array(pts)
        for i in range(len(p) - 1):
            for t in np.arange(0, 1, 0.16):
                c = p[i] + (p[i + 1] - p[i]) * t; d = p[i + 1] - p[i]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                for sgn in (-1, 1):
                    if rng.random() < 0.7:
                        x, z = c + nrm * sgn * rng.uniform(0.5, 0.8)
                        if free(x, z, 0.3): tufts.append((x, 0, z, 2.0, rng.uniform(0.8, 1.3)))
    for x, z in scatter(90, lambda x, z: min(1, 0.9 * rock_w(x, z) + 0.2 * band(path_d(x, z), 0.8, 1.6) + 0.05), 0.4): tufts.append((x, 0, z, 1.0, rng.uniform(0.8, 1.35)))     # hakone grass spills round the stones
    for x, z in scatter(140, lambda x, z: 0.5 * shade_w(x, z) + 0.5 * fence_w(x, z) + 0.6 * rock_w(x, z) + 0.06, 0.32, keep_off_path=0.4): tufts.append((x, 0, z, 2.0, rng.uniform(0.9, 1.5)))   # drifts of mondo grass
    tuft_plan = points_node(node, 'tuft_plan', tufts, ['kind', 'scale'])
    blades = wrangle(node, 'draw_blades', [tuft_plan, terrain], BLADES)
    out_blades = node('null', 'OUT_blades', blades)

    # ---------------------------------------------------------------- lily pads on the quiet water
    pads = []
    for cx, cz, n, r in ((-5.7, -2.9, 12, 0.85), (-6.0, 0.4, 9, 0.7), (-1.7, 1.5, 8, 0.6), (4.5, 1.5, 9, 0.65)):
        got = 0; tries = 0
        while got < n and tries < 400:
            tries += 1
            a = rng.uniform(0, 6.283); rr = r * math.sqrt(rng.random()); x, z = cx + math.cos(a) * rr, cz + math.sin(a) * rr
            sc = rng.uniform(0.75, 1.5)
            if shore(x, z) > -0.3: continue
            if any((x - p[0]) ** 2 + (z - p[2]) ** 2 < (0.115 * (sc + p[3])) ** 2 for p in pads): continue
            pads.append((x, 0, z, sc, rng.uniform(0, 360), 1.0 if rng.random() < 0.14 else 0.0)); got += 1
    pad_plan = points_node(node, 'lily_pads', pads, ['scale', 'yaw', 'flower'])
    out_pads = node('null', 'OUT_lily_pads', pad_plan)

    # ---------------------------------------------------------------- fallen leaves
    drops = []
    for i, (name, tree) in enumerate((('maple_a', 0.0), ('maple_b', 1.0))):
        if hou.node('/obj/%s/OUT_sprays' % name) is None: continue
        om = node('object_merge', name + '_sprays', objpath1='/obj/%s/OUT_sprays' % name, xformtype=1)
        pts = node('add', name + '_points', om, keep=1)
        clean = node('attribdelete', name + '_bare_points', pts, ptdel='* ^P')
        drops.append(wrangle(node, name + '_fallen', [clean, terrain], DROP, seed=i * 7.0, fraction=0.2 if i == 0 else 0.16, drift=0.55, wind_x=0.5, wind_z=0.25, tree=tree,
                             size_min=0.055, size_max=0.085))
    out_fallen = node('null', 'OUT_fallen_leaves', node('merge', 'fallen_leaves', drops)) if drops else None
    out_petals = None
    if hou.node('/obj/cherry/OUT_sprays') is not None:                         # in spring the cherry snows petals
        om = node('object_merge', 'cherry_sprays', objpath1='/obj/cherry/OUT_sprays', xformtype=1)
        clean = node('attribdelete', 'cherry_bare_points', node('add', 'cherry_points', om, keep=1), ptdel='* ^P')
        many = node('merge', 'cherry_petal_sources', [clean, clean, clean])
        out_petals = node('null', 'OUT_fallen_petals', wrangle(node, 'cherry_fallen', [many, terrain], DROP, seed=3.0, fraction=0.2, drift=1.1, wind_x=1.6, wind_z=0.5, tree=2.0,
                                                               size_min=0.02, size_max=0.03))

    finish(geo, out_ferns, [(out_ferns, (0.2, 0.7, 0.3)), (out_blades, (0.2, 0.7, 0.3)), (out_pads, (0.2, 0.7, 0.3))] + ([(out_fallen, (0.8, 0.3, 0.15))] if out_fallen else []),
           'Ground cover.\nfern clumps (fronds in a ring), blades (iris / hakone / mondo), lily pads, fallen maple leaves.\n'
           'Built by pipeline/houdini/garden_ground.py')

    # ---------------------------------------------------------------- bake
    g = cook(out_ferns, 'ferns')
    misc = np.stack([pattr(g, 'size'), pattr(g, 'variant', dtype=np.float32), pattr(g, 'path'), pattr(g, 'height'), pattr(g, 'depth'), pattr(g, 'tint')], 1).astype(np.float32)
    write_pack('fern_sprays', dict(P=P(g), axis=n8(pattr(g, 'axis', 3)), N=n8(pattr(g, 'N', 3)), hull=n8(pattr(g, 'hull', 3)), misc=misc),
               dict(kind='sprays', tree='fern', base=[0, 0, 0], height=1.0))
    np.savez(cache_path('ferns.npz'), P=P(g), axis=pattr(g, 'axis', 3), N=pattr(g, 'N', 3), size=pattr(g, 'size'), variant=pattr(g, 'variant', dtype=np.int32))
    nf = len(g.points())

    gs = cook(sasa_out, 'dwarf bamboo')
    misc = np.stack([pattr(gs, 'size'), pattr(gs, 'variant', dtype=np.float32), pattr(gs, 'path'), pattr(gs, 'height'), pattr(gs, 'depth'), pattr(gs, 'tint')], 1).astype(np.float32)
    write_pack('sasa_sprays', dict(P=P(gs), axis=n8(pattr(gs, 'axis', 3)), N=n8(pattr(gs, 'N', 3)), hull=n8(pattr(gs, 'hull', 3)), misc=misc), dict(kind='sprays', tree='sasa', base=[0, 0, 0], height=1.0))
    np.savez(cache_path('sasa.npz'), P=P(gs), axis=pattr(gs, 'axis', 3), N=pattr(gs, 'N', 3), size=pattr(gs, 'size'), variant=pattr(gs, 'variant', dtype=np.int32))
    if out_petals:
        gq = cook(out_petals, 'fallen petals')
        inst = np.concatenate([P(gq), pattr(gq, 'orient', 4), pattr(gq, 'size')[:, None], pattr(gq, 'variant', dtype=np.float32)[:, None], pattr(gq, 'tint')[:, None],
                               pattr(gq, 'tree')[:, None], pattr(gq, 'onwater', dtype=np.float32)[:, None]], 1).astype(np.float32)
        write_pack('fallen_petals', dict(inst=inst), dict(kind='instances', inst='x, y, z, quaternion xyzw, size, variant, tint, tree, on water'))
        log('   fallen petals', len(inst))
    bl, _ = mesh_arrays(node, 'blades', out_blades, point_attrs=('uv', 'tint', 'kind', 'path', 'height'), cusp=180)
    aux = np.stack([bl['path'], bl['height'], bl['tint'], bl['kind']], 1).astype(np.float32)
    write_pack('blades', dict(P=bl['P'].astype(np.float32), N=n8(bl['N']), uv=bl['uv'][:, :2].astype(np.float32), aux=aux, idx=bl['idx'].ravel()),
               dict(kind='blades', aux='path, height, tint, kind (0 iris, 1 hakone grass, 2 mondo grass)'))
    np.savez(cache_path('blades.npz'), **bl)

    gp = cook(out_pads, 'lily pads')
    lp = np.concatenate([P(gp), pattr(gp, 'scale')[:, None], pattr(gp, 'yaw')[:, None], pattr(gp, 'flower')[:, None]], 1).astype(np.float32)
    write_pack('lily_pads', dict(inst=lp), dict(kind='instances', inst='x, y, z, scale, yaw degrees, flower'))

    nl = 0
    if out_fallen:
        gl = cook(out_fallen, 'fallen leaves'); nl = len(gl.points())
        inst = np.concatenate([P(gl), pattr(gl, 'orient', 4), pattr(gl, 'size')[:, None], pattr(gl, 'variant', dtype=np.float32)[:, None], pattr(gl, 'tint')[:, None],
                               pattr(gl, 'tree')[:, None], pattr(gl, 'onwater', dtype=np.float32)[:, None]], 1).astype(np.float32)
        write_pack('fallen_leaves', dict(inst=inst), dict(kind='instances', inst='x, y, z, quaternion xyzw, size, variant, tint, tree (0 red, 1 gold), on water'))
        np.savez(cache_path('fallen_leaves.npz'), inst=inst)
        nw = int(inst[:, 11].sum())
    log('   ground: %d fern clumps (%d fronds), %d dwarf-bamboo patches (%d shoots), %d tufts (%d blade tris), %d lily pads, %d fallen leaves (%d on water)'
        % (len(ferns), nf, len(sasa), len(gs.points()), len(tufts), len(bl['idx']), len(pads), nl, nw if out_fallen else 0))
