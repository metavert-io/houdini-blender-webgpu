# Japanese garden — beyond the fence: a wood of Japanese cedars (sugi) and, behind it, hills (the borrowed scenery).
# Hills: a HeightField of layered noise that rises with distance from the garden, read out on a polar grid (fine near,
# coarse far). Cedars: each a straight trunk with whorls of drooping boughs; plumes of foliage hang along every bough.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
from garden_trees import tree_arrays
import garden_layout as L

CEDAR = '''// one cedar: trunk first, then whorl after whorl of boughs, each carrying three hanging plumes
float H = f@H, r0 = f@r0; vector base = @P; int seed = @ptnum;
vector lean = set(rand(seed + 0.3) - 0.5, 0, rand(seed + 0.7) - 0.5) * H * 0.05;
int pts[] = {}; int NS = 9;
for (int i = 0; i <= NS; i++) {
    float s = float(i) / NS;
    int pt = addpoint(0, base + lean * s * s + set(0, H * s, 0));
    setpointattrib(0, "pscale", pt, r0 * (1 - 0.93 * s)); setpointattrib(0, "arc", pt, H * s);
    setpointattrib(0, "path", pt, H * s * 0.45); setpointattrib(0, "height", pt, H * s); setpointattrib(0, "order", pt, 0.0);
    append(pts, pt);
}
int pr = addprim(0, "polyline", pts); setprimattrib(0, "radius", pr, r0);
float clear = H * lerp(0.16, 0.30, rand(seed + 1.0));                       // bare trunk below the crown
int whorls = int((H - clear) / ch("whorl_spacing"));
for (int w = 0; w < whorls; w++) {
    float h = clear + (H - clear) * (w + rand(seed * 7 + w)) / whorls, t = (h - clear) / (H - clear);
    float Lb = H * ch("spread") * (1 - 0.86 * t) * lerp(0.75, 1.12, rand(seed * 3 + w + 0.5));   // long boughs low down, short at the tip: a spire
    int nb = 4 + (rand(seed + w * 1.7) < 0.5);
    vector c0 = base + lean * (h / H) * (h / H) + set(0, h, 0);
    for (int b = 0; b < nb; b++) {
        float a = 6.2832 * (b + rand(seed + w * 11 + b) * 0.6) / nb + w * 1.3;
        vector out = set(cos(a), 0, sin(a));
        for (int k = 0; k < 3; k++) {
            float u = (k + 1) / 3.0, r1 = rand(set(seed, w * 8 + b, k)), r2 = rand(set(seed, w * 8 + b, k + 5));
            vector c = c0 + out * Lb * u + set(0, Lb * (0.14 * u - 0.42 * u * u), 0);          // boughs sweep down, tips lift a little
            vector axis = normalize(out * 0.9 + set(0, -0.3 - 0.45 * u, 0) + set(r1 - 0.5, 0, r2 - 0.5) * 0.5);
            vector nrm = normalize(set(0, 1, 0) + out * 0.35 + set(r2 - 0.5, 0, r1 - 0.5) * 0.7);
            nrm = normalize(nrm - axis * dot(nrm, axis));
            float size = clamp(Lb * lerp(0.6, 0.9, r1), 0.6, 2.0);
            int sp = addpoint(0, c - axis * size * 0.4);
            setpointgroup(0, "spray", sp, 1);
            setpointattrib(0, "axis", sp, axis); setpointattrib(0, "N", sp, nrm); setpointattrib(0, "hull", sp, normalize(out + set(0, 0.7, 0)));
            setpointattrib(0, "size", sp, size); setpointattrib(0, "variant", sp, int(r2 * 4));
            setpointattrib(0, "path", sp, h * 0.45 + Lb * u * 1.5); setpointattrib(0, "height", sp, c.y - base.y);
            setpointattrib(0, "depth", sp, lerp(0.52, 0.2, u)); setpointattrib(0, "tint", sp, r1);
        }
    }
}
removepoint(0, @ptnum);'''

POLAR = '''// read the hills out on a polar grid: 1 m rings by the fence, widening with distance
int rings = chi("rings"), sectors = chi("sectors");
float r0 = ch("inner"), r1 = ch("outer");
int idx[] = {};
for (int i = 0; i <= rings; i++) {
    float r = r0 * pow(r1 / r0, float(i) / rings);
    for (int j = 0; j < sectors; j++) {
        float a = 6.2832 * (j + 0.5 * (i % 2)) / sectors;
        vector q = set(cos(a) * r, 0, sin(a) * r - 0.6);
        q.y = volumesample(1, "height", q);
        append(idx, addpoint(0, q));
    }
}
for (int i = 0; i < rings; i++) for (int j = 0; j < sectors; j++) {
    int a = idx[i * sectors + j], b = idx[i * sectors + (j + 1) % sectors], c = idx[(i + 1) * sectors + j], d = idx[(i + 1) * sectors + (j + 1) % sectors];
    if (i % 2) { addprim(0, "poly", a, c, d); addprim(0, "poly", a, d, b); } else { addprim(0, "poly", a, c, b); addprim(0, "poly", b, c, d); }
}'''


def build():
    geo = container('backdrop', (0.15, 0.32, 0.22))
    node = maker(geo)
    G = L.GARDEN
    # ---------------------------------------------------------------- hills
    hf = node('heightfield', 'hills_grid', sizex=720, sizey=720, gridspacing=1.5)
    n1 = node('heightfield_noise', 'ranges', hf, combine=0, amp=150, elementsize=260, basis='simplex', fractal='hmfT', oct=5, rough=0.5, centernoise=0)
    n2 = node('heightfield_noise', 'spurs', n1, combine=1, amp=26, elementsize=60, basis='simplex', fractal='fBm', oct=4, rough=0.55)
    shape = node('volumewrangle', 'rise_from_the_garden', n2)
    shape.parm('snippet').set('''// level ground round the garden, foothills from 40 m, the ranges beyond; the valley stays open ahead of the veranda (where the sun sets)
float r = length(set(@P.x, 0, @P.z + 0.6));
float rise = smooth(34, 150, r) * 0.55 + smooth(120, 330, r) * 0.6;
float h = max(f@height, 0) * rise + smooth(26, 70, r) * 3.5;
float ang = atan2(@P.x + 60, -@P.z);                           // the gap lies a little left of straight ahead
h *= lerp(0.38, 1.0, smooth(0.10, 0.5, abs(ang)));
f@height = 0.14 + h + 0.25 * (noise(@P * 0.08) - 0.5) * smooth(15, 30, r);
// inside the fence the garden has its own ground: stay well under it
float inside = max(max(ch("gx0") - @P.x, @P.x - ch("gx1")), max(ch("gz0") - @P.z, @P.z - ch("gz1")));
f@height -= 1.2 * (1 - smooth(0.4, 1.6, inside));''')
    add_chans(shape, dict(gx0=G['xmin'], gx1=G['xmax'], gz0=G['zmin'], gz1=G['zmax'] + 4.0))
    out_hf = node('null', 'OUT_hills_field', shape)
    polar = wrangle(node, 'polar_grid', [None, out_hf], POLAR, cls='detail', rings=56, sectors=120, inner=15.0, outer=350.0)
    hills_n = node('normal', 'hill_normals', polar, type=1)
    out_hills = node('null', 'OUT_hills', hills_n)

    # ---------------------------------------------------------------- where the cedars stand: a band outside the fence, behind and to both sides
    rng = np.random.default_rng(21); pts = []
    for _ in range(6000):
        if len(pts) >= 62: break
        x, z = rng.uniform(G['xmin'] - 12, G['xmax'] + 12), rng.uniform(G['zmin'] - 12, G['zmax'] + 4)
        d = max(G['xmin'] - x, x - G['xmax'], G['zmin'] - z)              # metres outside the fence (back and sides only)
        if d < 2.2 or d > 12: continue
        if any((x - a) ** 2 + (z - b) ** 2 < 2.7 ** 2 for a, _, b, *_ in pts): continue
        near = 1 - min(1, (d - 2.2) / 8)
        pts.append((x, 0, z, rng.uniform(9.5, 12.5) + 3.5 * (1 - near) * rng.random(), rng.uniform(0.16, 0.24)))
    plan = points_node(node, 'cedar_plan', pts, ['H', 'r0'])
    plan_g = wrangle(node, 'cedar_feet', [plan, out_hf], '@P.y = volumesample(1, "height", @P) - 0.1;')
    trees = wrangle(node, 'grow_cedars', plan_g, CEDAR, whorl_spacing=0.62, spread=0.2)
    trunks = node('blast', 'trunks', trees, group='spray', grouptype=3)
    arc = wrangle(node, 'trunk_arc', trunks, 'f@arc_v = point(0, "arc", @ptnum);', cls='vertex')
    tubes = node('sweep::2.0', 'trunk_tubes', arc, surfaceshape=1, radius=1.0, cols=7, surfacetype=4, computeuvs=1, normalizeu=1, lengthweighteduvs=0)
    uvs = wrangle(node, 'trunk_uv', tubes, 'v@uv = set(v@uv.x * 2, f@arc_v / 0.45, 0);', cls='vertex')
    nrm = node('normal', 'trunk_normals', uvs, type=0, cuspangle=80)
    out_wood = node('null', 'OUT_trunks', wrangle(node, 'trunk_vertex_points', nrm, 'i@vtxpt = @ptnum;', cls='vertex'))
    out_sprays = node('null', 'OUT_plumes', node('blast', 'plumes', trees, group='spray', grouptype=3, negate=1))
    finish(geo, out_sprays, [(shape, (0.45, 0.36, 0.25)), (out_hills, (0.2, 0.7, 0.3)), (trees, (0.8, 0.35, 0.2)), (out_wood, (0.5, 0.35, 0.2)), (out_sprays, (0.15, 0.4, 0.25))],
           'Beyond the fence.\nhills: noise ranges that rise with distance, read on a polar grid.\ncedars: trunk -> whorls of drooping boughs -> hanging plumes.\n'
           'Built by pipeline/houdini/garden_backdrop.py')

    hills, _ = mesh_arrays(node, 'hills', out_hills, cusp=None)
    write_pack('hills', dict(P=hills['P'].astype(np.float32), N=n8(hills['N']), idx=hills['idx'].ravel()), dict(kind='mesh'))
    g_w = cook(out_wood, 'cedar trunks'); g_l = cook(out_sprays, 'cedar plumes')
    wood = tree_arrays(g_w)
    wind = np.stack([wood['path'], wood['height'], wood['order']], 1).astype(np.float32)
    write_pack('cedar_wood', dict(P=wood['P'].astype(np.float32), N=n8(wood['N']), uv=wood['uv'].astype(np.float32), wind=wind, idx=wood['idx'].astype(np.uint32).ravel()), dict(kind='wood', tree='cedar'))
    misc = np.stack([pattr(g_l, 'size'), pattr(g_l, 'variant', dtype=np.float32), pattr(g_l, 'path'), pattr(g_l, 'height'), pattr(g_l, 'depth'), pattr(g_l, 'tint')], 1).astype(np.float32)
    write_pack('cedar_sprays', dict(P=P(g_l), axis=n8(pattr(g_l, 'axis', 3)), N=n8(pattr(g_l, 'N', 3)), hull=n8(pattr(g_l, 'hull', 3)), misc=misc),
               dict(kind='sprays', tree='cedar', base=[0, 0, 0], height=14.0))
    np.savez(cache_path('cedars.npz'), wood_P=wood['P'], wood_idx=wood['idx'], card_P=P(g_l), card_axis=pattr(g_l, 'axis', 3), card_N=pattr(g_l, 'N', 3), card_size=pattr(g_l, 'size'),
             hills_P=hills['P'], hills_idx=hills['idx'])
    log('   backdrop: hills %d tris (to %.0f m high); %d cedars, trunks %d tris, %d plumes' % (len(hills['idx']), hills['P'][:, 1].max(), len(pts), len(wood['idx']), len(g_l.points())))
