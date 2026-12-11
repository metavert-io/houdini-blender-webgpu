# Japanese garden — bamboo groves (madake, Phyllostachys bambusoides) against the fences.
# Each culm is drawn node by node: short internodes at the foot, long ones in the middle, short again at the tip;
# a ring at every node; from mid-height up, two branches per node on alternating sides, carrying drooping leaf sprays.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
from garden_trees import tree_arrays
from garden_maple import preview_tree
import garden_layout as L

CULM_PLAN = '''// each culm: how tall, how thick, which way it leans (toward the open garden, where the light is)
float r1 = rand(@ptnum + ch("seed") * 13.0), r2 = rand(@ptnum * 3.7 + ch("seed"));
f@H = lerp(ch("height_min"), ch("height_max"), r1);
f@r0 = lerp(0.022, 0.040, pow(r1, 1.5)) * lerp(0.85, 1.15, r2);
vector to_garden = normalize(set(-@P.x, 0, -1.0 - @P.z) + set(rand(@ptnum + 5.0) - 0.5, 0, rand(@ptnum + 6.0) - 0.5) * 1.2);
v@lean = to_garden * lerp(0.06, 0.20, rand(@ptnum + 7.0));
i@culm = @ptnum + chi("id_offset");
@P.y = volumesample(1, "height", @P) - 0.05;'''

CULMS = '''// draw the culm node by node; three points per node make the ring
float H = f@H, r0 = f@r0; vector lean = v@lean; vector base = @P;
int pts[] = {}; float h = 0; int k = 0;
float turn = rand(@ptnum + 21.0) * 6.2832;
while (h < H) {
    float t = h / H;
    float r = r0 * (1 - 0.82 * pow(t, 1.6));
    // the culm arches over: a little all the way up, a lot in the last third (the nodding tip)
    vector off = lean * H * (t * t + 1.8 * pow(t, 5.0));
    vector c = base + set(0, h, 0) + off; c.y -= length(off) * length(off) / (2 * H);
    for (int j = -1; j <= 1; j++) {
        int pt = addpoint(0, c + set(0, j * r * 0.45, 0));
        setpointattrib(0, "pscale", pt, j == 0 ? r * 1.13 : r);
        setpointattrib(0, "order", pt, j == 0 ? 1.0 : 0.0);        // 1 on the node ring
        setpointattrib(0, "height", pt, h); setpointattrib(0, "path", pt, h * 0.75);
        setpointattrib(0, "culm", pt, i@culm);
        append(pts, pt);
    }
    // branches from 40% up: two per node, sides alternating, the pair's plane turning slowly up the culm
    if (t > ch("first_branch") && t < 0.985) {
        float a = turn + k * 3.14159 + k * 0.35;
        vector side = set(cos(a), 0, sin(a));
        for (int b = 0; b < 2; b++) {
            int bp = addpoint(0, c);
            setpointgroup(0, "branch", bp, 1);
            float a2 = a + (b == 0 ? 0.0 : (rand(@ptnum + k + 31.0) > 0.5 ? 0.6 : -0.6));
            setpointattrib(0, "side", bp, set(cos(a2), 0, sin(a2)));
            float len = lerp(1.25, 0.35, pow((t - ch("first_branch")) / (1 - ch("first_branch")), 1.3)) * lerp(0.75, 1.15, rand(@ptnum + k * 2 + b + 41.0)) * (b == 0 ? 1.0 : 0.62) * (H / 7.5);
            setpointattrib(0, "blen", bp, len); setpointattrib(0, "height", bp, h); setpointattrib(0, "culm", bp, i@culm);
            setpointattrib(0, "pscale", bp, max(r * 0.16, 0.0022));
        }
    }
    // internode length: short at the foot, longest around a third of the way up, short at the tip
    float L = lerp(0.13, 0.36, smooth(0.0, 0.3, t)) * lerp(1.0, 0.45, smooth(0.6, 1.0, t)) * lerp(0.9, 1.1, rand(@ptnum + k + 51.0)) * (H / 7.5 * 0.5 + 0.5);
    h += L; k++;
}
int pr = addprim(0, "polyline", pts);
setprimattrib(0, "radius", pr, r0);
removepoint(0, @ptnum);'''

BRANCHES = '''// each branch rises from its node at about 50 degrees, then droops under the weight of its leaves
vector side = v@side; float len = f@blen; vector p = @P; int pts[] = {};
int nseg = 4;
for (int i = 0; i <= nseg; i++) {
    float s = float(i) / nseg;
    vector q = p + (side * 0.72 + set(0, 0.70, 0)) * len * s + set(0, -1, 0) * len * 0.55 * s * s + side * len * 0.15 * s * s;
    int pt = addpoint(0, q);
    setpointattrib(0, "pscale", pt, f@pscale * (1 - 0.6 * s));
    setpointattrib(0, "height", pt, f@height); setpointattrib(0, "path", pt, f@height * 0.75 + len * s * 2.2);
    setpointattrib(0, "culm", pt, i@culm); setpointattrib(0, "order", pt, 0.0);
    append(pts, pt);
    // leaf sprays: along the outer two thirds, to both sides and at the tip
    if (i >= 1) {
        int n = 2;
        for (int k = 0; k < n; k++) {
            if (rand(set(@ptnum, i, k)) > ch("keep")) continue;
            float sg = k == 0 ? 1.0 : -1.0;
            vector fwd = normalize((side * 0.72 + set(0, 0.70 - 1.1 * s, 0)));
            vector lat = normalize(cross(fwd, {0, 1, 0}));
            vector axis = normalize(fwd * 0.6 + lat * sg * lerp(0.3, 0.9, rand(set(@ptnum, i, k + 3))) + set(0, -lerp(0.2, 0.75, rand(set(@ptnum, i, k + 5))), 0));
            vector nrm = normalize(set(0, 1, 0) + set(rand(set(@ptnum, i, k + 7)) - 0.5, 0, rand(set(@ptnum, i, k + 9)) - 0.5) * 1.2);
            nrm = normalize(nrm - axis * dot(nrm, axis));
            int sp = addpoint(0, q);
            setpointgroup(0, "spray", sp, 1);
            setpointattrib(0, "axis", sp, axis); setpointattrib(0, "N", sp, nrm);
            float sz = lerp(ch("size_min"), ch("size_max"), rand(set(@ptnum, i, k + 11)));
            setpointattrib(0, "size", sp, sz);
            setpointattrib(0, "variant", sp, int(rand(set(@ptnum, i, k + 13)) * 4));
            float tnt = rand(set(@ptnum, i, k + 15));
            setpointattrib(0, "tint", sp, tnt);
            setpointattrib(0, "height", sp, q.y); setpointattrib(0, "path", sp, f@height * 0.75 + len * s * 2.2);
        }
    }
}
int pr = addprim(0, "polyline", pts);
setprimattrib(0, "radius", pr, f@pscale);
removepoint(0, @ptnum);'''


def build():
    geo = container('bamboo', (0.3, 0.55, 0.2))
    node = maker(geo)
    terrain = node('file', 'terrain_layers', file=hip_rel('terrain.bgeo.sc'))
    plans = []; off = 0
    for i, g in enumerate(L.BAMBOO):
        rect = node('grid', 'grove_%d_area' % i, sizex=g['xmax'] - g['xmin'], sizey=g['zmax'] - g['zmin'],
                    tx=(g['xmax'] + g['xmin']) / 2, tz=(g['zmax'] + g['zmin']) / 2, rows=2, cols=2)
        sc = node('scatter::2.0', 'grove_%d_culms' % i, rect, npts=g['n'], seed=g['seed'], relaxpoints=1, relaxiterations=8)
        plans.append(wrangle(node, 'grove_%d_plan' % i, [sc, terrain], CULM_PLAN, seed=g['seed'], height_min=5.2, height_max=8.6, id_offset=off))
        off += g['n']
    plan = node('merge', 'all_culms', plans)
    culms = wrangle(node, 'draw_culms', plan, CULMS, first_branch=0.42)
    culm_curves = node('blast', 'culm_curves', culms, group='branch', grouptype=3)
    arc = wrangle(node, 'culm_arc', culm_curves, 'f@arc_v = point(0, "height", @ptnum);', cls='vertex')
    culm_tubes = node('sweep::2.0', 'culm_tubes', arc, surfaceshape=1, radius=1.0, cols=6, surfacetype=4, computeuvs=1, normalizeu=1, lengthweighteduvs=0)
    branch_pts = node('blast', 'branch_starts', culms, group='branch', grouptype=3, negate=1)
    branch_only = node('add', 'branch_points', branch_pts, keep=1)
    branches = wrangle(node, 'draw_branches', branch_only, BRANCHES, keep=0.8, size_min=0.26, size_max=0.36)
    branch_curves = node('blast', 'branch_curves', branches, group='spray', grouptype=3)
    arc2 = wrangle(node, 'branch_arc', branch_curves, 'f@arc_v = 0;', cls='vertex')
    branch_tubes = node('sweep::2.0', 'branch_tubes', arc2, surfaceshape=1, radius=1.0, cols=3, surfacetype=4, computeuvs=1, normalizeu=1, lengthweighteduvs=0)
    wood = node('merge', 'bamboo_wood', [culm_tubes, branch_tubes])
    uvs = wrangle(node, 'culm_uv', wood, '''// u wraps once around the culm; v in metres up it (the tile is 0.2 m)
v@uv = set(v@uv.x, f@arc_v / 0.2, 0);''', cls='vertex')
    nrm = node('normal', 'wood_normals', uvs, type=0, cuspangle=80)
    vtx = wrangle(node, 'wood_vertex_points', nrm, 'i@vtxpt = @ptnum;', cls='vertex')
    out_wood = node('null', 'OUT_wood', vtx)
    sprays = node('blast', 'sprays_only', branches, group='spray', grouptype=3, negate=1)
    out_leaves = node('null', 'OUT_sprays', sprays)

    finish(geo, out_wood, [(culms, (0.8, 0.35, 0.2)), (branches, (0.8, 0.35, 0.2)), (out_wood, (0.3, 0.55, 0.2)), (out_leaves, (0.3, 0.6, 0.2))],
           'Bamboo groves.\nscatter culm feet -> draw each culm node by node (rings) -> two branches per node -> leaf sprays.\n'
           'Built by pipeline/houdini/garden_bamboo.py')

    g_w = cook(out_wood, 'bamboo wood'); g_l = cook(out_leaves, 'bamboo sprays')
    # ring flag travels as a point attribute; tree_arrays reads pscale/path/height/order
    wood_a = tree_arrays(g_w)
    cards = dict(P=P(g_l), axis=pattr(g_l, 'axis', 3), N=pattr(g_l, 'N', 3), size=pattr(g_l, 'size'), variant=pattr(g_l, 'variant', dtype=np.int32),
                 path=pattr(g_l, 'path'), tint=pattr(g_l, 'tint'), height=pattr(g_l, 'height'))
    y0 = float(P(g_w)[:, 1].min())
    cards['height'] = cards['height'] - y0
    cards['depth'] = np.full(len(cards['P']), 0.25, np.float32)
    up = np.tile(np.array([[0, 1, 0]], np.float32), (len(cards['P']), 1)); cards['hull'] = (up + cards['N']) / np.linalg.norm(up + cards['N'], axis=1, keepdims=True)
    base = np.array([0, y0, 0], dtype=np.float32)
    np.savez(cache_path('bamboo.npz'), base=base, height=np.float32(8.6), **{'wood_' + k: v for k, v in wood_a.items()}, **{'card_' + k: v for k, v in cards.items()})
    wind = np.stack([wood_a['path'], wood_a['height'], wood_a['order']], 1).astype(np.float32)      # third value: 1 on the node rings
    b1 = write_pack('bamboo_wood', dict(P=wood_a['P'].astype(np.float32), N=n8(wood_a['N']), uv=wood_a['uv'].astype(np.float32), wind=wind,
                                        idx=wood_a['idx'].astype(np.uint32).ravel()), dict(kind='wood', tree='bamboo'))
    misc = np.stack([cards['size'], cards['variant'].astype(np.float32), cards['path'], cards['height'], cards['depth'], cards['tint']], 1).astype(np.float32)
    b2 = write_pack('bamboo_sprays', dict(P=cards['P'].astype(np.float32), axis=n8(cards['axis']), N=n8(cards['N']), hull=n8(cards['hull']), misc=misc),
                    dict(kind='sprays', tree='bamboo', base=[0, y0, 0], height=8.6))
    log('   bamboo: wood %d verts %d tris; %d leaf sprays; packs %.1f + %.1f MB' % (len(wood_a['P']), len(wood_a['idx']), len(cards['P']), b1 / 1e6, b2 / 1e6))
