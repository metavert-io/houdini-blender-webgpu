# Japanese garden — the cloud-pruned black pine (Pinus thunbergii, niwaki).
# A drawn, leaning S-curve trunk; flat "cloud" pads placed on the outside of its bends; branches found by space
# colonisation from the trunk into the pads; upright needle tufts on the thin shoots, mostly on top of each pad.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
from garden_trees import grow_skeleton, bark_tubes, tree_arrays, catmull, drawn_graph
from garden_maple import export_tree, preview_tree, CANOPY
import garden_layout as L

TUFTS = '''// needle tufts on the thin shoots: two crossed upright cards and one seen from above
if (f@pscale > ch("shoot_radius")) return;
if (rand(set(@ptnum, ch("seed"), 1.0)) > ch("keep")) return;
vector p0 = point(0, "P", 0);
// which way is out from the pad centre (nearest pad), so tufts lean outward at the rim
int pad = nearpoint(1, @P);
vector pc = point(1, "P", pad); float pr = point(1, "ra", pad);
vector out = @P - pc; out.y = 0;
float rim = clamp(length(out) / pr, 0, 1);
vector up = normalize(set(0, 1, 0) + normalize(out + {0.001, 0, 0}) * rim * rim * 0.9 + set(rand(@ptnum + 1.0) - 0.5, 0, rand(@ptnum + 2.0) - 0.5) * 0.5);
// shoots under the pad's mid-height are pruned clean (the underside shows bare wood)
if (@P.y < pc.y - 0.02 && rand(@ptnum + 3.0) > 0.12) return;
float size = lerp(ch("size_min"), ch("size_max"), rand(@ptnum + 4.0));
float yaw = rand(@ptnum + 5.0) * 3.14159;
vector h1 = normalize(cross(up, set(cos(yaw), 0, sin(yaw)))), h2 = normalize(cross(up, h1));
for (int k = 0; k < 3; k++) {
    int pt = addpoint(0, @P);
    setpointgroup(0, "spray", pt, 1);
    if (k < 2) {                                   // side views: the card stands on the shoot
        vector hn = k == 0 ? h1 : h2;
        setpointattrib(0, "axis", pt, up); setpointattrib(0, "N", pt, hn);
        setpointattrib(0, "variant", pt, int(rand(@ptnum + 6.0 + k) * 2));
        setpointattrib(0, "size", pt, size);
    } else {                                       // top view: a level card centred on the tuft, a little above the shoot
        setpointattrib(0, "P", pt, @P + up * size * 0.45 - h1 * size * 0.55);
        setpointattrib(0, "axis", pt, h1); setpointattrib(0, "N", pt, up);
        setpointattrib(0, "variant", pt, 2);
        setpointattrib(0, "size", pt, size * 1.1);
    }
    float tnt = rand(@ptnum + 9.0 + k);
    setpointattrib(0, "path", pt, f@path); setpointattrib(0, "tint", pt, tnt);
    setpointattrib(0, "height", pt, @P.y - p0.y);
}'''


def build():
    ground, shore = ground_sampler()
    spec = L.PINE; name = 'pine'
    geo = container(name, (0.15, 0.4, 0.25))
    node = maker(geo)
    h = spec['height']; y0 = float(ground(spec['x'], spec['z'])) - 0.05
    lx, lz = spec['lean']; n = math.hypot(lx, lz); lx, lz = lx / n, lz / n
    sx, sz = -lz, lx
    def at(a, b, c): return (spec['x'] + (a * lx + c * sx) * h, y0 + b * h, spec['z'] + (a * lz + c * sz) * h)

    # trunk: a strong S, the way a trained pine leans out over its hill
    ctrl = [(0, 0, 0), (0.05, 0.09, 0.02), (0.17, 0.20, 0.03), (0.27, 0.33, -0.03), (0.25, 0.47, -0.11), (0.16, 0.60, -0.10),
            (0.13, 0.72, -0.01), (0.20, 0.83, 0.07), (0.29, 0.93, 0.07), (0.33, 0.99, 0.04)]
    STEP = 0.07
    trunk_pts = catmull([at(*c) for c in ctrl], STEP)

    # pads: (height fraction, bearing from the lean direction in degrees, reach, radius, thickness)
    PADS = [(0.33, 15, 2.25, 0.95, 0.20), (0.31, -5, 1.15, 0.50, 0.15), (0.45, 205, 1.55, 0.80, 0.19), (0.55, 105, 1.45, 0.75, 0.18),
            (0.63, 300, 1.30, 0.70, 0.18), (0.73, 35, 1.25, 0.70, 0.18), (0.82, 185, 0.95, 0.60, 0.17), (0.90, 275, 0.75, 0.55, 0.16),
            (1.02, 60, 0.30, 0.70, 0.20)]
    # the trunk's own position at each height, so pads hang off the curve and not off a straight pole
    tp = trunk_pts
    def trunk_index(f): return int(np.argmin(np.abs(tp[:, 1] - (y0 + f * h))))
    rows = []; pts = [tuple(q) for q in tp]; parents = [i - 1 for i in range(len(tp))]
    rng = np.random.default_rng(spec['seed'])
    for f, bearing, reach, rad, th in PADS:
        a = math.radians(bearing)
        dx = lx * math.cos(a) - lz * math.sin(a); dz = lx * math.sin(a) + lz * math.cos(a)
        ti = trunk_index(min(f, 0.985) - 0.035 * (reach > 0.5)); c = tp[ti]
        droop = 0.10 * reach if f < 0.5 else 0.03 * reach             # the long low branches sag at the tip
        centre = np.array([c[0] + dx * reach, y0 + f * h - droop, c[2] + dz * reach])
        rows.append((centre[0], centre[1], centre[2], rad, th, rad * 0.9, math.degrees(math.atan2(-dz, dx))))
        if reach < 0.5: continue                                       # the crown pad sits on the trunk itself
        # the limb: leaves the trunk rising a little, runs out, and arrives under the middle of its pad
        end = centre - np.array([dx, 0, dz]) * rad * 0.35 - np.array([0, th * 0.6, 0])
        side = np.array([-dz, 0, dx]) * rng.uniform(-0.18, 0.18) * reach
        mid = c + (end - c) * 0.45 + np.array([0, 0.10 * reach if f >= 0.5 else -0.02 * reach, 0]) + side
        limb = catmull([c, c + (mid - c) * 0.5 + np.array([0, 0.05 * reach, 0]), mid, end], STEP)[1:]
        par = ti
        for q in limb:
            pts.append(tuple(q)); parents.append(par); par = len(pts) - 1
    pad_pts = points_node(node, 'pad_centres', rows, ['ra', 'th', 'rb', 'yaw'])
    pad_xf = wrangle(node, 'pad_shapes', pad_pts, 'v@scale = set(f@ra, f@th, f@rb); p@orient = quaternion(radians(f@yaw), {0, 1, 0});')
    ball = node('sphere', 'unit_ball', type=1, freq=6)
    pad_geo = node('copytopoints::2.0', 'cloud_pads', [ball, pad_xf])
    fog = node('vdbfrompolygons', 'pad_fog', pad_geo, builddistance=0, buildfog=1, voxelsize=0.04)
    attr = node('scatter::2.0', 'attraction_points', fog, npts=11500, seed=spec['seed'], relaxpoints=1, relaxiterations=4)

    params = dict(step=STEP, influence=0.75, reach=0.05, iterations=100, wander=0.30, wander_freq=1.1, inertia=0.6, tropism=0.02,
                  seed=spec['seed'], trunk_nodes=int(1.25 * h / STEP), base_radius=0.17, tip_radius=0.0038, segment_gain=0.05,
                  root_flare=0.9, flare_height=0.3, smooth_iterations=6, sag=0.0, min_branch_radius=0.0022, segment_per_radius=5.0,
                  min_segment=0.07, max_segment=0.22, max_exponent=2.6, twig_smooth=0.5, fork_gap=2, fork_angle=42.0, bud_chance=0.7)
    drawn = drawn_graph(node, 'pine', pts, parents)
    params['trunk_nodes'] = len(pts)
    skel, loop_end = grow_skeleton(node, 'pine', drawn, attr, params, drawn=True)
    wood, curves = bark_tubes(node, 'pine', skel, [(0.009, 4), (0.02, 6), (0.05, 8), (1.0, 14)], tile=0.45)
    vtx = wrangle(node, 'wood_vertex_points', wood, 'i@vtxpt = @ptnum;', cls='vertex')
    out_wood = node('null', 'OUT_wood', vtx)

    graph = node('blast', 'graph_nodes', skel, group='graph', grouptype=3, negate=1)
    graph_pts = node('add', 'graph_points', graph, keep=1)
    tufts_all = wrangle(node, 'needle_tufts', [graph_pts, pad_pts], TUFTS, shoot_radius=0.0085, keep=1.0, seed=spec['seed'], size_min=0.15, size_max=0.20)
    tufts = node('blast', 'tufts_only', tufts_all, group='spray', grouptype=3, negate=1)
    canopy_pts = wrangle(node, 'tuft_centres', tufts, '@P += v@axis * f@size * 0.5; f@pscale = 0.22;')
    canopy = node('vdbfromparticles', 'canopy_sdf', canopy_pts, voxelsize=0.07, builddistance=1, buildfog=0, bandwidthvoxels=12)
    canopy_s = node('vdbsmoothsdf', 'canopy_smooth', canopy, iterations=2)
    shaded = wrangle(node, 'canopy_depth', [tufts, canopy_s], CANOPY)
    out_leaves = node('null', 'OUT_tufts', shaded)

    finish(geo, out_wood, [(attr, (0.9, 0.6, 0.2)), (loop_end, (0.8, 0.35, 0.2)), (skel, (0.5, 0.35, 0.2)), (out_wood, (0.5, 0.35, 0.2)),
                           (out_leaves, (0.15, 0.5, 0.25))],
           'Cloud-pruned black pine (niwaki)\ndrawn S-curve trunk -> cloud pads on the outside of the bends -> space colonisation\n'
           'from the trunk into the pads -> pipe-model radii -> bark tubes; needle tufts on the shoots.\nBuilt by pipeline/houdini/garden_pine.py')

    g_end = cook(loop_end, 'pine growth')
    log('   nodes %d, attraction points left %d' % (len(g_end.findPointGroup('node').points()), len(g_end.findPointGroup('attr').points())))
    g_s = cook(skel, 'pine skeleton'); log('   pipe exponent %.2f, shoot tips %.0f' % (g_s.attribValue('pipe_exponent'), g_s.attribValue('tips')))
    g_w = cook(out_wood, 'pine wood'); g_l = cook(out_leaves, 'pine tufts')
    BUDGET = 21000
    if len(g_l.points()) > BUDGET:
        tufts_all.parm('keep').set(BUDGET / len(g_l.points())); g_l = cook(out_leaves, 'pine tufts (thinned)')
    wood_a = tree_arrays(g_w)
    cards = dict(P=P(g_l), axis=pattr(g_l, 'axis', 3), N=pattr(g_l, 'N', 3), size=pattr(g_l, 'size'), variant=pattr(g_l, 'variant', dtype=np.int32),
                 path=pattr(g_l, 'path'), tint=pattr(g_l, 'tint'), height=pattr(g_l, 'height'), depth=pattr(g_l, 'depth'), hull=pattr(g_l, 'hull', 3))
    base = np.array([spec['x'], y0, spec['z']], dtype=np.float32)
    np.savez(cache_path(name + '.npz'), base=base, height=np.float32(h), **{'wood_' + k: v for k, v in wood_a.items()}, **{'card_' + k: v for k, v in cards.items()})
    log('   pine: wood %d verts %d tris; %d tuft cards; canopy depth %.2f..%.2f' % (len(wood_a['P']), len(wood_a['idx']), len(cards['P']), cards['depth'].min(), cards['depth'].max()))
    export_tree(name, wood_a, cards, base, h, kind='pine')
    preview_tree(name, g_w, cards, base)
