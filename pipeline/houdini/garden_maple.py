# Japanese garden — the two Japanese maples (Acer palmatum).
# A short leaning trunk, then space colonisation into flat, layered tiers of foliage; leaf sprays in opposite pairs
# along the thin twigs, held nearly level the way a maple holds them. The canopy is also turned into a signed
# distance volume so every spray knows how deep inside the crown it sits and which way "out" is (soft shading later).
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
from garden_trees import grow_skeleton, bark_tubes, tree_arrays, catmull, drawn_graph
import garden_layout as L

LEAVES = '''// leaf sprays: opposite pairs along the thin twigs, nearly level, drooping a little toward the tip
if (f@pscale > ch("twig_radius")) return;
if (rand(set(@ptnum, ch("seed"), 1.0)) > ch("keep")) return;
int mc = i@mainc, par = i@parent;
vector pm = point(0, "P", max(mc, 0)), pq = point(0, "P", max(par, 0)), p0 = point(0, "P", 0);
vector t = mc >= 0 ? pm - @P : @P - pq;
t = normalize(t);
vector up = {0, 1, 0};
vector side = normalize(cross(t, up));
int n = chi("sprays");
for (int k = 0; k < n; k++) {
    float r1 = rand(set(@ptnum, k, 3.0)), r2 = rand(set(@ptnum, k, 7.0)), r3 = rand(set(@ptnum, k, 11.0)), r4 = rand(set(@ptnum, k, 17.0));
    float sgn = (k % 2) ? 1.0 : -1.0;
    float a = radians(lerp(25.0, 75.0, r1));
    vector axis = normalize(t * cos(a) + side * sgn * sin(a));
    axis.y = axis.y * 0.45 - lerp(0.05, 0.35, r2);                      // level, then weighed down
    if (r4 < ch("wild")) axis = normalize(axis + set(rand(@ptnum + k) - 0.5, rand(@ptnum + k + 5) - 0.2, rand(@ptnum + k + 9) - 0.5) * 1.6);
    axis = normalize(axis);
    vector nrm = normalize(up + set(r2 - 0.5, 0, r3 - 0.5) * ch("tilt"));
    nrm = normalize(nrm - axis * dot(nrm, axis));
    int pt = addpoint(0, @P + axis * 0.01);
    setpointgroup(0, "spray", pt, 1);
    setpointattrib(0, "axis", pt, axis); setpointattrib(0, "N", pt, nrm);
    setpointattrib(0, "size", pt, lerp(ch("size_min"), ch("size_max"), r3 * r3));
    setpointattrib(0, "variant", pt, int(rand(set(@ptnum, k, 23.0)) * chi("variants")));
    setpointattrib(0, "path", pt, f@path); setpointattrib(0, "tint", pt, r4);
    setpointattrib(0, "height", pt, @P.y - p0.y);
}'''

CANOPY = '''// how deep inside the crown, and which way is out (from the canopy's signed distance volume)
vector c = @P + v@axis * f@size * 0.5;
f@depth = -volumesample(1, 0, c);
vector g = volumegradient(1, 0, c);
v@hull = length(g) > 1e-5 ? normalize(g) : {0, 1, 0};'''


def tiers(spec, h):
    """Crown tiers for one maple: (along lean, across, height fraction, radius along, radius across, thickness)."""
    lx, lz = spec['lean']; n = math.hypot(lx, lz); lx, lz = lx / n, lz / n
    sx, sz = -lz, lx
    T = spec.get('tiers') or [(0.9, 0.0, 0.42, 1.7, 1.5, 0.34), (2.3, 0.2, 0.52, 1.5, 1.25, 0.30), (0.5, 1.45, 0.60, 1.5, 1.35, 0.34),
         (0.6, -1.35, 0.66, 1.4, 1.3, 0.34), (1.4, 0.0, 0.76, 1.8, 1.6, 0.40), (0.3, 0.1, 0.90, 1.45, 1.35, 0.42),
         (-0.9, -0.2, 0.68, 1.1, 1.0, 0.30)]        # order: 0, 1 the long reaching limb; 2 left; 3 right; 4, 5 the leader; 6 behind
    k = h / 4.4
    return [(spec['x'] + (a * lx + b * sx) * k, f * h, spec['z'] + (a * lz + b * sz) * k, ra * k, th * k * 1.0, rb * k, math.degrees(math.atan2(-lz, lx)))
            for a, b, f, ra, rb, th in T]


def build_one(name, spec, colour, n_attr, n_sprays, ground, kind='maple', leaves=None, grow=None, species='Acer palmatum'):
    geo = container(name, colour)
    node = maker(geo)
    h = spec['height']; y0 = ground(spec['x'], spec['z']) - 0.04
    lx, lz = spec['lean']; n = math.hypot(lx, lz); lx, lz = lx / n, lz / n
    sx, sz = -lz, lx

    # trunk: a short S-curve leaning the way the tree reaches, forking low into four sinuous scaffold limbs that carry the tiers
    k = h / 4.4; STEP = 0.06
    def at(a, b, c): return np.array([spec['x'] + (a * lx + c * sx) * k, y0 + b * k, spec['z'] + (a * lz + c * sz) * k])
    trunk_pts = catmull([at(0, 0, 0), at(0.04, 0.22, 0.03), at(0.13, 0.46, -0.05), at(0.26, 0.70, -0.03), at(0.36, 0.92, 0.04)], STEP)
    pts = [tuple(q) for q in trunk_pts]; parents = [i - 1 for i in range(len(pts))]
    T = tiers(spec, h); rng = np.random.default_rng(spec['seed'])
    def under(i): x, y, z, ra, th, rb, yaw = T[i]; return np.array([x, y0 + y - th * 0.45, z])
    def limb(start_index, targets):
        """A limb from an existing node through the undersides of its tiers, with a wandering line."""
        par = start_index; prev = np.array(pts[par])
        for tgt in targets:
            d = tgt - prev; L = np.linalg.norm(d); side = np.cross(d / L, [0, 1, 0])
            m1 = prev + d * 0.33 + side * rng.uniform(-0.16, 0.16) * L + np.array([0, rng.uniform(0.05, 0.16) * L, 0])
            m2 = prev + d * 0.68 + side * rng.uniform(-0.14, 0.14) * L + np.array([0, rng.uniform(-0.02, 0.10) * L, 0])
            for q in catmull([prev, m1, m2, tgt], STEP)[1:]:
                pts.append(tuple(q)); parents.append(par); par = len(pts) - 1
            prev = tgt
        return par
    n_t = len(trunk_pts)
    limb(n_t - 1, [under(4), under(5)])                      # the leader: up through the big middle tier to the top
    limb(int(n_t * 0.72), [under(0), under(1)])              # the long limb that reaches out over the water
    limb(int(n_t * 0.86), [under(2)])                        # left
    limb(int(n_t * 0.80), [under(3)])                        # right
    limb(int(n_t * 0.62), [under(6)])                        # the short counterweight behind

    # crown: flattened tiers, filled with attraction points
    tier_pts = points_node(node, 'tier_centres', [(x, y0 + y, z, ra, th, rb, yaw) for x, y, z, ra, th, rb, yaw in tiers(spec, h)], ['ra', 'th', 'rb', 'yaw'])
    tier_xf = wrangle(node, 'tier_shapes', tier_pts, 'v@scale = set(f@ra, f@th, f@rb); p@orient = quaternion(radians(f@yaw), {0, 1, 0});')
    ball = node('sphere', 'unit_ball', type=1, freq=6)
    tier_geo = node('copytopoints::2.0', 'crown_tiers', [ball, tier_xf])
    fog = node('vdbfrompolygons', 'crown_fog', tier_geo, builddistance=0, buildfog=1, voxelsize=0.06)
    attr = node('scatter::2.0', 'attraction_points', fog, npts=n_attr, seed=spec['seed'], relaxpoints=1, relaxiterations=4)

    params = dict(step=STEP, influence=1.15, reach=0.11, iterations=110, wander=0.42, wander_freq=0.9, inertia=0.75, tropism=0.06,
                  seed=spec['seed'], trunk_nodes=0, base_radius=0.115 * h / 4.4, tip_radius=0.0016,
                  segment_gain=0.035, root_flare=0.75, flare_height=0.22, smooth_iterations=5, sag=0.10, sag_radius=0.012,
                  min_branch_radius=0.0012, segment_per_radius=5.0, min_segment=0.055, max_segment=0.2, twig_smooth=0.38,
                  fork_gap=3, fork_angle=38.0, bud_chance=0.6)
    params.update(grow or {})
    drawn = drawn_graph(node, 'maple', pts, parents)
    params['trunk_nodes'] = len(pts)
    skel, loop_end = grow_skeleton(node, 'maple', drawn, attr, params, drawn=True)
    wood, curves = bark_tubes(node, 'maple', skel, [(0.006, 3), (0.014, 5), (0.04, 7), (1.0, 12)], tile=0.3)
    vtx = wrangle(node, 'wood_vertex_points', wood, 'i@vtxpt = @ptnum;', cls='vertex')
    out_wood = node('null', 'OUT_wood', vtx)

    # leaves
    graph = node('blast', 'graph_nodes', skel, group='graph', grouptype=3, negate=1)
    graph_pts = node('add', 'graph_points', graph, keep=1)
    lv = dict(twig_radius=0.0058, keep=1.0, seed=spec['seed'], sprays=2, tilt=1.1, wild=0.3, size_min=0.20, size_max=0.34, variants=4)
    lv.update(leaves or {})
    sprays_all = wrangle(node, 'leaf_sprays', graph_pts, LEAVES, **lv)
    sprays = node('blast', 'sprays_only', sprays_all, group='spray', grouptype=3, negate=1)
    canopy_pts = wrangle(node, 'spray_centres', sprays, '@P += v@axis * f@size * 0.5; f@pscale = 0.30;')
    canopy = node('vdbfromparticles', 'canopy_sdf', canopy_pts, voxelsize=0.09, builddistance=1, buildfog=0, bandwidthvoxels=14)
    canopy_s = node('vdbsmoothsdf', 'canopy_smooth', canopy, iterations=3)
    shaded = wrangle(node, 'canopy_depth', [sprays, canopy_s], CANOPY)
    out_leaves = node('null', 'OUT_sprays', shaded)

    finish(geo, out_wood, [(attr, (0.9, 0.6, 0.2)), (loop_end, (0.8, 0.35, 0.2)), (skel, (0.5, 0.35, 0.2)), (out_wood, (0.5, 0.35, 0.2)),
                           (out_leaves, (0.8, 0.2, 0.15))],
           '%s (%s)\ncrown tiers -> attraction points -> space colonisation loop -> pipe-model radii\n'
           '-> bark tubes; leaf sprays in opposite pairs along the twigs; canopy SDF for soft shading.\n'
           'Built by pipeline/houdini/garden_maple.py' % (name, species))

    # ---------------------------------------------------------------- cook
    g_end = cook(loop_end, name + ' growth')
    log('   nodes %d, attraction points left %d of %d' % (len(g_end.findPointGroup('node').points()), len(g_end.findPointGroup('attr').points()), n_attr))
    g_s = cook(skel, name + ' skeleton'); log('   pipe exponent %.2f, twig tips %.0f' % (g_s.attribValue('pipe_exponent'), g_s.attribValue('tips')))
    g_w = cook(out_wood, name + ' wood')
    g_c = curves.geometry(); rc = np.array(g_c.primFloatAttribValues('radius')); npts = np.array([len(pr.vertices()) for pr in g_c.prims()])
    log('   branch curves %d with %d points; by start radius: under 6 mm %d curves / %d points, 6-14 mm %d / %d, 14-40 mm %d / %d, thicker %d / %d'
        % (len(rc), npts.sum(), *sum(([int(m.sum()), int(npts[m].sum())] for m in (rc < 0.006, (rc >= 0.006) & (rc < 0.014), (rc >= 0.014) & (rc < 0.04), rc >= 0.04)), [])))
    g_l = cook(out_leaves, name + ' sprays')
    n_all = len(g_l.points())
    if n_sprays and n_all > n_sprays:                      # thin to the budget and cook again
        sprays_all.parm('keep').set(n_sprays / n_all); g_l = cook(out_leaves, name + ' sprays (thinned)')
    wood_a = tree_arrays(g_w)
    cards = dict(P=P(g_l), axis=pattr(g_l, 'axis', 3), N=pattr(g_l, 'N', 3), size=pattr(g_l, 'size'), variant=pattr(g_l, 'variant', dtype=np.int32),
                 path=pattr(g_l, 'path'), tint=pattr(g_l, 'tint'), height=pattr(g_l, 'height'), depth=pattr(g_l, 'depth'), hull=pattr(g_l, 'hull', 3))
    base = np.array([spec['x'], y0, spec['z']], dtype=np.float32)
    np.savez(cache_path(name + '.npz'), base=base, height=np.float32(h), **{'wood_' + k: v for k, v in wood_a.items()}, **{'card_' + k: v for k, v in cards.items()})
    log('   %s: wood %d verts %d tris; %d leaf sprays; canopy depth %.2f..%.2f; max path %.1f m'
        % (name, len(wood_a['P']), len(wood_a['idx']), len(cards['P']), cards['depth'].min(), cards['depth'].max(), cards['path'].max()))
    export_tree(name, wood_a, cards, base, h, kind=kind)
    preview_tree(name, g_w, cards, base)
    return geo


def export_tree(name, wood, cards, base, h, kind):
    """Web data: the bark mesh and one record per leaf spray."""
    # per vertex: metres of wood to the root, height above the base, branch order (0 = trunk), radius of the wood there
    wind = np.stack([wood['path'], wood['height'], wood['order'], wood.get('rad', np.full(len(wood['path']), 0.02, np.float32))], 1).astype(np.float32)
    b1 = write_pack(name + '_wood', dict(P=wood['P'].astype(np.float32), N=n8(wood['N']), uv=wood['uv'].astype(np.float32), wind=wind,
                                         idx=wood['idx'].astype(np.uint32).ravel()), dict(kind='wood', tree=kind))
    misc = np.stack([cards['size'], cards['variant'].astype(np.float32), cards['path'], cards['height'], cards['depth'], cards['tint']], 1).astype(np.float32)
    b2 = write_pack(name + '_sprays', dict(P=cards['P'].astype(np.float32), axis=n8(cards['axis']), N=n8(cards['N']), hull=n8(cards['hull']), misc=misc),
                    dict(kind='sprays', tree=kind, base=[float(v) for v in base], height=float(h),
                         misc='size, variant, path (m of wood to the root), height above the base, depth inside the canopy, tint'))
    log('   wrote %s packs: wood %.1f MB, sprays %.1f MB' % (name, b1 / 1e6, b2 / 1e6))


def preview_tree(name, g_w, cards, base):
    """Side and top views of the wood (as its curves' points) and the sprays, to judge the shape without a renderer."""
    from PIL import Image, ImageDraw
    S = 900; pw = P(g_w)
    img = Image.new('RGB', (S * 2, S), (238, 236, 230)); d = ImageDraw.Draw(img)
    sc = S / 8.0
    def side(p): return (S / 2 + (p[0] - base[0]) * sc, S - 40 - (p[1] - base[1]) * sc)
    def top(p): return (S + S / 2 + (p[0] - base[0]) * sc, S / 2 + (p[2] - base[2]) * sc)
    cp, ca, cs = cards['P'], cards['axis'], cards['size']
    dep = np.clip(cards['depth'] / 0.5, 0, 1)
    for f in (side, top):
        for i in range(0, len(cp), 1):
            a = f(cp[i]); b = f(cp[i] + ca[i] * cs[i])
            v = int(90 + 120 * (1 - dep[i]))
            d.line([a, b], fill=(v, int(v * 0.35), int(v * 0.2)), width=2)
        for i in range(0, len(pw), 3):
            x, y = f(pw[i]); d.point((x, y), fill=(40, 28, 20))
    img.save(cache_path('preview_%s.png' % name))


def build():
    T = np.load(cache_path('terrain.npz'))['height']; N = T.shape[0]
    def ground(x, z):
        fx = (x / L.SIZE + 0.5) * N - 0.5; fz = (z / L.SIZE + 0.5) * N - 0.5
        return float(T[int(round(fz)), int(round(fx))])
    build_one('maple_a', L.MAPLE_A, (0.75, 0.2, 0.12), 16000, 15000, ground)
    build_one('maple_b', L.MAPLE_B, (0.85, 0.6, 0.15), 10000, 9000, ground)


def build_cherry():
    """The Yoshino cherry uses the same growth as the maples: a broader, rounder crown, sprays set alternately and less level,
    twigs that hang a little at their tips. Its sprays use two atlas cells (the page shows blossom or leaf by season)."""
    T = np.load(cache_path('terrain.npz'))['height']; N = T.shape[0]
    def ground(x, z): return float(T[int(round((z / L.SIZE + 0.5) * N - 0.5)), int(round((x / L.SIZE + 0.5) * N - 0.5))])
    build_one('cherry', L.CHERRY, (0.95, 0.7, 0.78), 14000, 13000, ground, kind='cherry', species='Prunus x yedoensis',
              leaves=dict(variants=2, size_min=0.24, size_max=0.36, tilt=1.6, wild=0.5), grow=dict(sag=0.2, sag_radius=0.014, wander=0.5))
