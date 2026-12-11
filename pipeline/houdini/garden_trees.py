# Japanese garden — how a tree is grown.  Shared by the maple and pine stages.
#
# 1. Space colonisation (Runions et al. 2007): attraction points fill the crown; every step each one pulls on the
#    nearest twig tip, tips grow one step toward the average pull, and points that have been reached are removed.
#    It runs as a feedback loop of two wrangles so the growth can be read (and scrubbed) in the network.
# 2. The grown graph is smoothed and given radii by the pipe model (da Vinci's rule), then cut into branch curves.
# 3. Branch curves are swept into bark tubes; leaf sprays are placed along the thin twigs.
import hou
import numpy as np
from garden_lib import *   # noqa: F401,F403

ASSIGN = '''// every attraction point is reached once any wood comes close; until then it pulls on the nearest node that can still grow
if (nearpoint(0, "node", @P, ch("reach")) >= 0) { setpointgroup(0, "attr", @ptnum, 0); i@near = -1; return; }
i@near = nearpoint(0, "open", @P, ch("influence"));'''

GROW = '''// Each pulled node grows one step toward the average of its attraction points (plus a little wander and tropism).
// A branch divides the way wood does: a node carries its own continuation and at most one side shoot, side shoots keep
// their distance from each other along the branch, and a side shoot leaves at a real angle. (Without these rules one
// node in the middle of a cloud of points throws out a whole broom of straight sticks.)
int n = npoints(0);
vector sum[]; int cnt[]; resize(sum, n); resize(cnt, n);
int attr[] = expandpointgroup(0, "attr");
foreach (int a; attr) {
    int k = point(0, "near", a);
    if (k < 0) continue;
    vector pa = point(0, "P", a), pk = point(0, "P", k);
    sum[k] += normalize(pa - pk); cnt[k] += 1;
}
int kids[]; int ppt[]; int kpt[]; int ord[]; resize(kids, n); resize(ppt, n); resize(kpt, n); resize(ord, n);
int nodes[] = expandpointgroup(0, "node");
foreach (int k; nodes) { kids[k] = point(0, "kids", k); ppt[k] = point(0, "ppt", k); kpt[k] = point(0, "kpt", k); ord[k] = point(0, "ord", k); }
float D = ch("step"); int id = detail(0, "nodecount"); int grew = 0; int iter = detail(0, "iteration");
int maxkids = chi("max_kids"), gap0 = chi("fork_gap");
// may node k put out a side shoot? only if no other fork lies within `gap` nodes up or down the branch
function int spaced(int k; int kids[]; int ppt[]; int kpt[]; int gap; int n) {
    int a = ppt[k];
    for (int i = 0; i < gap && a >= 0 && a < n; i++) { if (kids[a] > 1) return 0; a = ppt[a]; }
    a = kpt[k];
    for (int i = 0; i < gap && a >= 0 && a < n; i++) { if (kids[a] > 1) return 0; a = kpt[a]; }
    return 1;
}
int open[] = expandpointgroup(0, "open");
foreach (int k; open) {
    if (cnt[k] == 0) continue;
    int nk = kids[k];
    if (nk >= maxkids) continue;
    int gap = max(1, gap0 - ord[k]);
    if (nk >= 1 && !spaced(k, kids, ppt, kpt, gap, n)) continue;
    vector p = point(0, "P", k), dir = normalize(sum[k]);
    vector old = point(0, "dir", k);
    // wander: a slow curl through space bends the limbs; tropism lifts or weighs them down; inertia keeps them from kinking
    vector w = curlnoise(p * ch("wander_freq") + chv("seed_offset"));
    if (nk == 0) dir = normalize(dir + w * ch("wander") + old * ch("inertia") + set(0, ch("tropism"), 0));
    else {
        vector cd = point(0, "kiddir", k);
        dir = normalize(dir + w * ch("wander") * 0.5 + set(0, ch("tropism"), 0));
        float al = dot(dir, cd), amin = radians(ch("fork_angle"));
        if (al > cos(amin)) {                                       // too close to the shoot already there: swing it out to the fork angle
            vector perp = dir - cd * al;
            if (length(perp) < 0.05) perp = cross(cd, set(0, 1, 0)) * (rand(k + 0.5) < 0.5 ? 1.0 : -1.0);
            perp = normalize(perp); dir = normalize(cd * cos(amin) + perp * sin(amin));
        }
    }
    vector q = p + dir * D;
    if (nearpoint(0, "node", q, D * 0.55) >= 0) continue;          // something already grew there
    int pt = addpoint(0, q);
    setpointgroup(0, "node", pt, 1); setpointgroup(0, "open", pt, 1);
    int pid = point(0, "id", k);
    setpointattrib(0, "id", pt, id); setpointattrib(0, "parent", pt, pid);
    setpointattrib(0, "dir", pt, dir); setpointattrib(0, "age", pt, iter + 1);
    setpointattrib(0, "ppt", pt, k); setpointattrib(0, "kpt", pt, -1); setpointattrib(0, "kids", pt, 0);
    setpointattrib(0, "ord", pt, ord[k] + (nk > 0 ? 1 : 0));
    setpointattrib(0, "bud", pt, rand(id * 7.31 + ch("bud_seed")) < ch("bud_chance") ? 1 : 0);
    setpointattrib(0, "kids", k, nk + 1); kids[k] = nk + 1;
    if (nk == 0) { setpointattrib(0, "kiddir", k, dir); setpointattrib(0, "kpt", k, pt); }
    id++; grew++;
}
// who may grow next time: twig tips, and nodes with a live bud that are far enough from the other forks
foreach (int k; nodes) {
    int nk = kids[k]; int ok = nk == 0;
    if (nk >= 1 && nk < maxkids && point(0, "bud", k) == 1) ok = spaced(k, kids, ppt, kpt, max(1, gap0 - ord[k]), n);
    setpointgroup(0, "open", k, ok);
}
setdetailattrib(0, "nodecount", id);
setdetailattrib(0, "iteration", iter + 1);
setdetailattrib(0, "grew", grew);'''

SKELETON = '''// Smooth the graph, size it with the pipe model and cut it into branch curves (one polyline from each fork to its tip).
int n = npoints(0);
int parent[]; vector P[]; resize(parent, n); resize(P, n);
for (int i = 0; i < n; i++) { parent[i] = point(0, "parent", i); P[i] = point(0, "P", i); }
int trunk_n = chi("trunk_nodes");

// children, and the pipe model from the tips down: r_parent^e = sum r_child^e (plus a little per segment so long
// limbs taper). "area" counts twig tips; the exponent e is then solved so the trunk comes out at its drawn girth.
float tip = ch("tip_radius"), gain = ch("segment_gain");
float area[]; resize(area, n); int nchild[]; resize(nchild, n);
for (int i = n - 1; i >= 0; i--) {
    if (nchild[i] == 0) area[i] = 1;
    area[i] += gain;
    if (parent[i] >= 0) { area[parent[i]] += area[i]; nchild[parent[i]] += 1; }
}
float e = clamp(log(area[0]) / log(ch("base_radius") / tip), ch("min_exponent"), ch("max_exponent"));
setdetailattrib(0, "pipe_exponent", e); setdetailattrib(0, "tips", area[0]);
float rad[]; resize(rad, n);
float r0 = tip * pow(area[0], 1.0 / e), fix = ch("base_radius") / r0;
for (int i = 0; i < n; i++) {
    float r = tip * pow(area[i], 1.0 / e);
    rad[i] = r * (1 + (fix - 1) * (r - tip) / (r0 - tip));
}
// the trunk flares where it meets the ground
for (int i = 0; i < n; i++) { float h = P[i].y - P[0].y; rad[i] *= 1 + ch("root_flare") * exp(-h / ch("flare_height")) * (rad[i] / rad[0]); }

// main child = the thickest one; the branch curve continues through it
int mainc[]; resize(mainc, n); for (int i = 0; i < n; i++) mainc[i] = -1;
for (int i = 1; i < n; i++) { int p = parent[i]; if (mainc[p] < 0 || area[i] > area[mainc[p]]) mainc[p] = i; }

// smooth: each node relaxes toward the midpoint of its parent and main child (the trunk less so, to keep its drawn shape)
for (int it = 0; it < chi("smooth_iterations"); it++) {
    vector Q[] = P;
    for (int i = 1; i < n; i++) {
        if (mainc[i] < 0) continue;
        float k = i < trunk_n ? 0.15 : lerp(ch("twig_smooth"), 0.5, smooth(2.0, 40.0, area[i]));      // twigs keep their small kinks
        Q[i] = lerp(P[i], (P[parent[i]] + P[mainc[i]]) * 0.5, k);
    }
    P = Q;
}
// tips sag under their own weight: the further along thin wood, the more
float sag = ch("sag");
float path[]; resize(path, n); int order[]; resize(order, n);
for (int i = 1; i < n; i++) {
    int p = parent[i];
    path[i] = path[p] + distance(P[i], P[p]);
    order[i] = order[p] + (mainc[p] == i ? 0 : 1);
}
if (sag > 0) for (int i = trunk_n; i < n; i++) { float t = clamp(1 - rad[i] / ch("sag_radius"), 0, 1); P[i].y -= sag * t * t; }

// branch curves
float D = ch("step");
for (int i = 0; i < n; i++) {
    if (i > 0 && mainc[parent[i]] == i) continue;            // not the start of a branch
    if (rad[i] < ch("min_branch_radius") && i > 0) continue;  // the finest twigs live in the leaf-spray pictures
    int chain[] = {};
    if (i > 0) append(chain, parent[i]);
    int k = i;
    while (k >= 0) { append(chain, k); k = mainc[k]; }
    if (len(chain) < 2) continue;
    int pts[] = {}; vector lastP = P[chain[0]]; float arc = 0; float keepd = 0;
    for (int j = 0; j < len(chain); j++) {
        int c = chain[j];
        float r = rad[c];
        if (i > 0 && rad[i] > ch("collar_min_radius")) {              // a collar: the limb leaves its parent swollen and narrows over two nodes
            if (j == 0) r = min(rad[chain[1]] * ch("collar"), rad[c] * 0.95);
            else if (j == 1) r = rad[c] * (1 + (ch("collar") - 1) * 0.45);
            else if (j == 2) r = rad[c] * (1 + (ch("collar") - 1) * 0.15);
        } else if (j == 0 && i > 0) r = min(rad[chain[1]] * 1.15, rad[c]);
        if (r < ch("min_branch_radius") && j > 1) break;
        if (mainc[c] < 0) r *= 0.45;                                  // a twig ends in a point, not a cut
        arc += distance(P[c], lastP); keepd += distance(P[c], lastP); lastP = P[c];
        int last = j == len(chain) - 1;
        if (j > 0 && !last && keepd < clamp(r * ch("segment_per_radius"), ch("min_segment"), ch("max_segment"))) continue;
        keepd = 0;
        vector q = P[c];
        if (j == 0 && i > 0) q = lerp(P[c], P[chain[1]], 0.0);
        int pt = addpoint(0, q);
        setpointattrib(0, "pscale", pt, r);
        setpointattrib(0, "arc", pt, arc);                        // metres along this branch
        setpointattrib(0, "path", pt, path[c]);                   // metres of wood back to the root
        setpointattrib(0, "order", pt, order[i] + (j == 0 && i > 0 ? 0 : 0));
        setpointattrib(0, "height", pt, P[c].y - P[0].y);
        append(pts, pt);
    }
    if (len(pts) < 2) { foreach (int p; pts) removepoint(0, p); continue; }
    int pr = addprim(0, "polyline", pts);
    setprimattrib(0, "order", pr, order[i]); setprimattrib(0, "radius", pr, rad[i]); setprimattrib(0, "branch", pr, i);
}
// keep the graph nodes too (for the leaves), in a group, with what was worked out
for (int i = 0; i < n; i++) {
    setpointattrib(0, "P", i, P[i]); setpointattrib(0, "pscale", i, rad[i]); setpointattrib(0, "path", i, path[i]);
    setpointattrib(0, "order", i, order[i]); setpointattrib(0, "nchild", i, nchild[i]); setpointattrib(0, "mainc", i, mainc[i]);
    setpointgroup(0, "graph", i, 1);
}'''

BARK_UV = '''// bark texture coordinates: u wraps a whole number of times around so the tile keeps its size on thick and thin wood
float r = prim(0, "radius", @primnum);
float wraps = max(1, rint(6.2832 * r / ch("tile")));
v@uv = set(v@uv.x * wraps, f@arc_v / ch("tile"), 0);'''


def catmull(ctrl, step):
    """Points every `step` metres along a Catmull-Rom curve through ctrl (list of xyz)."""
    c = np.asarray(ctrl, dtype=np.float64); c = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    dense = []
    for i in range(1, len(c) - 2):
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        p0, p1, p2, p3 = c[i - 1], c[i], c[i + 1], c[i + 2]
        dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    dense = np.vstack(dense + [c[-2][None]])
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, dense[:, k]) for k in range(3)], 1)


def drawn_graph(node, name, pts, parents, bud_chance=0.6):
    """A hand-drawn start for the tree (trunk and main limbs): points with the id of the point each grew from."""
    lines = ['// the drawn wood: trunk and main limbs, each point knows its parent', 'int pt;']
    for i, (q, par) in enumerate(zip(pts, parents)):
        lines.append('pt = addpoint(0, set(%r, %r, %r)); setpointattrib(0, "id", pt, %d); setpointattrib(0, "parent", pt, %d); setpointgroup(0, "node", pt, 1);'
                     % (float(q[0]), float(q[1]), float(q[2]), i, par))
    g = wrangle(node, name + '_drawn', None, '\n'.join(lines), cls='detail')
    return wrangle(node, name + '_drawn_directions', g, '''i@age = 0;
vector pp = point(0, "P", max(i@parent, 0));
v@dir = i@parent >= 0 ? normalize(@P - pp) : {0, 1, 0};
// for the growth rules: how many shoots each node already carries, and which way its first one goes
i@kids = findattribvalcount(0, "point", "parent", i@id);
i@ppt = i@parent; i@kpt = i@kids > 0 ? findattribval(0, "point", "parent", i@id, 0) : -1;
vector pk = point(0, "P", max(i@kpt, 0));
v@kiddir = i@kpt >= 0 ? normalize(pk - @P) : v@dir;
i@ord = 0; i@bud = rand(i@id * 7.31 + 3.0) < ch("bud_chance") ? 1 : 0;
setpointgroup(0, "open", @ptnum, i@kids <= 1);''', bud_chance=bud_chance)


def grow_skeleton(node, name, trunk, attractors, p, drawn=False):
    """Build the growth loop and the skeleton wrangle. trunk: polyline node (root first), or with drawn=True the
    output of drawn_graph(); attractors: points node. Returns (skeleton_node, loop_end)."""
    if drawn:
        seed_np = trunk
    else:
        seed = wrangle(node, name + '_seed', trunk, '''// the drawn trunk: the first nodes of the tree
i@id = @ptnum; i@parent = @ptnum - 1; i@age = 0;
vector pn = point(0, "P", min(@ptnum + 1, npoints(0) - 1)), pp = point(0, "P", max(@ptnum - 1, 0));
v@dir = normalize(pn - pp);
i@kids = @ptnum < npoints(0) - 1; i@ppt = @ptnum - 1; i@kpt = @ptnum < npoints(0) - 1 ? @ptnum + 1 : -1; v@kiddir = v@dir; i@ord = 0; i@bud = 1;
setpointgroup(0, "node", @ptnum, 1); setpointgroup(0, "open", @ptnum, 1);''')
        seed_np = node('add', name + '_seed_points', seed, keep=1)              # points only
    attr = wrangle(node, name + '_attraction', attractors, 'setpointgroup(0, "attr", @ptnum, 1); i@near = -1;')
    both = node('merge', name + '_seed_and_crown', [seed_np, attr])
    init = wrangle(node, name + '_count', both, 'i@nodecount = npointsgroup(0, "node"); i@iteration = 0; i@grew = 0;', cls='detail')
    begin = node('block_begin', name + '_grow_begin', init, method=0)
    assign = wrangle(node, name + '_reach', begin, ASSIGN, group='attr', influence=p['influence'], reach=p['reach'])
    grow = wrangle(node, name + '_grow', assign, GROW, cls='detail', step=p['step'], wander=p.get('wander', 0.3),
                   wander_freq=p.get('wander_freq', 0.8), inertia=p.get('inertia', 0.6), tropism=p.get('tropism', 0.05),
                   max_kids=p.get('max_kids', 2), fork_gap=p.get('fork_gap', 3), fork_angle=p.get('fork_angle', 38.0),
                   bud_chance=p.get('bud_chance', 0.6), bud_seed=p.get('seed', 0) * 1.3,
                   seed_offset=(p.get('seed', 0) * 3.1, p.get('seed', 0) * 1.7, p.get('seed', 0) * 5.3))
    end = node('block_end', name + '_grow_end', grow, itermethod=2, method=0, iterations=p['iterations'])
    end.parm('blockpath').set('../' + begin.name()); end.parm('templatepath').set('../' + begin.name())
    begin.parm('blockpath').set('../' + end.name())
    nodes_only = node('blast', name + '_nodes', end, group='node', grouptype=3, negate=1)
    skel = wrangle(node, name + '_skeleton', nodes_only, SKELETON, cls='detail',
                   trunk_nodes=p['trunk_nodes'], min_exponent=p.get('min_exponent', 1.7), max_exponent=p.get('max_exponent', 3.0),
                   tip_radius=p.get('tip_radius', 0.0016),
                   segment_gain=p.get('segment_gain', 0.02), base_radius=p['base_radius'], root_flare=p.get('root_flare', 0.5),
                   flare_height=p.get('flare_height', 0.25), smooth_iterations=p.get('smooth_iterations', 4), twig_smooth=p.get('twig_smooth', 0.22), sag=p.get('sag', 0.0),
                   sag_radius=p.get('sag_radius', 0.01), step=p['step'], min_branch_radius=p.get('min_branch_radius', 0.0025),
                   segment_per_radius=p.get('segment_per_radius', 5.0), min_segment=p.get('min_segment', 0.1), max_segment=p.get('max_segment', 0.22),
                   collar=p.get('collar', 1.75), collar_min_radius=p.get('collar_min_radius', 0.007))
    return skel, end


def bark_tubes(node, name, skel, classes, tile=0.35):
    """Sweep the branch curves into tubes; `classes` = [(max_radius, columns)], thick wood gets more sides."""
    curves = node('blast', name + '_branch_curves', skel, group='graph', grouptype=3)
    radc = wrangle(node, name + '_radius_for_gnarl', curves, 'f@rad = f@pscale;')            # pscale is consumed by the sweep; keep a copy
    arc = wrangle(node, name + '_arc_to_vertices', radc, 'f@arc_v = point(0, "arc", @ptnum);', cls='vertex')
    parts = []; lo = 0.0
    for i, (hi, cols) in enumerate(classes):
        sel = node('blast', '%s_radius_class_%d' % (name, i), arc, group='@radius>=%g ^@radius>=%g' % (lo, hi), grouptype=4, negate=1)      # (group syntax: A ^B is A without B; '&&' is not a group operator)
        sw = node('sweep::2.0', '%s_tubes_%d_sides' % (name, cols), sel, surfaceshape=1, radius=1.0, cols=cols, surfacetype=4,
                  computeuvs=1, normalizeu=1, lengthweighteduvs=0, endcaptype=0)
        parts.append(sw); lo = hi
    merged = node('merge', name + '_wood', parts)
    rough_n = node('normal', name + '_tube_normals', merged, type=1)
    gnarl = wrangle(node, name + '_gnarl', rough_n, '''// old wood is never a clean cylinder: slow swellings, a few burls, and ridged roots where the trunk meets the ground
float r = f@rad;
if (r < ch("min_radius")) return;
float w = smooth(ch("min_radius"), ch("min_radius") * 3, r);
vector q = @P * ch("freq") / max(r * 14, 0.4);
float swell = noise(q) - 0.5;
float burl = pow(max(noise(@P * ch("freq") * 2.7 + 31.0) - 0.62, 0) / 0.38, 1.5);
float foot = exp(-max(f@height, 0) / ch("foot_height")) * smooth(0.03, 0.06, r);
float ridges = noise(set(@P.x * 11, @P.y * 1.6, @P.z * 11)) - 0.35;                       // long in the grain: buttress ridges
@P += normalize(@N) * r * w * (swell * ch("swell") + burl * ch("burl") + foot * max(ridges, -0.1) * ch("buttress"));''',
                    min_radius=0.012, freq=6.0, swell=0.30, burl=0.5, buttress=0.9, foot_height=0.22)
    uvs = wrangle(node, name + '_bark_uv', gnarl, BARK_UV, cls='vertex', tile=tile)
    nrm = node('normal', name + '_wood_normals', uvs, type=0, cuspangle=80)
    return nrm, curves


def tree_arrays(wood_geo):
    """Triangles of the swept wood -> dict of numpy arrays (vertices split per corner so uv seams survive)."""
    g = wood_geo
    npt = len(g.points())
    Pp = P(g)
    # every prim is a triangle after the sweep (surfacetype tris) + divide
    vp = np.asarray(g.vertexIntAttribValues('vtxpt'), dtype=np.int64) if g.findVertexAttrib('vtxpt') else None
    if vp is None: raise RuntimeError('missing vtxpt (add a vertex wrangle i@vtxpt = @ptnum)')
    uv = np.asarray(g.vertexFloatAttribValues('uv'), dtype=np.float32).reshape(-1, 3)[:, :2]
    N = np.asarray(g.vertexFloatAttribValues('N'), dtype=np.float32).reshape(-1, 3) if g.findVertexAttrib('N') else pattr(g, 'N', 3)[vp]
    out = dict(P=Pp[vp], N=N, uv=uv)
    for nm in ('pscale', 'path', 'height', 'order', 'rad'):
        if g.findPointAttrib(nm): out[nm] = pattr(g, nm)[vp]
    # weld identical corners
    key = np.concatenate([out['P'], out['N'], out['uv']], 1).round(5)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    for k in list(out): out[k] = out[k][first]
    out['idx'] = inv.reshape(-1, 3)[:, ::-1].astype(np.uint32)      # Houdini winds polygons clockwise; three.js wants counter-clockwise
    return out
