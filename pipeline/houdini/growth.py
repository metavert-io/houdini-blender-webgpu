# growth — Houdini side.  Run: tools/hy pipeline/houdini/growth.py
#
# Reads the Blender-sculpted host (web/public/data/growth/host.glb), grows a merging vein tree over it with
# Find Shortest Path (many scattered tips -> a few roots, over a noise-weighted surface graph), derives
# flow / birth time / branch depth, scatters the bloom layers, computes the surface arrival field, bakes
# compact arrays for the page and saves hip/growth.hip.
import hou, os, json, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, 'web', 'public', 'data', 'growth')
HIP = os.path.join(ROOT, 'hip', 'growth.hip')
os.makedirs(DATA, exist_ok=True)
os.makedirs(os.path.dirname(HIP), exist_ok=True)

hou.hipFile.clear(suppress_save_prompt=True)
obj = hou.node('/obj')
geo = obj.createNode('geo', 'growth')
T0 = time.time()


def setp(node, **kw):
    for k, v in kw.items():
        p = node.parm(k)
        if p is None:
            pt = node.parmTuple(k)
            if pt is None:
                raise RuntimeError('%s (%s) has no parm %s' % (node.name(), node.type().name(), k))
            pt.set(v)
        else:
            p.set(v)
    return node


def mk(type_, name, inputs=(), **parms):
    n = geo.createNode(type_, name)
    for i, src in enumerate(inputs):
        if src is not None:
            n.setInput(i, src)
    return setp(n, **parms)


def wrangle(name, inputs, cls, code, **parms):
    n = mk('attribwrangle', name, inputs, snippet=code.strip() + '\n')
    n.parm('class').set(cls)
    return setp(n, **parms)


def spare(node, *templates):
    g = node.parmTemplateGroup()
    for t in templates:
        g.append(t)
    node.setParmTemplateGroup(g)


def check(node):
    node.cook(force=True)
    e, w = node.errors(), node.warnings()
    if e:
        raise RuntimeError('%s: %s' % (node.path(), e))
    if w:
        print('  warn', node.name(), w)
    g = node.geometry()
    print('  %-22s %7d pts %7d prims   %.1fs' % (node.name(), len(g.iterPoints()), len(g.iterPrims()), time.time() - T0))
    return g


F = hou.FloatParmTemplate
I = hou.IntParmTemplate

# ------------------------------------------------------------------------------------------ 1. host
host_in = mk('gltf', 'host_from_blender', gltffile=os.path.join(DATA, 'host.glb'))
host_in.parm('importnodegeometryas').set('flattenedgeometry')
host_in.parm('enablematerialimport').set(0)
host_weld = mk('fuse::2.0', 'weld_host', [host_in], tol3d=1e-5)
host_clean = mk('attribdelete', 'strip_gltf_attribs', [host_weld], ptdel='* ^P', vtxdel='*', primdel='*', dtldel='*')
host_remesh = mk('remesh::2.0', 'remesh_uniform', [host_clean], targetsize=0.0105, iterations=3, smoothing=0.2)
host_remesh.parm('sizing').set('uniform')
host_normal = mk('normal', 'host_normals', [host_remesh])
host_normal.parm('type').set('typepoint')

# cost + density fields that steer the growth
fields = wrangle('growth_fields', [host_normal], 'point', r'''
// cost: veins prefer low-cost "valleys" of a broad noise, with fine noise to make them wander
float broad = noise(@P * chf('broad_freq') + chv('offset'));
float fine  = noise(@P * chf('fine_freq') - chv('offset'));
float ridge = abs(noise(@P * chf('broad_freq') * 2.3 + 17.0) - 0.5) * 2.0;
f@cost = chf('edge') * (0.2 + chf('broad_amp') * pow(broad, 2.0) + chf('fine_amp') * fine + chf('ridge_amp') * ridge);
// tip density: quiet regions and busy regions
float d = noise(@P * chf('density_freq') + 41.3);
f@density = fit(smooth(0.32, 0.62, d), 0, 1, chf('density_min'), 1.0);
''')
spare(fields, F('edge', 'Edge Length', 1, (0.0105,)), F('broad_freq', 'Broad Freq', 1, (2.6,)), F('fine_freq', 'Fine Freq', 1, (38.0,)),
      F('broad_amp', 'Broad Amp', 1, (float(os.environ.get('G_BROAD', 14.0)),)), F('fine_amp', 'Fine Amp', 1, (float(os.environ.get('G_FINE', 6.0)),)), F('ridge_amp', 'Ridge Amp', 1, (float(os.environ.get('G_RIDGE', 10.0)),)),
      F('offset', 'Offset', 3, (3.1, 7.7, 1.9)), F('density_freq', 'Density Freq', 1, (1.7,)), F('density_min', 'Density Min', 1, (0.06,)))

# roots: a few points low on the form
roots = wrangle('pick_roots', [fields], 'detail', r'''
vector c = getbbox_center(0); vector mn = getbbox_min(0);
int n = chi('roots');
for (int i = 0; i < n; i++) {
    float a = radians(chf('angle') + 360.0 * i / n);
    vector target = set(c.x + cos(a) * 3.0, mn.y + chf('height') * (1 + 0.6 * (i % 2)), c.z + sin(a) * 3.0);
    setpointgroup(0, 'roots', nearpoint(0, target), 1);
}
''')
spare(roots, I('roots', 'Roots', 1, (3,)), F('angle', 'Angle', 1, (200.0,)), F('height', 'Height', 1, (0.07,)))

# tips: relaxed scatter by density, snapped onto graph points
tip_scatter = mk('scatter::2.0', 'scatter_tips', [roots], npts=int(os.environ.get('G_TIPS', 3200)), relaxiterations=12, usedensityattrib=1, seed=7)
tips = wrangle('snap_tips_to_graph', [roots, tip_scatter], 'detail', r'''
int n = npoints(1);
for (int i = 0; i < n; i++) {
    int pt = nearpoint(0, point(1, 'P', i));
    if (!inpointgroup(0, 'roots', pt)) setpointgroup(0, 'tips', pt, 1);
}
''')

# ------------------------------------------------------------------------------------------ 2. veins
# Pass 1 — arteries: a sparse subset of tips finds its way to the roots. The points they travel over become cheap,
# so in pass 2 every tip is drawn onto those highways and the network merges like a river system.
def shortest_paths(name, src, ends):
    n = mk('findshortestpath', name, [src], startpts='roots', endpts=ends, enablecost=1, cost='cost',
           enableoutputcost=1, outputcost='cost', enableoutputptnum=1, outputptnum='origpt')
    n.parm('multiplicity').set('anytoeach')
    return n


artery_tips = wrangle('choose_artery_tips', [tips], 'point', r"""
if (inpointgroup(0, 'tips', @ptnum) && rand(@ptnum + chi('seed')) < chf('fraction')) i@group_artery_tips = 1;
""")
spare(artery_tips, F('fraction', 'Fraction', 1, (float(os.environ.get('G_FRAC', 0.07)),)), I('seed', 'Seed', 1, (4,)))
artery_paths = shortest_paths('artery_paths', artery_tips, 'artery_tips')
arteries = wrangle('cheapen_arteries', [artery_tips, artery_paths], 'detail', r"""
int n = npoints(1);
for (int i = 0; i < n; i++) setpointattrib(0, 'artery', point(1, 'origpt', i), 1.0);
""")
artery_spread = mk('attribblur', 'spread_artery_influence', [arteries], attributes='artery', iterations=2, pinborder=0)
artery_cost = wrangle('artery_cost', [artery_spread], 'point', r"""
f@cost *= lerp(1.0, chf('discount'), smooth(0.0, 0.35, f@artery));
""")
spare(artery_cost, F('discount', 'Discount', 1, (float(os.environ.get('G_DISC', 0.3)),)))
paths = shortest_paths('find_shortest_paths', artery_cost, 'tips')
paths_tree = mk('fuse::2.0', 'fuse_paths_to_tree', [paths], tol3d=1e-6)
tree = wrangle('tree_parent_and_flow', [paths_tree], 'point', r'''
// every path runs root -> tip, so the neighbour with the lowest accumulated cost is the parent
int nb[] = neighbours(0, @ptnum);
i@parent = -1;
float best = f@cost;
foreach (int n; nb) { float c = point(0, 'cost', n); if (c < best) { best = c; i@parent = n; } }
// flow = number of tips fed through this point = number of paths that pass through it
f@flow = len(pointprims(0, @ptnum));
''')
relax = mk('attribblur', 'relax_veins', [tree], attributes='P', iterations=14, pinborder=0)
stick = mk('ray', 'stick_to_host', [relax, host_normal], getptattribs=1, ptattribnames='N', showguide=0)
stick.parm('method').set('minimum')
branches = wrangle('build_branches', [stick], 'detail', r'''
// Turn the bundle of overlapping root->tip paths into one polyline per branch.
// At every junction the child carrying the most flow continues the parent's curve; the others start new curves there.
int n = npoints(0);
float cost[]; resize(cost, n);
int parent[]; resize(parent, n);
float flow[]; resize(flow, n);
for (int i = 0; i < n; i++) { cost[i] = point(0, 'cost', i); parent[i] = point(0, 'parent', i); flow[i] = point(0, 'flow', i); }
int order[] = argsort(cost);
int heir[]; resize(heir, n); float heirflow[]; resize(heirflow, n);
for (int i = 0; i < n; i++) { heir[i] = -1; heirflow[i] = -1; }
foreach (int p; order) { int q = parent[p]; if (q >= 0 && flow[p] > heirflow[q]) { heirflow[q] = flow[p]; heir[q] = p; } }
float dist[]; resize(dist, n); int depth[]; resize(depth, n); int root[]; resize(root, n);
foreach (int p; order) {
    int q = parent[p];
    if (q < 0) { dist[p] = 0; depth[p] = 0; root[p] = p; continue; }
    dist[p] = dist[q] + distance(vector(point(0, 'P', p)), vector(point(0, 'P', q)));
    depth[p] = depth[q] + (heir[q] == p ? 0 : 1);
    root[p] = root[q];
}
for (int i = nprimitives(0) - 1; i >= 0; i--) removeprim(0, i, 0);
foreach (int p; order) {
    int q = parent[p];
    setpointattrib(0, 'dist', p, dist[p]);
    setpointattrib(0, 'depth', p, depth[p]);
    setpointattrib(0, 'root', p, root[p]);
    setpointattrib(0, 'istip', p, heir[p] < 0);
    if (q >= 0 && heir[q] == p) continue;          // continued by its parent's curve
    if (q < 0 && heir[p] < 0) continue;             // a root nothing grew from
    int prim = addprim(0, 'polyline');
    if (q >= 0) addvertex(0, prim, q);
    for (int w = p; w >= 0; w = heir[w]) addvertex(0, prim, w);
    setprimattrib(0, 'depth', prim, depth[p]);
}
''')
vein_attribs = wrangle('birth_and_width', [branches], 'point', r'''
// birth: arc length from the root, plus a little per-branch hesitation so side shoots lag the trunk
f@birth = f@dist;
// width: Murray-like power law of the accumulated flow
f@width = pow(f@flow, chf('exponent'));
''')
spare(vein_attribs, F('exponent', 'Flow Exponent', 1, (0.40,)))
width_blur = mk('attribblur', 'soften_width', [vein_attribs], attributes='width', iterations=3, pinborder=0)
veins = mk('null', 'OUT_veins', [width_blur])

# ------------------------------------------------------------------------------------------ 3. blooms
blossoms = wrangle('blossoms_at_tips', [veins], 'point', r'''
// one blossom candidate per vein tip; the page picks how many open by @rand
if (!i@istip) { removepoint(0, @ptnum); return; }
f@rand = rand(@ptnum * 3 + 11);
f@size = fit01(pow(rand(@ptnum * 7 + 5), 2.2), 0.45, 1.0);
f@birth = f@birth + chf('delay') * (0.4 + rand(@ptnum + 99));
''')
spare(blossoms, F('delay', 'Delay', 1, (0.25,)))
blossoms_pts = mk('add', 'blossom_points', [blossoms], keep=1)
out_blossoms = mk('null', 'OUT_blossoms', [blossoms_pts])

spore_scatter = mk('scatter::2.0', 'scatter_spores', [host_normal], npts=26000, relaxiterations=2, seed=23)
spores = wrangle('spores_near_veins', [spore_scatter, veins, host_normal], 'point', r'''
// keep spores that lie close to a vein; they appear after the vein passes, the farther the later
int prim; vector uv;
float d = xyzdist(1, @P, prim, uv);
float w = primuv(1, 'width', prim, uv);
float reach = chf('reach') * (0.35 + 0.65 * rand(@ptnum + 3)) * fit(w, 1, 6, 0.6, 1.6);
if (d > reach || d < 0.0015 * w) { removepoint(0, @ptnum); return; }
f@birth = primuv(1, 'birth', prim, uv) + d * chf('spread') + 0.05 * rand(@ptnum);
f@rand = rand(@ptnum * 5 + 1);
f@size = fit01(pow(rand(@ptnum * 13 + 2), 3.0), 0.25, 1.0) * (1.0 - 0.6 * d / reach);
int hp; vector huv; xyzdist(2, @P, hp, huv);
v@N = normalize(primuv(2, 'N', hp, huv));
''')
spare(spores, F('reach', 'Reach', 1, (0.075,)), F('spread', 'Spread', 1, (4.0,)))
out_spores = mk('null', 'OUT_spores', [spores])

# ------------------------------------------------------------------------------------------ 4. surface arrival field
arrival = wrangle('surface_arrival', [host_normal, veins], 'point', r'''
// time at which growth reaches each host vertex: the nearest vein's birth plus a slower lateral creep
int prim; vector uv;
float d = xyzdist(1, @P, prim, uv);
f@veindist = d;
f@veinwidth = primuv(1, 'width', prim, uv);
f@arrival = primuv(1, 'birth', prim, uv) + d * chf('spread');
''')
spare(arrival, F('spread', 'Spread', 1, (4.0,)))
occl = mk('maskbyfeature', 'ambient_occlusion', [arrival], usecombinedmask=0, usedirectionmask=0, useshadowmask=0, useaomask=1,
          aomaskattrib='ao', enableao=1, aosamples=96, aobluriterations=4)
host_vtx = wrangle('triangle_point_numbers', [occl], 'primitive', 'int p[] = primpoints(0, @primnum); i@p0 = p[0]; i@p1 = p[1]; i@p2 = p[2];')
out_host = mk('null', 'OUT_host', [host_vtx])

out_vein_bake = veins

# preview branch for the .hip: sweep-less visualisation (colour by birth)
viz = wrangle('preview_colour_by_birth', [veins], 'point', r'''
float m = detail(0, 'maxbirth', 0);
v@Cd = lerp({1.0, 0.75, 0.3}, {0.2, 0.05, 0.02}, f@birth / max(m, 1e-5));
f@pscale = 0.0016 * f@width;
''')
viz_max = mk('attribpromote', 'max_birth', [veins], inname='birth', outname='maxbirth', deletein=0)
viz_max.parm('inclass').set('point')
viz_max.parm('outclass').set('detail')
viz_max.parm('method').set('max')
viz.setInput(0, viz_max)
preview = mk('merge', 'PREVIEW', [viz, out_host, out_blossoms, out_spores])
preview.setDisplayFlag(True)
preview.setRenderFlag(True)

# ------------------------------------------------------------------------------------------ cook + report
print('cooking')
check(host_normal)
g_tips = check(tips)
print('  roots', len(g_tips.findPointGroup('roots').points()), 'tips', len(g_tips.findPointGroup('tips').points()))
check(paths)
g_tree = check(tree)
gv = check(out_vein_bake)
gh = check(out_host)
gb = check(out_blossoms)
gs = check(out_spores)
check(preview)


# ------------------------------------------------------------------------------------------ bake
def fa(g, name, size=1):
    a = np.frombuffer(g.pointFloatAttribValuesAsString(name), dtype=np.float32)
    return a.reshape(-1, size).copy() if size > 1 else a.copy()


def ia(g, name, cls='point'):
    fn = {'point': g.pointIntAttribValuesAsString, 'prim': g.primIntAttribValuesAsString, 'vertex': g.vertexIntAttribValuesAsString}[cls]
    return np.frombuffer(fn(name), dtype=np.int32).copy()


def u16(a, hi):
    return np.clip(a / hi * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def n16(n):
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return np.clip(np.round(n * 32767.0), -32767, 32767).astype(np.int16)


files = {}


def put(name, arr):
    arr.tofile(os.path.join(DATA, name))
    files[name] = {'dtype': str(arr.dtype), 'count': int(arr.size), 'bytes': int(arr.nbytes)}


# veins
vP, vN = fa(gv, 'P', 3), fa(gv, 'N', 3)
vbirth, vwidth, vflow = fa(gv, 'birth'), fa(gv, 'width'), fa(gv, 'flow')
vdepth = ia(gv, 'depth')
vparent = ia(gv, 'parent')
curves = [[pt.number() for pt in prim.points()] for prim in gv.prims()]
ccount = np.array([len(c) for c in curves], dtype=np.int32)
cidx = np.concatenate(curves).astype(np.int32)
cdepth = ia(gv, 'depth', 'prim')
assert ccount.sum() == len(cidx)
n_roots = int((vparent < 0).sum())
T = float(vbirth.max())                      # birth times are normalised by the longest root->tip length
print('vein points', len(vP), 'curves', len(ccount), 'roots', n_roots, 'max len', T, 'max flow', vflow.max(), 'max depth', vdepth.max())
# tree sanity: every non-root point has exactly one parent with a smaller birth
assert (vbirth[vparent[vparent >= 0]] <= vbirth[vparent >= 0] + 1e-6).all()
WMAX = float(vwidth.max())
put('vein_pos.bin', vP.astype(np.float32))
put('vein_nrm.bin', n16(vN))
put('vein_birth.bin', u16(vbirth, T))
put('vein_width.bin', u16(vwidth, WMAX))
put('vein_depth.bin', np.clip(vdepth, 0, 255).astype(np.uint8))
put('vein_curve_idx.bin', cidx.astype(np.uint32))
put('vein_curve_count.bin', ccount.astype(np.uint16))
put('vein_curve_depth.bin', np.clip(cdepth, 0, 255).astype(np.uint8))

# host
hP, hN = fa(gh, 'P', 3), fa(gh, 'N', 3)
harr, hvd = fa(gh, 'arrival'), fa(gh, 'veindist')
hidx = np.stack([ia(gh, 'p2', 'prim'), ia(gh, 'p1', 'prim'), ia(gh, 'p0', 'prim')], axis=1)      # Houdini winds clockwise
ARR = float(np.percentile(harr, 99.9))
VD = 0.25
put('host_pos.bin', hP.astype(np.float32))
put('host_nrm.bin', n16(hN))
put('host_idx.bin', np.ascontiguousarray(hidx).astype(np.uint32))
put('host_arrival.bin', u16(harr, ARR))
put('host_veindist.bin', u16(hvd, VD))
has_ao = gh.findPointAttrib('ao') is not None
if has_ao:
    ao = fa(gh, 'ao')
    print('ao range', ao.min(), ao.max(), ao.mean())
    put('host_ao.bin', np.clip(ao * 255 + 0.5, 0, 255).astype(np.uint8))

# blossoms + spores
for nm, g in (('blossom', gb), ('spore', gs)):
    put(nm + '_pos.bin', fa(g, 'P', 3).astype(np.float32))
    put(nm + '_nrm.bin', n16(fa(g, 'N', 3)))
    put(nm + '_birth.bin', u16(fa(g, 'birth'), ARR))
    put(nm + '_rand.bin', u16(fa(g, 'rand'), 1.0))
    put(nm + '_size.bin', u16(fa(g, 'size'), 1.0))

meta = {
    'houdini': hou.applicationVersionString(),
    'counts': {'tips': len(g_tips.findPointGroup('tips').points()), 'veinPoints': len(vP), 'veinCurves': len(ccount), 'roots': n_roots, 'hostPoints': len(hP), 'hostTris': len(hidx),
               'blossoms': len(gb.iterPoints()), 'spores': len(gs.iterPoints())},
    'scale': {'birthMax': T, 'arrivalMax': ARR, 'widthMax': WMAX, 'veinDistMax': VD},
    'spread': arrival.parm('spread').eval(),   # arrival = nearest vein birth + spread * distance to it
    'bbox': {'min': hP.min(0).tolist(), 'max': hP.max(0).tolist()},
    'hasAO': bool(has_ao),
    'files': files,
}
json.dump(meta, open(os.path.join(DATA, 'meta.json'), 'w'), indent=1)
print('baked %.2f MB' % (sum(f['bytes'] for f in files.values()) / 1e6), meta['counts'])

# ------------------------------------------------------------------------------------------ tidy + save
def box(label, nodes, color):
    b = geo.createNetworkBox()
    b.setComment(label)
    for n in nodes:
        b.addNode(n)
    b.setColor(hou.Color(color))
    return b


geo.layoutChildren()
groups = [
    ('1  Host form (sculpted in Blender) -> uniform graph + steering fields', [host_in, host_weld, host_clean, host_remesh, host_normal, fields], (0.30, 0.32, 0.36)),
    ('2  Roots and tips', [roots, tip_scatter, tips], (0.25, 0.36, 0.30)),
    ('3  Vein tree: shortest paths -> fuse -> parent/flow -> relax -> branches -> birth/width', [artery_tips, artery_paths, arteries, artery_spread, artery_cost, paths, paths_tree, tree, relax, stick, branches, vein_attribs, width_blur, veins], (0.45, 0.33, 0.16)),
    ('4  Bloom layers: blossoms at tips, spores along veins', [blossoms, blossoms_pts, out_blossoms, spore_scatter, spores, out_spores], (0.42, 0.24, 0.30)),
    ('5  Surface arrival field + bake outputs', [arrival, occl, host_vtx, out_host], (0.24, 0.30, 0.42)),
    ('Preview', [viz_max, viz, preview], (0.3, 0.3, 0.3)),
]
for label, nodes, color in groups:
    b = box(label, nodes, color)
    b.fitAroundContents()
for n in (out_host, out_blossoms, out_spores, veins):
    n.setColor(hou.Color((0.1, 0.1, 0.1)))
paths.setColor(hou.Color((0.95, 0.62, 0.15)))
paths.setComment('many tips -> nearest root over a noise-weighted graph: paths merge like rivers')
paths.setGenericFlag(hou.nodeFlag.DisplayComment, True)
hou.hipFile.save(HIP)
print('saved', HIP, '%.1fs' % (time.time() - T0))
