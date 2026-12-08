# Scrubbable destruction — step 2 (Houdini): fracture the Blender temple, run an RBD Bullet sim, bake it.
#   tools/hy pipeline/houdini/destruction.py            (after tools/bl pipeline/blender/destruction.py)
# Network /obj/destruction:
#   glTF import -> weld each stone -> RBD Material Fracture (concrete, per stone) -> second, finer fracture of the
#   pieces near the boulder's path -> glue constraints (strong inside a stone, weak between stones) -> RBD Configure
#   (marble density, static platform, packed pieces) -> RBD Bullet Solver (ground plane, breaking glue, impact
#   records) -> piece transforms + Debris Source (dust emission points where fresh faces separate).
# Bake (web/public/data/destruction/): fractured rest mesh (piece-local positions, normals, weathering, piece id,
#   inside flag), per-piece per-frame position + quaternion, and dust emission records.
import hou, os, sys, json, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GLB = os.path.join(ROOT, 'cache', 'destruction', 'temple.glb')
OUT = os.path.join(ROOT, 'web', 'public', 'data', 'destruction')
HIP = os.path.join(ROOT, 'hip', 'destruction.hip')
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(HIP), exist_ok=True)

FPS = 30
FRAMES = int(os.environ.get('FRAMES', 240))          # 8 s
NO_BOULDER = bool(os.environ.get('NO_BOULDER'))
# Boulder: starts off to the right of the porch and is thrown along the front row of columns.
B_RADIUS = 0.78
B_START = (15.5, 4.55, 2.62)
B_VEL = (-31.0, 0.6, -1.25)
B_DENSITY = 7800.0
MARBLE = 2700.0
GLUE_STONE = float(os.environ.get('GLUE_STONE', 26000))      # glue inside one stone (it has to crack)
GLUE_JOINT = float(os.environ.get('GLUE_JOINT', 5000))       # frieze facing pinned to its backing block
GLUE_ROOF = float(os.environ.get('GLUE_ROOF', 900))         # roof slabs, beams and raking cornices tied together
DUST_DENSITY = 220.0                                        # dust emitter points per square metre of fresh fracture face
IMPACT_MIN = 2.2                                            # m/s a piece must lose or gain in one frame to count as a hit       # mortarless joints between stones (weak)

hou.hipFile.clear(suppress_save_prompt=True)
hou.setFps(FPS); hou.playbar.setFrameRange(1, FRAMES); hou.playbar.setPlaybackRange(1, FRAMES); hou.setFrame(1)
hou.hipFile.save(HIP)                                        # so $HIP resolves for the file path below
obj = hou.node('/obj')
geo = obj.createNode('geo', 'destruction')

def node(type_, name, inputs=(), parent=geo, **parms):
    n = parent.createNode(type_, name)
    for i, src in enumerate(inputs):
        if src is None: continue
        if isinstance(src, tuple): n.setInput(i, src[0], src[1])
        else: n.setInput(i, src)
    for k, v in parms.items():
        p = n.parm(k) or n.parmTuple(k)
        if p is None: raise RuntimeError(f'{type_} has no parm {k}')
        p.set(v)
    return n

def wrangle(name, src, code, cls='point', inputs=()):
    w = node('attribwrangle', name, (src,) + tuple(inputs))
    w.parm('class').set(cls); w.parm('snippet').set(code)
    return w

def check(n, out=0):
    t = time.time(); g = n.geometry(out)
    e, w = n.errors(), n.warnings()
    print(f'  {n.name():24s} {len(g.points()):8d} pts {len(g.prims()):8d} prims  {time.time() - t:6.1f}s' + (f'  ERRORS {e}' if e else '') + (f'  warn {w}' if w else ''), flush=True)
    if e: raise RuntimeError(str(e))
    return g

# ------------------------------------------------------------------ A. the temple from Blender
gltf = node('gltf::2.0', 'temple_from_blender', gltffile='$HIP/../cache/destruction/temple.glb', importnodegeometryas=1, enablematerialimport=0)
tovtx = node('attribpromote', 'normals_to_vertices', (gltf,), inname='N _WEATHER', inclass='point', outclass='vertex')
stone = wrangle('stone_names', tovtx, 's@name = s@gltf_node_name;\n', 'primitive')
stonept = node('attribpromote', 'stone_name_on_points', (stone,), inname='name', inclass='primitive', outclass='point', useoutname=1, outname='stone', deletein=0)
weld = node('fuse', 'weld_each_stone', (stonept,), tol3d=0.0005, usematchattrib=1, matchattrib='stone')
clean = node('attribdelete', 'clean_attributes', (weld,), ptdel='stone Cd Alpha', vtxdel='tangentu', primdel='path gltf_mesh_name gltf_node_name', dtldel='*')
check(clean)

platform = node('blast', 'platform_static', (clean,), group='@name=step*', grouptype='prims', negate=1)
stones = node('blast', 'stones_to_fracture', (clean,), group='@name=step*', grouptype='prims')

# ------------------------------------------------------------------ B. fracture
frac1 = node('rbdmaterialfracture::4.0', 'fracture_every_stone', (stones,), fractureperpiece=1, concrete_fracturelevel=1,
             concrete_scatterpts1=9, concrete_scatterseed1=3, constraintsenable=0)
check(frac1)
cent = node('extractcentroid', 'piece_centroids', (frac1,), partitiontype=1, pieceattrib='name')
path_code = f'''// pieces whose centre lies near the boulder's line of flight get fractured again, finer
vector a = {{{B_START[0]}, {B_START[1]}, {B_START[2]}}};
vector d = normalize({{{B_VEL[0]}, {B_VEL[1] - 2.2}, {B_VEL[2]}}});
int pt = findattribval(1, "point", "name", s@name);
vector c = point(1, "P", pt);
float t = clamp(dot(c - a, d), 8.5, 17.5);             // the stretch of flight inside the colonnade
float dist = length(c - (a + d * t));
if (dist < ch("radius")) setprimgroup(0, "impact_zone", @primnum, 1);
if (dist < ch("radius") * 0.55) setprimgroup(0, "impact_core", @primnum, 1);
f@impact_dist = dist;
'''
near = wrangle('group_near_impact', frac1, path_code, 'primitive', inputs=(cent,))
ptg = near.parmTemplateGroup(); ptg.append(hou.FloatParmTemplate('radius', 'Radius', 1, default_value=(2.3,))); near.setParmTemplateGroup(ptg)
frac2 = node('rbdmaterialfracture::4.0', 'fracture_impact_zone', (near,), group='impact_zone', fractureperpiece=1, concrete_fracturelevel=1,
             concrete_scatterpts1=5, concrete_scatterseed1=11, constraintsenable=0)
frac3 = node('rbdmaterialfracture::4.0', 'fracture_impact_core', (frac2,), group='impact_core', fractureperpiece=1, concrete_fracturelevel=1,
             concrete_scatterpts1=3, concrete_scatterseed1=23, constraintsenable=0)
check(frac3)
inside_n = node('normal', 'interior_normals', (frac3,), group='inside', grouptype=4, type=1, cuspangle=30)

# the boulder
sph = node('sphere', 'boulder_sphere', type=1, freq=5, radx=B_RADIUS, rady=B_RADIUS * 0.9, radz=B_RADIUS, tx=B_START[0], ty=B_START[1], tz=B_START[2])
sphn = node('normal', 'boulder_point_normals', (sph,), type=0)
rough = node('attribnoise::2.0', 'boulder_roughness', (sphn,), attribs='P', displace=1, noiserange=1, amplitude=0.3, elementsize=0.55)
bname = wrangle('boulder_name', rough, f's@name = "boulder";\nsetprimgroup(0, "outside", @primnum, 1);\n', 'primitive')
bnrm = node('normal', 'boulder_normals', (bname,), type=1, cuspangle=40)
bvel = wrangle('boulder_velocity', bnrm, f'v@v = {{{B_VEL[0]}, {B_VEL[1]}, {B_VEL[2]}}};\n', 'point')
merge = node('merge', 'temple_fractured', (inside_n, platform) + (() if NO_BOULDER else (bvel,)))
g_rest = check(merge)

# ------------------------------------------------------------------ C. constraints + RBD setup
cons = node('rbdconstraintsfromrules', 'glue_adjacent_pieces', (merge,), rule_searchradius=0.035, rule_nptsperarea=160)
ctag = wrangle('tag_joints', cons, '''// A constraint joins two pieces. Same stone -> "within" (glue that cracks on impact).
// The temple is dry-stone: stones only rest on each other, so glue between different stones is removed ("loose"),
// except the frieze facing (triglyphs, metopes) pinned to its backing block, and the roof ("joint").
int pts[] = primpoints(0, @primnum);
string a = point(0, "name", pts[0]), b = point(0, "name", pts[1]);
string sa = split(a, "-")[0], sb = split(b, "-")[0];
string ta[] = split(sa, "_"), tb[] = split(sb, "_");
string grp = "loose";
if (sa == sb) grp = (ta[0] == "roof" || ta[0] == "veneer" || ta[0] == "beam") ? "within_thin" : "within";
else if (len(ta) > 1 && len(tb) > 1 && ta[1] == tb[1] &&
         ((ta[0] == "veneer" && tb[0] == "friezeback") || (tb[0] == "veneer" && ta[0] == "friezeback"))) grp = "joint";
// the roof is tied together: slabs to beams, beams into the pediment walls, raking cornices onto the pediment
string pair = ta[0] < tb[0] ? ta[0] + "+" + tb[0] : tb[0] + "+" + ta[0];
if (pair == "beam+roof" || pair == "beam+tympanum" || pair == "raking+tympanum" || pair == "raking+roof") grp = "roof";
setprimgroup(0, grp, @primnum, 1);
''', 'primitive')
ctag.setInput(0, cons, 1)
cdry = node('blast', 'dry_stone_joints', (ctag,), group='loose', grouptype=4)
glue_in = node('rbdconstraintproperties::2.0', 'glue_within_stone', (cons, cdry, (cons, 2)), constraintgroup='within', doglue_strength=1, glue_strength=GLUE_STONE,
               glue_randomizestrength=1, glue_strengthvariance=0.6)
glue_th = node('rbdconstraintproperties::2.0', 'glue_within_thin_stone', (glue_in, (glue_in, 1), (glue_in, 2)), constraintgroup='within_thin', doglue_strength=1, glue_strength=GLUE_STONE * 0.2,
               glue_randomizestrength=1, glue_strengthvariance=0.6)
glue_jt = node('rbdconstraintproperties::2.0', 'glue_between_stones', (glue_th, (glue_th, 1), (glue_th, 2)), constraintgroup='joint', doglue_strength=1, glue_strength=GLUE_JOINT,
               glue_randomizestrength=1, glue_strengthvariance=0.5)
glue_rf = node('rbdconstraintproperties::2.0', 'glue_roof_ties', (glue_jt, (glue_jt, 1), (glue_jt, 2)), constraintgroup='roof', doglue_strength=1, glue_strength=GLUE_ROOF,
               glue_randomizestrength=1, glue_strengthvariance=0.5)
conf = node('rbdconfigure', 'rbd_configure', (glue_rf, (glue_rf, 1), (glue_rf, 2)), attributes=3)
conf.setParms({'group1': '', 'adddensity1': 1, 'adduserdensity1': 1, 'userdensity1': MARBLE, 'addbounce1': 0, 'addfriction1': 0,
               'group2': '@name=step*', 'addactive2': 1, 'active2': 0, 'adddensity2': 0, 'addbounce2': 0,
               'group3': '@name=boulder', 'adddensity3': 1, 'adduserdensity3': 1, 'userdensity3': B_DENSITY, 'addbounce3': 0})
check(conf); check(conf, 1)

solver = node('rbdbulletsolver', 'bullet_solver', (conf, (conf, 1), (conf, 2)), startframe=1, substeps=10, numiteration=12,
              useground=1, bounce=0.12, friction=0.85, ground_bounce=0.1, ground_friction=1.1)
xf = wrangle('piece_transforms', solver, '''// rigid transform of every packed piece, ready to bake
matrix3 m = primintrinsic(0, "transform", @ptnum);
p@bake_orient = quaternion(m);
''', 'point')
out_sim = node('null', 'OUT_PIECES', (xf,))
unpack = node('unpack', 'unpack_pieces', (solver,), transfer_attributes='name v', transfer_groups='inside')
debris = node('debrissource::2.0', 'dust_emitters', (unpack,), useinteriorgroup=1, interiorgroup='inside', scatter_densityscale=DUST_DENSITY,
              distthreshold=0.04, createvolattrib=1, removeunreleased=1, removeatlife=1, lifespantype=1, lifespanf=1, docoloroverage=0)
out_dust = node('null', 'OUT_DUST_EMITTERS', (debris,))
tri = node('divide', 'triangulate_for_bake', (merge,))
vinfo = wrangle('vertex_lookup', tri, 'i@bake_pt = @ptnum;\ni@bake_prim = @primnum;\n', 'vertex')
pinfo = wrangle('inside_flag', vinfo, 'i@bake_inside = inprimgroup(0, "inside", @primnum);\n', 'primitive')
out_mesh = node('null', 'OUT_REST_MESH', (pinfo,))
prev = node('timeshift', 'previous_frame', (solver,))
prev.parm('frame').setExpression('$F - 1')
hits = wrangle('detect_impacts', solver, '''// a piece whose velocity jumps between two frames has hit something: keep it as a dust emitter
vector dv = v@v - point(1, "v", @ptnum);
float b[] = primintrinsic(0, "bounds", @ptnum);
f@size = max(b[1] - b[0], max(b[3] - b[2], b[5] - b[4]));
f@hit = length(dv);
if (f@hit < ch("min_dv") || i@active == 0 || s@name == "boulder") removepoint(0, @ptnum);
''', 'point', inputs=(prev,))
ptg = hits.parmTemplateGroup(); ptg.append(hou.FloatParmTemplate('min_dv', 'Min Velocity Change', 1, default_value=(IMPACT_MIN,))); hits.setParmTemplateGroup(ptg)
out_imp = node('null', 'OUT_IMPACTS', (hits,))
out_sim.setDisplayFlag(True); out_sim.setRenderFlag(True)
geo.layoutChildren()
def box(label, color, nodes):
    b = geo.createNetworkBox(); b.setComment(label); b.setColor(hou.Color(color))
    for n in nodes: b.addItem(n)
    b.fitAroundContents()
box('1  Temple from Blender (glTF), one welded solid per stone', (0.75, 0.70, 0.55), [gltf, tovtx, stone, stonept, weld, clean, platform, stones])
box('2  Fracture: every stone, then finer along the boulder path', (0.80, 0.55, 0.45), [frac1, cent, near, frac2, frac3, inside_n])
box('3  Boulder', (0.45, 0.45, 0.50), [sph, sphn, rough, bname, bnrm, bvel])
box('4  Glue constraints + RBD setup', (0.50, 0.65, 0.80), [cons, ctag, cdry, glue_in, glue_th, glue_jt, glue_rf, conf])
box('5  Bullet sim', (0.55, 0.75, 0.55), [solver])
box('6  Bake outputs: piece transforms, rest mesh, dust emitters', (0.70, 0.60, 0.80), [xf, out_sim, unpack, debris, out_dust, tri, vinfo, pinfo, out_mesh, prev, hits, out_imp])
note = geo.createStickyNote(); note.setText('Scrubbable destruction. Built by pipeline/houdini/destruction.py (hython). '
    'Play the timeline to run the Bullet sim; the script reads OUT_PIECES, OUT_REST_MESH, OUT_DUST_EMITTERS and OUT_IMPACTS each frame and writes web/public/data/destruction/.')
note.setSize(hou.Vector2(6, 2.2)); note.setPosition(gltf.position() + hou.Vector2(-8, 1))
hou.hipFile.save(HIP)
print('network built, saved', HIP, flush=True)
if os.environ.get('STOP') == 'setup': sys.exit(0)

# ------------------------------------------------------------------ D. simulate, collecting transforms each frame
g0 = conf.geometry(0)
names = list(g0.pointStringAttribValues('name')); N = len(names)
print('pieces', N, 'density attr', [a.name() for a in g0.pointAttribs()], flush=True)
pos = np.zeros((FRAMES, N, 3), np.float32); quat = np.zeros((FRAMES, N, 4), np.float32)
dust_rel = []; hit_rel = []
t0 = time.time()
for f in range(1, FRAMES + 1):
    hou.setFrame(f)
    g = out_sim.geometry()
    if f == 1 or f == FRAMES: assert list(g.pointStringAttribValues('name')) == names
    pos[f - 1] = np.frombuffer(g.pointFloatAttribValuesAsString('P'), np.float32).reshape(-1, 3)
    quat[f - 1] = np.frombuffer(g.pointFloatAttribValuesAsString('bake_orient'), np.float32).reshape(-1, 4)
    gd = out_dust.geometry()
    if len(gd.points()):
        dp = np.frombuffer(gd.pointFloatAttribValuesAsString('P'), np.float32).reshape(-1, 3)
        dv = np.frombuffer(gd.pointFloatAttribValuesAsString('v'), np.float32).reshape(-1, 3)
        dn = np.frombuffer(gd.pointFloatAttribValuesAsString('N'), np.float32).reshape(-1, 3)
        dust_rel.append(np.hstack([dp, dv, dn, np.full((len(dp), 1), (f - 1) / FPS, np.float32)]))
    gi = out_imp.geometry()
    if f > 1 and len(gi.points()):
        ip = np.frombuffer(gi.pointFloatAttribValuesAsString('P'), np.float32).reshape(-1, 3)
        iv = np.frombuffer(gi.pointFloatAttribValuesAsString('v'), np.float32).reshape(-1, 3)
        ih = np.frombuffer(gi.pointFloatAttribValuesAsString('hit'), np.float32).reshape(-1, 1)
        isz = np.frombuffer(gi.pointFloatAttribValuesAsString('size'), np.float32).reshape(-1, 1)
        hit_rel.append(np.hstack([ip, iv, ih, isz, np.full((len(ip), 1), (f - 1) / FPS, np.float32)]))
    if f % 10 == 0 or f == 2:
        d = np.linalg.norm(pos[f - 1] - pos[0], axis=1)
        print(f'  frame {f:4d}  {time.time() - t0:6.1f}s  moved>2cm {int((d > 0.02).sum()):5d}  >1m {int((d > 1).sum()):5d}  max {d.max():.2f}', solver.errors(), flush=True)
json.dump(names, open(os.path.join(ROOT, 'cache', 'destruction', 'names.json'), 'w'))
np.save(os.path.join(ROOT, 'cache', 'destruction', 'pos.npy'), pos); np.save(os.path.join(ROOT, 'cache', 'destruction', 'quat.npy'), quat)

imp = np.vstack(hit_rel) if hit_rel else np.zeros((0, 9), np.float32)
print('dust release points', sum(len(d) for d in dust_rel), ' impact records', len(imp),
      'hit pct', np.percentile(imp[:, 6], [50, 90, 99, 100]) if len(imp) else None, flush=True)
np.save(os.path.join(ROOT, 'cache', 'destruction', 'dust_rel.npy'), np.vstack(dust_rel) if dust_rel else np.zeros((0, 10), np.float32))
np.save(os.path.join(ROOT, 'cache', 'destruction', 'impacts.npy'), imp)
if os.environ.get('STOP') == 'sim': sys.exit(0)
hou.hipFile.save(HIP)

# ------------------------------------------------------------------ E. bake
# transforms: displacement from rest (float16: exact zero while intact) + speed, and orientation quaternion
disp = pos - pos[0:1]
speed = np.zeros((FRAMES, N), np.float32); speed[1:] = np.linalg.norm(pos[1:] - pos[:-1], axis=2) * FPS
# keep quaternions on one hemisphere frame to frame so nlerp takes the short way
for f in range(1, FRAMES):
    flip = np.sum(quat[f] * quat[f - 1], axis=1) < 0
    quat[f][flip] *= -1
np.concatenate([disp, speed[..., None]], axis=2).astype('<f2').tofile(os.path.join(OUT, 'xf_disp.bin'))
quat.astype('<f2').tofile(os.path.join(OUT, 'xf_quat.bin'))
pos[0].astype('<f4').tofile(os.path.join(OUT, 'pivot.bin'))

# rest mesh
hou.setFrame(1)
gm = out_mesh.geometry()
P = np.frombuffer(gm.pointFloatAttribValuesAsString('P'), np.float32).reshape(-1, 3)
vpt = np.frombuffer(gm.vertexIntAttribValuesAsString('bake_pt'), np.int32)
vpr = np.frombuffer(gm.vertexIntAttribValuesAsString('bake_prim'), np.int32)
vN = np.frombuffer(gm.vertexFloatAttribValuesAsString('N'), np.float32).reshape(-1, 3)
vW = np.frombuffer(gm.vertexFloatAttribValuesAsString('_WEATHER'), np.float32).reshape(-1, 3).copy()
inside = np.frombuffer(gm.primIntAttribValuesAsString('bake_inside'), np.int32)
pname = gm.primStringAttribValues('name')
index = {n: i for i, n in enumerate(names)}
ppiece = np.array([index[n] for n in pname], np.int32)
kind = np.array([2 if n.startswith('step') else 1 if n == 'boulder' else 0 for n in names], np.int32)   # 0 marble, 1 boulder, 2 platform
order = np.argsort(vpr, kind='stable')                      # vertices grouped by primitive, 3 per triangle
assert len(order) == 3 * len(gm.prims()) and np.all(vpr[order].reshape(-1, 3) == np.arange(len(gm.prims()))[:, None])
vpt, vpr, vN, vW = vpt[order], vpr[order], vN[order], vW[order]
vpiece = ppiece[vpr]; vin = inside[vpr]; vkind = kind[vpiece]
# any missing / degenerate normal falls back to the triangle's own normal (flipped: Houdini's winding)
tri_p = P[vpt].reshape(-1, 3, 3)
fn = np.cross(tri_p[:, 2] - tri_p[:, 0], tri_p[:, 1] - tri_p[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
fn = np.repeat(fn, 3, axis=0)
ln = np.linalg.norm(vN, axis=1)
bad = (ln < 0.5) | ~np.isfinite(ln) | (np.sum(vN * fn, axis=1) < 0.0)
vN = np.where(bad[:, None], fn, vN / np.maximum(ln, 1e-6)[:, None])
print('normals repaired', int(bad.sum()), 'of', len(bad))
vW[vkind == 1] = (1, 0, 0.5)
vW[vin == 1] = (1, 0, 0.5) * np.ones(3) * [1, 1, 1]
nq = np.round(vN * 127).astype(np.int32); wq = np.round(np.clip(vW, 0, 1) * 255).astype(np.int32)
flags = vin + 2 * vkind
key = np.column_stack([vpt, nq, wq, flags, vpiece])
uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.reshape(-1)
upiece = vpiece[first]
local = P[uniq[:, 0]] - pos[0][upiece]
local.astype('<f4').tofile(os.path.join(OUT, 'mesh_pos.bin'))
np.column_stack([uniq[:, 1:4], uniq[:, 7]]).astype(np.int8).tofile(os.path.join(OUT, 'mesh_nrm.bin'))       # normal xyz, flags
np.column_stack([uniq[:, 4:7], np.zeros(len(uniq), np.int32)]).astype(np.uint8).tofile(os.path.join(OUT, 'mesh_col.bin'))  # ao, grime, tint
upiece.astype('<u2').tofile(os.path.join(OUT, 'mesh_piece.bin'))
inv.reshape(-1, 3)[:, ::-1].astype('<u4').tofile(os.path.join(OUT, 'mesh_idx.bin'))     # Houdini winds polygons the other way round

# dust emitters: fresh faces separating (Debris Source) + hard collisions (solver impact records)
rng = np.random.default_rng(5)
rel = np.vstack(dust_rel) if dust_rel else np.zeros((0, 10), np.float32)
E = []
if len(rel):   # position, time, velocity (piece velocity + a puff along the face normal), size
    v = rel[:, 3:6] * 0.35 + rel[:, 6:9] * rng.uniform(0.3, 1.6, (len(rel), 1))
    E.append(np.column_stack([rel[:, 0:3], rel[:, 9], v, rng.uniform(0.35, 0.8, len(rel))]))
if len(imp):   # several emitters per hit, spread over the piece's footprint, thrown outwards along the ground
    w = np.clip(imp[:, 6] / 12.0, 0.1, 1.0) * np.clip(imp[:, 7] / 1.2, 0.25, 1.3)        # how hard x how big
    reps = np.clip(np.round(w * 10), 1, 12).astype(int)
    idx = np.repeat(np.arange(len(imp)), reps)
    I, W = imp[idx], w[idx]
    side = rng.normal(size=(len(I), 3)); side[:, 1] = np.abs(side[:, 1]) * 0.3
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    p = I[:, 0:3] + side * I[:, 7:8] * 0.45
    p[:, 1] = np.maximum(I[:, 1] - I[:, 7] * 0.35, 0.08)
    v = side * (1.0 + 3.5 * W[:, None]) * rng.uniform(0.4, 1.3, (len(I), 1)) + I[:, 3:6] * 0.15
    E.append(np.column_stack([p, I[:, 8] + rng.uniform(0, 1 / FPS, len(I)), v, 0.8 + 1.0 * W]))
E = np.vstack(E).astype(np.float32) if E else np.zeros((0, 8), np.float32)
E = E[np.argsort(E[:, 3])]
E.astype('<f2').tofile(os.path.join(OUT, 'dust.bin'))

meta = {'fps': FPS, 'frames': FRAMES, 'pieces': N, 'verts': int(len(uniq)), 'tris': int(len(inv) // 3), 'dust': int(len(E)),
        'dust_release': int(len(rel)), 'dust_impact': int(len(E) - len(rel)),
        'boulder': {'piece': index.get('boulder', -1), 'radius': B_RADIUS, 'start': B_START, 'velocity': B_VEL},
        'bounds': [[float(x) for x in pos[0].min(0)], [float(x) for x in pos[0].max(0)]],
        'files': {'mesh_pos': 'f32 x3 piece-local', 'mesh_nrm': 'i8 x4 (normal, flags: bit0 inside, bits1-2 kind)', 'mesh_col': 'u8 x4 (ao, grime, tint, 0)',
                  'mesh_piece': 'u16', 'mesh_idx': 'u32', 'pivot': 'f32 x3 per piece', 'xf_disp': 'f16 x4 [frame][piece] (dx,dy,dz,speed)',
                  'xf_quat': 'f16 x4 [frame][piece]', 'dust': 'f16 x8 (pos, t0, vel, size)'}}
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
tot = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print(json.dumps({k: meta[k] for k in ('frames', 'pieces', 'verts', 'tris', 'dust', 'dust_release', 'dust_impact')}), f'total {tot / 1e6:.1f} MB')
