# Japanese garden — stones.  Standing stones and boulders, stepping stones along the paths, and the pebbles of the
# beach and the stream bed.  Every stone starts as a round blank that is "chipped" against random planes (flat faces
# and edges, like split rock), lumped with noise, weathered by smoothing, then set into the ground.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
import garden_layout as L

CHIP = '''// chip the round blank: whatever sticks out past a random plane is pushed back onto it
int seed = i@seed, kind = i@kind;
int cuts = kind == 4 ? 5 : (kind == 3 ? 9 : (kind == 2 ? 14 : (kind == 5 ? 12 : 20)));
vector p = @P;
for (int i = 0; i < cuts; i++) {
    vector dir = normalize(set(rand(seed * 13.1 + i * 7.7) - 0.5, (rand(seed * 3.3 + i * 5.1) - 0.5) * (kind == 1 ? 0.5 : 1.0), rand(seed * 9.7 + i * 2.3) - 0.5));
    float d = lerp(ch("cut_min"), ch("cut_max"), rand(seed * 1.7 + i * 11.3));
    if (kind == 5) d = lerp(0.74, 0.96, rand(seed * 1.7 + i * 11.3));
    if (kind == 4) d = lerp(0.8, 0.97, rand(seed * 1.7 + i * 11.3));
    if (kind == 3) d = lerp(0.62, 0.95, rand(seed * 1.7 + i * 11.3));
    float over = dot(p, dir) - d;
    if (over > 0) p -= dir * over;
}
if (kind == 2 && p.y > 0.42) p.y = 0.42;          // flat stones and stepping stones get a level top
if (kind == 3 && p.y > 0.28) p.y = 0.28;
if (kind == 5 && p.y > 0.55) p.y = 0.55;          // the water-falling stone: a tall block with a level top
@P = p;'''

LUMP = '''// lumps, hollows and bedding planes at several scales, then the stone's proportions
int seed = i@seed, kind = i@kind;
vector q = @P * 1.1 + seed * 17.3;
float level = (kind == 2 || kind == 3) ? (1 - smooth(0.02, 0.2, @P.y)) * 0.94 + 0.06 : (kind == 5 ? (1 - smooth(0.3, 0.5, @P.y)) * 0.96 + 0.04 : 1.0);      // tops stay level
float amt = kind == 4 ? 0.35 : (kind == 3 ? 0.5 : (kind == 5 ? 0.6 : 1.0));
vector dirn = normalize(@P);
float big = noise(q) - 0.5;
float ridged = 0.5 - abs(noise(q * 2.3 + 3.0) - 0.5) * 2.0;             // creases
float strata = sin((@P.y + 0.25 * noise(q * 0.8)) * ch("strata_freq") + seed) * 0.5;   // faint bedding
float fine = noise(q * 6.0 + 9.0) - 0.5;
@P += dirn * (big * ch("lump") + ridged * ch("lump") * 0.45 + strata * ch("strata") + fine * ch("lump") * 0.14) * level * amt;
vector k = kind == 1 ? set(0.74, 1.9, 0.6) : (kind == 5 ? set(1.0, 1.0, 0.86) : set(1.0, 1.0, 0.78 + 0.25 * rand(seed + 3.0)));
v@S = 0.5 * f@size * set(k.x, f@squash * k.y, k.z);'''

PLACE = '''// set the stone into the ground (or the pond bed): turned, scaled, part buried
int kind = i@kind;
vector S = v@S;
vector c = v@place;
float ground = volumesample(1, "height", set(c.x, 0, c.z));
float cy = kind == 1 ? ground + S.y * 0.5 : (kind == 2 ? ground + S.y * 0.18 : (kind == 3 ? ground + ch("step_height") - 0.28 * S.y : ground + S.y * 0.3));
if (ground < -0.05 && kind != 3) cy = max(cy, -0.22 * S.y);            // stones standing in the pond keep their heads above water
matrix3 r = ident(); rotate(r, radians(f@yaw), {0, 1, 0});
// a small lean for the natural stones; stepping stones stay level
if (kind < 2) { vector ax = normalize(set(rand(i@seed + 0.5) - 0.5, 0, rand(i@seed + 1.5) - 0.5)); rotate(r, radians(lerp(-9.0, 9.0, rand(i@seed + 2.5))), ax); }
vector local = @P * S;
@P = local * r + set(c.x, cy, c.z);
f@rockh = local.y / S.y;                         // -1..1 up the stone, for moss and the waterline'''

STEPS = '''// stepping stones along the path, staggered left and right (chidori), none in the water
vector t = normalize(point(0, "P", min(@ptnum + 1, npoints(0) - 1)) - point(0, "P", max(@ptnum - 1, 0)));
vector side = cross(t, {0, 1, 0});
int k = @ptnum;
@P += side * ((k % 2) ? 0.09 : -0.09) + set(rand(k + 3.1) - 0.5, 0, rand(k + 7.7) - 0.5) * 0.06;
if (volumesample(1, "shore", @P) < 0.22) { removepoint(0, @ptnum); return; }
f@size = lerp(0.46, 0.66, rand(k + 1.0)); f@squash = 0.42; f@yaw = rand(k + 5.0) * 360; i@kind = 3; i@seed = 500 + k; f@want_top = -1000;'''

PEBBLE_XF = '''// each pebble: which shape, how big, lying flat on the ground with a little tilt
int v = int(rand(@ptnum * 3.17 + 1.0) * chi("variants"));
i@variant = v;
float s = lerp(ch("size_min"), ch("size_max"), pow(rand(@ptnum + 11.0), 1.8)) * 0.5 * lerp(1.0, 0.72, f@inwater);
// under water and in the stream they are a little larger and rounder
float shore = volumesample(1, "shore", @P);
v@scale = set(s, s * lerp(0.38, 0.62, rand(@ptnum + 21.0)), s * lerp(0.7, 1.0, rand(@ptnum + 31.0)));      // water-worn: flatter than they are wide
vector n = normalize(v@N + set(rand(@ptnum + 41.0) - 0.5, 0, rand(@ptnum + 51.0) - 0.5) * ch("tilt"));
vector4 q = dihedral({0, 1, 0}, n);
p@orient = qmultiply(q, quaternion(rand(@ptnum + 61.0) * 6.2832, {0, 1, 0}));
@P.y = volumesample(1, "height", @P) + v@scale.y * 0.3;
f@tint = rand(@ptnum + 71.0); f@shore = shore;'''


def build():
    geo = container('rocks', (0.45, 0.45, 0.48))
    node = maker(geo)
    kinds = dict(boulder=0, tall=1, flat=2, block=5)
    terrain = node('file', 'terrain_layers', file=hip_rel('terrain.bgeo.sc'))

    # ---------------------------------------------------------------- standing stones + stepping stones
    plan = points_node(node, 'stone_plan', [(x, 0, z, s, q, yaw, kinds[k], i + 1, L.ROCK_TOPS.get((x, z), -1000.0)) for i, (x, z, s, q, yaw, k) in enumerate(L.ROCKS)],
                       ['size', 'squash', 'yaw', 'kind_f', 'seed_f', 'want_top'])
    plan_i = wrangle(node, 'stone_plan_types', plan, 'i@kind = int(f@kind_f); i@seed = int(f@seed_f);')
    paths = []
    for nm, pts in (('path_main', L.PATH_MAIN), ('path_far', L.PATH_FAR), ('path_beach', L.PATH_BEACH)):
        c = polyline_node(node, nm, [(x, 0, z) for x, z in pts])
        r = node('resample', nm + '_spacing', c, length=0.64, treatpolysas=2)
        paths.append(node('add', nm + '_points', r, keep=1))
    path_pts = node('merge', 'step_positions', paths)
    steps = wrangle(node, 'stepping_stones', [path_pts, terrain], STEPS)
    all_plan = node('merge', 'all_stones', [plan_i, steps])
    at_origin = wrangle(node, 'plan_to_origin', all_plan, 'v@place = @P; @P = 0;')
    blank = node('sphere', 'round_blank', type=1, freq=10)
    copies = node('copytopoints::2.0', 'one_blank_per_stone', [blank, at_origin])
    chip = wrangle(node, 'chip', copies, CHIP, cut_min=0.42, cut_max=0.8)
    lump = wrangle(node, 'lump', chip, LUMP, lump=0.34, strata=0.035, strata_freq=14.0)
    weather = node('smooth::2.0', 'weather', lump, strength=1.6, filterquality=2)
    place0 = wrangle(node, 'set_in_ground', [weather, terrain], PLACE, step_height=0.085)
    place = wrangle(node, 'set_exact_tops', place0, '''// a stone given a level in the plan is raised or sunk until its highest point is exactly there
float top[]; resize(top, 4096); for (int i = 0; i < 4096; i++) top[i] = -1e9;
int n = npoints(0);
for (int i = 0; i < n; i++) { float w = point(0, "want_top", i); if (w < -100) continue; int sd = point(0, "seed", i); vector p = point(0, "P", i); top[sd] = max(top[sd], p.y); }
for (int i = 0; i < n; i++) { float w = point(0, "want_top", i); if (w < -100) continue; int sd = point(0, "seed", i); vector p = point(0, "P", i); p.y += w - top[sd]; setpointattrib(0, "P", i, p); }''', cls='detail')
    moss = wrangle(node, 'moss_and_lichen', place, '''// moss grows on the level, sheltered tops; nothing on stepping stones
vector n = normalize(@N);
float up = smooth(0.35, 0.9, n.y);
float patch = smooth(0.35, 0.7, noise(@P * 2.3 + 40.0));
f@moss = (i@kind == 3 || i@kind == 5) ? 0.0 : up * patch * smooth(-0.6, 0.2, f@rockh);''')
    lean = node('polyreduce::2.0', 'fewer_polygons', moss, percentage=62)            # the page does not need every chip
    out_rocks = node('null', 'OUT_stones', lean)
    rocks, _ = mesh_arrays(node, 'stones', out_rocks, point_attrs=('moss', 'rockh'), cusp=42)
    full, _ = mesh_arrays(node, 'stones_before_reduction', moss, point_attrs=('seed',))        # which stone is which, for their heights

    # ---------------------------------------------------------------- pebble shapes
    NV = 8
    vplan = points_node(node, 'pebble_shapes_plan', [(i * 0.3, 0, 0, 1.0, 1.0, 0, 4, 900 + i) for i in range(NV)], ['size', 'squash', 'yaw', 'kind_f', 'seed_f'])
    vplan_i = wrangle(node, 'pebble_plan_types', vplan, 'i@kind = int(f@kind_f); i@seed = int(f@seed_f); v@place = @P; @P = 0;')
    pblank = node('sphere', 'pebble_blank', type=1, freq=2)
    pcopies = node('copytopoints::2.0', 'one_blank_per_shape', [pblank, vplan_i])
    pchip = wrangle(node, 'pebble_chip', pcopies, CHIP, cut_min=0.8, cut_max=0.97)
    plump = wrangle(node, 'pebble_lump', pchip, LUMP, lump=0.22, strata=0.0, strata_freq=1.0)
    pweather = node('smooth::2.0', 'pebble_water_worn', plump, strength=18, filterquality=2)
    ptag = wrangle(node, 'pebble_shape_number', pweather, 'f@shape = i@seed - 900;')      # a float survives PolyReduce; the int seed does not
    plean = node('polyreduce::2.0', 'pebble_fewer_polygons', ptag, percentage=60)
    out_shapes = node('null', 'OUT_pebble_shapes', node('normal', 'pebble_round_normals', plean, type=1))      # point normals: water-worn stones have no edges
    shapes, _ = mesh_arrays(node, 'pebble_shapes', out_shapes, point_attrs=('shape',), cusp=None)
    shapes['variant'] = np.rint(shapes['shape'])

    # ---------------------------------------------------------------- where the pebbles lie
    G = L.GARDEN; SP = 0.068                                     # one candidate every 7.4 cm, rows staggered like laid stones
    lattice = node('grid', 'pebble_lattice', sizex=G['xmax'] - G['xmin'], sizey=G['zmax'] - G['zmin'],
                   tx=(G['xmax'] + G['xmin']) / 2, tz=(G['zmax'] + G['zmin']) / 2,
                   rows=int((G['zmax'] - G['zmin']) / (SP * 0.866)), cols=int((G['xmax'] - G['xmin']) / SP))
    lattice_pts = node('add', 'lattice_points', lattice, keep=1)
    scat = wrangle(node, 'lay_pebbles', [lattice_pts, terrain, out_rocks], '''// keep lattice points where the beach mask says pebbles; stagger and jitter them
int row = int(floor((@P.z - ch("z0")) / (ch("spacing") * 0.866) + 0.5));
@P.x += (row % 2) * ch("spacing") * 0.5;
@P += set(rand(@ptnum + 1.5) - 0.5, 0, rand(@ptnum + 2.5) - 0.5) * ch("spacing") * ch("jitter");
float m = volumesample(1, "beach", @P);
// where the stream's water runs the bed is mostly gravel: fewer stones there, and smaller, so the water can cover them
float wet = (1 - smooth(0.14, 0.30, volumesample(1, "stream", @P))) * (1 - smooth(0.5, 1.3, -volumesample(1, "shore", @P)));     // down to where the stream is lost in the pond
f@inwater = wet;
if (m < 0.25 || rand(@ptnum + 9.5) > (smooth(0.25, 0.6, m) + 0.15) * lerp(1.0, ch("channel_keep"), wet)) { removepoint(0, @ptnum); return; }
// nothing under or inside a standing stone
float ground = volumesample(1, "height", @P); vector hp; float hu, hv;
if (intersect(2, set(@P.x, ground - 0.05, @P.z), {0, 4, 0}, hp, hu, hv) >= 0) { removepoint(0, @ptnum); return; }
vector g = volumegradient(1, "height", @P);
v@N = normalize(set(-g.x, 1, -g.z));''', spacing=SP, jitter=0.55, z0=G['zmin'], channel_keep=0.42)
    pxf = wrangle(node, 'pebble_transforms', [scat, terrain], PEBBLE_XF, variants=NV, size_min=0.07, size_max=0.135, tilt=0.4)
    # ---- let them fall: every pebble is lifted a little, tumbled, and dropped with the Bullet solver so the beach settles
    # into its own rest positions (stones lean on their neighbours instead of all lying level). Simulated at ten times
    # life size, where the solver's collision margins are small against the stones.
    SIM = 10.0; FRAMES = 60
    shape_id = wrangle(node, 'pebble_shape_ids', out_shapes, 'i@variant = int(rint(f@shape));')
    lifted = wrangle(node, 'lift_and_tumble', pxf, '''@P.y += lerp(0.05, 0.16, rand(@ptnum + 81.0));
vector ax = normalize(set(rand(@ptnum + 83.0) - 0.5, 0.2, rand(@ptnum + 84.0) - 0.5));
p@orient = qmultiply(quaternion(radians(lerp(-35.0, 35.0, rand(@ptnum + 82.0))), ax), p@orient);
s@name = sprintf("pebble%d", @ptnum); i@pid = @ptnum; v@size3 = v@scale;''')      # packing consumes scale: keep a copy
    packed = node('copytopoints::2.0', 'pack_pebbles', [shape_id, lifted], useidattrib=1, idattrib='variant', pack=1)
    big = node('xform', 'ten_times_life_size', packed, scale=SIM)
    bx0, bx1, bz0, bz1 = L.BEACH['x'] - L.BEACH['r'] - 1.5, L.BEACH['x'] + L.BEACH['r'] + 1.5, L.BEACH['z'] - L.BEACH['r'] - 1.5, L.BEACH['z'] + L.BEACH['r'] + 1.0
    sx = [q[0] for q in L.STREAM]; sz = [q[2] for q in L.STREAM]
    beds = []
    for nm, (x0, x1, z0, z1) in (('beach_bed', (bx0, bx1, bz0, bz1)), ('stream_bed', (min(sx) - 1.6, max(sx) + 1.6, min(sz) - 1.6, max(sz) + 1.2))):
        gr = node('grid', nm + '_grid', sizex=x1 - x0, sizey=z1 - z0, tx=(x0 + x1) / 2, tz=(z0 + z1) / 2, rows=int((z1 - z0) / 0.035), cols=int((x1 - x0) / 0.035))
        beds.append(wrangle(node, nm, [gr, terrain], '@P.y = volumesample(1, "height", @P);'))
    near = wrangle(node, 'stones_near_pebbles', [out_rocks, terrain], '''// only the stones that stand among the pebbles need to be in the simulation
int pts[] = primpoints(0, @primnum); vector c = point(0, "P", pts[0]);
if (volumesample(1, "beach", c) < 0.02 && volumesample(1, "stream", c) > 1.6) removeprim(0, @primnum, 1);''', cls='prim')
    bed = node('xform', 'bed_ten_times', node('merge', 'pebble_beds', beds + [near]), scale=SIM)
    solver = node('rbdbulletsolver', 'settle_pebbles', [big, None, None, bed], startframe=1, substeps=12, useground=0, usecollisions=1)
    for k, v in (('collision_bullet_georep', 'concave'), ('collision_friction', 1.2), ('collision_bounce', 0.02), ('friction', 0.9), ('bounce', 0.03),
                 ('collision_margin', 0.004), ('margin', 0.004)):
        if solver.parm(k) is not None: solver.parm(k).set(v)
    rest = wrangle(node, 'rest_pose', solver, '''// where each pebble came to rest: position and rotation (its scale is its own)
matrix3 m = primintrinsic(0, "transform", @ptnum);
p@orient = quaternion(polardecomp(m));
@P /= ch("sim_scale"); v@scale = v@size3;''', sim_scale=SIM)
    out_peb = node('null', 'OUT_pebbles', rest)
    hou.setFps(24); hou.playbar.setFrameRange(1, FRAMES); hou.playbar.setPlaybackRange(1, FRAMES)
    P0 = None
    try:
        for f in range(1, FRAMES + 1):
            hou.setFrame(f); gq = solver.geometry()
            if f == 1: P0 = P(gq).copy()
            if f in (1, 20, 40, FRAMES): log('   settling: frame %d, mean drop %.3f m, errors %s' % (f, float((P0[:, 1] - P(gq)[:, 1]).mean()) / SIM, solver.errors()))
        gp = cook(out_peb, 'pebbles at rest').freeze()                 # a copy: the node's own geometry goes back to the lifted pebbles when the frame is reset below
        # the same pebbles as real geometry, and the stones, for the stream stage (its water is solved over them)
        at_rest = node('copytopoints::2.0', 'pebbles_as_geometry', [shape_id, node('add', 'rest_points', rest, keep=1)], useidattrib=1, idattrib='variant')
        cook(at_rest, 'pebble geometry').saveToFile(cache_path('pebbles_rest.bgeo.sc'))
        pp = P(gp); fell = pp[:, 1] < -1.2
        if fell.mean() > 0.02 or len(pp) < 100: raise RuntimeError('%.1f%% of the pebbles fell through' % (100 * fell.mean()))
        settled = True
    except Exception as ex:                                             # never lose the beach to a failed sim: fall back to the laid positions
        log('   pebble settle failed (%s): using the laid positions' % ex); settled = False
        out_peb = node('null', 'OUT_pebbles_laid', pxf); gp = cook(out_peb, 'pebbles')
    hou.setFrame(1)

    finish(geo, out_rocks, [(chip, (0.8, 0.35, 0.2)), (place, (0.3, 0.6, 0.3)), (out_rocks, (0.2, 0.7, 0.3)), (scat, (0.3, 0.5, 0.8)),
                            (out_peb, (0.2, 0.7, 0.3)), (out_shapes, (0.2, 0.7, 0.3))],
           'Stones.\nround blank -> chip against random planes -> lump -> weather (smooth) -> set into the ground.\n'
           'Stepping stones follow the paths; pebbles are scattered and relaxed on the beach mask.\nBuilt by pipeline/houdini/garden_rocks.py')

    # ---------------------------------------------------------------- bake
    aux = np.stack([rocks['moss'], rocks['rockh']], 1).astype(np.float32)
    write_pack('stones', dict(P=rocks['P'].astype(np.float32), N=n8(rocks['N']), aux=aux, idx=rocks['idx'].ravel()), dict(kind='mesh', aux='moss, height up the stone (-1..1)'))
    np.savez(cache_path('stones.npz'), **rocks)
    out_rocks.geometry().saveToFile(cache_path('stones.bgeo.sc'))
    # per-stone top heights (the lantern stands on one; props need them)
    seeds = np.rint(full['seed']).astype(int); tops = []
    for i, (x, z, s, q, yaw, k) in enumerate(L.ROCKS):
        m = seeds == i + 1
        tops.append(dict(x=x, z=z, kind=k, size=s, top=float(full['P'][m, 1].max()), bottom=float(full['P'][m, 1].min())))
    steps_xyz = []
    for sd in np.unique(seeds[seeds >= 500]):
        m = seeds == sd; c = full['P'][m]
        steps_xyz.append([float(c[:, 0].mean()), float(c[:, 1].max()), float(c[:, 2].mean())])
    manifest('stones', dict(rocks=tops, stepping=steps_xyz))

    # pebble shapes: one mesh, ranges per variant
    sv = shapes['variant'].astype(int); order = np.argsort(sv[shapes['idx'][:, 0]], kind='stable')
    idx = shapes['idx'][order]; tri_var = sv[idx[:, 0]]
    ranges = [[int(np.searchsorted(tri_var, v) * 3), int((tri_var == v).sum() * 3)] for v in range(NV)]
    Pv = shapes['P'].copy()                                              # every shape is modelled about its own origin
    pp = P(gp); n = len(pp)
    inst = np.concatenate([pp, pattr(gp, 'orient', 4), pattr(gp, 'scale', 3), pattr(gp, 'variant', dtype=np.float32)[:, None], pattr(gp, 'tint')[:, None],
                           pattr(gp, 'shore')[:, None]], 1).astype(np.float32)
    write_pack('pebbles', dict(P=Pv.astype(np.float32), N=n8(shapes['N']), idx=idx.ravel().astype(np.uint32), inst=inst),
               dict(kind='instances', ranges=ranges, inst='x, y, z, quaternion xyzw, scale xyz, variant, tint, shore distance'))
    np.savez(cache_path('pebbles.npz'), P=Pv, N=shapes['N'], idx=idx, inst=inst, ranges=np.array(ranges))
    log('   stones: %d verts %d tris (%d standing, %d stepping); pebble shapes %d tris; %d pebbles (%s)'
        % (len(rocks['P']), len(rocks['idx']), len(L.ROCKS), len(steps_xyz), len(idx), n, 'settled by Bullet' if settled else 'laid, not simulated'))
