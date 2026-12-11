# Japanese garden — clipped azalea domes (karikomi).  Each is a lumpy dome set on the ground; its surface is covered
# with small leafy shoots that point up and out, the way a sheared satsuki azalea looks close up.
import hou, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
import garden_layout as L

SHOOTS = '''// one leafy shoot per scattered point: it leaves the dome's surface pointing up and out
vector n = normalize(v@N);
float a = rand(@ptnum + 1.0) * 6.2832;
vector t1 = normalize(cross(n, abs(n.y) < 0.95 ? {0, 1, 0} : {1, 0, 0})), t2 = cross(n, t1);
vector tang = t1 * cos(a) + t2 * sin(a);
vector axis = normalize(tang * lerp(0.35, 0.9, rand(@ptnum + 2.0)) + n * lerp(0.5, 0.9, rand(@ptnum + 3.0)) + {0, 0.25, 0});
vector nrm = normalize(n + tang * -0.4 + set(rand(@ptnum + 4.0) - 0.5, rand(@ptnum + 5.0) - 0.5, rand(@ptnum + 6.0) - 0.5) * ch("tilt"));
nrm = normalize(nrm - axis * dot(nrm, axis));
v@axis = axis; v@N = nrm; v@hull = n;
f@size = lerp(ch("size_min"), ch("size_max"), rand(@ptnum + 7.0));
i@variant = int(rand(@ptnum + 8.0) * 4);
f@tint = rand(@ptnum + 9.0);
float ground = volumesample(1, "height", @P);
f@height = @P.y - ground; f@path = 0.6 + f@height * 0.8;
if (f@height < 0.01) { removepoint(0, @ptnum); return; }
f@depth = lerp(0.42, 0.2, smooth(0.0, 0.35, f@height)) + 0.1 * (1 - n.y) * 0.5;      // darker low down and underneath
@P -= n * 0.025;'''


def build():
    geo = container('shrubs', (0.2, 0.45, 0.2))
    node = maker(geo)
    terrain = node('file', 'terrain_layers', file=hip_rel('terrain.bgeo.sc'))
    plan = points_node(node, 'dome_plan', [(x, 0, z, r, h, i) for i, (x, z, r, h) in enumerate(L.AZALEAS)], ['r', 'h', 'seed'])
    plan_s = wrangle(node, 'dome_sizes', [plan, terrain], '''// a dome is a ball squashed to the shrub's height, its middle at ground level
@P.y = volumesample(1, "height", @P) - 0.03;
v@scale = set(f@r, f@h, f@r * lerp(0.85, 1.0, rand(@ptnum + 3.0)));
p@orient = quaternion(rand(@ptnum + 1.0) * 6.2832, {0, 1, 0});''')
    ball = node('sphere', 'unit_ball', type=1, freq=7)
    domes = node('copytopoints::2.0', 'domes', [ball, plan_s])
    lumpy = wrangle(node, 'sheared_lumps', domes, '''// the sheared surface is never a perfect dome: soft lumps, a flatter top
vector c = point(1, "P", nearpoint(1, @P));
vector d = @P - c;
float n1 = noise(@P * 2.6 + f@seed * 9.1) - 0.5, n2 = noise(@P * 6.5 + 3.0) - 0.5;
@P += normalize(d) * (n1 * 0.14 + n2 * 0.04) * f@r;''')
    lumpy.setInput(1, plan_s)
    body_n = node('normal', 'dome_normals', lumpy, type=1)                 # point normals (the lower half stays underground)
    out_body = node('null', 'OUT_dome_bodies', body_n)
    scat = node('scatter::2.0', 'shoot_positions', body_n, forcetotal=0, densityscale=280, relaxpoints=1, relaxiterations=3, seed=2)
    shoots = wrangle(node, 'leafy_shoots', [scat, terrain], SHOOTS, tilt=0.9, size_min=0.11, size_max=0.16)
    out_shoots = node('null', 'OUT_shoots', shoots)
    finish(geo, out_shoots, [(lumpy, (0.8, 0.35, 0.2)), (scat, (0.3, 0.5, 0.8)), (out_body, (0.2, 0.45, 0.2)), (out_shoots, (0.2, 0.7, 0.3))],
           'Clipped azalea domes.\nball per shrub -> squash -> sheared lumps -> keep what is above ground -> scatter leafy shoots.\n'
           'Built by pipeline/houdini/garden_shrubs.py')

    body, _ = mesh_arrays(node, 'dome_body', out_body, cusp=180)
    g = cook(out_shoots, 'azalea shoots')
    n = len(g.points())
    misc = np.stack([pattr(g, 'size'), pattr(g, 'variant', dtype=np.float32), pattr(g, 'path'), pattr(g, 'height'), pattr(g, 'depth'), pattr(g, 'tint')], 1).astype(np.float32)
    write_pack('azalea_body', dict(P=body['P'].astype(np.float32), N=n8(body['N']), idx=body['idx'].ravel()), dict(kind='mesh'))
    b = write_pack('azalea_sprays', dict(P=P(g), axis=n8(pattr(g, 'axis', 3)), N=n8(pattr(g, 'N', 3)), hull=n8(pattr(g, 'hull', 3)), misc=misc),
                   dict(kind='sprays', tree='azalea', base=[0, 0, 0], height=1.0))
    np.savez(cache_path('azalea.npz'), body_P=body['P'], body_N=body['N'], body_idx=body['idx'], card_P=P(g), card_axis=pattr(g, 'axis', 3),
             card_N=pattr(g, 'N', 3), card_size=pattr(g, 'size'), card_variant=pattr(g, 'variant', dtype=np.int32))
    log('   azaleas: %d domes, body %d tris, %d leafy shoots (%.1f MB)' % (len(L.AZALEAS), len(body['idx']), n, b / 1e6))
