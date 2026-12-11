# Japanese garden — the ground.  HeightField network: hills -> undulation -> stream channel -> pond basin -> flat gravel court
# -> painted masks (court, pebble beach, stream bed, paths) and the signed distance to the shoreline.
# (The stream's water surface is solved over this ground, the stones and the pebbles in the stream stage.)
import hou, os, json
import numpy as np
from garden_lib import *   # noqa: F401,F403
import garden_layout as L

RES = 1024


def build():
    geo = container('terrain', (0.45, 0.36, 0.25))
    node = maker(geo)

    grid = node('heightfield', 'garden_grid', sizex=L.SIZE, sizey=L.SIZE, gridspacing=L.SIZE / RES)
    for nm in ('shore', 'stream', 'court', 'beach', 'path'):
        grid = node('heightfield_copylayer', 'layer_' + nm, grid, srcname1='mask', dstname1=nm)

    # --- hills
    mounds = points_node(node, 'hills', [(x, 0, z, h, r) for x, z, h, r in L.MOUNDS], ['h', 'r'])
    shape = node('volumewrangle', 'raise_hills', [grid, mounds])
    shape.parm('snippet').set('''// tsukiyama: soft hills with slightly irregular outlines
float h = ch("floor");
for (int i = 0; i < npoints(1); i++) {
    vector c = point(1, "P", i); float mh = point(1, "h", i), r = point(1, "r", i);
    float d = distance(set(@P.x, 0, @P.z), c) / r;
    d += 0.22 * (noise(@P * 0.33 + i * 7.1) - 0.5);
    float f = 1 - smooth(0, 1, d);
    h += mh * f * f;
}
f@height = h;''')
    add_chans(shape, dict(floor=0.17))
    und = node('heightfield_noise', 'undulation', shape, combine=1, amp=0.22, elementsize=7.0, basis='simplex', fractal='fBm', oct=3, rough=0.45)
    fine = node('heightfield_noise', 'lumps', und, combine=1, amp=0.045, elementsize=0.9, basis='simplex', fractal='fBm', oct=4, rough=0.55)

    # --- stream channel: bed heights come from the curve, banks blend back to the hill
    stream_c = polyline_node(node, 'stream_centreline', [(x, y, z) for x, y, z in L.STREAM])
    stream_r = node('resample', 'stream_resample', stream_c, length=0.08)
    stream_f = wrangle(node, 'stream_flatten', stream_r, 'f@bed = @P.y; @P.y = 0;')
    pools = points_node(node, 'stream_pools', [(x, 0, z, r, e) for x, z, r, e in L.STREAM_POOLS], ['r', 'extra'])
    carve_s = node('volumewrangle', 'carve_stream', [fine, stream_f, pools])
    carve_s.parm('snippet').set('''// The stream: a channel deep enough to hold its water, with a level floor that follows the curve (the cascades are the
// steep steps in it), a deeper pool below each cascade, and banks that blend back into the hill.
vector q = set(@P.x, 0, @P.z); int prim; vector uv;
float d = xyzdist(1, q, prim, uv);
float bed = primuv(1, "bed", prim, uv);
float w = ch("width") * 0.5 * (0.85 + 0.5 * noise(q * 0.9 + 4.0));
float chan = bed - ch("depth") * (1 - smooth(0.45 * w, 1.15 * w, d)) + 0.02 * (noise(q * 5.0) - 0.5);
for (int i = 0; i < npoints(2); i++) {
    vector c = point(2, "P", i); float r = point(2, "r", i), ex = point(2, "extra", i);
    chan -= ex * (1 - smooth(0.4 * r, r, distance(q, c)));
}
float around = lerp(max(f@height, bed + 0.28), f@height, smooth(w + 0.5, w + 1.8, d));
f@height = lerp(chan, around, smooth(w * 0.9, w + 0.75, d));
f@stream = d;
// The waterfall. Behind the lip: a small level basin among the rocks where the water wells up, open toward the lip.
// In front of it: the hill is cut straight down to the plunge pool (the water-falling stone stands in that cut).
vector L = set(ch("lipx"), 0, ch("lipz")), D = normalize(set(ch("dirx"), 0, ch("dirz"))), S = set(-D.z, 0, D.x);
float s = dot(q - L, D), t = dot(q - L, S);
float bowl = 1 - smooth(ch("spring_r") * 0.7, ch("spring_r") * 1.25, distance(q, set(ch("springx"), 0, ch("springz"))));
float way = (1 - smooth(0.20, 0.38, abs(t))) * smooth(-1.05, -0.85, s) * (1 - smooth(-0.04, 0.0, s));
f@height = lerp(f@height, min(f@height, ch("spring_level")), max(bowl, way));
if (s > 0) {
    float dp = distance(q, set(ch("poolx"), 0, ch("poolz"))), pr = ch("pool_r");
    float bowl2 = lerp(ch("pool_bed"), ch("sill"), smooth(0.35 * pr, pr, dp)) + 1.8 * max(dp - pr, 0) + 0.02 * (noise(q * 6.0) - 0.5);
    f@height = min(f@height, bowl2);
}''')
    F = L.FALL
    add_chans(carve_s, dict(width=L.STREAM_WIDTH, depth=L.STREAM_DEPTH, lipx=F['lip'][0], lipz=F['lip'][2], dirx=F['dir'][0], dirz=F['dir'][1],
                            springx=F['spring'][0], springz=F['spring'][1], spring_r=F['spring_r'], spring_level=F['spring_level'],
                            poolx=F['pool'][0], poolz=F['pool'][1], pool_r=F['pool_r'], pool_bed=F['pool_bed'], sill=F['sill']))

    # --- pond basin
    pond_pts = polyline_node(node, 'pond_outline_points', [(x, 0, z) for x, z in L.POND], closed=True)
    pond_sub = node('resample', 'pond_outline_smooth', pond_pts, length=0.12, treatpolysas=2)     # as a subdivision curve
    pond_curve = wrangle(node, 'pond_shoreline', pond_sub, '''// the same loop as an open curve, so distances are to the shoreline and not to the filled shape
int pts[] = primpoints(0, 0); append(pts, pts[0]);
addprim(0, "polyline", pts); removeprim(0, 0, 0);''', cls='detail')
    carve_p = node('volumewrangle', 'carve_pond', [carve_s, pond_sub, pond_curve])
    carve_p.parm('snippet').set('''// signed distance to the shoreline (negative in the water), then a bank / shelf / bowl profile
vector q = set(@P.x, 0, @P.z); int prim; vector uv;
float d = xyzdist(2, q, prim, uv);
vector hp; float hu, hv;
int inside = intersect(1, q + {0, 5, 0}, {0, -10, 0}, hp, hu, hv) >= 0;
float sd = (inside ? -d : d) + 0.16 * (noise(q * 1.1 + 3.3) - 0.5) + 0.05 * (noise(q * 4.0 + 9.0) - 0.5);
f@shore = sd;
float depth = ch("depth");
if (sd < 0) {
    float bed = 0.02 - 0.15 * smooth(0, 0.4, -sd) - (depth - 0.13) * smooth(0.45, 2.9, -sd);
    f@height = bed + 0.035 * (noise(q * 2.2 + 1.0) - 0.5) * smooth(0.2, 1.0, -sd);
} else {
    float bank = 0.02 + 0.12 * smooth(0, 0.4, sd) + 0.02 * (noise(q * 3.0) - 0.5);
    float keep = smooth(0.25, 1.9, sd);
    // the stream runs into the pond: keep its channel where it is lower than the bank
    f@height = min(lerp(bank, f@height, keep), f@stream < 0.9 ? max(f@height, 0.02) : 1e9);
}''')
    add_chans(carve_p, dict(depth=L.POND_DEPTH))

    # --- gravel court, beach, paths
    C = L.COURT
    islands = points_node(node, 'court_islands', [(x, 0, z, r) for x, z, r in L.COURT_ISLANDS], ['r'])
    paths = []
    for nm, pts in (('path_main', L.PATH_MAIN), ('path_far', L.PATH_FAR), ('path_beach', L.PATH_BEACH)):
        paths.append(polyline_node(node, nm, [(x, 0, z) for x, z in pts]))
    path_m = node('merge', 'paths', paths)
    path_s = node('resample', 'paths_smooth', path_m, length=0.1)
    path_s.parm('treatpolysas').set(2)   # subdivision curves
    masks = node('volumewrangle', 'paint_masks', [carve_p, islands, path_s])
    masks.parm('snippet').set('''// what covers the ground where
vector q = set(@P.x, 0, @P.z);
// raked gravel court: a rounded rectangle, level, with mossy islands around its rocks
vector2 c = set((ch("cx0") + ch("cx1")) / 2, (ch("cz0") + ch("cz1")) / 2), e = set((ch("cx1") - ch("cx0")) / 2, (ch("cz1") - ch("cz0")) / 2) - ch("round");
vector2 dq = abs(set(q.x, q.z) - c) - e;
float sdc = length(max(dq, 0)) + min(max(dq.x, dq.y), 0) - ch("round") + 0.25 * (noise(q * 0.7 + 2.0) - 0.5);
float court = 1 - smooth(-0.08, 0.08, sdc);
float isl = 0;
for (int i = 0; i < npoints(1); i++) {
    vector p = point(1, "P", i); float r = point(1, "r", i);
    float di = distance(q, p) - r - 0.12 * (noise(q * 2.0 + i * 3.0) - 0.5);
    isl = max(isl, 1 - smooth(-0.05, 0.1, di));
    f@height += 0.16 * (1 - smooth(-r, 0.15, di)) * court;          // the islands are low mossy swellings
}
f@height = lerp(f@height, ch("court_level") + isl * (f@height - ch("court_level")), court * (1 - isl) + court * isl * 0.0);
f@court = court * (1 - isl);
// pebble beach on the south shore and under the shallows there, plus the stream bed
float bd = distance(q, set(ch("bx"), 0, ch("bz")));
float beach = (1 - smooth(ch("br") * 0.55, ch("br"), bd + 0.8 * (noise(q * 0.8 + 5.0) - 0.5))) * (1 - smooth(0.7, 1.6, f@shore)) * smooth(-2.2, -0.9, f@shore);
float sbed = (1 - smooth(0.3, 0.75, f@stream)) * smooth(-0.6, 0.1, f@shore);
f@beach = max(beach, sbed);
// trodden paths under the stepping stones
int prim; vector uv;
float pd = xyzdist(2, q, prim, uv);
f@path = (1 - smooth(0.32, 0.7, pd + 0.2 * (noise(q * 1.7) - 0.5))) * (1 - court) * smooth(0.1, 0.5, f@shore);
f@height -= 0.02 * f@path;''')
    add_chans(masks, dict(cx0=C['xmin'], cx1=C['xmax'], cz0=C['zmin'], cz1=C['zmax'], round=C['round'], court_level=0.175,
                          bx=L.BEACH['x'], bz=L.BEACH['z'], br=L.BEACH['r']))
    cushions = node('volumewrangle', 'moss_cushions', masks)
    cushions.parm('snippet').set('''// moss grows in cushions: soft mounds a hand or two across, only where moss covers the ground
vector q = set(@P.x, 0, @P.z);
float moss = (1 - f@court) * (1 - f@beach) * (1 - f@path) * smooth(0.25, 0.9, f@shore) * (1 - smooth(0.6, 0.2, f@stream) * 0.0);
vector jit; int seed;
float d1, d2; vector p1, p2;
vnoise(q * ch("freq"), set(0.9, 0.9, 0.9), seed, d1, d2, p1, p2);                 // cellular: each cell is a cushion
float dome = smooth(0.0, 0.55, d2 - d1);                                           // 0 in the seams between cushions, 1 on their crowns
f@height += moss * (dome * ch("height") + (noise(q * 9.0) - 0.5) * 0.012);''')
    add_chans(cushions, dict(freq=1.6, height=0.055))
    out = node('null', 'OUT_terrain', cushions)

    finish(geo, out, [(grid, (0.35, 0.35, 0.4)), (carve_s, (0.2, 0.5, 0.85)), (carve_p, (0.2, 0.5, 0.85)), (masks, (0.3, 0.6, 0.3)),
                      (out, (0.2, 0.7, 0.3))],
           'The ground of the garden.\nhills -> undulation -> stream channel -> pond basin -> gravel court -> masks.\n'
           'Layers: height, shore (signed distance to the shoreline), stream, court, beach, path.\nBuilt by pipeline/houdini/garden_terrain.py')

    # ------------------------------------------------------------------ cook + bake
    g = cook(out, 'terrain')
    Lyr, vol = layers(g)
    for k, a in Lyr.items(): log('  layer %-8s %s min %.3f max %.3f' % (k, a.shape, a.min(), a.max()))
    p00, p10, p01 = vol.indexToPos((0, 0, 0)), vol.indexToPos((1, 0, 0)), vol.indexToPos((0, 1, 0))
    log('voxel(0,0) at', p00, '+i', p10 - p00, '+j', p01 - p00)
    g.saveToFile(cache_path('terrain.bgeo.sc'))
    np.savez_compressed(cache_path('terrain.npz'), **Lyr)

    H = Lyr['height']; N = H.shape[0]
    hmin, hmax = float(H.min()) - 0.01, float(H.max()) + 0.01
    ((H - hmin) / (hmax - hmin) * 65535 + 0.5).astype('<u2').tofile(os.path.join(OUT, 'height.bin'))
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    half = lambda a: a.reshape(N // 2, 2, N // 2, 2).mean((1, 3))                # the masks are soft: half resolution is plenty
    np.stack([u8(half(Lyr['court'])), u8(half(Lyr['beach'])), u8(half(Lyr['path'])), u8(half(Lyr['shore']) / 8.0 + 0.5)], -1).tofile(os.path.join(OUT, 'masks.bin'))

    for old_pack in ('stream_water', 'waterfall'): drop_pack(old_pack)              # the stream's surface now comes from the stream stage (a solve over the real bed)

    # ---- the pond's slow current: water enters at the stream mouth and leaves by the far (west) bay. Potential flow on the
    # pond's cells (walls = banks): relax Laplace's equation, then the current is the downhill direction of the potential.
    FN = 256; step = N // FN
    wet = (Lyr['shore'][::step, ::step] < -0.05)
    cx = (np.arange(FN) + 0.5) * (L.SIZE / FN) - L.SIZE / 2; X, Z = np.meshgrid(cx, cx)
    src = wet & (np.hypot(X - L.STREAM[-1][0], Z - L.STREAM[-1][2]) < 0.9); snk = wet & (np.hypot(X + 7.0, Z + 0.9) < 0.9)
    phi = np.zeros((FN, FN), np.float32); phi[src] = 1.0
    for it in range(6000):
        pad = np.pad(phi, 1, mode='edge'); wp = np.pad(wet, 1, mode='constant')
        nb = [(pad[1:-1, :-2], wp[1:-1, :-2]), (pad[1:-1, 2:], wp[1:-1, 2:]), (pad[:-2, 1:-1], wp[:-2, 1:-1]), (pad[2:, 1:-1], wp[2:, 1:-1])]
        acc = sum(np.where(w, v, phi) for v, w in nb)                 # a bank reflects: use the cell's own value there
        phi = np.where(wet, acc / 4, 0.0).astype(np.float32); phi[src] = 1.0; phi[snk] = 0.0
    gz, gx = np.gradient(phi, L.SIZE / FN)
    vx, vz = -gx * wet, -gz * wet; sp = np.hypot(vx, vz); ref = float(np.percentile(sp[wet], 92)) + 1e-9
    k = np.minimum(1.0, sp / ref) ** 0.6 / (sp + 1e-9)                # soften the range: fast at the mouth, never zero in the bays
    vx, vz = vx * k, vz * k
    flow8 = np.stack([vx * 0.5 + 0.5, vz * 0.5 + 0.5], -1); (np.clip(flow8, 0, 1) * 255 + 0.5).astype(np.uint8).tofile(os.path.join(OUT, 'flow.bin'))
    manifest('flow', dict(file='flow.bin', res=FN, speed=0.045, note='rg8: direction * strength (0..1) of the pond current, x and z, over the whole height field; multiply by speed for m/s'))
    log('pond current solved: %d wet cells, mean strength %.2f' % (int(wet.sum()), float(np.hypot(vx, vz)[wet].mean())))

    meta = dict(size=L.SIZE, res=N, mask_res=N // 2, hmin=hmin, hmax=hmax, water=L.WATER,
                layout='row = +z, col = +x; world x,z in [-size/2, size/2]',
                files=dict(height='height.bin uint16 res^2', masks='masks.bin rgba8 mask_res^2: court, beach, path, shore distance ((v - 0.5) * 8 metres, negative in the water)'),
                houdini=hou.applicationVersionString())
    json.dump(meta, open(cache_path('terrain_meta.json'), 'w'), indent=1)
    manifest('terrain', meta)
    manifest('layout', dict(garden=L.GARDEN, court=L.COURT, court_islands=L.COURT_ISLANDS, beach=L.BEACH, bridge=L.BRIDGE, lantern=L.LANTERN, basin=L.BASIN,
                            deer_scarer=L.DEER_SCARER, veranda=L.VERANDA, fall=L.FALL, stream=L.STREAM, stream_sound=L.STREAM[len(L.STREAM) // 2], maple_a=L.MAPLE_A, maple_b=L.MAPLE_B, pine=L.PINE,
                            cherry=dict(x=L.CHERRY['x'], z=L.CHERRY['z']), azaleas=L.AZALEAS))

    # preview: top-down shade with water and masks tinted
    dx = L.SIZE / N
    gj, gi = np.gradient(H, dx)
    nrm = np.stack([-gi, -gj, np.ones_like(H)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    sun = np.array([-0.5, -0.6, 0.62]); sun /= np.linalg.norm(sun)
    shade = np.clip(nrm @ sun, 0, 1)[..., None]
    col = np.array([0.30, 0.42, 0.18]) * np.ones((N, N, 3))
    for k, c in (('court', (0.78, 0.76, 0.70)), ('beach', (0.5, 0.48, 0.45)), ('path', (0.42, 0.34, 0.25))):
        m = Lyr[k][..., None]; col = col * (1 - m) + np.array(c) * m
    col = col * (0.35 + 0.75 * shade)
    wet = (H < L.WATER)[..., None]; depth = np.clip(-H / L.POND_DEPTH, 0, 1)[..., None]
    col = np.where(wet, col * (1 - 0.7 * depth) + np.array([0.05, 0.22, 0.25]) * (0.3 + 0.7 * depth), col)
    from PIL import Image
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(cache_path('preview_terrain.png'))
    save_png(H, 'preview_height.png')
    log('terrain baked: height %.2f..%.2f' % (hmin, hmax))
    return meta
