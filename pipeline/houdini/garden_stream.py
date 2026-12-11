# Japanese garden — the stream's water, from the spring on the hill to the pond.
#
# The bed is everything the water can touch: the ground, the standing stones and every pebble where the Bullet solver
# left it. Houdini casts a ray down onto all of that for each cell of a fine grid over the stream. A shallow-water solver
# (the inertial scheme used for flood maps: gravity down the surface slope, Manning friction, flow kept from running
# faster than a wave could carry it) then lets a steady flow of water find its own way over that bed until nothing
# changes: where it runs, how deep, how fast, where it backs up into pools behind stones and where it breaks into white
# water. Foam is made where the water tumbles and carried downstream until it fades.
# The waterfall cannot be a height field (it leaves the rock), so its sheet is built from what crosses the lip: every
# cell of the lip throws its water out at its own speed and depth, and gravity draws the curve down to the pool.
#
# Writes: stream (the water surface: position, depth, velocity, foam), waterfall (the falling sheet), stream_map.bin
# (how wet the ground is, for the ground and the pebbles), and the measured lip and landing place of the fall.
import hou, os, math
import numpy as np
from garden_lib import *   # noqa: F401,F403
import garden_layout as L

G = 9.81


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def blur(a, n=1):
    for _ in range(n):
        p = np.pad(a, 1, mode='edge')
        a = (p[1:-1, 1:-1] * 4 + (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 2 + p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]) / 16.0
    return a


def solve(zb, src, pond, dx, seconds, manning=0.035, theta=0.8, froude=1.0):
    """Steady shallow-water flow over the bed zb (metres, [z][x]). src: water added per cell (m/s); pond: cells held at level 0.
    Returns depth h and the flow per unit width at cell centres (qx, qz)."""
    zb = zb.astype(np.float64); nzc, nxc = zb.shape
    h = np.zeros_like(zb); qx = np.zeros((nzc, nxc + 1)); qz = np.zeros((nzc + 1, nxc))
    zxm = np.maximum(zb[:, :-1], zb[:, 1:]); zzm = np.maximum(zb[:-1, :], zb[1:, :])
    n2 = manning * manning; t = 0.0; step = 0; dt = 0.002; inflow = float(src.sum()) * dx * dx; last = t
    pond_level = np.maximum(-zb, 0) * pond
    while t < seconds:
        if step % 20 == 0: dt = min(0.012, 0.5 * dx / math.sqrt(G * max(float(h[~pond].max()), 0.03)))
        eta = zb + h
        # flow across the faces between cells: gravity down the surface slope against friction
        hf = np.maximum(np.maximum(eta[:, :-1], eta[:, 1:]) - zxm, 0.0)
        q = qx[:, 1:-1]; qs = theta * q + (1 - theta) * 0.5 * (qx[:, :-2] + qx[:, 2:])
        qn = (qs - G * hf * dt * (eta[:, 1:] - eta[:, :-1]) / dx) / (1 + G * dt * n2 * np.abs(q) / np.maximum(hf, 1e-4) ** (7.0 / 3.0))
        qm = hf * np.sqrt(G * hf) * froude; qx[:, 1:-1] = np.clip(qn, -qm, qm)
        hf = np.maximum(np.maximum(eta[:-1, :], eta[1:, :]) - zzm, 0.0)
        q = qz[1:-1, :]; qs = theta * q + (1 - theta) * 0.5 * (qz[:-2, :] + qz[2:, :])
        qn = (qs - G * hf * dt * (eta[1:, :] - eta[:-1, :]) / dx) / (1 + G * dt * n2 * np.abs(q) / np.maximum(hf, 1e-4) ** (7.0 / 3.0))
        qm = hf * np.sqrt(G * hf) * froude; qz[1:-1, :] = np.clip(qn, -qm, qm)
        # no cell gives away more water than it holds
        out = np.maximum(qx[:, 1:], 0) + np.maximum(-qx[:, :-1], 0) + np.maximum(qz[1:, :], 0) + np.maximum(-qz[:-1, :], 0)
        f = np.minimum(1.0, h * dx / (dt * out + 1e-12))
        qx[:, 1:-1] *= np.where(qx[:, 1:-1] > 0, f[:, :-1], f[:, 1:]); qz[1:-1, :] *= np.where(qz[1:-1, :] > 0, f[:-1, :], f[1:, :])
        div = (qx[:, 1:] - qx[:, :-1] + qz[1:, :] - qz[:-1, :]) / dx
        h = np.maximum(h - dt * div + dt * src, 0.0)
        if step % 400 == 0 and t - last >= 0 :
            into_pond = float(-(div * pond).sum()) * dx * dx           # what the pond swallows = what arrives at the mouth
            log('     t %5.1f s  dt %.4f  deepest %.3f m  wet cells %d  reaching the pond %.1f of %.1f l/s'
                % (t, dt, float(h[~pond].max()), int((h > 0.003).sum() - pond.sum()), into_pond * 1000, inflow * 1000))
        h = np.where(pond, pond_level, h)
        t += dt; step += 1
    cx = 0.5 * (qx[:, 1:] + qx[:, :-1]); cz = 0.5 * (qz[1:, :] + qz[:-1, :])
    return h, cx, cz, step


def build(quick=False):
    geo = container('stream', (0.2, 0.5, 0.85)); node = maker(geo)
    F = L.FALL; DX = 0.03 if quick else 0.025
    xs = [p[0] for p in L.STREAM] + [F['spring'][0], F['lip'][0]]; zs = [p[2] for p in L.STREAM] + [F['spring'][1], F['lip'][2]]
    x0, x1, z0, z1 = min(xs) - 1.2, max(xs) + 1.2, min(zs) - 0.9, max(zs) + 0.8
    nx, nz = int(round((x1 - x0) / DX)), int(round((z1 - z0) / DX))

    # ---------------------------------------------------------------- the bed: ground, stones and pebbles
    terrain = node('file', 'terrain_layers', file=hip_rel('terrain.bgeo.sc'))
    stones = node('file', 'stones', file=hip_rel('stones.bgeo.sc'))
    pebbles = node('file', 'pebbles_at_rest', file=hip_rel('pebbles_rest.bgeo.sc'))
    solid = node('merge', 'stones_and_pebbles', [stones, pebbles])
    grid = node('grid', 'stream_cells', sizex=nx * DX, sizey=nz * DX, tx=x0 + nx * DX / 2, tz=z0 + nz * DX / 2, rows=nz, cols=nx)
    cells = node('add', 'cell_centres', grid, keep=1)
    bed = wrangle(node, 'bed_under_each_cell', [cells, terrain, solid], '''// what the water meets here: the ground, or the top of a stone or pebble lying on it
float ground = volumesample(1, "height", @P);
f@ground = ground; f@shore = volumesample(1, "shore", @P); f@centre = volumesample(1, "stream", @P);
vector hp; float hu, hv; float top = ground;
if (intersect(2, set(@P.x, 6, @P.z), {0, -12, 0}, hp, hu, hv) >= 0) top = max(top, hp.y);
@P.y = top;''')
    out_bed = node('null', 'OUT_bed', bed)
    gb = cook(out_bed, 'stream bed')
    pb = P(gb); ix = np.clip(np.rint((pb[:, 0] - x0) / DX - 0.5).astype(int), 0, nx - 1); iz = np.clip(np.rint((pb[:, 2] - z0) / DX - 0.5).astype(int), 0, nz - 1)
    def field(v):
        a = np.zeros((nz, nx), np.float64); a[iz, ix] = v; return a
    zb = field(pb[:, 1]); ground = field(pattr(gb, 'ground')); shore = field(pattr(gb, 'shore')); centre = field(pattr(gb, 'centre'))
    X = x0 + (np.arange(nx) + 0.5) * DX; Z = z0 + (np.arange(nz) + 0.5) * DX; XX, ZZ = np.meshgrid(X, Z)
    log('   bed: %d x %d cells of %.1f cm; stones or pebbles under %.0f%% of the channel' % (nx, nz, DX * 100, 100 * float(((zb - ground > 0.005) & (centre < 0.3)).mean() / max((centre < 0.3).mean(), 1e-9))))

    # ---------------------------------------------------------------- the solve
    pond = (shore < -0.03) & (ground < L.WATER) & (np.hypot(XX - L.STREAM[-1][0], ZZ - L.STREAM[-1][2]) < 3.5)
    spring = np.hypot(XX - F['spring'][0], ZZ - F['spring'][1]) < F['spring_r'] * 0.6
    src = np.where(spring, F['flow'] / (spring.sum() * DX * DX), 0.0)
    h, qx, qz, steps = solve(zb, src, pond, DX, seconds=36.0 if quick else 75.0)
    eta = zb + h; wet = (h > 0.003) & ~pond
    ux = qx / np.maximum(h, 0.006); uz = qz / np.maximum(h, 0.006)
    gz, gx = np.gradient(blur(np.where(wet, eta, zb), 1), DX); steep = np.hypot(gx, gz)
    # on the cascades real water runs faster than the solver lets it (it holds the flow at the speed of a wave): show that speed
    fast = 1 + np.clip(2.2 * (steep - 0.12), 0, 3.0)
    ux, uz = blur(ux * fast * wet, 2), blur(uz * fast * wet, 2); sp = np.hypot(ux, uz); k = np.minimum(1.0, 3.2 / np.maximum(sp, 1e-6)); ux *= k; uz *= k; sp *= k
    log('   solved in %d steps: %.1f m2 of water surface, mean depth %.1f cm, mean speed %.2f m/s, fastest %.2f m/s'
        % (steps, wet.sum() * DX * DX, 100 * float(h[wet].mean()), float(sp[wet].mean()), float(sp[wet].max())))

    # ---------------------------------------------------------------- the waterfall: what leaves the lip, drawn down by gravity
    D = np.array([F['dir'][0], F['dir'][1]]); D /= np.linalg.norm(D); S = np.array([-D[1], D[0]])
    lip = np.array([F['lip'][0], F['lip'][2]])
    s_c = (XX - lip[0]) * D[0] + (ZZ - lip[1]) * D[1]; t_c = (XX - lip[0]) * S[0] + (ZZ - lip[1]) * S[1]
    zone = (np.abs(t_c) < 0.75) & (s_c > -0.45) & (s_c < 1.0)
    pool_level = float(np.median(eta[wet & (np.hypot(XX - F['pool'][0], ZZ - F['pool'][1]) < 0.3)])) if (wet & (np.hypot(XX - F['pool'][0], ZZ - F['pool'][1]) < 0.3)).any() else F['sill'] + 0.05
    top_level = F['lip'][1]
    above = zone & wet & (eta > top_level - 0.06)                         # the water on top of the stone
    sheet = None; strands = []
    if above.any():
        for tb in np.arange(-0.75, 0.75, DX):                               # one strand of the sheet per cell across the lip
            m = above & (t_c >= tb) & (t_c < tb + DX)
            if not m.any(): continue
            j = np.argmax(np.where(m, s_c, -9)); c = np.unravel_index(j, m.shape)
            hh = float(h[c]); q = math.hypot(qx[c], qz[c])
            if hh < 0.004 or q < 2e-4: continue
            dirn = np.array([qx[c], qz[c]]) / max(q, 1e-9); dirn = dirn * 0.5 + D * 0.5; dirn /= np.linalg.norm(dirn)
            v0 = max(q / hh, 1.25 * math.sqrt(G * hh))
            strands.append(dict(t=float(t_c[c]), p=np.array([XX[c], eta[c], ZZ[c]]) + np.array([dirn[0], 0, dirn[1]]) * DX * 0.6, d=dirn, v=v0, h=hh, q=q))
    if len(strands) >= 3:
        M = 22; qref = max(np.percentile([s['q'] for s in strands], 80), 1e-6)
        Pv = []; Av = []
        for s in strands:
            tau_end = math.sqrt(max(2 * (s['p'][1] - pool_level + 0.03), 0.02) / G)
            for k in range(M + 1):
                tau = tau_end * k / M
                Pv.append([s['p'][0] + s['d'][0] * s['v'] * tau, s['p'][1] - 0.5 * G * tau * tau, s['p'][2] + s['d'][1] * s['v'] * tau])
                Av.append([tau, s['t'], min(s['q'] / qref, 1.5), s['h']])
        Pv = np.array(Pv, np.float32); Av = np.array(Av, np.float32); n = len(strands); idx = []
        for i in range(n - 1):
            if strands[i + 1]['t'] - strands[i]['t'] > DX * 2.5: continue     # a dry gap in the lip splits the sheet
            for k in range(M):
                a = i * (M + 1) + k; b = a + 1; c2 = a + M + 1; d2 = c2 + 1; idx += [a, c2, b, b, c2, d2]
        land = np.array([Pv[k * (M + 1) + M] for k in range(n)]); foot = land.mean(0); width = strands[-1]['t'] - strands[0]['t']
        sheet = dict(P=Pv, aux=Av, idx=np.array(idx, np.uint32))
        log('   waterfall: %d strands across %.2f m of lip, leaving at %.2f m/s and %.1f cm deep, falling %.2f m, landing %.2f m out'
            % (n, width, np.mean([s['v'] for s in strands]), 100 * np.mean([s['h'] for s in strands]), strands[0]['p'][1] - pool_level, float(np.hypot(foot[0] - lip[0], foot[2] - lip[1]))))
    else:
        foot = np.array([F['foot'][0], pool_level, F['foot'][2]]); land = foot[None]; width = 0.0
        log('   waterfall: no water crosses the lip (%d wet cells on the stone)' % int(above.sum()))
    # the water sliding down the face of the stone belongs to the sheet, not to the surface
    behind = zone & wet & (eta > pool_level + 0.05) & (s_c > -0.02) & ~above
    on_face = behind | (above & (steep > 1.2))

    # ---------------------------------------------------------------- foam: made where water tumbles, carried along, fading
    spg_z, spg_x = np.gradient(sp, DX)
    slowing = -(ux * spg_x + uz * spg_z)                                  # running into slower water: a hydraulic jump
    make = 1.5 * sstep(0.35, 1.1, steep) + 0.8 * sstep(0.8, 3.5, slowing) + 0.5 * sstep(0.035, 0.012, h) * sstep(0.3, 0.7, sp)
    plunge = np.zeros_like(h)
    for p in land: plunge = np.maximum(plunge, np.exp(-((XX - p[0]) ** 2 + (ZZ - p[2]) ** 2) / 0.10 ** 2))
    make = np.clip(make + 3.0 * plunge, 0, 3.0) * wet
    c = np.zeros_like(h); dtc = 0.4 * DX / max(float(sp.max()), 0.5)
    for _ in range(int(7.0 / dtc)):
        pc = np.pad(c, 1, mode='edge')
        dcx = np.where(ux > 0, c - pc[1:-1, :-2], pc[1:-1, 2:] - c) / DX; dcz = np.where(uz > 0, c - pc[:-2, 1:-1], pc[2:, 1:-1] - c) / DX
        c = np.clip(c + dtc * (-(ux * dcx + uz * dcz) + 5.0 * make * (1 - c) - c / 1.5), 0, 1) * wet
    foam = blur(c, 1)
    log('   foam on %.0f%% of the surface' % (100 * float((foam[wet] > 0.3).mean())))

    # ---------------------------------------------------------------- the surface mesh
    def grow(m):
        p = np.pad(m, 1); return p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    show = wet & ~on_face
    # the pond end: carry the surface a little way into the pond so the two waters meet without a seam
    mouth = pond & (np.hypot(XX - L.STREAM[-1][0], ZZ - L.STREAM[-1][2]) < 0.9)
    skirt = grow(show) & ~show & ~on_face
    pe = np.pad(np.where(show, eta, -1e9), 1, constant_values=-1e9)
    near = np.maximum.reduce([pe[1:-1, 1:-1], pe[:-2, 1:-1], pe[2:, 1:-1], pe[1:-1, :-2], pe[1:-1, 2:], pe[:-2, :-2], pe[:-2, 2:], pe[2:, :-2], pe[2:, 2:]])
    # the drawn surface is the solved one, eased over the cell-sized steps the pebbles leave in it
    ws = blur(show.astype(np.float64), 2); eta_s = np.where(ws > 1e-3, blur(np.where(show, eta, 0.0), 2) / np.maximum(ws, 1e-3), eta)
    eta_s = np.where(steep > 0.6, eta_s, 0.5 * (eta + eta_s))
    Y = np.where(show, eta_s, np.where(mouth, L.WATER, near - 0.012))      # just outside the water the surface dips under the bank
    keep = show | skirt
    vid = -np.ones((nz, nx), np.int64); vid[keep] = np.arange(int(keep.sum()))
    quad = keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1] & keep[1:, 1:] & (show[:-1, :-1] | show[:-1, 1:] | show[1:, :-1] | show[1:, 1:])
    a, b, c2, d2 = vid[:-1, :-1][quad], vid[:-1, 1:][quad], vid[1:, :-1][quad], vid[1:, 1:][quad]
    idx = np.stack([a, c2, b, b, c2, d2], 1).astype(np.uint32)
    Pw = np.stack([XX[keep], Y[keep], ZZ[keep]], 1).astype(np.float32)
    depth = np.where(show, h, 0.0)
    aux = np.stack([depth[keep], ux[keep], uz[keep], foam[keep]], 1).astype(np.float32)
    b1 = write_pack('stream', dict(P=Pw, aux=aux, idx=idx.ravel()), dict(kind='water', aux='depth (m), velocity x, velocity z (m/s), foam (0..1)', cell=DX))
    if sheet is not None: b2 = write_pack('waterfall', dict(P=sheet['P'], aux=sheet['aux'], idx=sheet['idx']), dict(kind='water', aux='seconds since leaving the lip, place across the lip (m), share of the flow, depth at the lip (m)', pool_level=pool_level))
    else: drop_pack('waterfall'); b2 = 0
    # how wet the ground is: depth of water, and a soft damp margin (for the ground's and the pebbles' colour)
    damp = blur((wet | pond).astype(np.float64), 3)
    sm = np.stack([np.clip(np.where(wet, h, 0) / 0.25, 0, 1), damp], -1)
    (np.clip(sm, 0, 1) * 255 + 0.5).astype(np.uint8).tofile(os.path.join(OUT, 'stream_map.bin'))
    manifest('stream', dict(map=dict(file='stream_map.bin', w=nx, h=nz, x0=x0, z0=z0, cell=DX, depth_max=0.25, note='rg8: water depth / depth_max, dampness 0..1'),
                            lip=[float(lip[0]), float(top_level), float(lip[1])], foot=[float(v) for v in foot], pool_level=pool_level, fall_width=float(width),
                            flow_litres=F['flow'] * 1000, surface_m2=float(wet.sum() * DX * DX)))
    np.savez_compressed(cache_path('stream.npz'), zb=zb, h=h, ux=ux, uz=uz, foam=foam, wet=wet, x0=x0, z0=z0, dx=DX)

    # the solved water back in the scene file: one point per wet cell with its depth, velocity and foam
    back = wrangle(node, 'solved_water', None, '// filled in by pipeline/houdini/garden_stream.py after the solve (see the stash below)', cls='detail')
    try:
        gw = hou.Geometry(); gw.addAttrib(hou.attribType.Point, 'depth', 0.0); gw.addAttrib(hou.attribType.Point, 'v', (0.0, 0.0, 0.0)); gw.addAttrib(hou.attribType.Point, 'foam', 0.0)
        pts = gw.createPoints([hou.Vector3(float(x), float(y), float(z)) for x, y, z in np.stack([XX[wet], eta[wet], ZZ[wet]], 1)])
        gw.setPointFloatAttribValues('depth', h[wet].astype(np.float32).tolist()); gw.setPointFloatAttribValues('foam', foam[wet].astype(np.float32).tolist())
        gw.setPointFloatAttribValues('v', np.stack([ux[wet], np.zeros(int(wet.sum())), uz[wet]], 1).astype(np.float32).ravel().tolist())
        st = node('stash', 'solved_water_points'); st.parm('stash').set(gw); back = st
    except Exception as ex: log('   (could not keep the solved points in the scene file: %s)' % ex)
    out = node('null', 'OUT_stream_water', back)
    finish(geo, out, [(out_bed, (0.45, 0.45, 0.48)), (out, (0.2, 0.5, 0.85))],
           'The stream.\\nbed = ground + stones + settled pebbles (a ray cast down per cell) -> shallow-water solve to a steady flow\\n'
           '-> depth, velocity and foam per cell; the waterfall sheet from what crosses the lip.\\nBuilt by pipeline/houdini/garden_stream.py')

    # ---------------------------------------------------------------- a picture to judge it by
    from PIL import Image
    gzb, gxb = np.gradient(zb, DX); nrm = np.stack([-gxb, -gzb, np.ones_like(zb)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    shade = np.clip(nrm @ (np.array([-0.5, -0.6, 0.62]) / 0.997), 0, 1)[..., None]
    img = np.array([0.50, 0.50, 0.46]) * (0.3 + 0.8 * shade) * np.ones((nz, nx, 3))
    wcol = np.stack([0.10 + 0.0 * h, 0.35 - 1.2 * np.clip(h, 0, 0.2), 0.55 + 0.0 * h], -1)
    wcol = wcol * (1 - foam[..., None]) + foam[..., None]
    al = (sstep(0.0, 0.01, h) * 0.8 * (wet | pond))[..., None]; img = img * (1 - al) + wcol * al
    img[on_face] = img[on_face] * 0.5 + np.array([0.9, 0.3, 0.2]) * 0.5
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((nx * 3, nz * 3), Image.NEAREST).save(cache_path('preview_stream.png'))
    log('   wrote stream %.2f MB (%d vertices, %d triangles), waterfall %.2f MB' % (b1 / 1e6, len(Pw), len(idx) * 2, b2 / 1e6))
