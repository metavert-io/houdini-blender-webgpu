# Eroded world — Houdini side.  Run:  tools/hy pipeline/houdini/erosion.py [--preview]
#
# Builds a HeightField network (noise -> island falloff -> distort -> terrace -> HeightField Erode
# -> HeightField Flow Field -> feature masks), cooks it, bakes the layers to web/public/data/erosion/
# and saves hip/erosion.hip.   --preview cooks at 1024^2 and only writes preview PNGs to cache/erosion/.
import hou, sys, os, json, time
import numpy as np
np.seterr(all='ignore')
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(ROOT, 'web/public/data/erosion')
CACHE = os.path.join(ROOT, 'cache/erosion')
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
PREVIEW = '--preview' in sys.argv
REBAKE = '--rebake' in sys.argv      # skip the cook, bake again from cache/erosion/raw_layers.npz

SIZE = 8192.0                      # metres, square
RES = 1024                         # erosion grid; the fine pass and the bake run at 2x (2048)
SEA = 0.0                          # lake / sea level (world height in metres)
SNOWLINE = 760.0
T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)

# ------------------------------------------------------------------ network
hou.hipFile.clear(suppress_save_prompt=True)
geo = hou.node('/obj').createNode('geo', 'eroded_world')

def node(type_, name, inp=None, **parms):
    n = geo.createNode(type_, name)
    if inp is not None:
        for i, s in enumerate(inp if isinstance(inp, (list, tuple)) else [inp]):
            if s is not None: n.setInput(i, s)
    for k, v in parms.items():
        p = n.parm(k) or n.parmTuple(k)
        if p is None: raise RuntimeError('%s has no parm %s' % (type_, k))
        p.set(v)
    return n

grid = node('heightfield', 'terrain_grid', sizex=SIZE, sizey=SIZE, gridspacing=SIZE / RES)

# Large landmasses, then ridged mountain chains on top.
continents = node('heightfield_noise', 'continental_noise', grid, combine=0, amp=5200, elementsize=5200,
                  basis='sparse', fractal='hmfT', oct=5, rough=0.42, offsetx=310, offsetz=-1240, centernoise=1)
ridges = node('heightfield_noise', 'ridge_noise', continents, combine=1, amp=2600, elementsize=2300,
              basis='simplex', fractal='hmfT', oct=9, rough=0.52, lac=2.02, fold=1, offsetx=77, offsetz=913,
              dogwarp=1, gflow=0.35)

# Sink the borders under the sea so the world reads as a mountainous island, lift the interior.
falloff = node('volumewrangle', 'island_falloff', ridges)
falloff.parm('snippet').set('''// radial falloff: edges sink below sea level, interior is lifted
vector2 q = set(@P.x, @P.z) / ch("half_size");
float r = length(q * set(1.0, 1.12));
float wob = 0.16 * noise(@P * 0.00045 + 11.3) + 0.08 * noise(@P * 0.0013 + 4.1);
float land = 1.0 - smooth(0.60, 1.10, r + wob);
float hn = f@height > 0 ? f@height : f@height * 0.35;          // soften the deepest noise troughs
float h_land = 240.0 + 300.0 * land + hn * 0.66;                // broad dome so valleys drain to the coast
f@height = lerp(-300.0, h_land, land);''')
ptg = falloff.parmTemplateGroup()
ptg.append(hou.FloatParmTemplate('half_size', 'Half Size', 1, default_value=(SIZE / 2,)))
falloff.setParmTemplateGroup(ptg)

warp = node('heightfield_distort', 'warp_ridges', falloff, noisetype=0, amp=130, element_size=900, rough=0.5, maxoctave=5, steps=2)

# Hard rock bands in the upper slopes (kept subtle; erosion chews through them).
strata = node('heightfield_terrace::2.0', 'rock_strata', warp, minheight=250, maxheight=1500,
              terrace_max_step_size=85, smoothedges=0.9, terrace_fade=0.5)

strata_mix = node('heightfield_layer', 'soften_strata', [warp, strata], mode=7, blend=0.25, layer='height')

# Hydraulic + thermal erosion (HeightField Erode 2.0: rain -> water flow carves bed and banks, thermal
# weathering cuts cliffs back to the cut angle, loose debris settles at the repose angle; sediment drops in fans).
erode = node('heightfield_erode::2.0', 'erode_hydraulic_thermal', strata_mix, dofreeze=1, dovisualize=0)
# Double the resolution and erode again briefly: fine gullies on the slopes, crisp ridgelines.
upres = node('heightfield_resample', 'upres_x2', erode, resscale=1.0 if PREVIEW else 2.0, filter='catrom')
detail = node('heightfield_erode::2.0', 'erode_fine_gullies', upres, dofreeze=1, dovisualize=0)

# Clean river network for the browser: rain + slump on the final height.
flow = node('heightfield_flowfield', 'river_flow', detail, waterlayer='rain')

# Feature masks, each copied to its own named layer.
slope_m = node('heightfield_maskbyfeature', 'mask_slope', flow, min_slopeangle=0, max_slopeangle=75, smooth_radius=0.5)
slope_m.parm('sloperamp').set(hou.Ramp((hou.rampBasis.Linear,) * 2, (0, 1), (0, 1)))
slope_c = node('heightfield_copylayer', 'layer_slope', slope_m, srcname1='mask', dstname1='slope')
snow_m = node('heightfield_maskbyfeature', 'mask_snow', slope_c, maskbyslope=1, min_slopeangle=0, max_slopeangle=52,
              maskbyheight=1, minheight=SNOWLINE - 180, maxheight=SNOWLINE + 240)
snow_m.parm('sloperamp').set(hou.Ramp((hou.rampBasis.Linear,) * 3, (0, 0.7, 1), (1, 1, 0)))
snow_m.parm('heightramp').set(hou.Ramp((hou.rampBasis.Linear,) * 2, (0, 1), (0, 1)))
snow_c = node('heightfield_copylayer', 'layer_snow', snow_m, srcname1='mask', dstname1='snow')
occ_m = node('heightfield_maskbyocclusion', 'mask_occlusion', snow_c, viewdistance=600, numsearches=16)
occ_c = node('heightfield_copylayer', 'layer_occlusion', occ_m, srcname1='mask', dstname1='occlusion')
water_m = node('heightfield_maskbyfeature', 'mask_sea', occ_c, maskbyslope=0, maskbyheight=1, minheight=SEA - 0.8, maxheight=SEA + 0.3)
water_m.parm('heightramp').set(hou.Ramp((hou.rampBasis.Linear,) * 2, (0, 1), (1, 0)))
water_c = node('heightfield_copylayer', 'layer_sea', water_m, srcname1='mask', dstname1='sea')
out = node('null', 'OUT_terrain', water_c)
out.setDisplayFlag(True); out.setRenderFlag(True)

# --- erosion settings (tuned by looking at cache/erosion/preview_*.png)
ERODE_FRAMES = 60 if PREVIEW else 100
erode.setParms(dict(freezeframe=ERODE_FRAMES, globalerosionrate=1.0, hydro_erosionrate=0.5, hydro_bankangle=62, rain_amount=0.28,
                    thermal_erosionrate=0.035, thermal_cutangle=38, debris_reposeangle=18, seed=2042))
DETAIL_FRAMES = 10 if PREVIEW else 22
detail.setParms(dict(freezeframe=DETAIL_FRAMES, globalerosionrate=1.0, hydro_erosionrate=0.5, hydro_bankangle=66, rain_amount=0.22, rain_density=0.06,
                     thermal_erosionrate=0.02, thermal_cutangle=40, debris_reposeangle=20, seed=77))
flow.setParms(dict(slumpmode=1, rainamount=0.4, raindensity=0.08, iterations=700, smoothiterations=1, domask=0, doheight=0))

for n, c in ((grid, (0.35, 0.35, 0.4)), (continents, (0.55, 0.45, 0.3)), (ridges, (0.55, 0.45, 0.3)), (erode, (0.8, 0.35, 0.2)), (detail, (0.8, 0.35, 0.2)), (flow, (0.2, 0.5, 0.85)), (out, (0.2, 0.7, 0.3))):
    n.setColor(hou.Color(c))
geo.layoutChildren()
notes = geo.createStickyNote('about')
notes.setText('Eroded world\nnoise -> island falloff -> distort -> terrace -> HeightField Erode (hydraulic+thermal)\n'
              '-> HeightField Flow Field -> masks (slope, snow, occlusion, sea).\nBaked by pipeline/houdini/erosion.py')
notes.setSize(hou.Vector2(7, 1.6)); notes.setPosition(grid.position() + hou.Vector2(3, 0.2))

# ------------------------------------------------------------------ cook
def layers(n):
    g = n.geometry(); d = {}
    for p in g.prims():
        if not isinstance(p, hou.Volume): continue
        r = p.resolution()
        d[p.attribValue('name')] = np.asarray(p.allVoxels(), dtype=np.float32).reshape(r[1], r[0]).T.copy()   # -> [z][x]
    return d, g

def hrange(n):
    a = layers(n)[0]['height']; return 'height %.0f..%.0f' % (a.min(), a.max())
RAW = os.path.join(CACHE, 'raw_layers.npz')
if REBAKE:
    L = dict(np.load(RAW))
else:
    for n in (continents, ridges, falloff, warp, strata): log('  ', n.name(), hrange(n))
    for n in (strata_mix, erode, detail, flow, out):
        t = time.time(); n.cook(force=True)
        log('cooked', n.name(), '%.1fs' % (time.time() - t), 'errors', n.errors(), 'warnings', n.warnings())
    L, g = layers(out)
    for k, a in L.items(): log('  layer %-10s %s min %.3f max %.3f mean %.3f' % (k, a.shape, a.min(), a.max(), a.mean()))
    hv = [p for p in g.prims() if p.attribValue('name') == 'height'][0]
    p00, p10, p01 = hv.indexToPos((0, 0, 0)), hv.indexToPos((1, 0, 0)), hv.indexToPos((0, 1, 0))
    log('voxel (0,0)', p00, ' +i', p10 - p00, ' +j', p01 - p00)
    if not PREVIEW: np.savez(RAW, **L)

if not PREVIEW and not REBAKE:
    hou.hipFile.save(os.path.join(ROOT, 'hip/erosion.hip'))
    log('saved hip/erosion.hip')

# ------------------------------------------------------------------ previews
def png(a, name, lo=None, hi=None, gamma=1.0):
    lo = float(a.min()) if lo is None else lo; hi = float(a.max()) if hi is None else hi
    Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) ** gamma * 255).astype(np.uint8)).save(os.path.join(CACHE, name))

H = L['height']; dx = SIZE / H.shape[0]
gj, gi = np.gradient(H, dx)
nrm = np.stack([-gi, -gj, np.ones_like(H)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
sun = np.array([-0.75, -0.45, 0.42]); sun /= np.linalg.norm(sun)
shade = np.clip(nrm @ sun, 0, 1) * 0.9 + 0.1 * nrm[..., 2]
col = np.stack([shade] * 3, -1) * np.array([1.0, 0.93, 0.82])
col[H < SEA] = col[H < SEA] * 0.25 + np.array([0.05, 0.16, 0.25])
fl = np.clip(L['flow'] / (np.percentile(L['flow'], 99.7) + 1e-6), 0, 1)[..., None] ** 0.7
col = col * (1 - fl * 0.8) + fl * 0.8 * np.array([0.3, 0.75, 1.0])
Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(os.path.join(CACHE, 'preview_shade.png'))
png(H, 'preview_height.png')
png(L['flow'], 'preview_flow.png', 0, float(np.percentile(L['flow'], 99.7)), 0.5)
png(L['sediment'], 'preview_sediment.png', 0, float(np.percentile(L['sediment'], 99.7)), 0.6)
png(L['debris'], 'preview_debris.png', 0, float(np.percentile(L['debris'], 99.7)), 0.6)
for k in ('slope', 'snow', 'occlusion', 'sea', 'water'):
    if k in L: png(L[k], 'preview_%s.png' % k, 0, max(1e-6, float(np.percentile(L[k], 99.9))))
log('previews written; height range', H.min(), H.max(), 'land fraction', float((H > SEA).mean()))
if PREVIEW: sys.exit(0)

# ------------------------------------------------------------------ bake for the browser
def blur(a, n=1):
    for _ in range(n):
        a = (np.roll(a, 1, 0) + np.roll(a, -1, 0) + 2 * a) / 4; a = (np.roll(a, 1, 1) + np.roll(a, -1, 1) + 2 * a) / 4
    return a
def half(a): return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
def u8(a): return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
def norm2(x, y):
    m = np.sqrt(x * x + y * y) + 1e-12; return x / m, y / m, m
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

N = H.shape[0]
hmin, hmax = float(H.min()), float(H.max())
((H - hmin) / (hmax - hmin) * 65535 + 0.5).astype('<u2').tofile(os.path.join(OUT, 'height.bin'))

debris = np.clip(L['debris'], 0, None); sediment = np.clip(L['sediment'], 0, None)
dmax, smax = float(np.percentile(debris, 99.8)), float(np.percentile(sediment, 99.8))
masksA = np.stack([u8(L['slope']), u8((debris / dmax) ** 0.5), u8((sediment / smax) ** 0.5), u8(L['snow'])], -1)
masksA.tofile(os.path.join(OUT, 'masks_a.bin'))

# flow accumulation -> 0..1 (log), carved depth (bedrock - height), lake depth from the erosion water layer
F = L['flow']; f0 = float(np.percentile(F, 60)) + 1e-6; fmax = float(np.percentile(F, 99.97))
acc = np.clip(np.log1p(F / f0) / np.log1p(fmax / f0), 0, 1)
carve = np.clip((L['bedrock'] - H) / 120.0, 0, 1) if 'bedrock' in L and L['bedrock'].shape == H.shape else np.zeros_like(H)
water = np.clip(L.get('water', np.zeros_like(H)), 0, None)
pool = sstep(1.2, 3.5, water).astype(np.float32) * (H > SEA + 3)
edge = np.zeros_like(pool); edge[24:-24, 24:-24] = 1; pool *= edge                      # nothing pools on the map border
lake = sstep(0.0, 1.0, blur(pool, 3) * 1.6 - 0.3)
# lake surface height = terrain + pooled water, spread a little past the shore so the mesh meets the banks cleanly
wsum, wsurf = blur(pool, 8), blur(pool * (H + water), 8)
lake_level = np.where(wsum > 1e-3, wsurf / np.maximum(wsum, 1e-3), hmin)
((half(lake_level) - hmin) / (hmax - hmin) * 65535 + 0.5).clip(0, 65535).astype('<u2').tofile(os.path.join(OUT, 'lake_level.bin'))
lake_ext = sstep(0.02, 0.2, half(wsum))
masksB = np.stack([u8(half(acc)), u8(half(L['occlusion'])), u8(half(carve)), u8(lake_ext)], -1)
masksB.tofile(os.path.join(OUT, 'masks_b.bin'))

# 2D flow-direction field for the particles (1024^2): Houdini's flowdir where water actually ran,
# plain downhill elsewhere, plus a pull toward the nearest channel so drops gather into the rivers.
Hs = blur(H, 2); gz, gx = np.gradient(Hs, SIZE / N)
dgx, dgz, gm = norm2(-gx, -gz)
fx, fz = L['flowdir.x'], L['flowdir.z']
hfx, hfz, fm = norm2(blur(fx, 1), blur(fz, 1))
agree = float(np.average(hfx * dgx + hfz * dgz, weights=fm))
log('flowdir vs downhill agreement (1 = same direction): %.3f' % agree)
if agree < 0: hfx, hfz = -hfx, -hfz
w = sstep(0.15, 0.6, acc)
la = blur(acc, 6); cz, cx = np.gradient(la); ccx, ccz, cm = norm2(cx, cz); pull = np.clip(cm * 60, 0, 1) * (1 - w)
dx_, dz_, _ = norm2(w * hfx + (1 - w) * dgx + 0.7 * pull * ccx, w * hfz + (1 - w) * dgz + 0.7 * pull * ccz)
dx_, dz_, _ = norm2(half(dx_), half(dz_))
sea = L['sea']                                                      # Houdini's mask-by-height at the water line
wat = np.maximum(half(sea), sstep(0.1, 0.4, half(wsum)))          # where the rain fades out: sea and lakes
flowtex = np.stack([u8(dx_ * 0.5 + 0.5), u8(dz_ * 0.5 + 0.5), u8(half(acc)), u8(wat)], -1)
flowtex.tofile(os.path.join(OUT, 'flow.bin'))

meta = dict(size=SIZE, res=N, sea=SEA, snowline=SNOWLINE, hmin=hmin, hmax=hmax, debris_max=dmax, sediment_max=smax,
            layout='row = +z, col = +x; world x,z in [-size/2, size/2]',
            files=dict(height='height.bin uint16 res^2', masks_a='masks_a.bin rgba8 res^2: slope(0..75deg), debris, sediment, snow',
                       masks_b='masks_b.bin rgba8 (res/2)^2: flow accumulation (log), occlusion, carve depth, lake extent',
                       lake_level='lake_level.bin uint16 (res/2)^2: lake surface height, same scale as height',
                       flow='flow.bin rgba8 (res/2)^2: dir.x, dir.z (0.5+0.5d), accumulation, water'),
            houdini=hou.applicationVersionString())
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
# full-res layers for the Blender side
np.savez_compressed(os.path.join(CACHE, 'layers.npz'), height=H, slope=L['slope'], snow=L['snow'], debris=debris, sediment=sediment, acc=acc, lake=sstep(0.02, 0.2, wsum), occlusion=L['occlusion'])
png(lake, 'bake_lake.png', 0, 1); png(acc, 'bake_acc.png', 0, 1)
Image.fromarray(np.dstack([flowtex[..., 0], flowtex[..., 1], flowtex[..., 2]])).save(os.path.join(CACHE, 'bake_flow.png'))
log('baked', {f: os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)})
