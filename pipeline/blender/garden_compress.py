# Japanese garden — last step for the textures: make the download smaller.
# Run:  tools/bl pipeline/blender/garden_compress.py [-- --only n|b]
# Normal maps do not need to be lossless. Every tex/*_n.png (tileable surfaces: normal x, y + roughness) and tex/*_b.png
# (foliage atlases: normal x, y + thickness) is rewritten as an RGB WebP at high quality, and the PNG moves to
# cache/garden/tex_src/ (so it is not served or published; the page loads the .webp). The *_a.png atlases stay as they are:
# they carry data under transparent texels that a lossy codec would destroy. Rerun after garden_atlas.py / garden_textures.py.
import bpy, os, sys, shutil
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
TEX = os.path.join(ROOT, 'web/public/data/garden/tex'); SRC = os.path.join(ROOT, 'cache/garden/tex_src'); os.makedirs(SRC, exist_ok=True)
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
only = ARGS[ARGS.index('--only') + 1] if '--only' in ARGS else 'nb'
QUALITY = 93

def pixels(path):
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name = 'Non-Color'
    w, h = im.size; a = np.empty(w * h * im.channels, dtype=np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, im.channels)
    bpy.data.images.remove(im); return a

total_before = total_after = 0
for f in sorted(os.listdir(TEX)):
    if not f.endswith('.png') or f[-6:-4] not in ('_n', '_b') or f[-5] not in only: continue
    src = os.path.join(TEX, f); dst = src[:-4] + '.webp'
    a = pixels(src); h, w = a.shape[:2]
    out = bpy.data.images.new(f[:-4], w, h, alpha=False); out.colorspace_settings.name = 'Non-Color'; out.alpha_mode = 'NONE'
    rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = a[..., :3]; out.pixels.foreach_set(rgba.ravel())
    out.file_format = 'WEBP'; out.filepath_raw = dst; out.save(quality=QUALITY); bpy.data.images.remove(out)
    b = pixels(dst); err = float(np.abs(b[..., :3] - a[..., :3]).mean()) * 255
    before, after = os.path.getsize(src), os.path.getsize(dst); total_before += before; total_after += after
    shutil.move(src, os.path.join(SRC, f))
    print('%-22s %7.0f KB -> %6.0f KB   mean error %.2f / 255' % (f, before / 1024, after / 1024, err), flush=True)
print('total %.1f MB -> %.1f MB' % (total_before / 1e6, total_after / 1e6))
