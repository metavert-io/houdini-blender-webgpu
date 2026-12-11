// Japanese garden — Blender's textures: tileable surfaces (colour + packed normal/roughness/height) and foliage atlases.
import * as THREE from 'three/webgpu';

// metres one tile covers (set where the textures are made: pipeline/blender/garden_textures.py)
export const TILE = { bark_maple: 0.30, bark_pine: 0.45, bamboo: 0.20, bamboo_dry: 0.20, moss: 0.50, gravel: 0.60, earth: 0.60, granite: 0.80,
  stone_dark: 0.80, wood: 0.60, pond_bed: 0.80, plaster: 1.0 };
const ATLAS = { maple: [2, 2], maple_leaf: [2, 2], pine: [2, 2], bamboo: [2, 2], azalea: [2, 2], fern: [4, 1], cherry: [2, 2], petal: [2, 2], azalea_flower: [2, 2], cedar: [2, 2], maple_bare: [2, 2], cherry_bare: [2, 2] };

export async function loadTextures(dir, onProgress = () => {}) {
  const loader = new THREE.TextureLoader();
  const load = async (file, { srgb = false, repeat = false } = {}) => {
    try {
      const t = await loader.loadAsync(dir + file);
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.wrapS = t.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.anisotropy = 8; t.needsUpdate = true;
      onProgress(file); return t;
    } catch { return null; }                                         // not baked yet: the page falls back to plain colours
  };
  const either = async (stem, o) => (await load(stem + '.webp', o)) ?? (await load(stem + '.png', o));      // compressed copy if garden_compress.py has run
  const mat = {}, atlas = {};
  await Promise.all([
    ...Object.keys(TILE).map(async name => {
      const [c, n] = await Promise.all([load(name + '_c.webp', { srgb: true, repeat: true }), either(name + '_n', { repeat: true })]);
      if (c && n) mat[name] = { c, n, tile: TILE[name] };
    }),
    ...Object.entries(ATLAS).map(async ([name, [cols, rows]]) => {
      const [a, b] = await Promise.all([load(name + '_a.png'), either(name + '_b')]);
      if (a) atlas[name] = { a, b, cols, rows };
    }),
  ]);
  return { mat, atlas };
}
