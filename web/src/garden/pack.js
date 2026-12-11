// Japanese garden — loads the raw array packs listed in garden.json.
const TYPES = { float32: Float32Array, uint32: Uint32Array, int32: Int32Array, uint16: Uint16Array, int16: Int16Array, uint8: Uint8Array, int8: Int8Array };

/** entry = { file, arrays: { key: [dtype, itemSize, offset, count] } } -> { key: TypedArray (with .itemSize) } */
export async function loadPack(dir, entry) {
  const r = await fetch(dir + entry.file); if (!r.ok) throw new Error(entry.file + ' ' + r.status);
  const buf = await r.arrayBuffer(), out = {};
  for (const [k, [dtype, item, offset, count]] of Object.entries(entry.arrays)) {
    let a = new TYPES[dtype](buf, offset, count * item);
    const q = entry.quant?.[k];
    if (q) {                                                           // 16-bit steps between each column's min and max -> floats
      const f = new Float32Array(a.length), lo = q[0], sc = q[1].map((hi, c) => (hi - lo[c]) / 65535);
      for (let i = 0, c = 0; i < a.length; i++, c = c + 1 === item ? 0 : c + 1) f[i] = a[i] * sc[c] + lo[c];
      a = f;
    }
    a.itemSize = item; out[k] = a;
  }
  out.meta = entry;
  return out;
}

export async function loadPacks(dir, manifest, names) {
  const list = await Promise.all(names.map(n => manifest.packs[n] ? loadPack(dir, manifest.packs[n]) : null));
  return Object.fromEntries(names.map((n, i) => [n, list[i]]));
}
