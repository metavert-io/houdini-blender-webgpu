# Japanese garden — helpers shared by the Houdini stages (see garden.py).
import hou, os, sys, time, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
import garden_layout as L   # noqa: E402

OUT = os.path.join(ROOT, 'web/public/data/garden')
CACHE = os.path.join(ROOT, 'cache/garden')
HIP = os.path.join(ROOT, 'hip/garden.hip')
for d in (OUT, CACHE): os.makedirs(d, exist_ok=True)

T0 = time.time()
def log(*a): print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


def container(name, colour=None):
    """A fresh geo object for one stage (an older one with the same name is replaced)."""
    old = hou.node('/obj/' + name)
    if old is not None: old.destroy()
    g = hou.node('/obj').createNode('geo', name)
    if colour: g.setColor(hou.Color(colour))
    return g


def maker(parent):
    """node(type, name, inputs, **parms) inside `parent`; parms may be parm or parm-tuple names."""
    def node(type_, name, inp=None, **parms):
        n = parent.createNode(type_, name)
        if inp is not None:
            for i, s in enumerate(inp if isinstance(inp, (list, tuple)) else [inp]):
                if s is not None: n.setInput(i, s)
        if type_.startswith('copytopoints'): n.parm('resettargetattribs').pressButton()     # copy the target points' attributes onto the copies
        for k, v in parms.items():
            p = n.parm(k) or n.parmTuple(k)
            if p is None: raise RuntimeError('%s (%s) has no parm %s' % (name, type_, k))
            p.set(v)
        return n
    return node


def wrangle(node, name, inp, code, cls='point', group=None, **chans):
    """Attribute Wrangle with spare float/int/vector channels so the numbers are visible on the node."""
    n = node('attribwrangle', name, inp, snippet=code, **{'class': {'detail': 0, 'prim': 1, 'point': 2, 'vertex': 3}[cls]})
    if group: n.parm('group').set(group)
    add_chans(n, chans)
    return n


def add_chans(n, chans):
    if not chans: return
    ptg = n.parmTemplateGroup()
    for k, v in chans.items():
        label = k.replace('_', ' ').title()
        if isinstance(v, str): ptg.append(hou.StringParmTemplate(k, label, 1, default_value=(v,)))
        elif isinstance(v, int) and not isinstance(v, bool): ptg.append(hou.IntParmTemplate(k, label, 1, default_value=(v,)))
        elif isinstance(v, (tuple, list)): ptg.append(hou.FloatParmTemplate(k, label, len(v), default_value=tuple(float(x) for x in v)))
        else: ptg.append(hou.FloatParmTemplate(k, label, 1, default_value=(float(v),)))
    n.setParmTemplateGroup(ptg)
    for k, v in chans.items():
        (n.parmTuple(k) if isinstance(v, (tuple, list)) else n.parm(k)).set(v)


def points_node(node, name, rows, attribs):
    """An Add-like node made with a Python-free wrangle: points with float attributes, readable in the network.
    rows: list of tuples (x, y, z, a0, a1, ...); attribs: names for a0.."""
    lines = ['// %d points placed from pipeline/garden_layout.py' % len(rows), 'int pt;']
    for r in rows:
        lines.append('pt = addpoint(0, set(%g, %g, %g));' % tuple(r[:3]))
        for a, v in zip(attribs, r[3:]):
            if isinstance(v, str): lines.append('setpointattrib(0, "%s", pt, "%s");' % (a, v))
            else: lines.append('setpointattrib(0, "%s", pt, %r);' % (a, float(v)))        # always a float literal: "3" would be an int and be lost
    return wrangle(node, name, None, '\n'.join(lines), cls='detail')


def polyline_node(node, name, pts, closed=False):
    """A polygon curve through pts [(x, y, z), ...]."""
    lines = ['int pts[];']
    for p in pts: lines.append('append(pts, addpoint(0, set(%g, %g, %g)));' % tuple(p))
    lines.append('addprim(0, "%s", pts);' % ('poly' if closed else 'polyline'))
    return wrangle(node, name, None, '\n'.join(lines), cls='detail')


def cook(n, label=None):
    t = time.time()
    try: n.cook(force=True)
    except hou.OperationFailed:
        for c in n.parent().children():                      # say which node failed and why
            if c.errors() and 'Invalid source' not in ' '.join(c.errors())[:40]:
                log('  ERROR in', c.name(), '->', ' | '.join(c.errors())[:900])
            for k in c.allSubChildren():
                if k.errors() and 'Invalid source' not in ' '.join(k.errors())[:40]: log('     ', k.path(), '->', ' | '.join(k.errors())[:1500])
        raise
    e, w = n.errors(), n.warnings()
    log('cooked', label or n.path(), '%.1fs' % (time.time() - t), ('ERRORS %s' % (e,)) if e else '', ('warnings %s' % (w,)) if w else '')
    if e: raise RuntimeError('%s: %s' % (n.path(), e))
    return n.geometry()


def P(geo): return np.asarray(geo.pointFloatAttribValues('P'), dtype=np.float32).reshape(-1, 3)
def pattr(geo, name, size=1, dtype=np.float32):
    a = geo.findPointAttrib(name)
    if a is None: raise KeyError(name)
    v = geo.pointIntAttribValues(name) if a.dataType() == hou.attribData.Int else geo.pointFloatAttribValues(name)
    v = np.asarray(v, dtype=dtype)
    return v.reshape(-1, size) if size > 1 else v
def prattr(geo, name, size=1, dtype=np.float32):
    a = geo.findPrimAttrib(name)
    if a is None: raise KeyError(name)
    v = geo.primIntAttribValues(name) if a.dataType() == hou.attribData.Int else geo.primFloatAttribValues(name)
    v = np.asarray(v, dtype=dtype)
    return v.reshape(-1, size) if size > 1 else v
def vattr(geo, name, size=1, dtype=np.float32):
    a = geo.findVertexAttrib(name)
    v = geo.vertexIntAttribValues(name) if a.dataType() == hou.attribData.Int else geo.vertexFloatAttribValues(name)
    v = np.asarray(v, dtype=dtype)
    return v.reshape(-1, size) if size > 1 else v


def layers(geo):
    """Height-field layers as {name: array[z][x]} plus the voxel->world mapping of the first one."""
    d = {}; first = None
    for p in geo.prims():
        if not isinstance(p, hou.Volume): continue
        r = p.resolution()
        d[p.attribValue('name')] = np.asarray(p.allVoxels(), dtype=np.float32).reshape(r[1], r[0]).T.copy()
        first = first or p
    return d, first


def load_hip():
    if os.path.exists(HIP):
        hou.hipFile.load(HIP, suppress_save_prompt=True, ignore_load_warnings=True)
        log('loaded', HIP)
    else:
        hou.hipFile.clear(suppress_save_prompt=True)
        os.makedirs(os.path.dirname(HIP), exist_ok=True)
        hou.hipFile.setName(HIP)                      # so $HIP (used by the File nodes) points at hip/ before the first save


def save_hip():
    os.makedirs(os.path.dirname(HIP), exist_ok=True)
    hou.node('/obj').layoutChildren()
    hou.hipFile.save(HIP)
    log('saved', HIP)


def finish(geo_node, out, colour_nodes=(), note=None):
    out.setDisplayFlag(True); out.setRenderFlag(True)
    for n, c in colour_nodes: n.setColor(hou.Color(c))
    geo_node.layoutChildren()
    if note:
        s = geo_node.createStickyNote('about'); s.setText(note)
        s.setSize(hou.Vector2(7.5, 1.8)); s.setPosition(hou.Vector2(-9, 1))


def cache_path(name): return os.path.join(CACHE, name)
def hip_rel(name): return '$HIP/../cache/garden/' + name


def save_png(a, name, lo=None, hi=None, gamma=1.0):
    from PIL import Image
    lo = float(a.min()) if lo is None else lo; hi = float(a.max()) if hi is None else hi
    Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) ** gamma * 255).astype(np.uint8)).save(os.path.join(CACHE, name))


def write_json(name, obj):
    with open(os.path.join(OUT, name), 'w') as f: json.dump(obj, f, indent=1)


def manifest(key, value):
    """Merge one entry into web/public/data/garden/garden.json, the list of everything the page loads."""
    path = os.path.join(OUT, 'garden.json')
    m = json.load(open(path)) if os.path.exists(path) else {}
    m[key] = value
    with open(path, 'w') as f: json.dump(m, f, indent=1)


QUANT = ('P', 'uv', 'wind', 'aux', 'misc')          # float arrays stored as 16-bit steps between each column's min and max


def write_pack(name, arrays, extra=None, quant=QUANT):
    """Raw little-endian arrays in one file, listed in the manifest: packs[name] = {file, arrays: {key: [dtype, itemsize, offset, count]}}.
    Arrays named in `quant` are stored as uint16 (quant[key] = [mins, maxs] per column); the page turns them back into floats."""
    blob = bytearray(); table = {}; qinfo = {}
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        if k in quant and a.dtype.kind == 'f' and len(a):
            a2 = a.reshape(len(a), -1).astype(np.float64); lo = a2.min(0); hi = a2.max(0); span = np.where(hi > lo, hi - lo, 1.0)
            a = np.rint((a2 - lo) / span * 65535).astype(np.uint16).reshape(a.shape)
            qinfo[k] = [[float(v) for v in lo], [float(v) for v in lo + span]]
        while len(blob) % 4: blob.append(0)
        item = 1 if a.ndim == 1 else int(np.prod(a.shape[1:]))
        table[k] = [a.dtype.name, item, len(blob), int(a.shape[0])]
        blob += a.astype(a.dtype.newbyteorder('<')).tobytes()
    with open(os.path.join(OUT, name + '.bin'), 'wb') as f: f.write(blob)
    path = os.path.join(OUT, 'garden.json')
    m = json.load(open(path)) if os.path.exists(path) else {}
    entry = dict(file=name + '.bin', bytes=len(blob), arrays=table)
    if qinfo: entry['quant'] = qinfo
    if extra: entry.update(extra)
    m.setdefault('packs', {})[name] = entry
    with open(path, 'w') as f: json.dump(m, f, indent=1)
    return len(blob)


def drop_pack(name):
    """Take a pack out of the manifest and delete its file (for data a stage no longer makes)."""
    path = os.path.join(OUT, 'garden.json')
    if not os.path.exists(path): return
    m = json.load(open(path))
    if m.get('packs', {}).pop(name, None) is not None:
        with open(path, 'w') as f: json.dump(m, f, indent=1)
    f2 = os.path.join(OUT, name + '.bin')
    if os.path.exists(f2): os.remove(f2)


def n8(v):
    """Unit vectors -> int8 x4 (normalised in the shader)."""
    v = np.asarray(v, dtype=np.float32)
    o = np.zeros((len(v), 4), dtype=np.int8); o[:, :3] = np.clip(np.round(v * 127), -127, 127); return o


def mesh_arrays(node, name, src, point_attrs=(), vertex_uv=False, cusp=None):
    """Triangulate `src`, cook it and return welded arrays: P, N, (uv), idx and the named point attributes."""
    tri = node('divide', name + '_triangles', src)
    last = tri
    if cusp is not None: last = node('normal', name + '_normals', tri, type=0, cuspangle=cusp)
    vt = wrangle(node, name + '_vertex_points', last, 'i@vtxpt = @ptnum;', cls='vertex')
    g = cook(vt, name)
    vp = np.asarray(g.vertexIntAttribValues('vtxpt'), dtype=np.int64)
    out = dict(P=P(g)[vp])
    if g.findVertexAttrib('N'): out['N'] = np.asarray(g.vertexFloatAttribValues('N'), dtype=np.float32).reshape(-1, 3)
    elif g.findPointAttrib('N'): out['N'] = pattr(g, 'N', 3)[vp]
    if vertex_uv:
        if g.findVertexAttrib('uv'): out['uv'] = np.asarray(g.vertexFloatAttribValues('uv'), dtype=np.float32).reshape(-1, 3)[:, :2]
        else: out['uv'] = pattr(g, 'uv', 3)[vp][:, :2]
    for a in point_attrs:
        at = g.findPointAttrib(a)
        out[a] = pattr(g, a, at.size())[vp] if at.size() > 1 else pattr(g, a)[vp]
    key = np.concatenate([out[k].reshape(len(vp), -1) for k in out], 1).round(5)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    for k in list(out): out[k] = out[k][first]
    out['idx'] = inv.reshape(-1, 3)[:, ::-1].astype(np.uint32)      # Houdini winds polygons clockwise; three.js wants counter-clockwise
    return out, vt


def ground_sampler():
    """ground(x, z) and shore(x, z) from the baked terrain layers (bilinear)."""
    T = np.load(cache_path('terrain.npz')); H = T['height']; S = T['shore']; N = H.shape[0]
    def at(A, x, z):
        fx = np.clip((np.asarray(x) / L.SIZE + 0.5) * N - 0.5, 0, N - 1.001); fz = np.clip((np.asarray(z) / L.SIZE + 0.5) * N - 0.5, 0, N - 1.001)
        x0 = fx.astype(int); z0 = fz.astype(int); tx = fx - x0; tz = fz - z0
        return (A[z0, x0] * (1 - tx) + A[z0, x0 + 1] * tx) * (1 - tz) + (A[z0 + 1, x0] * (1 - tx) + A[z0 + 1, x0 + 1] * tx) * tz
    return (lambda x, z: at(H, x, z)), (lambda x, z: at(S, x, z))
