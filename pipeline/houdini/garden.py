# Japanese garden — Houdini side.  Run:  tools/hy pipeline/houdini/garden.py <stage> [<stage> ...]
#
# Stages (each is its own geo object in hip/garden.hip, and bakes to cache/garden/ for the Blender side):
#   terrain   the ground: hills, pond basin, stream channel, gravel court, masks; the pond's current
#   rocks     standing stones, stepping stones, pebble shapes and where every pebble lies
#   stream    the stream's water: a shallow-water solve over the ground, the stones and the settled pebbles; the waterfall's sheet
#   maple     the two Japanese maples (space colonisation, pipe-model radii, leaf sprays)
#   cherry    the Yoshino cherry (blossom in spring)
#   pine      the cloud-pruned black pine
#   bamboo    the bamboo groves
#   shrubs    clipped azalea domes
#   ground    fern clumps, irises and grasses, lily pads, fallen leaves (run after maple: it drops their leaves)
#   backdrop  the cedar wood beyond the fence and the hills behind it
#   all       everything, in that order
# Then the Blender side: garden_atlas.py (leaf atlases), garden_textures.py (tileable surfaces), garden_props.py
# (lantern, bridge, fence, veranda, koi ...), garden_life.py and garden_birds.py (insects, wind bell, songbirds), garden.py
# (assembles blend/garden.blend, bakes soft shade onto the ground, trunks and stones) and garden_compress.py (smaller textures).
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garden_lib import load_hip, save_hip, log   # noqa: E402

ORDER = ['terrain', 'rocks', 'stream', 'maple', 'cherry', 'pine', 'bamboo', 'shrubs', 'ground', 'backdrop']
stages = [a for a in sys.argv[1:] if not a.startswith('--')]
if 'all' in stages: stages = ORDER
if not stages: sys.exit('usage: tools/hy pipeline/houdini/garden.py <%s|all> ...' % '|'.join(ORDER))
bad = [s for s in stages if s not in ORDER]
if bad: sys.exit('unknown stage(s): %s' % bad)

load_hip()
for s in sorted(stages, key=ORDER.index):
    log('==== stage', s)
    m = importlib.import_module('garden_' + s)
    m.build(quick=True) if s == 'stream' and '--quick' in sys.argv else m.build()
if '--nosave' not in sys.argv: save_hip()
