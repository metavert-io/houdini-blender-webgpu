# Japanese garden — the plan of the garden, shared by the Houdini and Blender scripts (pure Python, no imports).
# Axes are three.js / Houdini: x east (right), y up, z south (toward the viewer on the veranda). Units are metres.
# Blender is z-up: (x, y, z) here -> (x, -z, y) there.

SIZE = 40.0            # side of the square height field, centred on the origin
WATER = 0.0            # pond surface height
GARDEN = dict(xmin=-13.6, xmax=13.6, zmin=-12.6, zmax=11.4)       # inside of the fence; the veranda sits at zmax

# Pond outline, counter-clockwise seen from above: a gourd (hyotan) with a narrow waist the bridge crosses.
POND = [(-7.6, -0.8), (-7.0, 1.4), (-5.4, 2.9), (-3.2, 3.3), (-1.0, 2.6), (0.4, 1.5), (1.6, 1.9), (3.2, 2.9), (5.0, 2.6),
        (6.2, 1.2), (6.3, -0.4), (5.2, -1.6), (3.4, -1.7), (1.4, -1.0), (0.2, -1.9), (-1.0, -3.6), (-3.0, -4.6),
        (-5.4, -4.3), (-7.0, -2.8)]
POND_DEPTH = 0.75

# The waterfall. Water wells up in a small basin among the rocks on top of the hill, crosses the flat top of the
# water-falling stone and drops clear of its face into a plunge pool; the stream leaves the pool over a sill.
# dir: the way the water leaves the lip (x, z). flow: cubic metres a second.
FALL = dict(lip=(10.19, 2.30, -9.34), dir=(-0.591, 0.806), stone=(10.40, -9.62), spring=(10.72, -10.05), spring_r=0.30, spring_level=2.25,
            pool=(9.93, -8.98), pool_r=0.55, pool_bed=1.08, sill=1.27, flow=0.014,
            top=(10.19, 2.30, -9.34), foot=(9.97, 1.33, -9.04), width=0.6)
# Stream centreline (x, bank-line y, z) from the plunge pool to the pond mouth. The channel floor lies STREAM_DEPTH below
# this line; the three short steep stretches are the cascades, each with a deeper pool below it.
STREAM = [(9.93, 1.24, -8.98), (9.76, 1.30, -8.78), (9.60, 1.43, -8.60), (9.0, 1.40, -7.7), (8.55, 1.37, -7.05), (8.42, 1.33, -6.86),
          (8.30, 1.00, -6.66), (8.2, 0.98, -6.5), (7.8, 0.95, -5.7), (7.35, 0.93, -4.98), (7.22, 0.89, -4.78), (7.08, 0.58, -4.56),
          (7.0, 0.56, -4.4), (6.6, 0.53, -3.7), (6.25, 0.51, -3.08), (6.14, 0.47, -2.86), (6.04, 0.18, -2.62), (6.0, 0.16, -2.5),
          (5.7, 0.10, -2.0), (5.5, 0.0, -1.5)]
STREAM_WIDTH = 0.62
STREAM_DEPTH = 0.16
STREAM_POOLS = [(8.14, -6.36, 0.42, 0.09), (6.96, -4.26, 0.42, 0.09), (5.96, -2.36, 0.40, 0.06)]      # (x, z, radius, extra depth)

# Hills (tsukiyama): (x, z, height, radius)
MOUNDS = [(-8.4, -7.4, 1.35, 4.6), (10.68, -9.72, 2.65, 4.4), (0.5, -10.6, 0.8, 5.5), (5.8, 5.4, 0.5, 3.2),
          (-11.4, 0.5, 0.65, 3.0), (11.2, 1.0, 0.7, 3.4), (-3.0, -8.6, 0.55, 2.8)]

# Raked gravel court (front left) and its rock islands (x, z, radius).
COURT = dict(xmin=-12.6, xmax=-4.2, zmin=5.4, zmax=11.0, round=1.2)
COURT_ISLANDS = [(-9.6, 7.4, 0.95), (-6.4, 9.2, 0.6)]

# Pebble beach (suhama): the south shore of the big lobe, centre and radius of the patch.
BEACH = dict(x=-3.3, z=3.6, r=3.4)

# Stepping stones: the path from the veranda to the beach, on to the bridge, and from the far bank toward the pine.
PATH_MAIN = [(1.2, 10.6), (0.9, 9.0), (0.0, 7.5), (-0.4, 6.0), (0.3, 4.6), (1.2, 3.4), (1.3, 2.4)]
PATH_FAR = [(0.8, -2.3), (0.2, -3.6), (-0.6, -5.0), (-2.0, -6.0), (-3.8, -6.4), (-5.4, -6.0)]
PATH_BEACH = [(-0.4, 6.0), (-1.6, 5.2), (-2.6, 4.4)]
BRIDGE = dict(a=(1.25, 2.05), b=(0.85, -1.75), width=0.62, thick=0.16, top=0.34)      # two offset granite slabs

# Plants. Trees: base (x, z), height, a lean direction (x, z) and a seed.
MAPLE_A = dict(x=5.1, z=4.5, height=4.4, lean=(-0.75, -0.65), seed=11)       # the red one that reaches over the water
MAPLE_B = dict(x=-2.6, z=-8.9, height=3.5, lean=(0.35, 0.9), seed=23)        # smaller, gold, at the back
PINE = dict(x=-8.3, z=-7.0, height=4.6, lean=(0.8, 0.55), seed=5)            # cloud-pruned black pine on its hill
CHERRY = dict(x=-10.7, z=-0.4, height=4.7, lean=(0.95, 0.2), seed=31,        # Yoshino cherry on the west hill, arching toward the lantern and the water
              tiers=[(1.0, 0.0, 0.46, 1.6, 1.4, 0.40), (2.3, 0.3, 0.50, 1.4, 1.2, 0.34), (0.3, 1.5, 0.62, 1.4, 1.3, 0.40), (0.4, -1.4, 0.66, 1.4, 1.3, 0.40),
                     (1.2, 0.1, 0.76, 1.8, 1.6, 0.46), (0.3, 0.0, 0.93, 1.5, 1.4, 0.46), (-0.9, 0.2, 0.70, 1.2, 1.1, 0.36)])
BAMBOO = [dict(xmin=2.5, xmax=13.2, zmin=-12.3, zmax=-10.9, n=44, seed=3),   # groves against the back and right fences
          dict(xmin=-13.3, xmax=-11.9, zmin=-9.5, zmax=-1.5, n=18, seed=7),
          dict(xmin=12.2, xmax=13.3, zmin=-8.0, zmax=3.0, n=16, seed=9),
          dict(xmin=-13.2, xmax=-7.5, zmin=-12.3, zmax=-11.2, n=16, seed=13)]
# Clipped azalea domes (x, z, radius, height) in odd groups.
AZALEAS = [(-9.2, 3.2, 0.95, 0.75), (-10.4, 2.0, 0.7, 0.6), (-8.4, 4.3, 0.55, 0.45),
           (7.6, -2.6, 0.8, 0.65), (8.7, -3.5, 1.0, 0.8), (8.3, -1.5, 0.5, 0.42),
           (-5.0, -7.9, 0.85, 0.7), (-3.9, -9.0, 0.6, 0.5), (2.6, -6.0, 0.75, 0.6), (3.7, -6.7, 0.5, 0.4),
           (9.2, 6.4, 0.9, 0.7), (10.3, 5.2, 0.6, 0.5), (8.3, 7.5, 0.5, 0.42), (-12.0, -4.2, 0.8, 0.65), (11.6, -5.2, 0.7, 0.55),
           (-1.6, 9.6, 0.7, 0.55), (-0.7, 10.3, 0.45, 0.38), (11.9, 9.4, 0.8, 0.65), (12.4, 8.2, 0.5, 0.42), (-12.2, 4.4, 0.6, 0.5),
           (0.6, -11.3, 0.8, 0.6), (-0.5, -11.6, 0.5, 0.42), (12.3, -1.2, 0.6, 0.5)]

# Standing stones. (x, z, size, squash, yaw degrees, kind); kind picks the shape family in Houdini.
ROCKS = [
    # island triad in the big lobe (sanzon: tall, medium, low)
    (-4.2, -1.7, 1.05, 1.2, 20, 'tall'), (-3.2, -1.25, 0.8, 0.8, 75, 'boulder'), (-4.9, -1.0, 0.6, 0.5, 140, 'flat'),
    # waterfall group
    (11.3, -10.5, 1.5, 1.25, 15, 'tall'), (9.3, -10.3, 1.1, 1.05, 100, 'tall'), (11.3, -8.9, 1.2, 0.9, 200, 'boulder'),
    (9.2, -8.9, 0.8, 0.7, 30, 'boulder'), (10.6, -8.3, 0.7, 0.6, 310, 'boulder'),
    (9.42, -9.62, 0.95, 0.75, 70, 'boulder'), (11.3, -9.45, 1.0, 0.8, 250, 'boulder'), (10.05, -10.85, 1.5, 0.9, 140, 'boulder'),
    # the water-falling stone (a tall block with a level top: see ROCK_TOPS), its right-hand companion, and the sill stones of the three cascades
    (10.40, -9.62, 0.95, 2.5, 36, 'block'), (10.71, -8.78, 0.8, 1.0, 80, 'boulder'),
    (8.59, -6.76, 0.28, 0.75, 20, 'boulder'), (8.25, -6.96, 0.24, 0.8, 130, 'boulder'),
    (7.39, -4.67, 0.27, 0.75, 60, 'boulder'), (7.05, -4.89, 0.24, 0.8, 200, 'boulder'),
    (6.32, -2.78, 0.26, 0.75, 10, 'boulder'), (5.96, -2.94, 0.23, 0.8, 300, 'boulder'),
    (8.6, -7.9, 0.55, 0.55, 210, 'boulder'), (9.9, -7.4, 0.5, 0.5, 20, 'flat'), (8.9, -5.6, 0.45, 0.5, 160, 'boulder'),
    # stream banks
    (8.9, -6.6, 0.6, 0.7, 40, 'boulder'), (7.6, -6.6, 0.5, 0.6, 90, 'boulder'), (7.9, -4.3, 0.55, 0.6, 10, 'boulder'),
    (6.4, -4.4, 0.6, 0.65, 150, 'boulder'), (6.8, -2.4, 0.5, 0.55, 260, 'boulder'), (5.2, -2.5, 0.6, 0.6, 60, 'boulder'),
    # pond edge
    (-7.9, 0.4, 0.9, 0.75, 35, 'boulder'), (-6.6, 2.5, 0.7, 0.5, 300, 'flat'), (6.7, 0.6, 0.85, 0.8, 110, 'boulder'),
    (3.5, 3.4, 0.7, 0.6, 20, 'boulder'), (-1.8, -4.4, 0.8, 0.9, 170, 'tall'), (-6.4, -4.1, 0.75, 0.6, 220, 'boulder'),
    (2.3, -1.9, 0.55, 0.5, 80, 'flat'), (-0.3, 2.7, 0.5, 0.4, 250, 'flat'),
    # the lantern's rock, pine hill, maple foot, court islands
    (-6.9, 0.9, 0.9, 0.32, 15, 'flat'), (-7.2, -6.0, 0.9, 0.7, 190, 'boulder'), (-9.6, -6.4, 0.6, 0.6, 320, 'boulder'),
    (6.6, 6.2, 0.6, 0.5, 45, 'boulder'), (4.6, 6.4, 0.45, 0.4, 130, 'flat'),
    (-9.6, 7.4, 0.95, 1.1, 25, 'tall'), (-9.0, 7.9, 0.5, 0.45, 200, 'flat'), (-6.4, 9.2, 0.6, 0.5, 70, 'boulder'),
    # groups that break up the open moss: front right, between path and court, right middle, back
    (7.6, 9.1, 0.75, 0.7, 40, 'boulder'), (8.5, 9.7, 0.5, 0.4, 120, 'flat'), (6.9, 9.9, 0.4, 0.5, 250, 'boulder'),
    (-2.7, 8.3, 0.65, 0.65, 300, 'boulder'), (-3.5, 9.0, 0.45, 0.4, 80, 'flat'),
    (10.9, 2.5, 0.8, 1.0, 15, 'tall'), (11.7, 3.3, 0.5, 0.5, 190, 'boulder'), (10.2, 3.4, 0.4, 0.4, 100, 'flat'),
    (-11.6, -7.6, 0.7, 0.7, 60, 'boulder'), (1.6, -9.1, 0.8, 0.8, 140, 'boulder'), (2.5, -9.7, 0.5, 0.45, 20, 'flat'),
    (3.2, 7.6, 0.5, 0.5, 210, 'boulder'), (-11.9, 2.9, 0.55, 0.6, 330, 'boulder'),
    # the stones set round the water basin (front stone to stand on, and its two companions)
    (9.25, 9.25, 0.62, 0.3, 20, 'flat'), (10.25, 8.95, 0.42, 0.45, 110, 'boulder'), (8.95, 8.15, 0.4, 0.5, 280, 'boulder'),
]
ROCK_TOPS = {(10.40, -9.62): 2.30}          # stones set to an exact height: (x, z) -> level of the top
LANTERN = dict(x=-6.9, z=0.9, yaw=35)          # yukimi-doro on its flat rock at the pond's edge
BASIN = dict(x=9.6, z=8.6, yaw=-30)            # tsukubai (water basin) with its bamboo spout
DEER_SCARER = dict(x=6.9, z=-1.6, yaw=200)     # shishi-odoshi by the stream mouth
VERANDA = dict(z=11.4, depth=3.2, height=0.52, xmin=-6.0, xmax=8.0)
