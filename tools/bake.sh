#!/bin/sh
# Rebuild the baked data for one or more demos from nothing, in the order each one needs.
# usage: tools/bake.sh [wind] [destruction] [growth] [erosion] [sand]      (no names = all five)
set -e
cd "$(dirname "$0")/.."
[ $# -eq 0 ] && set -- wind destruction growth erosion sand
for d in "$@"; do
  echo "== $d"
  mkdir -p hip blend "cache/$d" "web/public/data/$d"
  case $d in
    erosion) tools/hy pipeline/houdini/erosion.py; tools/bl pipeline/blender/erosion.py ;;   # Blender lights and scatters on Houdini's terrain
    wind|destruction|growth|sand) tools/bl pipeline/blender/$d.py; tools/hy pipeline/houdini/$d.py ;;   # Houdini simulates Blender's model
    *) echo "unknown demo: $d" >&2; exit 1 ;;
  esac
done
