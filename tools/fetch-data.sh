#!/bin/sh
# Download the baked data for all six demos (about 240 MB unpacked) from this repository's release, so the pages run
# without Houdini or Blender.   usage: tools/fetch-data.sh [tag]
set -e
cd "$(dirname "$0")/.."
TAG=${1:-data-v2}
URL=https://github.com/metavert-io/houdini-blender-webgpu/releases/download/$TAG/baked-data.tar.xz
echo "fetching $URL"
curl -fL --retry 3 -o /tmp/houdini-blender-webgpu-data.tar.xz "$URL"
mkdir -p web/public
tar -xJf /tmp/houdini-blender-webgpu-data.tar.xz -C web/public
rm -f /tmp/houdini-blender-webgpu-data.tar.xz
du -sh web/public/data
