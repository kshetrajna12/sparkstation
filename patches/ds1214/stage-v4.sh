#!/usr/bin/env bash
# Stage the launch scripts and encoder without selecting them or restarting v3.
source "$(dirname "$0")/common.sh"
kit=${1:?Pass a pinned checkout}
case ${2:-v4} in
  v4) version=v4; pin=e3571c7a4017cc47455e8a69ea9649f9c5df6448 ;;
  v5) version=v5; pin=308cad0fea33d3fddb29c8f4a483b84fa8ae1882 ;;
  *) exit 2 ;;
esac
[[ $(git -C "$kit" rev-parse HEAD) == "$pin" ]]
mkdir -p "$vision_dir"
dest="$vision_dir/vision-$version"
if [[ ! -d "$dest" ]]; then
  tmp=$(mktemp -d "$vision_dir/stage.XXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  git -C "$kit" archive "$pin" tools/vision | tar -x -C "$tmp"
  patch -s -d "$tmp/tools/vision" -p1 < "$(dirname "$0")/vision-$version.patch"
  mv "$tmp/tools/vision" "$dest"
fi
git -C "$kit" archive "$pin" | "${ssh_cmd[@]}" "${nodes[0]}" \
  "set -e; mkdir -m 700 ~/ds1214-$version; tar -x -C ~/ds1214-$version; cp ~/ds1214/scripts/local.sh ~/ds1214-$version/scripts/"
tar -C "$dest" -cf - video_frames.py inference/image_processor.py |
  "${ssh_cmd[@]}" "${nodes[0]}" "tar -x -C ~/ds1214-$version/tools/vision"
