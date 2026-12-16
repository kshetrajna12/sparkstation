#!/usr/bin/env bash
# Ship only the patched executable. All other layers are already on each worker.
source "$(dirname "$0")/common.sh"
version=${1:-$rank_version}
[[ $version == v2 || $version == v3 ]] || exit 2
rank_image=tensorfold-dsv41:sparkstation-1214-pieces-$version
source_image=tensorfold-dsv41:sparkstation-1214-effort-$version
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
cp "$(dirname "$0")/Dockerfile.pieces" "$ctx/Dockerfile"
if [[ $version == v3 ]]; then
  cat "$(dirname "$0")/sessions.dockerfile" >> "$ctx/Dockerfile"
fi
docker run --rm --entrypoint cat "$source_image" \
  /opt/tensorfold/bin/tensorfold-dsv41 > "$ctx/tensorfold-dsv41"
digest=$(sha256sum "$ctx/tensorfold-dsv41" | cut -d' ' -f1)
for node in "${nodes[@]}"; do
  tar -C "$ctx" -cf - Dockerfile tensorfold-dsv41 |
    "${ssh_cmd[@]}" "$node" "docker build -t $rank_image -"
  "${ssh_cmd[@]}" "$node" "docker run --rm --entrypoint sha256sum $rank_image /opt/tensorfold/bin/tensorfold-dsv41" |
    grep -F "$digest  /opt/tensorfold/bin/tensorfold-dsv41"
done
