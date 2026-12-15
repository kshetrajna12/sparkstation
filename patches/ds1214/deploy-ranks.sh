#!/usr/bin/env bash
# Ship only the patched executable. All other layers are already on each worker.
source "$(dirname "$0")/common.sh"
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
cp "$(dirname "$0")/Dockerfile.pieces" "$ctx/Dockerfile"
docker run --rm --entrypoint cat "$vision_image" \
  /opt/tensorfold/bin/tensorfold-dsv41 > "$ctx/tensorfold-dsv41"
digest=$(sha256sum "$ctx/tensorfold-dsv41" | cut -d' ' -f1)
for node in "${nodes[@]}"; do
  tar -C "$ctx" -cf - Dockerfile tensorfold-dsv41 |
    "${ssh_cmd[@]}" "$node" "docker build -t $rank_image -"
  "${ssh_cmd[@]}" "$node" "docker run --rm --entrypoint sha256sum $rank_image /opt/tensorfold/bin/tensorfold-dsv41" |
    grep -F "$digest  /opt/tensorfold/bin/tensorfold-dsv41"
done
