#!/usr/bin/env bash
# Ship only the patched executable. All other layers are already on each worker.
source "$(dirname "$0")/common.sh"
version=${1:-$rank_version}
[[ $version == v2 || $version == v3 || $version == v[45] ]] || exit 2
rank_image=tensorfold-dsv41:sparkstation-1214-pieces-$version
source_image=tensorfold-dsv41:sparkstation-1214-effort-$version
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
cp "$(dirname "$0")/Dockerfile.pieces" "$ctx/Dockerfile"
if [[ $version != v2 ]]; then
  cat "$(dirname "$0")/sessions.dockerfile" >> "$ctx/Dockerfile"
fi
files=(tensorfold-dsv41)
if [[ $version == v[45] ]]; then
  files+=(tf-dsv41)
  echo 'COPY --chmod=755 tf-dsv41 /opt/tensorfold/bin/tf-dsv41' >> "$ctx/Dockerfile"
fi
for file in "${files[@]}"; do
  docker run --rm --entrypoint cat "$source_image" "/opt/tensorfold/bin/$file" > "$ctx/$file"
done
for node in "${nodes[@]}"; do
  tar -C "$ctx" -cf - Dockerfile "${files[@]}" |
    "${ssh_cmd[@]}" "$node" "docker build -t $rank_image -"
  for file in "${files[@]}"; do
    digest=$(sha256sum "$ctx/$file" | cut -d' ' -f1)
    "${ssh_cmd[@]}" "$node" "docker run --rm --entrypoint sha256sum $rank_image /opt/tensorfold/bin/$file" |
      grep -F "$digest  /opt/tensorfold/bin/$file"
  done
done
