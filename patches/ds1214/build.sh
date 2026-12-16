#!/usr/bin/env bash
# Build a separate image from the verified recipe, leaving stock intact.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
version=${2:-v2}
[[ $version == v2 || $version == v3 ]] || exit 2
cd "${1:?Pass the prepared Mia 1214 checkout}"
[[ $(git rev-parse HEAD) == f740dc9de257266fe952ec2173fe01d8b4baa88d ]]
source scripts/config.sh
[[ $(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE") == "$(image_hash)" ]]
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
cp -r zig/patches-upstream "$ctx/"
cp "$here/../dsv41-numeric-effort.patch" "$ctx/"
cp "$here/piece-vision.patch" "$here/output.patch" "$here/output_seconds.zig" "$ctx/"
# Reuse the expensive stock CUDA build layers. Rebuild the API executable only.
sed '/^# Build libtfgrammar/,$d' zig/Dockerfile | sed 's/^FROM ${BASE_IMAGE}$/FROM ${BASE_IMAGE} AS build/' > "$ctx/Dockerfile"
extra_patch=
if [[ $version == v3 ]]; then
  extra_patch="/tmp/output.patch "
  cat >>"$ctx/Dockerfile" <<'DOCKER'
COPY dsv41-numeric-effort.patch piece-vision.patch output.patch output_seconds.zig /tmp/
RUN /opt/zig/zig test /tmp/output_seconds.zig && cp /tmp/output_seconds.zig /tensorfold/zig/src/server/
DOCKER
else
  echo 'COPY dsv41-numeric-effort.patch piece-vision.patch /tmp/' >>"$ctx/Dockerfile"
fi
cat >>"$ctx/Dockerfile" <<DOCKER
RUN cd /tensorfold && git apply ${extra_patch}/tmp/dsv41-numeric-effort.patch /tmp/piece-vision.patch && /opt/zig/zig build dsv41-serve -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=121 -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4
DOCKER
echo "FROM $IMAGE" >>"$ctx/Dockerfile"
echo 'COPY --from=build /opt/tensorfold/bin/tensorfold-dsv41 /opt/tensorfold/bin/tensorfold-dsv41' >>"$ctx/Dockerfile"
docker build --build-arg "TF_REF=$TF_REF" -t tensorfold-dsv41:sparkstation-1214-effort-"$version" "$ctx"
