#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
kit=${1:?Pass the pinned Mia checkout}
builder=${2:-$kit}
base=e3571c7a4017cc47455e8a69ea9649f9c5df6448
case $(git -C "$kit" rev-parse HEAD) in
  "$base") version=v4 ;;
  308cad0fea33d3fddb29c8f4a483b84fa8ae1882) version=v5 ;;
  *) echo "Unknown recipe commit" >&2; exit 2 ;;
esac
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
# Use the identical v4 build stage to reuse CUDA layers. Only the engine
# patches and executables change, including the rank-one binary.
git -C "$builder" show "$base:zig/Dockerfile" > "$ctx/Dockerfile"
git -C "$kit" archive HEAD zig/patches-upstream | tar -x -C "$ctx" --strip-components=1
cp "$here"/{output.patch,numeric-v4.patch,output_seconds.zig} "$ctx/"
sed '/^# Build tp_mailbox/,$d' "$ctx/Dockerfile" | sed 's/^FROM ${BASE_IMAGE}$/FROM ${BASE_IMAGE} AS build/' > "$ctx/base"
mv "$ctx/base" "$ctx/Dockerfile"
cat >> "$ctx/Dockerfile" <<'BUILD'
COPY numeric-v4.patch output.patch output_seconds.zig /tmp/
RUN cd /tensorfold && git apply /tmp/numeric-v4.patch /tmp/output.patch && cp /tmp/output_seconds.zig zig/src/server/ && /opt/zig/zig test /tmp/output_seconds.zig
RUN cd /tensorfold && mkdir -p /opt/tensorfold/share && /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu && /opt/zig/zig build dsv41-serve -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=121 -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4
FROM tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303
COPY --from=build /opt/tensorfold/bin/ /opt/tensorfold/bin/
COPY --from=build /opt/tensorfold/share/tp_mailbox.fatbin /opt/tensorfold/share/
BUILD
docker build --build-arg TF_REF=83b5b7f186570f74066f31454b43f499d54a8628 -t tensorfold-dsv41:sparkstation-1214-effort-$version "$ctx"
