#!/usr/bin/env bash
# Run on the primary after building the primary image and installing stock on both ranks.
source "$(dirname "$0")/common.sh"
here=$(cd "$(dirname "$0")" && pwd)
kit=${1:?Pass the pinned Mia 1214 checkout}
[[ $(git -C "$kit" rev-parse HEAD) == f740dc9de257266fe952ec2173fe01d8b4baa88d ]]
git -C "$kit" diff --quiet HEAD -- tools/vision
mkdir -p "$vision_dir/model"
cp -r "$kit/tools/vision" "$vision_dir/"
patch -s -d "$vision_dir/vision" -p1 < "$here/vision.patch"
(
  cd "$vision_dir/model"
  shard=model-00041-of-00041.safetensors
  verify() {
    echo "2d73598405be2fb168aa5fa8cb5fad3041f7a75bd44cdf6f34bee5cce06c5e95  $shard" | sha256sum -c -
  }
  if ! verify 2>/dev/null; then
    scp -q "${nodes[0]}:models/ds1214-mul1/$shard" .
    verify
  fi
  scp -q "${nodes[0]}:models/ds1214-mul1/model.safetensors.index.json" .
  echo "7d5f29731f58b888db6128ac5b2cc6eb3bd96930fe9c4b1c15c5d08e1981229f  model.safetensors.index.json" | sha256sum -c -
)
"$here/deploy-ranks.sh"
