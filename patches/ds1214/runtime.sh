#!/usr/bin/env bash
# Capture the running binary and installed HF snapshot, never a desired selector.
source "$(dirname "$0")/common.sh"
# Don't reuse an earlier launch's identity if the probe fails.
mkdir -p "$root/.cache"
printf '{}\n' > "$root/.cache/ds1214-runtime.json"
info=$("${ssh_cmd[@]}" "${nodes[0]}" 'set -e
docker inspect -f "{{.Image}}" ds1214-tf
docker exec ds1214-tf sh -c "cd /model/.cache/huggingface/download && head -q -n1 model-*.safetensors.metadata config.json.metadata" 2>/dev/null | sort -u')
mapfile -t ids <<< "$info"
[[ ${ids[0]} =~ ^sha256:[0-9a-f]{64}$ ]]
revision=
if [[ ${#ids[@]} == 2 && ${ids[1]} =~ ^[0-9a-f]{40}$ ]]; then revision=${ids[1]}; fi
tmp=$(mktemp "$root/.cache/ds1214-runtime.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
curl -fsS --max-time 5 "http://${nodes[0]#*@}:8019/v1/models" |
  python3 -c '
import json, sys
model = next(m for m in json.load(sys.stdin)["data"] if m["id"] == "DeepSeek-V4.1-Flash-1214-numeric")
limits = model["capabilities"]["limits"]
json.dump(dict(build=sys.argv[1], revision=sys.argv[2] or None,
               context_tokens=limits.get("context_window"),
               max_output_tokens=limits.get("max_output_tokens"),
               default_output_tokens=limits.get("default_output_tokens"),
               max_images=limits.get("max_images_per_request")), sys.stdout)
' "${ids[0]}" "$revision" > "$tmp"
mv "$tmp" "$root/.cache/ds1214-runtime.json"
