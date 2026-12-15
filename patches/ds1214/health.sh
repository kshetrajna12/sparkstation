#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
for node in "${nodes[@]}"; do
  [[ $("${ssh_cmd[@]}" "$node" "docker inspect -f '{{.State.Running}} {{.Config.Image}}' ds1214-tf") == "true $rank_image" ]] || exit 1
done
"$(dirname "$0")/vision.sh" health
curl -fsS --max-time 4 "http://${nodes[0]#*@}:8019/v1/models" |
  python3 -c 'import json,sys; sys.exit(not any(m["id"] == "DeepSeek-V4.1-Flash-1214-numeric" for m in json.load(sys.stdin)["data"]))'
