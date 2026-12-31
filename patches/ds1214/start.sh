#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
[[ $# == 0 || "$*" == "--host 0.0.0.0 --port 8019" ]] || exit 2
# Adopt a verified trial already running on the same port.
if "$(dirname "$0")/health.sh" 2>/dev/null; then
  "$(dirname "$0")/runtime.sh" || echo "Runtime identity unavailable" >&2
  exit 0
fi
here=$(dirname "$0")
if [[ $local_vision == 0 ]]; then
  trap '"$here/vision.sh" stop' EXIT
  "$here/vision.sh" start
fi
# VISION=0 skips Mia's worker-local encoder. Both ranks retain native vision
# and the address of the forwarded encoder through Dockerfile.pieces.
session_env=
if [[ $rank_version != v2 ]]; then
  # Private directories on both ranks, separate from any stock session data.
  for node in "${nodes[@]}"; do
    "${ssh_cmd[@]}" "$node" "mkdir -p -m 700 ~/.cache/ds1214-$rank_version-sessions"
  done
  session_env="SESSIONS=1 SESSIONS_DIR=\$HOME/.cache/ds1214-$rank_version-sessions WORKER_SESSIONS_DIR=\\\$HOME/.cache/ds1214-$rank_version-sessions SESSION_DISK_GIB=8"
fi
if [[ $rank_version == v5 ]]; then session_env+=" PREFILL_FAST=1 GRAPH_FLOOR_GIB=4.5"; fi
if [[ $rank_version == v[45] ]]; then
  session_env+=" SPARK_ATTIC=0 SERVE_DIP_GIB=3 MEMGUARD_GIB=2.5 SSE_PACE=0 SESSION_MARKS=0 VISION_PORT=18951 VISION_ON_WORKER=0 VISION_WARMUP=1 VISION_MALLOC_TUNING=1"
fi
"${ssh_cmd[@]}" "${nodes[0]}" "cd ~/$recipe && $session_env IMAGE=$rank_image VISION=$local_vision SERVED_NAME=DeepSeek-V4.1-Flash-1214-numeric PORT=8019 POOL_TOKENS=1114112 FLOOR_GIB=3.5 FLOOR_HARD_GIB=2.5 PREPARE=0 ./start.sh"
"$here/health.sh"
"$here/runtime.sh" || echo "Runtime identity unavailable" >&2
trap - EXIT
