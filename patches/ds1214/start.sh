#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
[[ $# == 0 || "$*" == "--host 0.0.0.0 --port 8019" ]] || exit 2
# Adopt a verified trial already running on the same port.
if "$(dirname "$0")/health.sh" 2>/dev/null; then exit 0; fi
here=$(dirname "$0")
trap '"$here/vision.sh" stop' EXIT
"$here/vision.sh" start
# VISION=0 skips Mia's worker-local encoder. Both ranks retain native vision
# and the address of the forwarded encoder through Dockerfile.pieces.
session_env=
if [[ $rank_version == v3 ]]; then
  # Private directories on both ranks, separate from any stock session data.
  for node in "${nodes[@]}"; do
    "${ssh_cmd[@]}" "$node" 'mkdir -p -m 700 ~/.cache/ds1214-v3-sessions'
  done
  session_env='SESSIONS=1 SESSIONS_DIR=$HOME/.cache/ds1214-v3-sessions WORKER_SESSIONS_DIR=\$HOME/.cache/ds1214-v3-sessions SESSION_DISK_GIB=8'
fi
"${ssh_cmd[@]}" "${nodes[0]}" "cd ~/ds1214 && $session_env IMAGE=$rank_image VISION=0 SERVED_NAME=DeepSeek-V4.1-Flash-1214-numeric PORT=8019 POOL_TOKENS=1114112 FLOOR_GIB=3.5 FLOOR_HARD_GIB=2.5 PREPARE=0 ./start.sh"
"$here/health.sh"
trap - EXIT
