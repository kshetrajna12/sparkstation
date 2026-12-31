#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
# The supervisor may run as a system service without a login environment.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
# Check the actual encoder protocol through the same tunnel used by the model.
probe() {
  "${ssh_cmd[@]}" "${nodes[0]}" python3 - "$rank_version" <<'PY'
import json, socket, struct, sys
native = sys.argv[1] in ("v4", "v5")
with socket.create_connection(("127.0.0.1", 18951), timeout=3) as sock:
    payload = b'{"ping":true}' if native else b'{"health":true}'
    sock.sendall(struct.pack("<I", len(payload)) + payload)
    with sock.makefile("rb") as stream:
        size, = struct.unpack("<I", stream.read(4))
        if size >= 4096:
            raise SystemExit("Oversize vision response")
        reply = json.loads(stream.read(size))
        if reply != ({"ok": True} if native else {"ok": True, "encoder": "ds1214"}):
            raise SystemExit("Unexpected vision service response")
PY
}
# With Mia's rank-zero sidecar, the recipe owns the entire lifecycle.
if [[ $local_vision == 1 ]]; then
  if [[ ${1:-} == health ]]; then probe; fi
  exit 0
fi
case "${1:-}" in
  start)
    if ! docker inspect "$vision_container" >/dev/null 2>&1; then
      docker run -d --init --name "$vision_container" --gpus all --network host \
        --memory=6g --restart=on-failure:3 -e VISION_PRELOAD=1 \
        -v "$vision_dir/model:/model:ro" -v "$vision_code:/vision:ro" \
        --entrypoint python3 "$vision_image" /vision/vision_encoder.py \
        --model /model --host 127.0.0.1 --port 18951 --max-images 50 --max-rows 40000
    else
      [[ $(docker inspect -f '{{.Config.Image}}' "$vision_container") == "$vision_image" ]]
      docker start "$vision_container"
    fi
    if ! systemctl --user is-active --quiet "$tunnel"; then
      systemd-run --user --collect --unit="$tunnel" --property=Restart=always \
        --property=RestartSec=5 /usr/bin/ssh -NT -o BatchMode=yes -o ConnectTimeout=5 \
        -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
        -R 127.0.0.1:18951:127.0.0.1:18951 "${nodes[0]}"
    fi
    for _ in {1..45}; do
      if probe 2>/dev/null; then exit 0; fi
      sleep 1
    done
    echo "Primary encoder not reachable from rank zero" >&2
    exit 1 ;;
  health)
    [[ $(docker inspect -f '{{.State.Running}} {{.Config.Image}}' "$vision_container") == "true $vision_image" ]]
    probe ;;
  stop)
    if systemctl --user is-active --quiet "$tunnel"; then systemctl --user stop "$tunnel"; fi
    if docker inspect "$vision_container" >/dev/null 2>&1; then docker rm -f "$vision_container"; fi ;;
  *) exit 2 ;;
esac
