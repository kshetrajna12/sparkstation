# Sourced by the primary's DSpark wrappers. Resolve site SSH targets locally.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
targets=$(cd "$root" && .venv/bin/python - <<'PY'
from supervisor.models_config import get_cluster_config
cluster = get_cluster_config()
for name in ("worker1", "worker2"):
    uri = cluster.docker_host_env(name)
    if not uri:
        raise SystemExit(f"Missing SSH target for {name}")
    print(uri.removeprefix("ssh://"))
PY
)
mapfile -t nodes <<< "$targets"
ssh_cmd=(ssh -o BatchMode=yes -o ConnectTimeout=4)
rank_version=v2
if [[ -f "$root/.cache/ds1214-use-v3" ]]; then rank_version=v3; fi
rank_image=tensorfold-dsv41:sparkstation-1214-pieces-$rank_version
vision_image=tensorfold-dsv41:sparkstation-1214-effort-v2
vision_dir="$root/.cache/ds1214-vision"
vision_container=sparkstation-ds1214-vision
tunnel=sparkstation-ds1214-vision.service
