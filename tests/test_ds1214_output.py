"""Offline checks. Never contact SparkStation, a worker or a live Prometheus."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.unit


@pytest.mark.skipif(not shutil.which("promtool"), reason="requires Prometheus tools")
def test_peak_and_idle(tmp_path):
    dashboard = json.loads((ROOT / "monitoring/grafana-dashboard-fixed.json").read_text())
    panel = next(p for p in dashboard["panels"] if p["id"] == 18)
    assert panel["targets"][0]["interval"] == "1s"
    expr = panel["targets"][0]["expr"].replace("$host", ".*")
    series = 'tensorfold:output_tokens_last_second{job="sparkstation-output",host="worker1",alias="ds1214"}'
    cases = []
    for step, t, expected in [(1, 3, 75), (1, 5, 0), (10, 10, 75), (1, 14, None)]:
        query = expr.replace("$__interval_ms", str(step * 1000)).replace("$__interval", f"{step}s")
        cases.append({
            "expr": f"sum by (alias) ({query})",
            "eval_time": f"{t}s",
            "exp_samples": [] if expected is None else [
                {"labels": '{alias="ds1214"}', "value": expected}
            ],
        })
    spec = {"evaluation_interval": "1s", "tests": [{
        "interval": "1s",
        "input_series": [{"series": series, "values": "0 75 75 75 75 0 0 0 0 0 0"}],
        "promql_expr_test": cases,
    }]}
    path = tmp_path / "graph.yml"
    path.write_text(json.dumps(spec))
    subprocess.run(["promtool", "test", "rules", str(path)], check=True)


@pytest.mark.parametrize("version,primary", [("v2", True), ("v3", True), ("v4", False), ("v4", True), ("v5", True), ("v5", False)])
def test_candidate_is_opt_in(tmp_path, version, primary):
    scripts = tmp_path / "patches" / "ds1214"
    scripts.mkdir(parents=True)
    for name in ["common.sh", "start.sh"]:
        shutil.copy(ROOT / "patches/ds1214" / name, scripts)
    fake = tmp_path / ".venv/bin"
    fake.mkdir(parents=True)
    for path, body in [
        (fake / "python", "echo first; echo second"),
        (fake / "ssh", 'echo "$@"'),
        (scripts / "runtime.sh", "exit 0"),
        (scripts / "vision.sh", 'echo "primary $1"'),
        (scripts / "health.sh", "if [[ ! -e seen ]]; then touch seen; exit 1; fi"),
    ]:
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    if version != "v2":
        (tmp_path / ".cache").mkdir()
        (tmp_path / ".cache/ds1214-use-v3").touch()
        (tmp_path / f".cache/ds1214-use-{version}").touch()
    if version in ("v4", "v5") and primary:
        (tmp_path / ".cache/ds1214-primary-vision").touch()
    output = subprocess.check_output(
        ["bash", str(scripts / "start.sh")], cwd=tmp_path,
        env={"PATH": f"{fake}:/usr/bin:/bin"}, text=True,
    )
    assert f"IMAGE=tensorfold-dsv41:sparkstation-1214-pieces-{version}" in output
    assert ("SESSIONS=1" in output) == (version != "v2")
    assert output.count("mkdir -p -m 700") == (2 if version != "v2" else 0)
    if version != "v2":
        assert f"mkdir -p -m 700 ~/.cache/ds1214-{version}-sessions" in output
    assert ("primary start" in output) == primary
    assert f"VISION={int(not primary)} " in output
    if version in ("v4", "v5"):
        assert f"cd ~/ds1214-{version}" in output
        assert ("PREFILL_FAST=1 " in output) == (version == "v5")
        assert "SERVE_DIP_GIB=3" in output and "VISION_WARMUP=1" in output
        assert "MEMGUARD_GIB=2.5" in output and "POOL_TOKENS=1114112" in output
    else:
        assert "VISION=0 " in output
