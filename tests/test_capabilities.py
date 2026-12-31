"""Exercise discovery and dispatch without supervisor or model network access."""
import json
import time

import httpx
import pytest

from gateway import proxy
from gateway.capabilities import LEVELS, describe, diagnostics
from gateway.clients import Registry
from gateway.qualify import correct, summarize
from gateway.reasoning import DialectResolver, normalize

pytestmark = pytest.mark.unit
NAME = "DeepSeek-V4.1-Flash-1214-numeric"
MODEL = dict(id="run", alias="ds1214", is_default=True, is_vision=True, status="running",
             backend="dspark", model_name=NAME, base_url="http://test", model_type="chat")


def resolver(tmp_path, name=NAME):
    path = tmp_path / "routes"
    path.write_text(json.dumps({"model_list": [
        dict(model_name=a, litellm_params=dict(model="openai/" + name, api_base="http://test/v1"))
        for a in ("default", "vision", "ds1214")]}))
    return DialectResolver("gateway/reasoning.yaml", str(path))


def test_identity_contract(tmp_path):
    config = resolver(tmp_path)
    def get(m=MODEL, revision="r1", pref=None, alias="default"):
        return describe(alias, config, m, pref, {"revision": revision})
    info = get()
    assert list(info["reasoning"]["mappings"]) == list(LEVELS)
    for level, mapping in info["reasoning"]["mappings"].items():
        assert normalize({"reasoning": {"effort": level}}, *config.policy_for("default")) == mapping
    assert get(alias="vision")["generation"] == info["generation"]
    assert get(dict(MODEL, id="new"))["generation"] != info["generation"]
    assert get(revision="r2")["generation"] != info["generation"]
    assert get(pref="low")["generation"] != info["generation"]
    assert get(dict(MODEL, base_url="http://other")) is None
    assert get(dict(MODEL, status="starting")) is None
    assert get(dict(MODEL, model_name="other")) is None
    config.profiles[NAME]["max_output_tokens"] = 4096
    assert get()["generation"] != info["generation"]


def test_no_claims_from_substrings(tmp_path):
    name = "unknown-glm"
    result = describe("default", resolver(tmp_path, name), dict(MODEL, model_name=name), None, {})
    assert result["reasoning"]["levels"] == []
    assert result["reasoning"]["can_disable"] is None
    assert result["tools"] is result["inputs"] is result["revision"] is None


def test_portable_aliases(tmp_path):
    config = resolver(tmp_path, "glm-5.3-flash")
    info = describe("default", config, dict(MODEL, model_name="glm-5.3-flash"), "high", {})
    mappings = info["reasoning"]["mappings"]
    assert mappings["minimal"] == mappings["low"]
    assert mappings["max"] == mappings["xhigh"]
    assert mappings["off"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert normalize({"reasoning_effort": "off", "thinking": True}, *config.policy_for("default")) == mappings["off"]
    assert normalize({}, *config.policy_for("default")) == {}


def test_input_diagnostics():
    p = {"messages": [{"content": "private"}], "tools": [{"name": "a"}]}
    key = "X-SparkStation-Prompt-ID"
    a = diagnostics(p, "one")
    assert "private" not in str(a)
    assert a == diagnostics(dict(p, temperature=1, stream=True), "one")
    assert a != diagnostics(p, "two")
    assert a != diagnostics(dict(p, tools=[]), "one")
    b = diagnostics(dict(p, messages=p["messages"] + [{}]), "one", "1")
    assert b[key] != a[key] == b["X-SparkStation-Prefix-ID"]


async def test_auth_and_atomic_dispatch(tmp_path, monkeypatch):
    path = tmp_path / "keys"
    path.write_text('clients: [{keys: [test], name: app, allow: [default], reasoning: high}]')
    monkeypatch.setattr(proxy, "clients", Registry(str(path)))
    monkeypatch.setattr(proxy, "reasoning", resolver(tmp_path))
    monkeypatch.setattr(proxy, "LITELLM_PORT_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr(proxy, "_models_cache", dict(ts=time.monotonic(), models=[MODEL]))
    sent = []

    def respond(request):
        assert not any(k.startswith("x-sparkstation-") for k in request.headers)
        sent.append(json.loads(request.content))
        return httpx.Response(200, stream=httpx.ByteStream(b'{}'))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://mock") as upstream:
        monkeypatch.setattr(proxy, "client", upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://test") as c:
            path = "/v1/models/default/capabilities"
            assert (await c.get(path)).status_code == 401
            c.headers["Authorization"] = "Bearer test"
            assert (await c.get(path.replace("default", "vision"))).status_code == 403
            r = await c.get(path)
            assert (await c.get(path, headers={"If-None-Match": r.headers["etag"]})).status_code == 304
            body = dict(model="default", messages=[])
            chat = "/v1/chat/completions"
            c.headers["X-SparkStation-If-Generation"] = "old"
            assert (await c.post(chat, json=body)).status_code == 409
            assert not sent
            c.headers["X-SparkStation-If-Generation"] = r.json()["generation"]
            c.headers["X-SparkStation-Diagnostics"] = "1"
            for level in (None, "off"):
                if level:
                    body.update(reasoning_effort=level)
                answer = await c.post(chat, json=body)
                assert answer.headers["x-sparkstation-generation"] == r.json()["generation"]
                assert answer.headers["x-sparkstation-prompt-id"]
            assert sent[0]["chat_template_kwargs"]["reasoning_effort"] == "75"
            assert sent[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_scoring():
    assert correct("tools", "", {0: ("lookup", '{"order":71}'), 1: ("lookup", '{"order":42}')})
    assert not correct("tools", "", {0: ("lookup", "{}")})
    assert not correct("coding", "list(set(xs))", {})
    row = dict(case="chat", level="low", passed=True)
    report, = summarize([dict(row, visible_s=t) for t in [None, 3, 5, 40]])
    assert report["visible_s"] == {"median": 5, "n": 3, "p95": 40}


def test_contrast_excludes_truncated_and_unknown():
    from gateway.qualify import contrast
    rows = [dict(case="x", rep=i, level=level, reasoning_tokens=t, done=True, truncated=i == 2)
            for level, values in (("low", [3, 1, 3, None]), ("high", [5, 2, 1, 0]))
            for i, t in enumerate(values)]
    item, = contrast(rows, ["low", "high"])
    assert item["pairs"] == item["increased"] == 2
    assert item["median_token_change"] == 1.5


def test_launch_metadata_limits_and_revision(tmp_path, monkeypatch):
    from gateway.capabilities import runtime_identity
    config = resolver(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".cache").mkdir()
    path = tmp_path / ".cache/ds1214-runtime.json"
    def get():
        return describe("default", config, MODEL, None, runtime_identity("ds1214"))
    assert get()["default_output_tokens"] is None
    path.write_text(json.dumps(dict(revision="abc", default_output_tokens=32768, private="secret")))
    first = get()
    assert first["revision"] == "abc" and "secret" not in str(first)
    path.write_text(json.dumps(dict(revision="abc", default_output_tokens=262144)))
    assert get()["default_output_tokens"] == 262144
    assert get()["generation"] != first["generation"]


def test_qualifier_splits_phases_and_counts_once():
    from gateway.qualify import sample

    def stream(request):
        assert json.loads(request.content)["reasoning_effort"] == "minimal"
        frames = [{"choices": [{"delta": d}]} for d in (
            {"role": "assistant"}, {"reasoning_content": "internal"}, {"content": " "},
            {"content": "194.40"})]
        frames += [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                   {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 12},
                    "completion_tokens_details": {"reasoning_tokens": 4}}}]
        data = "".join("data: " + json.dumps(f) + "\n\n" for f in frames)
        return httpx.Response(200, text=data + "data: [DONE]\n\n")

    with httpx.Client(base_url="http://mock", transport=httpx.MockTransport(stream)) as client:
        r = sample(client, "default", "arithmetic", "minimal", 1, 100)
    assert r["passed"] and r["reasoning_seen"]
    assert r["cached"] == 12 and r["fresh"] == 8 and r["reasoning_tokens"] == 4
    assert r["first_s"] <= r["visible_s"] <= r["elapsed_s"]
    assert "internal" not in str(r) and "194.40" not in str(r)
