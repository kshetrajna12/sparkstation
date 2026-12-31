"""Public, allow-listed execution facts. Never serialize registry/config objects."""
import hashlib
import hmac
import json
import secrets
from pathlib import Path

from gateway.reasoning import normalize

LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
_FIELDS = ("context_tokens", "max_output_tokens", "default_output_tokens", "tools",
           "parallel_tools", "inputs", "max_images", "streaming", "separate_reasoning", "prompt_cache")
_KEY = secrets.token_bytes(32)
SCOPE = secrets.token_hex(8)


_LIMITS = ("context_tokens", "max_output_tokens", "default_output_tokens", "max_images")


def runtime_identity(runtime):
    if not runtime or not runtime.isalnum():
        return {}
    try:
        info = json.loads(Path(f".cache/{runtime}-runtime.json").read_text())
        return {k: info.get(k) for k in ("build", "revision", *_LIMITS)}
    except (OSError, ValueError, AttributeError):
        return {}


def describe(alias, resolver, model, default, runtime):
    """Join the actual gateway route and the supervisor snapshot, fail closed on drift."""
    name = resolver.served_name(alias)
    if not name or not model or model.get("status") != "running" or name != model["model_name"]:
        return None
    base = resolver.bases.get(alias)
    if base and base.rstrip("/") != model["base_url"].rstrip("/") + "/v1":
        return None
    profile = resolver.profiles.get(name, {})
    if profile.get("backend", model["backend"]) != model["backend"]:
        profile = {}
    identity = runtime if profile.get("runtime") and profile["runtime"] == model.get("alias") else {}
    policy = resolver.policy_for(alias)
    mappings = {}
    if profile.get("reasoning") and policy[0] != "passthrough":
        for level in LEVELS:
            if level == "off" and not profile.get("can_disable"):
                continue
            native = normalize({"reasoning_effort": level}, *policy)
            if native.get("chat_template_kwargs"):
                mappings[level] = native
    result = {key: profile.get(key) for key in _FIELDS}
    for field in _LIMITS:
        if type(identity.get(field)) is int and identity[field] > 0:
            result[field] = identity[field]
    if result["inputs"] is None and model.get("supports_vision") and model.get("model_type") == "chat":
        result["inputs"] = ["text", "image"]
    result["vision"] = "image" in result["inputs"] if result["inputs"] else None
    result.update(schema=1, model=name, revision=identity.get("revision", profile.get("revision")),
                  build=identity.get("build"), backend=model["backend"], model_type=model.get("model_type"),
                  reasoning=dict(supported=profile.get("reasoning"), levels=list(mappings),
                                 mappings=mappings, can_disable=profile.get("can_disable"),
                                 mode=profile.get("effort_mode"),
                                 numeric_range=profile.get("numeric_range"),
                                 omitted=(default if policy[0] != "passthrough" else None)
                                 or profile.get("backend_default")))
    # A re-launch may change a template, adapter or KV layout even under the same name.
    data = json.dumps([result, model["id"], policy], sort_keys=True).encode()
    return dict(result, alias=alias, generation=hashlib.sha256(data).hexdigest()[:32])


def diagnostics(body, client, prefix=None):
    """Fingerprint gateway input, not backend tokens. Preserve order within tool schemas."""
    prompt = {k: body[k] for k in sorted(body) if k not in (
        "model", "stream", "stream_options", "max_tokens", "max_completion_tokens",
        "temperature", "seed", "top_p", "top_k", "stop", "user", "metadata",
        "frequency_penalty", "presence_penalty")}
    def digest():
        data = json.dumps([client, prompt], separators=(",", ":")).encode()
        return hmac.digest(_KEY, data, "sha256").hex()[:32]

    headers = {"X-SparkStation-Prompt-ID": digest(), "X-SparkStation-Prompt-Scope": SCOPE}
    messages = prompt.get("messages")
    if prefix is not None and isinstance(messages, list) and prefix.isdecimal() and len(prefix) <= 8:
        n = int(prefix)
        if n <= len(messages):
            prompt["messages"] = messages[:n]
            headers["X-SparkStation-Prefix-ID"] = digest()
    return headers
