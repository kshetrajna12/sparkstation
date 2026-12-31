"""
Reasoning-control normalization for the Sparkstation gateway.

Problem this solves: every reasoning-capable backend spells "control the
thinking" differently, and the *same* model family changes dialect between
serving builds. Concretely, on Qwen3.8-27B:
  - the SGLang NVFP4 build honors `chat_template_kwargs.enable_thinking` (bool)
    for on/off and TOP-LEVEL `reasoning_effort` for the level (inside
    chat_template_kwargs it 400s);
  - the earlier DFlash2 build honored `chat_template_kwargs.thinking` (bool)
    plus `reasoning_effort` INSIDE chat_template_kwargs, and `thinking_token_budget`.

So a client that sends `thinking:false` (pi/openclaw's old config, the CLAUDE.md
examples) is silently ignored by the NVFP4 build → the model reasons on every
call → agentic clients crawl. Rather than reconfigure pi, foxhole, desire-foundry
and re-break them on the next model swap, the gateway translates whatever the
client sends into the dialect the *currently loaded* backend actually wants.

Dialect per served model is declared explicitly in gateway/reasoning.yaml
(matched by substring on the litellm target model), because "it's Qwen" is NOT
enough to pick the dialect — DFlash2 and NVFP4 are both Qwen and disagree.

A request that carries NO thinking signal is left untouched (the model's own
default applies) — we only rewrite when the client expressed an intent.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

logger = logging.getLogger("gateway.reasoning")

# Keys a client might use to express the on/off intent (first bool wins).
_ENABLE_KEYS_CTK = ("enable_thinking", "thinking")
_ENABLE_KEYS_TOP = ("enable_thinking", "thinking", "reasoning")
# Keys a client might use to express the effort level.
_EFFORT_OFF = {"none", "off", "false", "disable", "disabled"}

# Effort VOCABULARY differs per chat template, and an unsupported value is not
# ignored — Qwen3.8-Flash-Next's template raises:
#   'Unexpected reasoning effort high. Supported types are xhigh, medium, low.'
# (chat_template.jinja:49, identical in the AutoRound and MiaAI NVFP4 builds).
# So a client sending the OpenAI-conventional "high" gets a 400 instead of a
# degraded answer. We map the client's intent into whatever the loaded template
# accepts, so clients never have to know a model's vocabulary.
_DEFAULT_EFFORT_ALIASES = {
    "high": "xhigh", "max": "xhigh", "maximum": "xhigh", "xhigh": "xhigh",
    "medium": "medium", "mid": "medium", "default": "medium",
    "low": "low", "minimal": "low", "min": "low",
}


def _map_effort(effort, allowed, aliases) -> Optional[str]:
    """Coerce an effort level into the vocabulary the loaded template accepts.

    `allowed` empty/None = no declared vocabulary, pass through untouched (the
    old behaviour, for dialects where we haven't recorded the template's terms).
    """
    if effort is None or not allowed:
        return effort
    e = str(effort).strip().lower()
    if e in allowed:
        return e
    mapped = (aliases or {}).get(e) or _DEFAULT_EFFORT_ALIASES.get(e)
    if mapped in allowed:
        return mapped
    fallback = "medium" if "medium" in allowed else allowed[-1]
    logger.warning(
        "Unknown reasoning effort without an alias; "
        f"using {fallback!r} (sending it verbatim would raise in the template)")
    return fallback


def _extract_intent(body: dict):
    """Pull (enabled, effort) intent from anywhere a client might have put it.

    enabled: True/False/None (None = client said nothing about on/off).
    effort:  str level or None. A None/off effort is treated as "no level".
    """
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}

    def switch(v):
        if isinstance(v, dict):
            return {"enabled": True, "disabled": False}.get(str(v.get("type")))
        return v

    enabled: Optional[bool] = None
    for k in _ENABLE_KEYS_CTK:
        v = switch(ctk.get(k))
        if isinstance(v, bool):
            enabled = v
            break
    if enabled is None:
        for k in _ENABLE_KEYS_TOP:
            v = switch(body.get(k))
            if isinstance(v, bool):
                enabled = v
                break

    effort = body.get("reasoning_effort")
    if effort is None:
        effort = ctk.get("reasoning_effort")
    if isinstance(body.get("reasoning"), dict):
        reasoning = body["reasoning"]
        if effort is None:
            effort = reasoning.get("effort")
        if enabled is None and isinstance(reasoning.get("enabled"), bool):
            enabled = reasoning["enabled"]
    if isinstance(effort, str) and effort.strip().lower() in _EFFORT_OFF:
        effort = None
        enabled = False  # "reasoning_effort: none" is an off signal

    # An explicit effort level implies thinking is ON: a client that asks for a
    # level obviously wants to think. This lets a client express reasoning with a
    # single knob — the level — and we derive the on/off switch. (openclaw's
    # openai-format spark provider emits only a top-level reasoning_effort and no
    # enable_thinking, so without this the switch would be left to the model's
    # template default, which on Qwen3.8 is xhigh.)
    if enabled is None and effort is not None:
        enabled = True

    return enabled, effort


def _strip_reasoning(body: dict) -> dict:
    """Remove every reasoning-control key so a dialect can re-add its own."""
    for k in ("reasoning_effort", "thinking", "enable_thinking", "reasoning",
              "thinking_token_budget"):
        body.pop(k, None)
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k in ("reasoning_effort", "thinking", "enable_thinking",
                  "thinking_token_budget"):
            ctk.pop(k, None)
        if not ctk:
            body.pop("chat_template_kwargs", None)
    return body


def _has_signal(body: dict) -> bool:
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    keys = ("reasoning_effort", "thinking", "enable_thinking", "reasoning",
            "thinking_token_budget")
    return any(k in body for k in keys) or any(k in ctk for k in keys)


def _apply_enable_thinking(body: dict, enabled, effort) -> None:
    """SGLang and TensorFold: enable_thinking + reasoning_effort, both inside ctk.

    Effort MUST ride inside chat_template_kwargs, not top level: LiteLLM
    recognizes top-level `reasoning_effort` as an official OpenAI param and
    consumes it instead of forwarding — the backend then falls back to the
    template default (xhigh) and spirals (~35K reasoning chars on hard
    structured prompts; 2026-08-25 live-test failure). ctk is unknown to
    LiteLLM, so with drop_params:false it lands in extra_body verbatim.
    (An earlier build 400'd on ctk.reasoning_effort — the current
    qwen38-27b-dflash2 SGLang image accepts and honors it, verified direct.)
    """
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    if enabled is not None:
        ctk["enable_thinking"] = enabled
    if effort is not None and enabled is not False:
        ctk["reasoning_effort"] = effort
    if ctk:
        body["chat_template_kwargs"] = ctk


def _apply_qwen_thinking(body: dict, enabled, effort) -> None:
    """DFlash2 build: thinking (ctk bool) + reasoning_effort INSIDE ctk."""
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    if enabled is not None:
        ctk["thinking"] = enabled
    if effort is not None and enabled is not False:
        ctk["reasoning_effort"] = effort
    if ctk:
        body["chat_template_kwargs"] = ctk


_DIALECTS = {
    "deepseek_v41": _apply_enable_thinking,
    "deepseek_v41_numeric": _apply_enable_thinking,
    "qwen_enable_thinking": _apply_enable_thinking,
    "qwen_thinking": _apply_qwen_thinking,
    "passthrough": None,  # leave the request exactly as the client sent it
}


_OFF_WORDS = {"off", "false", "none", "disable", "disabled", "0", "no"}


def apply_client_default(body: dict, pref) -> None:
    """Inject a client's DEFAULT reasoning intent when the request carries none.

    `pref` is a per-client policy string ('off' | 'low' | 'medium' | 'high' |
    'xhigh' | None). No-op when it's None or the request already expresses a
    thinking intent — an explicit client signal always wins. What we inject is a
    canonical intent (`reasoning` bool + `reasoning_effort`) that normalize()
    then translates into the loaded backend's dialect, so this stays
    engine-agnostic. Used for clients whose framework marks the model
    non-reasoning and thus sends no thinking control (e.g. openclaw), letting
    qwen's xhigh template default be overridden centrally.
    """
    if not pref or _has_signal(body):
        return
    p = str(pref).strip().lower()
    if p in _OFF_WORDS:
        body["reasoning"] = False
    else:
        body["reasoning"] = True
        body["reasoning_effort"] = p


def normalize(body: dict, dialect: str, efforts=None, effort_aliases=None) -> dict:
    """Rewrite a chat request's reasoning controls into `dialect`.

    `efforts` is the effort vocabulary the loaded template accepts (from
    reasoning.yaml); the client's level is coerced into it so an unsupported
    value degrades instead of raising upstream.

    No-op when the dialect is passthrough/unknown or the client sent no
    thinking signal at all.
    """
    apply = _DIALECTS.get(dialect)
    if apply is None or not _has_signal(body):
        return body
    enabled, effort = _extract_intent(body)
    if dialect == "deepseek_v41_numeric" and effort is not None:
        # Keep numeric input exact. Let the server reject out-of-range values
        # rather than silently substituting a different level.
        level = str(effort).strip().lower()
        effort = (effort_aliases or {}).get(level, level)
    else:
        effort = _map_effort(effort, efforts, effort_aliases)
    _strip_reasoning(body)
    apply(body, enabled, effort)
    return body


class DialectResolver:
    """Maps a request's model alias -> its backend's reasoning dialect.

    Two small inputs, both hot-reloaded on mtime change:
      - gateway/reasoning.yaml: substring rules (served-model -> dialect) + default
      - gateway/litellm.yaml:   alias -> litellm target model string (authoritative
                                 map of what an alias currently resolves to)
    Keying on the *served model* (not the alias) is what makes this survive
    model swaps: `default` can point at NVFP4 today and DFlash2 tomorrow, and
    each is matched to its own dialect.
    """

    def __init__(self, config_path: Optional[str] = None, litellm_path: Optional[str] = None):
        self.config_path = config_path or os.environ.get(
            "SPARKSTATION_REASONING_FILE", "gateway/reasoning.yaml")
        self.litellm_path = litellm_path or os.environ.get(
            "SPARKSTATION_LITELLM_CONFIG", "gateway/litellm.yaml")
        # (match, dialect, efforts, effort_aliases)
        self.profiles = {}
        self.bases = {}
        self._rules: list[tuple[str, str, list, dict]] = []
        self._default = "passthrough"
        self._alias_to_model: dict[str, str] = {}
        self._cfg_mtime = 0.0
        self._litellm_mtime = 0.0
        self._load_config(force=True)
        self._load_litellm(force=True)

    def maybe_reload(self) -> None:
        self._load_config()
        self._load_litellm()

    def _load_config(self, force: bool = False) -> None:
        if yaml is None:
            return
        try:
            mtime = os.path.getmtime(self.config_path)
        except OSError:
            return
        if not force and mtime == self._cfg_mtime:
            return
        try:
            cfg = yaml.safe_load(open(self.config_path)) or {}
            self._rules = [
                (str(r["match"]), str(r["dialect"]),
                 [str(e).strip().lower() for e in (r.get("efforts") or [])],
                 {str(k).strip().lower(): str(v).strip().lower()
                  for k, v in (r.get("effort_aliases") or {}).items()})
                for r in (cfg.get("dialects") or []) if r.get("match")]
            self.profiles = cfg.get("profiles") or {}
            self._default = str(cfg.get("default", "passthrough"))
            self._cfg_mtime = mtime
            logger.info(f"Loaded {len(self._rules)} reasoning dialect rule(s) "
                        f"from {self.config_path} (default={self._default})")
        except Exception as e:
            logger.error(f"Failed to load {self.config_path}: {e}")

    def _load_litellm(self, force: bool = False) -> None:
        if yaml is None:
            return
        try:
            mtime = os.path.getmtime(self.litellm_path)
        except OSError:
            return
        if not force and mtime == self._litellm_mtime:
            return
        try:
            cfg = yaml.safe_load(open(self.litellm_path)) or {}
            m, bases = {}, {}
            for entry in (cfg.get("model_list") or []):
                name = entry.get("model_name")
                target = (entry.get("litellm_params") or {}).get("model", "")
                if name:
                    bases[name] = (entry.get("litellm_params") or {}).get("api_base")
                    m[name] = target
            self.bases = bases
            self._alias_to_model = m
            self._litellm_mtime = mtime
        except Exception as e:
            logger.error(f"Failed to load {self.litellm_path}: {e}")

    def served_name(self, alias: str) -> str:
        return self._alias_to_model.get(alias, "").removeprefix("openai/")

    def dialect_for(self, alias: str) -> str:
        return self.policy_for(alias)[0]

    def policy_for(self, alias: str):
        """(dialect, efforts, effort_aliases) for an alias's loaded backend."""
        served = self._alias_to_model.get(alias, alias) or alias
        for match, dialect, efforts, aliases in self._rules:
            # The staged TensorFold build has a mixed-case model ID. Restrict
            # its policy to this release, including behind the openai/ prefix.
            if dialect.startswith("deepseek_v41"):
                if served.rsplit("/", 1)[-1].casefold() == match.casefold():
                    return dialect, efforts, aliases
            elif match in served:
                return dialect, efforts, aliases
        return self._default, [], {}
