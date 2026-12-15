"""Reasoning-control normalization: clients express intent, the gateway
translates it into the loaded template's dialect AND vocabulary.

The vocabulary half matters because Qwen3.8-Flash-Next's chat template does not
ignore an unsupported effort - it raises:
    'Unexpected reasoning effort high. Supported types are xhigh, medium, low.'
so an un-mapped "high" from a client is a 400, not a degraded answer.
"""
from pathlib import Path

import pytest

from gateway.reasoning import DialectResolver, apply_client_default, normalize

pytestmark = pytest.mark.unit

FLASH_NEXT = dict(efforts=["low", "medium", "xhigh"],
                  effort_aliases={"high": "xhigh", "max": "xhigh", "minimal": "low"})


def _norm(body, **kw):
    return normalize(body, "qwen_enable_thinking", kw.get("efforts"), kw.get("effort_aliases"))


class TestKeyTranslation:
    def test_thinking_false_becomes_enable_thinking(self):
        """`thinking` is not a variable in this template; `enable_thinking` is.

        Sending `thinking: false` verbatim leaves enable_thinking undefined, and
        the template treats undefined as ON - the opposite of the client's ask.
        """
        body = {"chat_template_kwargs": {"thinking": False}}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}

    def test_top_level_reasoning_bool_translated(self):
        body = {"reasoning": False}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        assert "reasoning" not in body

    def test_effort_rides_inside_chat_template_kwargs(self):
        """Top-level reasoning_effort is consumed by LiteLLM and never forwarded."""
        body = {"reasoning_effort": "low"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["reasoning_effort"] == "low"
        assert "reasoning_effort" not in body

    def test_effort_implies_thinking_on(self):
        body = {"reasoning_effort": "medium"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["enable_thinking"] is True


class TestEffortVocabulary:
    def test_high_maps_to_xhigh_instead_of_raising(self):
        body = {"reasoning_effort": "high"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["reasoning_effort"] == "xhigh"

    def test_unknown_effort_degrades_not_raises(self):
        body = {"reasoning_effort": "turbo"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["reasoning_effort"] == "medium"

    def test_supported_value_passes_through(self):
        body = {"reasoning_effort": "xhigh"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["reasoning_effort"] == "xhigh"

    def test_no_vocabulary_declared_leaves_value_alone(self):
        """Dialects without a recorded vocabulary keep the old behaviour."""
        body = {"reasoning_effort": "high"}
        _norm(body)
        assert body["chat_template_kwargs"]["reasoning_effort"] == "high"

    def test_effort_off_word_disables_thinking(self):
        body = {"reasoning_effort": "none"}
        _norm(body, **FLASH_NEXT)
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        assert "reasoning_effort" not in body["chat_template_kwargs"]


class TestNoSignal:
    def test_request_without_any_signal_untouched(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        _norm(body, **FLASH_NEXT)
        assert body == {"messages": [{"role": "user", "content": "hi"}]}


class TestResolver:
    def test_flash_next_rule_matches_both_served_names(self, tmp_path):
        cfg = tmp_path / "reasoning.yaml"
        cfg.write_text(
            "dialects:\n"
            '  - match: "flash-next"\n'
            "    dialect: qwen_enable_thinking\n"
            "    efforts: [low, medium, xhigh]\n"
            "    effort_aliases: {high: xhigh}\n"
            'default: passthrough\n')
        lite = tmp_path / "litellm.yaml"
        lite.write_text(
            "model_list:\n"
            "  - model_name: default\n"
            "    litellm_params: {model: openai/qwen3.8-flash-next}\n"
            "  - model_name: rollback\n"
            "    litellm_params: {model: openai/qwen-flash-next}\n"
            "  - model_name: other\n"
            "    litellm_params: {model: openai/glm-5.3-flash}\n")
        r = DialectResolver(str(cfg), str(lite))
        for alias in ("default", "rollback"):
            dialect, efforts, aliases = r.policy_for(alias)
            assert dialect == "qwen_enable_thinking"
            assert efforts == ["low", "medium", "xhigh"]
            assert aliases["high"] == "xhigh"
        assert r.policy_for("other")[0] == "passthrough"


@pytest.fixture
def staged_resolver(tmp_path):
    lite = tmp_path / "litellm.yaml"
    lite.write_text(
        "model_list:\n"
        "  - model_name: default\n"
        "    litellm_params: {model: openai/DeepSeek-V4.1-Flash-1214-numeric}\n"
        "  - model_name: vision\n"
        "    litellm_params: {model: openai/deepseek-v4.1-flash-1214-numeric}\n"
        "  - model_name: rollback\n"
        "    litellm_params: {model: openai/glm-5.3-flash}\n")
    return DialectResolver(Path(__file__).parents[1] / "gateway/reasoning.yaml", lite)


@pytest.mark.parametrize("level,expected", [
    ("minimal", "25"), ("low", "50"), ("medium", "63"), ("high", "75"),
    ("xhigh", "88"), ("max", "100"), ("maximum", "100"), (37, "37"), ("1", "1"),
])
def test_deepseek_effort(staged_resolver, level, expected):
    for alias in ("default", "vision", "DeepSeek-V4.1-Flash-1214-numeric"):
        body = {"reasoning_effort": level}
        normalize(body, *staged_resolver.policy_for(alias))
        assert body == {"chat_template_kwargs": {
            "enable_thinking": True, "reasoning_effort": expected}}


@pytest.mark.parametrize("body", [
    {"reasoning": False}, {"reasoning_effort": "none"}, {"thinking": False},
    {"thinking": {"type": "disabled"}, "reasoning_effort": "max"},
    {"chat_template_kwargs": {"thinking": {"type": "disabled"}}},
    {"reasoning": {"enabled": False, "effort": "high"}},
])
def test_deepseek_off_overrides_client_default(staged_resolver, body):
    apply_client_default(body, "high")
    normalize(body, *staged_resolver.policy_for("default"))
    assert body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_deepseek_preserves_vision_and_tool_history(staged_resolver):
    messages = [{"role": "user", "content": [{"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                {"role": "assistant", "reasoning_content": "prior", "content": "ok"}]
    body = {"messages": messages, "chat_template_kwargs": {"clear_thinking": False},
            "reasoning": {"effort": "xhigh"}}
    normalize(body, *staged_resolver.policy_for("vision"))
    assert body == {"messages": messages, "chat_template_kwargs": {
        "clear_thinking": False, "enable_thinking": True, "reasoning_effort": "88"}}


def test_deepseek_defaults_and_rollback(staged_resolver):
    policy = staged_resolver.policy_for("default")
    assert normalize({}, *policy) == {}
    body = {}
    apply_client_default(body, "low")
    assert normalize(body, *policy) == {"chat_template_kwargs": {
        "enable_thinking": True, "reasoning_effort": "50"}}
    assert staged_resolver.dialect_for("rollback") == "qwen_enable_thinking"
    assert staged_resolver.dialect_for("deepseek-v4-flash-0731") == "passthrough"
    assert staged_resolver.dialect_for("deepseek-v4.1-flash-1214-other") == "passthrough"


@pytest.mark.parametrize("level", ["minimal", "low", "medium", "high", "xhigh", "max"])
def test_stock_deepseek_keeps_named_levels(staged_resolver, level):
    policy = staged_resolver.policy_for("DeepSeek-V4.1-Flash-1214")
    body = {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": level}}
    assert normalize(body, *policy) == {"chat_template_kwargs": {
        "enable_thinking": True, "reasoning_effort": level}}


def test_deepseek_profile_and_glm_rollback(tmp_path, monkeypatch, staged_resolver):
    from supervisor import models_config as config

    # Resolve the checked-in profiles without site-specific overrides.
    root = Path(__file__).parents[1]
    (tmp_path / "models.yaml").write_bytes((root / "models.yaml").read_bytes())
    monkeypatch.setattr(config, "find_sparkstation_root", lambda: tmp_path)
    services = []
    for profile, alias, dialect in [
        ("deepseek", "ds1214", "deepseek_v41_numeric"),
        ("deep", "glm5.3-flash", "qwen_enable_thinking"),
    ]:
        assert config.get_default_model_alias(profile) == alias
        assert config.get_vision_model_alias(profile) == alias
        assert alias in config.get_vision_capable_aliases(profile)
        models = {m.alias: m for m in config.get_profile_models(profile)}
        assert staged_resolver.dialect_for(models.pop(alias).name) == dialect
        services.append(set(models))
    assert services[0] == services[1]
