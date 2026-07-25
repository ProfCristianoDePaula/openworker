"""The curated model matrix — the only models we actively suggest, label, and vouch for.

Keyed by the FULL routed id, exactly as the ProviderRouter receives it — including reseller
"ugly names" like ``together:zai-org/GLM-5.2`` (bare ids route to the OpenAI default). Each
entry carries the UI display label and the model's capabilities, making this the single
source of truth the capability probe and the GUI's pickers read from.

Deliberately SMALL (owner call, 2026-07-04): current-generation, agent-capable (tool-calling)
models only. It is not user-editable — users can still add any custom model string, which
falls back to the conservative heuristics in ``capabilities.py`` at their own risk of
degraded results. Ids verified against vendor/reseller catalogs on 2026-07-04; refresh the
reseller rows when catalogs rotate (they rename on every model generation).

Resellers: Together + Fireworks for now. TODO: add Groq and OpenRouter entries here AND their
descriptors in ``registry.py`` once the current provider surface is tested — deliberately
deferred to bound how much needs verifying at once.

OpenCode Zen + Go (2026-07): two independent picker entries that happen to share the
upstream OpenAI-compatible endpoint and the `OPENCODE_API_KEY` env-var fallback. Each has
its own curated roster — Zen fronts frontier credit-tier models; Go is the flat-rate
subscription tier. The user can configure either, both, or neither; the entries don't
share a stored api_key.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import ModelCapabilities

_AGENTIC = ModelCapabilities(
    tools=True, vision=False, parallel_tool_calls=True, streaming=True
)
# The native three (OpenAI, Anthropic, Gemini) all take PDFs directly; every
# OpenAI-compatible vendor and reseller in the matrix does not (their chat APIs have
# no inline file part — checked 2026-07-17), so those fall back via pdf_support.py.
_AGENTIC_VISION = ModelCapabilities(
    tools=True, vision=True, pdf=True, parallel_tool_calls=True, streaming=True
)


@dataclass(frozen=True)
class ModelEntry:
    label: str  # UI display name, e.g. "GLM-5.2 · via Together"
    caps: ModelCapabilities = _AGENTIC


MATRIX: dict[str, ModelEntry] = {
    # -- first-party ------------------------------------------------------------
    # GPT-5.6 (2026-07-09): number = generation, Sol/Terra/Luna = capability tiers.
    # Bare "gpt-5.6" aliases to Sol server-side; we list the explicit tier ids only.
    # Rolling out — accounts without access get a friendly error (providers/errors.py).
    "gpt-5.6-sol": ModelEntry("GPT-5.6 Sol · OpenAI", _AGENTIC_VISION),
    "gpt-5.6-terra": ModelEntry("GPT-5.6 Terra · OpenAI", _AGENTIC_VISION),
    "gpt-5.6-luna": ModelEntry("GPT-5.6 Luna · OpenAI", _AGENTIC_VISION),
    "gpt-5.5": ModelEntry("GPT-5.5 · OpenAI", _AGENTIC_VISION),
    # Fable 5 (2026-06-09) is GA; its Mythos 5 sibling is approved-orgs-only, so it
    # stays out of a picker meant for the public.
    "anthropic:claude-fable-5": ModelEntry(
        "Claude Fable 5 · Anthropic", _AGENTIC_VISION
    ),
    "anthropic:claude-opus-4-8": ModelEntry(
        "Claude Opus 4.8 · Anthropic", _AGENTIC_VISION
    ),
    "anthropic:claude-sonnet-4-6": ModelEntry(
        "Claude Sonnet 4.6 · Anthropic", _AGENTIC_VISION
    ),
    "anthropic:claude-haiku-4-5": ModelEntry(
        "Claude Haiku 4.5 · Anthropic", _AGENTIC_VISION
    ),
    # Gemini 3 (thought signatures required in tool loops — carried via the `_gemini`
    # message sidecar, see gemini_provider.py; ids from the vendor catalog 2026-07-22).
    "gemini:gemini-3.1-pro-preview": ModelEntry(
        "Gemini 3.1 Pro · Google", _AGENTIC_VISION
    ),
    "gemini:gemini-3.6-flash": ModelEntry("Gemini 3.6 Flash · Google", _AGENTIC_VISION),
    "gemini:gemini-2.5-pro": ModelEntry("Gemini 2.5 Pro · Google", _AGENTIC_VISION),
    "gemini:gemini-2.5-flash": ModelEntry("Gemini 2.5 Flash · Google", _AGENTIC_VISION),
    # -- direct OpenAI-compatible vendors ----------------------------------------
    "zai:glm-5.2": ModelEntry("GLM-5.2 · Z AI"),
    "deepseek:deepseek-v4-flash": ModelEntry("DeepSeek V4 Flash · DeepSeek"),
    "deepseek:deepseek-v4-pro": ModelEntry("DeepSeek V4 Pro · DeepSeek"),
    "kimi:kimi-k2.6": ModelEntry("Kimi K2.6 · Moonshot"),
    "minimax:MiniMax-M2.5": ModelEntry("MiniMax M2.5 · MiniMax"),
    "qwen:qwen3-max": ModelEntry("Qwen3 Max · Alibaba"),
    "xai:grok-4.3": ModelEntry("Grok 4.3 · xAI"),
    "mistral:mistral-large-latest": ModelEntry("Mistral Large · Mistral"),
    # -- resellers (their model namespaces, verbatim) -----------------------------
    "together:thinkingmachines/Inkling": ModelEntry("Inkling · via Together"),
    "together:zai-org/GLM-5.2": ModelEntry("GLM-5.2 · via Together"),
    # Kimi K3 (2026-07-16) is not on Together yet — weights land ~07-27; revisit then.
    "together:moonshotai/Kimi-K2.7-Code": ModelEntry("Kimi K2.7 Code · via Together"),
    "together:moonshotai/Kimi-K2.6": ModelEntry("Kimi K2.6 · via Together"),
    "together:deepseek-ai/DeepSeek-V4-Pro": ModelEntry(
        "DeepSeek V4 Pro · via Together"
    ),
    "together:meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8": ModelEntry(
        "Llama 4 Maverick · via Together"
    ),
    "fireworks:accounts/fireworks/models/glm-5p2": ModelEntry(
        "GLM-5.2 · via Fireworks"
    ),
    "fireworks:accounts/fireworks/models/kimi-k2p6": ModelEntry(
        "Kimi K2.6 · via Fireworks"
    ),
    "fireworks:accounts/fireworks/models/deepseek-v4-pro": ModelEntry(
        "DeepSeek V4 Pro · via Fireworks"
    ),
    "fireworks:accounts/fireworks/models/llama4-maverick-instruct-basic": ModelEntry(
        "Llama 4 Maverick · via Fireworks"
    ),
    # -- OpenCode (opencode.ai/zen) — curated aggregator rosters. Each picker entry
    # stores its own api_key and points at its own OpenAI-compatible /v1/chat/completions
    # endpoint (`https://opencode.ai/zen/v1/` for Zen, `https://opencode.ai/zen/go/v1/` for Go).
    "opencode_zen:claude-fable-5": ModelEntry("Claude Fable 5 · OpenCode Zen"),
    "opencode_zen:claude-opus-5": ModelEntry("Claude Opus 5 · OpenCode Zen"),
    "opencode_zen:claude-opus-4-8": ModelEntry("Claude Opus 4.8 · OpenCode Zen"),
    "opencode_zen:claude-opus-4-7": ModelEntry("Claude Opus 4.7 · OpenCode Zen"),
    "opencode_zen:claude-opus-4-6": ModelEntry("Claude Opus 4.6 · OpenCode Zen"),
    "opencode_zen:claude-opus-4-5": ModelEntry("Claude Opus 4.5 · OpenCode Zen"),
    "opencode_zen:claude-opus-4-1": ModelEntry("Claude Opus 4.1 · OpenCode Zen"),
    "opencode_zen:claude-sonnet-5": ModelEntry("Claude Sonnet 5 · OpenCode Zen"),
    "opencode_zen:claude-sonnet-4-6": ModelEntry("Claude Sonnet 4.6 · OpenCode Zen"),
    "opencode_zen:claude-sonnet-4-5": ModelEntry("Claude Sonnet 4.5 · OpenCode Zen"),
    "opencode_zen:claude-sonnet-4": ModelEntry("Claude Sonnet 4 · OpenCode Zen"),
    "opencode_zen:claude-haiku-4-5": ModelEntry("Claude Haiku 4.5 · OpenCode Zen"),
    "opencode_zen:gemini-3.6-flash": ModelEntry("Gemini 3.6 Flash · OpenCode Zen"),
    "opencode_zen:gemini-3.5-flash-lite": ModelEntry("Gemini 3.5 Flash Lite · OpenCode Zen"),
    "opencode_zen:gemini-3.5-flash": ModelEntry("Gemini 3.5 Flash · OpenCode Zen"),
    "opencode_zen:gemini-3.1-pro": ModelEntry("Gemini 3.1 Pro · OpenCode Zen"),
    "opencode_zen:gemini-3-flash": ModelEntry("Gemini 3 Flash · OpenCode Zen"),
    "opencode_zen:gpt-5.6-sol": ModelEntry("GPT-5.6 Sol · OpenCode Zen"),
    "opencode_zen:gpt-5.6-terra": ModelEntry("GPT-5.6 Terra · OpenCode Zen"),
    "opencode_zen:gpt-5.6-luna": ModelEntry("GPT-5.6 Luna · OpenCode Zen"),
    "opencode_zen:gpt-5.5": ModelEntry("GPT-5.5 · OpenCode Zen"),
    "opencode_zen:gpt-5.5-pro": ModelEntry("GPT-5.5 Pro · OpenCode Zen"),
    "opencode_zen:gpt-5.4": ModelEntry("GPT-5.4 · OpenCode Zen"),
    "opencode_zen:gpt-5.4-pro": ModelEntry("GPT-5.4 Pro · OpenCode Zen"),
    "opencode_zen:gpt-5.4-mini": ModelEntry("GPT-5.4 Mini · OpenCode Zen"),
    "opencode_zen:gpt-5.4-nano": ModelEntry("GPT-5.4 Nano · OpenCode Zen"),
    "opencode_zen:gpt-5.3-codex-spark": ModelEntry("GPT-5.3 Codex Spark · OpenCode Zen"),
    "opencode_zen:gpt-5.3-codex": ModelEntry("GPT-5.3 Codex · OpenCode Zen"),
    "opencode_zen:gpt-5.2": ModelEntry("GPT-5.2 · OpenCode Zen"),
    "opencode_zen:gpt-5.2-codex": ModelEntry("GPT-5.2 Codex · OpenCode Zen"),
    "opencode_zen:gpt-5.1": ModelEntry("GPT-5.1 · OpenCode Zen"),
    "opencode_zen:gpt-5.1-codex-max": ModelEntry("GPT-5.1 Codex Max · OpenCode Zen"),
    "opencode_zen:gpt-5.1-codex": ModelEntry("GPT-5.1 Codex · OpenCode Zen"),
    "opencode_zen:gpt-5.1-codex-mini": ModelEntry("GPT-5.1 Codex Mini · OpenCode Zen"),
    "opencode_zen:gpt-5": ModelEntry("GPT-5 · OpenCode Zen"),
    "opencode_zen:gpt-5-codex": ModelEntry("GPT-5 Codex · OpenCode Zen"),
    "opencode_zen:gpt-5-nano": ModelEntry("GPT-5 Nano · OpenCode Zen"),
    "opencode_zen:grok-build-0.1": ModelEntry("Grok Build 0.1 · OpenCode Zen"),
    "opencode_zen:grok-4.5": ModelEntry("Grok 4.5 · OpenCode Zen"),
    "opencode_zen:deepseek-v4-pro": ModelEntry("DeepSeek V4 Pro · OpenCode Zen"),
    "opencode_zen:deepseek-v4-flash": ModelEntry("DeepSeek V4 Flash · OpenCode Zen"),
    "opencode_zen:deepseek-v4-flash-free": ModelEntry(
        "DeepSeek V4 Flash Free · OpenCode Zen"
    ),
    "opencode_zen:glm-5.2": ModelEntry("GLM 5.2 · OpenCode Zen"),
    "opencode_zen:glm-5.1": ModelEntry("GLM 5.1 · OpenCode Zen"),
    "opencode_zen:glm-5": ModelEntry("GLM 5 · OpenCode Zen"),
    "opencode_zen:minimax-m3": ModelEntry("MiniMax M3 · OpenCode Zen"),
    "opencode_zen:minimax-m2.7": ModelEntry("MiniMax M2.7 · OpenCode Zen"),
    "opencode_zen:minimax-m2.5": ModelEntry("MiniMax M2.5 · OpenCode Zen"),
    "opencode_zen:kimi-k2.7-code": ModelEntry("Kimi K2.7 Code · OpenCode Zen"),
    "opencode_zen:kimi-k2.6": ModelEntry("Kimi K2.6 · OpenCode Zen"),
    "opencode_zen:kimi-k2.5": ModelEntry("Kimi K2.5 · OpenCode Zen"),
    "opencode_zen:qwen3.6-plus": ModelEntry("Qwen3.6 Plus · OpenCode Zen"),
    "opencode_zen:qwen3.5-plus": ModelEntry("Qwen3.5 Plus · OpenCode Zen"),
    "opencode_zen:big-pickle": ModelEntry("Big Pickle · OpenCode Zen"),
    "opencode_zen:mimo-v2.5-free": ModelEntry("Mimo V2.5 Free · OpenCode Zen"),
    "opencode_zen:ling-3.0-flash-free": ModelEntry("Ling 3.0 Flash Free · OpenCode Zen"),
    "opencode_zen:nemotron-3-ultra-free": ModelEntry(
        "Nemotron 3 Ultra Free · OpenCode Zen"
    ),
    "opencode_zen:north-mini-code-free": ModelEntry("North Mini Code Free · OpenCode Zen"),
    "opencode_zen:laguna-s-2.1-free": ModelEntry("Laguna S 2.1 Free · OpenCode Zen"),
    "opencode_go:minimax-m3": ModelEntry("MiniMax M3 · OpenCode Go"),
    "opencode_go:minimax-m2.7": ModelEntry("MiniMax M2.7 · OpenCode Go"),
    "opencode_go:minimax-m2.5": ModelEntry("MiniMax M2.5 · OpenCode Go"),
    "opencode_go:kimi-k3": ModelEntry("Kimi K3 · OpenCode Go"),
    "opencode_go:kimi-k2.7-code": ModelEntry("Kimi K2.7 Code · OpenCode Go"),
    "opencode_go:kimi-k2.6": ModelEntry("Kimi K2.6 · OpenCode Go"),
    "opencode_go:kimi-k2.5": ModelEntry("Kimi K2.5 · OpenCode Go"),
    "opencode_go:glm-5.2": ModelEntry("GLM 5.2 · OpenCode Go"),
    "opencode_go:glm-5.1": ModelEntry("GLM 5.1 · OpenCode Go"),
    "opencode_go:glm-5": ModelEntry("GLM 5 · OpenCode Go"),
    "opencode_go:deepseek-v4-pro": ModelEntry("DeepSeek V4 Pro · OpenCode Go"),
    "opencode_go:deepseek-v4-flash": ModelEntry("DeepSeek V4 Flash · OpenCode Go"),
    "opencode_go:qwen3.7-max": ModelEntry("Qwen3.7 Max · OpenCode Go"),
    "opencode_go:qwen3.7-plus": ModelEntry("Qwen3.7 Plus · OpenCode Go"),
    "opencode_go:qwen3.6-plus": ModelEntry("Qwen3.6 Plus · OpenCode Go"),
    "opencode_go:qwen3.5-plus": ModelEntry("Qwen3.5 Plus · OpenCode Go"),
    "opencode_go:mimo-v2-pro": ModelEntry("Mimo V2 Pro · OpenCode Go"),
    "opencode_go:mimo-v2-omni": ModelEntry("Mimo V2 Omni · OpenCode Go"),
    "opencode_go:mimo-v2.5-pro": ModelEntry("Mimo V2.5 Pro · OpenCode Go"),
    "opencode_go:mimo-v2.5": ModelEntry("Mimo V2.5 · OpenCode Go"),
    "opencode_go:hy3": ModelEntry("Hy3 · OpenCode Go"),
    "opencode_go:hy3-preview": ModelEntry("Hy3 Preview · OpenCode Go"),
    "opencode_go:grok-4.5": ModelEntry("Grok 4.5 · OpenCode Go"),
}


def entry_for(model: str) -> ModelEntry | None:
    return MATRIX.get(model)


def model_labels() -> dict[str, str]:
    """Full-id → display-label map, shipped to the GUI so every picker shows human names."""
    return {mid: e.label for mid, e in MATRIX.items()}


def models_for_provider(provider: str) -> list[str]:
    """BARE model ids (prefix stripped) the matrix curates for a provider — feeds the
    Settings pane's suggestions and the composer picker so both stay in lockstep with the
    matrix. OpenAI entries are stored without a prefix (bare ids route to the OpenAI
    default), so its list is every un-prefixed id."""
    if provider == "openai":
        return [mid for mid in MATRIX if ":" not in mid]
    prefix = provider + ":"
    return [mid[len(prefix) :] for mid in MATRIX if mid.startswith(prefix)]
