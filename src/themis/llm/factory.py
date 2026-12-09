"""Build the configured provider: ``THEMIS_LLM_PROVIDER`` picks the core, settings add
retries, the response cache and usage recording around it (ADR-0003)."""

from __future__ import annotations

from themis.config import Settings
from themis.llm.base import LLMError, LLMProvider, Prices
from themis.llm.fake import FakeProvider
from themis.llm.ollama import OllamaProvider
from themis.llm.openai_compat import OpenAICompatibleProvider
from themis.llm.wrappers import Caching, Recorder, Recording, Retrying


class ProviderNotConfiguredError(LLMError):
    """The chosen provider can't run with the current settings."""


def core_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider:
        case "local":
            return OllamaProvider(
                settings.llm_model,
                settings.ollama_url,
                settings.llm_timeout_s,
                think=settings.ollama_think,
                num_ctx=settings.ollama_num_ctx,
            )
        case "fake":
            return FakeProvider()
        case "hosted":
            if not settings.hosted_url:
                raise ProviderNotConfiguredError(
                    "THEMIS_LLM_PROVIDER=hosted needs THEMIS_HOSTED_URL: the base URL of "
                    "an OpenAI-compatible API, e.g. https://<vendor>/v1"
                )
            prices = Prices({settings.llm_model: (settings.hosted_price_in,
                                                  settings.hosted_price_out)})  # fmt: skip
            return OpenAICompatibleProvider(
                settings.llm_model,
                settings.hosted_url,
                settings.hosted_api_key.get_secret_value(),
                prices,
                settings.llm_timeout_s,
            )
    raise ProviderNotConfiguredError(f"unknown THEMIS_LLM_PROVIDER {settings.llm_provider!r}")


def build_llm(settings: Settings, recorder: Recorder, core: LLMProvider | None = None) -> Recording:
    """The provider the agent uses: Recording(Caching(Retrying(core)))."""
    provider: LLMProvider = core or core_provider(settings)
    provider = Retrying(provider, attempts=settings.llm_max_attempts)
    if settings.llm_cache != "off":
        provider = Caching(provider, settings.llm_cache_dir, settings.llm_cache)
    return Recording(provider, recorder)
