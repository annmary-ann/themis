"""Build the configured provider: ``THEMIS_LLM_PROVIDER`` picks the core, settings add
retries, the response cache and usage recording around it (ADR-0003)."""

from __future__ import annotations

from themis.config import Settings
from themis.llm.base import LLMError, LLMProvider
from themis.llm.fake import FakeProvider
from themis.llm.ollama import OllamaProvider
from themis.llm.wrappers import Caching, Recorder, Recording, Retrying


class ProviderNotConfiguredError(LLMError):
    """The chosen provider can't run with the current settings."""


def core_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider:
        case "local":
            return OllamaProvider(settings.llm_model, settings.ollama_url, settings.llm_timeout_s)
        case "fake":
            return FakeProvider()
        case "hosted":
            # The hosted vendor hasn't been chosen yet (#17). Adding one means one
            # class here with the same complete/stream methods, plus its prices.
            raise ProviderNotConfiguredError(
                "THEMIS_LLM_PROVIDER=hosted: no hosted vendor is implemented yet; "
                "use local (Ollama) or fake"
            )
    raise ProviderNotConfiguredError(f"unknown THEMIS_LLM_PROVIDER {settings.llm_provider!r}")


def build_llm(settings: Settings, recorder: Recorder, core: LLMProvider | None = None) -> Recording:
    """The provider the agent uses: Recording(Caching(Retrying(core)))."""
    provider: LLMProvider = core or core_provider(settings)
    provider = Retrying(provider, attempts=settings.llm_max_attempts)
    if settings.llm_cache != "off":
        provider = Caching(provider, settings.llm_cache_dir, settings.llm_cache)
    return Recording(provider, recorder)
