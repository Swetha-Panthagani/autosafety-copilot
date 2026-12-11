from app.config import Settings
from app.llm.base import LLMProvider


def create_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        from app.llm.fake import FakeLLM

        return FakeLLM()
    if settings.llm_provider == "gemini":
        from app.llm.gemini_provider import GeminiProvider

        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        return GeminiProvider(settings.gemini_model, settings.llm_max_tokens, key)

    from app.llm.anthropic_provider import AnthropicProvider

    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    return AnthropicProvider(
        settings.anthropic_model, settings.anthropic_effort, settings.llm_max_tokens, key
    )
