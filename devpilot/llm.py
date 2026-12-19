from __future__ import annotations

from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from . import config

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
    "google": "gemini-2.5-flash",
    "ollama": "llama3.1",
    "fake": "offline",
}


def resolve(provider: Optional[str] = None, model: Optional[str] = None) -> tuple[str, str]:
    """Fill in defaults: returns (provider, model) exactly as they will be used."""
    provider = (provider or config.LLM_PROVIDER).strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}. Use one of: {sorted(DEFAULT_MODELS)}")
    env_model = config.LLM_MODEL if provider == config.LLM_PROVIDER else ""
    model = model or env_model or DEFAULT_MODELS[provider]
    return provider, model


def _fake_model() -> BaseChatModel:
    """Offline stand-in so the whole CLI can run with no API key (answers are canned)."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(
        responses=["[offline model] No LLM is configured, so I can't write an answer. "
                   "The retrieved code is listed under Sources below."]
    )


def build(provider: str, model: str) -> BaseChatModel:
    """Create the chat model. Provider packages are imported only when used."""
    if provider == "fake":
        return _fake_model()
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=0)
    raise ValueError(f"Unknown provider {provider!r}")


def get_chat_model(provider: Optional[str] = None, model: Optional[str] = None) -> BaseChatModel:
    return build(*resolve(provider, model))
