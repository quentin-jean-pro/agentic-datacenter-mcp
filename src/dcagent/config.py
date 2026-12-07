"""Settings from environment / .env. Keys are SecretStr: never printed, never logged."""

from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from dcagent.agent.embeddings import (
    EmbeddingProvider,
    GeminiEmbeddings,
    HashingEmbeddings,
    OpenAICompatEmbeddings,
)
from dcagent.agent.llm import ChatProvider, FallbackChat, GeminiChat, OpenAICompatChat


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # chat: providers tried in this order (only those with a key are used)
    dcagent_chat_chain: str = "gemini,mistral,openai,ollama"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    mistral_api_key: SecretStr | None = None
    mistral_model: str = "mistral-small-latest"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b-instruct"

    # embeddings: ONE space, no fallback (see agent/embeddings.py)
    dcagent_embeddings: str = "gemini"  # gemini | mistral | openai | ollama | hashing
    dcagent_embedding_dim: int = 768


def build_chat(s: Settings) -> ChatProvider:
    chain = []
    for name in [x.strip() for x in s.dcagent_chat_chain.split(",") if x.strip()]:
        if name == "gemini" and s.gemini_api_key:
            chain.append(GeminiChat(s.gemini_api_key, s.gemini_model))
        elif name == "mistral" and s.mistral_api_key:
            chain.append(
                OpenAICompatChat(
                    "mistral", "https://api.mistral.ai/v1", s.mistral_model, s.mistral_api_key
                )
            )
        elif name == "openai" and s.openai_api_key:
            chain.append(
                OpenAICompatChat("openai", s.openai_base_url, s.openai_model, s.openai_api_key)
            )
        elif name == "ollama" and s.ollama_enabled:
            chain.append(OpenAICompatChat("ollama", s.ollama_base_url, s.ollama_model))
    return FallbackChat(chain)


def build_embeddings(s: Settings) -> EmbeddingProvider:
    kind = s.dcagent_embeddings
    if kind == "gemini" and s.gemini_api_key:
        return GeminiEmbeddings(s.gemini_api_key, dim=s.dcagent_embedding_dim)
    if kind == "mistral" and s.mistral_api_key:
        return OpenAICompatEmbeddings(
            "mistral", "https://api.mistral.ai/v1", "mistral-embed", 1024, s.mistral_api_key
        )
    if kind == "openai" and s.openai_api_key:
        return OpenAICompatEmbeddings(
            "openai",
            s.openai_base_url,
            "text-embedding-3-small",
            1536,
            s.openai_api_key,
            dim=s.dcagent_embedding_dim,
        )
    if kind == "ollama":
        return OpenAICompatEmbeddings("ollama", s.ollama_base_url, "nomic-embed-text", 768)
    return HashingEmbeddings()
