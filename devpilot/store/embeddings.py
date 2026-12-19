from __future__ import annotations

import hashlib
import math
import re
from typing import Optional

from langchain_core.embeddings import Embeddings

from .. import config

DEFAULT_MODELS = {
    "openai": "text-embedding-3-small",
    "google": "gemini-embedding-001",
    "ollama": "nomic-embed-text",
    "fake": "hashing-384",
}

# Splits identifiers into words: validate_token -> validate, token; SessionManager -> Session, Manager
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


class HashingEmbeddings(Embeddings):
    """Offline, free, deterministic embeddings for tests and demos (no API key needed).

    Each word is hashed into one of `dim` buckets, so texts that share words get similar
    vectors. It is NOT semantic (it can't match 'login' with 'authentication'), but it is
    enough to test the whole pipeline end to end.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _WORD.findall(text):
            # md5, NOT Python's hash(): hash() changes on every run, which would break saved indexes
            digest = hashlib.md5(word.lower().encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vec[bucket] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1.0   # avoid an all-zero vector (undefined cosine similarity)
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def resolve(provider: Optional[str] = None, model: Optional[str] = None) -> tuple[str, str]:
    """Fill in defaults: returns (provider, model) exactly as they will be used and recorded."""
    provider = (provider or config.EMBEDDING_PROVIDER).strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER {provider!r}. Use one of: {sorted(DEFAULT_MODELS)}")
    env_model = config.EMBEDDING_MODEL if provider == config.EMBEDDING_PROVIDER else ""
    model = model or env_model or DEFAULT_MODELS[provider]
    return provider, model


def build(provider: str, model: str) -> Embeddings:
    """Create the embeddings object. Provider packages are imported only when used."""
    if provider == "fake":
        return HashingEmbeddings()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model)
    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model)
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model)
    raise ValueError(f"Unknown provider {provider!r}")


def get_embeddings(provider: Optional[str] = None, model: Optional[str] = None) -> Embeddings:
    return build(*resolve(provider, model))