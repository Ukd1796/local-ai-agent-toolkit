"""Model interfaces and provider adapters."""

from .interface import ModelClient, ModelError
from .ollama import LocalOllama

__all__ = ["LocalOllama", "ModelClient", "ModelError"]
