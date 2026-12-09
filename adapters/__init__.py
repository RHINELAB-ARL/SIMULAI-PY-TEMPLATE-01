"""Unified Compute & Backend Adapters for PyTorch, JAX, CuPy, NumPy, and Custom Engines."""

from .base import ComputeAdapter, AdapterCapabilities
from .custom_engine import (
    CustomEngineAdapter,
    get_adapter,
    list_engines,
    load_engines_from_yaml,
    register_engine,
)

__all__ = [
    "ComputeAdapter",
    "AdapterCapabilities",
    "CustomEngineAdapter",
    "get_adapter",
    "list_engines",
    "load_engines_from_yaml",
    "register_engine",
]
