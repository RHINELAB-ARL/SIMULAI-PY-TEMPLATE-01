from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type, Union
import numpy as np

from .base import AdapterCapabilities, ComputeAdapter
from .numpy_adapter import NumPyAdapter

_ENGINE_REGISTRY: Dict[str, Union[Type[ComputeAdapter], Callable[..., ComputeAdapter], str]] = {
    "numpy": "adapters.numpy_adapter:NumPyAdapter",
    "pytorch": "adapters.pytorch_adapter:PyTorchAdapter",
    "torch": "adapters.pytorch_adapter:PyTorchAdapter",
    "jax": "adapters.jax_adapter:JAXAdapter",
    "cupy": "adapters.cupy_adapter:CuPyAdapter",
}


def register_engine(
    name: str,
    target: Union[Type[ComputeAdapter], Callable[..., ComputeAdapter], str],
    overwrite: bool = True,
) -> None:
    """Register a custom ComputeAdapter class, factory function, or 'module:Class' path."""
    key = name.strip().lower()
    if not overwrite and key in _ENGINE_REGISTRY:
        raise ValueError(f"Engine '{key}' is already registered.")
    _ENGINE_REGISTRY[key] = target


def list_engines() -> List[str]:
    """Return all registered backend/engine names."""
    return sorted(_ENGINE_REGISTRY.keys())


def _resolve_target(target: Union[Type[ComputeAdapter], Callable[..., ComputeAdapter], str]) -> Callable[..., ComputeAdapter]:
    if isinstance(target, str):
        if ":" not in target:
            raise ValueError(f"Invalid target '{target}'. Expected 'module.path:ClassName'.")
        mod_name, attr_name = target.split(":", 1)
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    return target


def load_engines_from_yaml(yaml_path: Union[str, Path]) -> List[str]:
    """Load and register engines declared in config/custom_engines.yaml."""
    import yaml

    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Engine config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    engines = data.get("engines", {})
    loaded: List[str] = []
    for name, spec in engines.items():
        if isinstance(spec, dict) and "target" in spec:
            register_engine(name, spec["target"])
            loaded.append(name)
    return loaded


def get_adapter(backend: str = "auto", **kwargs: Any) -> ComputeAdapter:
    """Instantiate a compute adapter by name, 'module:Class', or 'auto' hardware detection."""
    key = backend.strip().lower()

    if key == "auto":
        for candidate in ("pytorch", "jax", "cupy", "numpy"):
            try:
                adapter = get_adapter(candidate, **kwargs)
                if candidate == "numpy" or adapter.is_gpu:
                    return adapter
            except Exception:
                continue
        return NumPyAdapter(**kwargs)

    if ":" in backend:
        cls_or_fn = _resolve_target(backend)
        return cls_or_fn(**kwargs)

    if key not in _ENGINE_REGISTRY:
        raise KeyError(f"Unknown backend '{backend}'. Registered engines: {list_engines()}")

    cls_or_fn = _resolve_target(_ENGINE_REGISTRY[key])
    return cls_or_fn(**kwargs)


class CustomEngineAdapter(NumPyAdapter):
    """Template adapter for plugging in custom C++/CUDA/Fortran/Taichi/Rust engines.

    Subclasses can override `matmul`, `einsum`, `jit`, or `synchronize` to dispatch
    to a custom shared library (ctypes/pybind11), Taichi kernel, or domain solver,
    while inheriting NumPy interop and finite-difference `grad` out of the box.
    """

    def __init__(
        self,
        engine_name: str = "custom",
        device: str = "cpu",
        is_gpu: bool = False,
        dtype: str = "float64",
        kernel_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(dtype=dtype)
        self._engine_name = engine_name
        self._device_str = device
        self._is_gpu = is_gpu
        self._kernel_fn = kernel_fn

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._engine_name,
            is_gpu=self._is_gpu,
            supports_autodiff=False,
            supports_jit=self._kernel_fn is not None,
            supports_dlpack=False,
            device=self._device_str,
        )

    def run_kernel(self, *args: Any, **kwargs: Any) -> Any:
        if self._kernel_fn is None:
            raise NotImplementedError(f"No kernel_fn configured for custom engine '{self._engine_name}'.")
        return self._kernel_fn(*args, **kwargs)
