from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from .base import AdapterCapabilities, ComputeAdapter


class JAXAdapter(ComputeAdapter):
    """JAX backend adapter with XLA JIT, autodiff, and device synchronization."""

    def __init__(self, enable_x64: bool = True, dtype: Optional[str] = None) -> None:
        import jax
        import jax.numpy as jnp

        if enable_x64:
            jax.config.update("jax_enable_x64", True)

        self._jax = jax
        self._jnp = jnp
        self._devices = jax.devices()
        self._primary = self._devices[0]
        self._default_dtype = dtype or ("float64" if enable_x64 else "float32")

    @property
    def capabilities(self) -> AdapterCapabilities:
        platform = self._primary.platform
        return AdapterCapabilities(
            name="jax",
            is_gpu=platform in ("gpu", "tpu"),
            supports_autodiff=True,
            supports_jit=True,
            supports_dlpack=True,
            device=f"{platform}:{self._primary.id}",
        )

    def _resolve_dtype(self, dtype: Optional[str]) -> Any:
        return getattr(self._jnp, dtype or self._default_dtype)

    def array(self, data: Any, dtype: Optional[str] = None) -> Any:
        return self._jnp.asarray(data, dtype=self._resolve_dtype(dtype))

    def zeros(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._jnp.zeros(tuple(shape), dtype=self._resolve_dtype(dtype))

    def ones(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._jnp.ones(tuple(shape), dtype=self._resolve_dtype(dtype))

    def linspace(self, start: float, stop: float, num: int, dtype: Optional[str] = None) -> Any:
        return self._jnp.linspace(start, stop, num, dtype=self._resolve_dtype(dtype))

    def randn(self, shape: Sequence[int], seed: int = 0, dtype: Optional[str] = None) -> Any:
        key = self._jax.random.PRNGKey(seed)
        return self._jax.random.normal(key, tuple(shape), dtype=self._resolve_dtype(dtype))

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(self._jax.device_get(x))

    def matmul(self, a: Any, b: Any) -> Any:
        return self._jnp.matmul(a, b)

    def sum(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._jnp.sum(x, axis=axis)

    def mean(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._jnp.mean(x, axis=axis)

    def einsum(self, subscripts: str, *operands: Any) -> Any:
        return self._jnp.einsum(subscripts, *operands)

    def grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        return self._jax.grad(fn, argnums=argnums)

    def value_and_grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Tuple[Any, Any]]:
        return self._jax.value_and_grad(fn, argnums=argnums)

    def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        return self._jax.jit(fn)

    def synchronize(self) -> None:
        self._jax.effects_barrier()

    def memory_info(self) -> Dict[str, Any]:
        stats = self._primary.memory_stats() if hasattr(self._primary, "memory_stats") else None
        if stats:
            return {
                "device": self.device,
                "allocated_bytes": stats.get("bytes_in_use"),
                "total_bytes": stats.get("bytes_limit"),
            }
        return super().memory_info()
