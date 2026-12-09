from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class AdapterCapabilities:
    name: str
    is_gpu: bool
    supports_autodiff: bool
    supports_jit: bool
    supports_dlpack: bool
    device: str


class ComputeAdapter(ABC):
    """Unified interface across PyTorch, JAX, CuPy, NumPy, and custom compute engines."""

    @property
    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.capabilities.name

    @property
    def device(self) -> str:
        return self.capabilities.device

    @property
    def is_gpu(self) -> bool:
        return self.capabilities.is_gpu

    # --- Array / Tensor Creation ---
    @abstractmethod
    def array(self, data: Any, dtype: Optional[str] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def zeros(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def ones(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def linspace(self, start: float, stop: float, num: int, dtype: Optional[str] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def randn(self, shape: Sequence[int], seed: int = 0, dtype: Optional[str] = None) -> Any:
        raise NotImplementedError

    # --- Host / Interop Conversions ---
    @abstractmethod
    def to_numpy(self, x: Any) -> Any:
        raise NotImplementedError

    def from_numpy(self, x: Any, dtype: Optional[str] = None) -> Any:
        return self.array(x, dtype=dtype)

    # --- Core Linear Algebra & Reductions ---
    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def sum(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def mean(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def einsum(self, subscripts: str, *operands: Any) -> Any:
        raise NotImplementedError

    # --- Autodiff & Compilation ---
    @abstractmethod
    def grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        raise NotImplementedError

    def value_and_grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Tuple[Any, Any]]:
        g_fn = self.grad(fn, argnums=argnums)

        def wrapped(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            return fn(*args, **kwargs), g_fn(*args, **kwargs)

        return wrapped

    @abstractmethod
    def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        raise NotImplementedError

    # --- Synchronization & Diagnostics ---
    @abstractmethod
    def synchronize(self) -> None:
        raise NotImplementedError

    def memory_info(self) -> Dict[str, Any]:
        return {"device": self.device, "allocated_bytes": None, "total_bytes": None}
