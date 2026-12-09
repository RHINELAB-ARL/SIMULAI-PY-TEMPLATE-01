from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from .base import AdapterCapabilities, ComputeAdapter


class CuPyAdapter(ComputeAdapter):
    """CuPy CUDA GPU array adapter with RawKernel & stream synchronization support."""

    def __init__(self, device_id: int = 0, dtype: str = "float64", fd_eps: float = 1e-6) -> None:
        import cupy as cp

        self._cp = cp
        self._device_id = device_id
        self._default_dtype = cp.dtype(dtype)
        self._fd_eps = fd_eps
        cp.cuda.Device(device_id).use()

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name="cupy",
            is_gpu=True,
            supports_autodiff=False,
            supports_jit=True,
            supports_dlpack=True,
            device=f"cuda:{self._device_id}",
        )

    def _resolve_dtype(self, dtype: Optional[str]) -> Any:
        return self._cp.dtype(dtype) if dtype is not None else self._default_dtype

    def array(self, data: Any, dtype: Optional[str] = None) -> Any:
        return self._cp.asarray(data, dtype=self._resolve_dtype(dtype))

    def zeros(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._cp.zeros(tuple(shape), dtype=self._resolve_dtype(dtype))

    def ones(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._cp.ones(tuple(shape), dtype=self._resolve_dtype(dtype))

    def linspace(self, start: float, stop: float, num: int, dtype: Optional[str] = None) -> Any:
        return self._cp.linspace(start, stop, num, dtype=self._resolve_dtype(dtype))

    def randn(self, shape: Sequence[int], seed: int = 0, dtype: Optional[str] = None) -> Any:
        rng = self._cp.random.default_rng(seed)
        return rng.standard_normal(tuple(shape), dtype=self._resolve_dtype(dtype))

    def to_numpy(self, x: Any) -> np.ndarray:
        return self._cp.asnumpy(x)

    def matmul(self, a: Any, b: Any) -> Any:
        return self._cp.matmul(a, b)

    def sum(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._cp.sum(x, axis=axis)

    def mean(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._cp.mean(x, axis=axis)

    def einsum(self, subscripts: str, *operands: Any) -> Any:
        return self._cp.einsum(subscripts, *operands)

    def grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        cp = self._cp
        eps = self._fd_eps

        def grad_fn(*args: Any, **kwargs: Any) -> Any:
            args_list = list(args)
            x = cp.asarray(args_list[argnums], dtype=cp.float64)
            grad_out = cp.zeros_like(x, dtype=cp.float64)
            flat_x = x.ravel()
            flat_g = grad_out.ravel()
            for i in range(flat_x.size):
                orig = float(flat_x[i])
                xp = x.copy()
                xm = x.copy()
                xp.ravel()[i] = orig + eps
                xm.ravel()[i] = orig - eps
                args_list[argnums] = xp
                fp = float(fn(*args_list, **kwargs))
                args_list[argnums] = xm
                fm = float(fn(*args_list, **kwargs))
                flat_g[i] = (fp - fm) / (2.0 * eps)
            return grad_out

        return grad_fn

    def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        if hasattr(self._cp, "fuse"):
            return self._cp.fuse()(fn)
        return fn

    def raw_kernel(self, code: str, name: str) -> Any:
        return self._cp.RawKernel(code, name)

    def synchronize(self) -> None:
        self._cp.cuda.Stream.null.synchronize()

    def memory_info(self) -> Dict[str, Any]:
        free_b, total_b = self._cp.cuda.runtime.memGetInfo()
        pool = self._cp.get_default_memory_pool()
        return {
            "device": self.device,
            "allocated_bytes": pool.used_bytes(),
            "free_bytes": free_b,
            "total_bytes": total_b,
        }
