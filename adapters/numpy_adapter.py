from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np

from .base import AdapterCapabilities, ComputeAdapter


class NumPyAdapter(ComputeAdapter):
    """CPU NumPy/SciPy fallback adapter with finite-difference grad fallback."""

    def __init__(self, dtype: str = "float64", fd_eps: float = 1e-6) -> None:
        self._default_dtype = np.dtype(dtype)
        self._fd_eps = fd_eps

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name="numpy",
            is_gpu=False,
            supports_autodiff=False,
            supports_jit=False,
            supports_dlpack=True,
            device="cpu",
        )

    def _resolve_dtype(self, dtype: Optional[str]) -> np.dtype:
        return np.dtype(dtype) if dtype is not None else self._default_dtype

    def array(self, data: Any, dtype: Optional[str] = None) -> np.ndarray:
        return np.asarray(data, dtype=self._resolve_dtype(dtype))

    def zeros(self, shape: Sequence[int], dtype: Optional[str] = None) -> np.ndarray:
        return np.zeros(tuple(shape), dtype=self._resolve_dtype(dtype))

    def ones(self, shape: Sequence[int], dtype: Optional[str] = None) -> np.ndarray:
        return np.ones(tuple(shape), dtype=self._resolve_dtype(dtype))

    def linspace(self, start: float, stop: float, num: int, dtype: Optional[str] = None) -> np.ndarray:
        return np.linspace(start, stop, num, dtype=self._resolve_dtype(dtype))

    def randn(self, shape: Sequence[int], seed: int = 0, dtype: Optional[str] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal(tuple(shape)).astype(self._resolve_dtype(dtype))

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x)

    def matmul(self, a: Any, b: Any) -> np.ndarray:
        return np.matmul(a, b)

    def sum(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return np.sum(x, axis=axis)

    def mean(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return np.mean(x, axis=axis)

    def einsum(self, subscripts: str, *operands: Any) -> np.ndarray:
        return np.einsum(subscripts, *operands)

    def grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        eps = self._fd_eps

        def grad_fn(*args: Any, **kwargs: Any) -> np.ndarray:
            args_list = list(args)
            x = np.asarray(args_list[argnums], dtype=np.float64)
            grad_out = np.zeros_like(x, dtype=np.float64)
            it = np.nditer(x, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[idx] += eps
                x_minus[idx] -= eps
                args_list[argnums] = x_plus
                f_plus = float(fn(*args_list, **kwargs))
                args_list[argnums] = x_minus
                f_minus = float(fn(*args_list, **kwargs))
                grad_out[idx] = (f_plus - f_minus) / (2.0 * eps)
                it.iternext()
            return grad_out

        return grad_fn

    def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    def synchronize(self) -> None:
        return None
