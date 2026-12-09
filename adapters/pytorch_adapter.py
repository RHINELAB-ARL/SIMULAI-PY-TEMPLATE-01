from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from .base import AdapterCapabilities, ComputeAdapter


class PyTorchAdapter(ComputeAdapter):
    """PyTorch backend adapter supporting CPU/CUDA/MPS, autograd, and torch.compile."""

    def __init__(self, device: str = "auto", dtype: str = "float32") -> None:
        import torch

        self._torch = torch
        if device == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(device)
        self._default_dtype = self._resolve_dtype(dtype)

    def _resolve_dtype(self, dtype: Optional[str]) -> Any:
        if dtype is None:
            return self._default_dtype
        return getattr(self._torch, dtype)

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name="pytorch",
            is_gpu=self._device.type in ("cuda", "mps"),
            supports_autodiff=True,
            supports_jit=hasattr(self._torch, "compile"),
            supports_dlpack=True,
            device=str(self._device),
        )

    def array(self, data: Any, dtype: Optional[str] = None) -> Any:
        return self._torch.as_tensor(data, dtype=self._resolve_dtype(dtype), device=self._device)

    def zeros(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._torch.zeros(tuple(shape), dtype=self._resolve_dtype(dtype), device=self._device)

    def ones(self, shape: Sequence[int], dtype: Optional[str] = None) -> Any:
        return self._torch.ones(tuple(shape), dtype=self._resolve_dtype(dtype), device=self._device)

    def linspace(self, start: float, stop: float, num: int, dtype: Optional[str] = None) -> Any:
        return self._torch.linspace(start, stop, num, dtype=self._resolve_dtype(dtype), device=self._device)

    def randn(self, shape: Sequence[int], seed: int = 0, dtype: Optional[str] = None) -> Any:
        gen = self._torch.Generator(device=self._device if self._device.type != "mps" else "cpu")
        gen.manual_seed(seed)
        t = self._torch.randn(tuple(shape), generator=gen, dtype=self._resolve_dtype(dtype), device=gen.device)
        return t.to(self._device)

    def to_numpy(self, x: Any) -> Any:
        if isinstance(x, self._torch.Tensor):
            return x.detach().cpu().numpy()
        return x

    def matmul(self, a: Any, b: Any) -> Any:
        return self._torch.matmul(a, b)

    def sum(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._torch.sum(x) if axis is None else self._torch.sum(x, dim=axis)

    def mean(self, x: Any, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Any:
        return self._torch.mean(x) if axis is None else self._torch.mean(x, dim=axis)

    def einsum(self, subscripts: str, *operands: Any) -> Any:
        return self._torch.einsum(subscripts, *operands)

    def grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Any]:
        torch = self._torch

        def grad_fn(*args: Any, **kwargs: Any) -> Any:
            args_list = list(args)
            target = args_list[argnums]
            if not isinstance(target, torch.Tensor):
                target = self.array(target)
            target = target.detach().clone().requires_grad_(True)
            args_list[argnums] = target
            out = fn(*args_list, **kwargs)
            (g,) = torch.autograd.grad(out, target, create_graph=False)
            return g

        return grad_fn

    def value_and_grad(self, fn: Callable[..., Any], argnums: int = 0) -> Callable[..., Tuple[Any, Any]]:
        torch = self._torch

        def vag_fn(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            args_list = list(args)
            target = args_list[argnums]
            if not isinstance(target, torch.Tensor):
                target = self.array(target)
            target = target.detach().clone().requires_grad_(True)
            args_list[argnums] = target
            out = fn(*args_list, **kwargs)
            (g,) = torch.autograd.grad(out, target, create_graph=False)
            return out.detach(), g

        return vag_fn

    def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        if hasattr(self._torch, "compile"):
            return self._torch.compile(fn)
        return fn

    def synchronize(self) -> None:
        if self._device.type == "cuda":
            self._torch.cuda.synchronize(self._device)
        elif self._device.type == "mps" and hasattr(self._torch.mps, "synchronize"):
            self._torch.mps.synchronize()

    def memory_info(self) -> Dict[str, Any]:
        if self._device.type == "cuda":
            free_b, total_b = self._torch.cuda.mem_get_info(self._device)
            return {
                "device": str(self._device),
                "allocated_bytes": self._torch.cuda.memory_allocated(self._device),
                "free_bytes": free_b,
                "total_bytes": total_b,
            }
        return super().memory_info()
