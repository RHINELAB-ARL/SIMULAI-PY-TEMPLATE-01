from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import (
    CustomEngineAdapter,
    get_adapter,
    list_engines,
    load_engines_from_yaml,
    register_engine,
)


def test_numpy_adapter_ops_and_fd_grad():
    ad = get_adapter("numpy")
    a = ad.array([[1.0, 2.0], [3.0, 4.0]])
    b = ad.ones((2, 2))
    c = ad.matmul(a, b)
    np.testing.assert_allclose(ad.to_numpy(c), [[3.0, 3.0], [7.0, 7.0]])

    grad_fn = ad.grad(lambda x: ad.sum(x ** 2))
    g = grad_fn(ad.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(ad.to_numpy(g), [2.0, -4.0, 6.0], atol=1e-5)


def test_custom_engine_registration_and_kernel():
    def my_kernel(x):
        return x * 3.0 + 1.0

    register_engine(
        "demo_physics_engine",
        lambda: CustomEngineAdapter(engine_name="demo_physics_engine", kernel_fn=my_kernel),
    )
    assert "demo_physics_engine" in list_engines()

    ad = get_adapter("demo_physics_engine")
    out = ad.run_kernel(ad.array([1.0, 2.0]))
    np.testing.assert_allclose(ad.to_numpy(out), [4.0, 7.0])


def test_yaml_engine_registry_loading():
    yaml_path = ROOT / "config" / "custom_engines.yaml"
    try:
        import yaml  # noqa: F401
    except ImportError:
        pytest.skip("PyYAML not installed")
    loaded = load_engines_from_yaml(yaml_path)
    assert "numpy" in loaded
    assert "pytorch" in loaded
    assert "jax" in loaded
    assert "cupy" in loaded


@pytest.mark.parametrize("backend", ["pytorch", "jax", "cupy"])
def test_optional_gpu_ml_adapters(backend: str):
    try:
        ad = get_adapter(backend)
    except Exception:
        pytest.skip(f"{backend} not installed in current environment")

    x = ad.array([1.0, 2.0, 3.0])
    s = ad.sum(x * x)
    ad.synchronize()
    np.testing.assert_allclose(float(ad.to_numpy(s)), 14.0, rtol=1e-5)

    if ad.capabilities.supports_autodiff:
        g = ad.grad(lambda v: ad.sum(v ** 2))(x)
        np.testing.assert_allclose(ad.to_numpy(g), [2.0, 4.0, 6.0], rtol=1e-5)
