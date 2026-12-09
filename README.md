# SciML, Deep Learning, HPC & Computational Physics Environment

Modular one-go installer, per-domain requirement profiles, and a unified Python compute adapter layer for **PyTorch**, **JAX**, **CuPy**, **NumPy**, and **custom engines**.

## Folder Structure

- `install_env.sh` — One-go installer supporting `venv` or `conda`, `uv` or `pip`, CUDA/ROCm/CPU auto-detection, domain profiles, custom PyPI mirrors, local custom engines, and install logging.
- `config/env.conf` — Default configuration variables loaded automatically by `install_env.sh`.
- `config/custom_engines.yaml` — Declarative registry mapping backend names to Python adapter classes (`module:ClassName`).
- `requirements/` — Split domain profiles (`core.txt`, `classical_ml.txt`, `deep_learning.txt`, `non_standard_ml.txt`, `hpc.txt`, `comp_physics.txt`, `custom.txt`) plus the combined `requirements.txt`.
- `adapters/` — Unified `ComputeAdapter` interface (`PyTorchAdapter`, `JAXAdapter`, `CuPyAdapter`, `NumPyAdapter`, and `CustomEngineAdapter` + dynamic registry).
- `scripts/verify_env.py` — Domain import checks and adapter smoke tests.
- `scripts/export_env.sh` — Freezes installed packages to `requirements.lock`.
- `tests/test_adapters.py` — `pytest` suite for all adapters and custom engine registration.

## Quickstart

```bash
chmod +x install_env.sh scripts/export_env.sh
./install_env.sh --system-deps
```

Install specific profiles or custom options:

```bash
./install_env.sh --profile core,dl,physics --cuda cu124 --custom-engine ./my_solver
```

## Using the Compute Adapters

```python
from adapters import get_adapter, register_engine, CustomEngineAdapter

# Auto-selects GPU backend (PyTorch / JAX / CuPy) or falls back to NumPy
ad = get_adapter("auto")
x = ad.linspace(0.0, 1.0, 100)
grad_fn = ad.grad(lambda v: ad.sum(v ** 2))
print(ad.device, ad.to_numpy(grad_fn(x))[:3])

# Register a custom C++/CUDA/Taichi engine
register_engine("my_solver", lambda: CustomEngineAdapter(engine_name="my_solver", kernel_fn=lambda v: v * 2.0))
custom = get_adapter("my_solver")
```
