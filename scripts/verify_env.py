#!/usr/bin/env python3
"""Verify installed ML, DL, Non-Standard Learning, HPC, Physics packages & adapters."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOMAIN_MODULES = {
    "core": ["numpy", "scipy", "pandas", "polars", "sympy", "matplotlib"],
    "classical": ["sklearn", "xgboost", "lightgbm", "catboost", "statsmodels", "optuna", "shap"],
    "dl": ["torch", "jax", "flax", "optax", "equinox", "lightning", "transformers", "einops"],
    "nonstandard": ["pymc", "numpyro", "gpytorch", "torch_geometric", "gymnasium", "stable_baselines3", "deepxde", "river", "snntorch"],
    "hpc": ["numba", "dask", "ray", "mpi4py", "taichi", "h5py", "zarr", "pyarrow"],
    "physics": ["pde", "skfem", "meshio", "qutip", "pennylane", "qiskit", "tenpy", "ase", "MDAnalysis", "astropy", "pyvista"],
}


def verify_packages(profiles: list[str]) -> list[tuple[str, str, str]]:
    failed: list[tuple[str, str, str]] = []
    for prof in profiles:
        mods = DOMAIN_MODULES.get(prof, [])
        if not mods:
            continue
        ok = []
        for m in mods:
            try:
                importlib.import_module(m)
                ok.append(m)
            except Exception as exc:
                failed.append((prof, m, str(exc)))
        print(f"[{prof:11s}] OK ({len(ok)}/{len(mods)}): {', '.join(ok)}")
    return failed


def verify_adapters() -> None:
    from adapters import get_adapter, list_engines

    print(f"\nRegistered adapter engines: {', '.join(list_engines())}")
    for name in ("numpy", "pytorch", "jax", "cupy"):
        try:
            ad = get_adapter(name)
            x = ad.array([1.0, 2.0, 3.0])
            y = ad.sum(x * x)
            ad.synchronize()
            print(f"  - Adapter '{name:7s}' -> device={ad.device:8s} | sum(x^2)={float(ad.to_numpy(y)):.1f}")
        except Exception as exc:
            print(f"  - Adapter '{name:7s}' -> skipped/unavailable ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SciML & Computational Physics environment.")
    parser.add_argument("--profiles", default="all", help="Comma-separated profiles or 'all'")
    args = parser.parse_args()

    if args.profiles == "all":
        selected = list(DOMAIN_MODULES.keys())
    else:
        selected = [p.strip().lower() for p in args.profiles.split(",") if p.strip()]

    failed = verify_packages(selected)
    verify_adapters()

    if failed:
        print("\nWarnings / Unavailable optional modules:")
        for prof, mod, err in failed:
            print(f"  - [{prof}] {mod}: {err}")
    else:
        print("\nAll selected domain modules verified successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
