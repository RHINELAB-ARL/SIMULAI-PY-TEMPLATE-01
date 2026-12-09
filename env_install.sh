#!/usr/bin/env bash
# ==============================================================================
# One-Go Environment Setup for:
#   1. Classical Machine Learning
#   2. Deep Learning
#   3. Non-Standard Learning (Bayesian, GNNs, RL, PINNs, TDA, SNNs, Online)
#   4. High-Power Computation (Numba, Dask, Ray, MPI, CuPy, Taichi, HDF5/Zarr)
#   5. Computational Physics (PDEs, FEM, QuTiP, TeNPy, ASE, Astropy, PyVista)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"
VENV_DIR=".venv"
PYTHON_BIN="python3"
CUDA_MODE="auto"       # auto | cpu | cu118 | cu121 | cu124 | cu126
INSTALL_SYS_DEPS=false
VERIFY_ONLY=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --venv DIR         Virtual environment directory (default: .venv)
  --python BIN       Python executable to use (default: python3)
  --cuda MODE        Backend mode: auto, cpu, cu118, cu121, cu124, cu126 (default: auto)
  --system-deps      Install OS-level build/HPC libs (OpenMPI, HDF5, FFTW, CMake) via apt/brew
  --verify-only      Skip installation and run environment verification checks
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)        VENV_DIR="$2"; shift 2 ;;
        --python)      PYTHON_BIN="$2"; shift 2 ;;
        --cuda)        CUDA_MODE="$2"; shift 2 ;;
        --system-deps) INSTALL_SYS_DEPS=true; shift ;;
        --verify-only) VERIFY_ONLY=true; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

log()  { printf "\n\033[1;34m==>\033[0m \033[1m%s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m[WARN]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[ERROR]\033[0m %s\n" "$*" >&2; }

if [[ ! -f "$REQ_FILE" ]]; then
    err "requirements.txt not found at: $REQ_FILE"
    exit 1
fi

# ------------------------------------------------------------------------------
# 1. Optional OS-level HPC & Build Dependencies
# ------------------------------------------------------------------------------
install_system_dependencies() {
    log "Installing OS-level build and HPC dependencies..."
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update
        sudo apt-get install -y --no-install-recommends \
            build-essential cmake gfortran pkg-config git \
            openmpi-bin libopenmpi-dev \
            libhdf5-dev libfftw3-dev libopenblas-dev liblapack-dev \
            libglu1-mesa libxrender1
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y \
            gcc gcc-c++ gcc-gfortran cmake pkgconfig git \
            openmpi openmpi-devel hdf5-devel fftw-devel openblas-devel
    elif command -v brew >/dev/null 2>&1; then
        brew install cmake gcc open-mpi hdf5 fftw pkg-config
    else
        warn "Unsupported package manager. Ensure C/C++/Fortran compilers, OpenMPI, HDF5, and FFTW are installed."
    fi
}

if [[ "$INSTALL_SYS_DEPS" == true ]]; then
    install_system_dependencies
fi

# Check mpicc availability for mpi4py
if ! command -v mpicc >/dev/null 2>&1; then
    warn "mpicc not found in PATH. mpi4py build may fail unless OpenMPI/MPICH dev headers are installed (or re-run with --system-deps)."
fi

# ------------------------------------------------------------------------------
# 2. Detect Hardware / CUDA Version
# ------------------------------------------------------------------------------
detect_cuda_mode() {
    if [[ "$CUDA_MODE" != "auto" ]]; then
        echo "$CUDA_MODE"
        return
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local cuda_ver
        cuda_ver=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | awk '{print $3}' | head -n1 || true)
        if [[ -n "$cuda_ver" ]]; then
            local major minor
            major="${cuda_ver%%.*}"
            minor="${cuda_ver#*.}"
            if (( major > 12 || (major == 12 && minor >= 6) )); then
                echo "cu126"
            elif (( major == 12 && minor >= 4 )); then
                echo "cu124"
            elif (( major == 12 )); then
                echo "cu121"
            elif (( major == 11 && minor >= 8 )); then
                echo "cu118"
            else
                echo "cu121"
            fi
            return
        fi
    fi
    echo "cpu"
}

RESOLVED_CUDA="$(detect_cuda_mode)"
log "Target compute backend: ${RESOLVED_CUDA}"

# ------------------------------------------------------------------------------
# 3. Create & Activate Virtual Environment
# ------------------------------------------------------------------------------
if [[ "$VERIFY_ONLY" == false ]]; then
    if [[ ! -d "$VENV_DIR" ]]; then
        log "Creating virtual environment at ${VENV_DIR} using ${PYTHON_BIN}..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    else
        log "Using existing virtual environment at ${VENV_DIR}..."
    fi
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# Choose installer: uv (fast) if available, otherwise pip
if command -v uv >/dev/null 2>&1; then
    INSTALLER="uv pip install"
    log "Using 'uv' for accelerated package installation."
else
    INSTALLER="python -m pip install"
    if [[ "$VERIFY_ONLY" == false ]]; then
        log "Upgrading pip, setuptools, and wheel..."
        python -m pip install --upgrade pip setuptools wheel
    fi
fi

# ------------------------------------------------------------------------------
# 4. Install Hardware-Matched Backends (PyTorch, JAX, CuPy) & requirements.txt
# ------------------------------------------------------------------------------
if [[ "$VERIFY_ONLY" == false ]]; then
    log "Installing PyTorch (${RESOLVED_CUDA})..."
    if [[ "$RESOLVED_CUDA" == "cpu" ]]; then
        $INSTALLER torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    else
        $INSTALLER torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${RESOLVED_CUDA}"
    fi

    log "Installing JAX (${RESOLVED_CUDA})..."
    if [[ "$RESOLVED_CUDA" == "cpu" ]]; then
        $INSTALLER "jax[cpu]"
    else
        $INSTALLER -U "jax[cuda12]"
    fi

    if [[ "$RESOLVED_CUDA" != "cpu" ]]; then
        log "Installing CuPy for GPU-accelerated array computing..."
        if [[ "$RESOLVED_CUDA" == "cu118" ]]; then
            $INSTALLER cupy-cuda11x
        else
            $INSTALLER cupy-cuda12x
        fi
    fi

    log "Installing all packages from requirements.txt..."
    $INSTALLER -r "$REQ_FILE"

    log "Registering Jupyter kernel..."
    python -m ipykernel install --user --name "sciml-physics" --display-name "Python (SciML & Physics)" || true
fi

# ------------------------------------------------------------------------------
# 5. Verification Smoke Test
# ------------------------------------------------------------------------------
log "Verifying installed stack..."
python - <<'EOF'
import importlib

checks = [
    ("Core",       ["numpy", "scipy", "pandas", "polars", "sympy", "matplotlib"]),
    ("Classical",  ["sklearn", "xgboost", "lightgbm", "catboost", "statsmodels", "optuna", "shap"]),
    ("DeepLearn",  ["torch", "jax", "flax", "optax", "equinox", "lightning", "transformers", "einops"]),
    ("NonStdML",   ["pymc", "numpyro", "gpytorch", "torch_geometric", "gymnasium", "stable_baselines3", "deepxde", "river", "snntorch"]),
    ("HPC",        ["numba", "dask", "ray", "mpi4py", "taichi", "h5py", "zarr", "pyarrow"]),
    ("Physics",    ["pde", "skfem", "meshio", "qutip", "pennylane", "qiskit", "tenpy", "ase", "MDAnalysis", "astropy", "pyvista"]),
]

failed = []
for category, mods in checks:
    ok = []
    for m in mods:
        try:
            importlib.import_module(m)
            ok.append(m)
        except Exception as e:
            failed.append((category, m, str(e)))
    print(f"[{category:10s}] OK ({len(ok)}/{len(mods)}): {', '.join(ok)}")

try:
    import torch
    print(f"\nPyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
except Exception:
    pass

try:
    import jax
    print(f"JAX     {jax.__version__} | Devices: {jax.devices()}")
except Exception:
    pass

if failed:
    print("\nSome optional/system-dependent imports failed:")
    for cat, mod, err in failed:
        print(f"  - [{cat}] {mod}: {err}")
else:
    print("\nAll core modules imported successfully!")
EOF

log "Done! Activate anytime with: source ${VENV_DIR}/bin/activate"
