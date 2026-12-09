#!/usr/bin/env bash
# ==============================================================================
# Modular One-Go Installer for ML, DL, Non-Standard Learning, HPC & Physics
# Supports: config/env.conf, domain profiles, venv/conda, uv/pip, CUDA/ROCm/CPU,
#           custom PyPI mirrors, custom requirements, and local custom engines.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/config/env.conf"

# Defaults (can be overridden by config/env.conf and CLI flags)
VENV_DIR=".venv"
CONDA_ENV=""
PYTHON_BIN="python3"
CUDA_MODE="auto"
INSTALLER_MODE="auto"
PROFILES="all"
PYPI_INDEX_URL=""
PYPI_EXTRA_INDEX_URL=""
CUSTOM_REQ_FILE=""
CUSTOM_ENGINE_PATHS=""
INSTALL_SYS_DEPS=false
SKIP_BACKENDS=false
REGISTER_JUPYTER=true
JUPYTER_KERNEL_NAME="sciml-physics"
JUPYTER_DISPLAY_NAME="Python (SciML & Physics)"
LOG_DIR="logs"
LOG_FILE=""
DRY_RUN=false
VERIFY_ONLY=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --config FILE            Load options from config file (default: config/env.conf)
  --profile LIST           Comma-separated profiles: all, core, classical, dl,
                           nonstandard, hpc, physics, custom (default: all)
  --venv DIR               Virtual environment path (default: .venv)
  --conda NAME             Use/create a Conda/Mamba environment instead of venv
  --python BIN             Python binary for venv (default: python3)
  --cuda MODE              auto | cpu | cu118 | cu121 | cu124 | cu126 | rocm
  --installer MODE         auto | uv | pip (default: auto)
  --index-url URL          Custom PyPI index URL
  --extra-index-url URL    Additional PyPI index URL
  --custom-req FILE        Extra requirements file to install
  --custom-engine PATH     Local package path(s) (comma-separated) for editable install
  --system-deps            Install OS-level HPC/build libs (OpenMPI, HDF5, FFTW, CMake)
  --skip-backends          Skip PyTorch/JAX/CuPy installation
  --no-jupyter             Skip Jupyter kernel registration
  --log-file FILE          Write install log to FILE (default: logs/install_<ts>.log)
  --dry-run                Print resolved settings and exit without installing
  --verify-only            Run scripts/verify_env.py only
  -h, --help               Show this help message
EOF
}

# Pre-scan for --config before loading defaults
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
    if [[ "${ARGS[$i]}" == "--config" && $((i+1)) -lt ${#ARGS[@]} ]]; then
        CONFIG_FILE="${ARGS[$((i+1))]}"
    fi
done

if [[ -f "$CONFIG_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)          CONFIG_FILE="$2"; shift 2 ;;
        --profile)         PROFILES="$2"; shift 2 ;;
        --venv)            VENV_DIR="$2"; shift 2 ;;
        --conda)           CONDA_ENV="$2"; shift 2 ;;
        --python)          PYTHON_BIN="$2"; shift 2 ;;
        --cuda)            CUDA_MODE="$2"; shift 2 ;;
        --installer)       INSTALLER_MODE="$2"; shift 2 ;;
        --index-url)       PYPI_INDEX_URL="$2"; shift 2 ;;
        --extra-index-url) PYPI_EXTRA_INDEX_URL="$2"; shift 2 ;;
        --custom-req)      CUSTOM_REQ_FILE="$2"; shift 2 ;;
        --custom-engine)   CUSTOM_ENGINE_PATHS="$2"; shift 2 ;;
        --system-deps)     INSTALL_SYS_DEPS=true; shift ;;
        --skip-backends)   SKIP_BACKENDS=true; shift ;;
        --no-jupyter)      REGISTER_JUPYTER=false; shift ;;
        --log-file)        LOG_FILE="$2"; shift 2 ;;
        --dry-run)         DRY_RUN=true; shift ;;
        --verify-only)     VERIFY_ONLY=true; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Setup logging
mkdir -p "${SCRIPT_DIR}/${LOG_DIR}"
if [[ -z "$LOG_FILE" ]]; then
    LOG_FILE="${SCRIPT_DIR}/${LOG_DIR}/install_$(date +%Y%m%d_%H%M%S).log"
fi
if [[ "$DRY_RUN" == false ]]; then
    exec > >(tee -a "$LOG_FILE") 2>&1
fi

log()  { printf "\n\033[1;34m==>\033[0m \033[1m%s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m[WARN]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[ERROR]\033[0m %s\n" "$*" >&2; }

detect_cuda_mode() {
    if [[ "$CUDA_MODE" != "auto" ]]; then
        echo "$CUDA_MODE"
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local cuda_ver
        cuda_ver=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | awk '{print $3}' | head -n1 || true)
        if [[ -n "$cuda_ver" ]]; then
            local major="${cuda_ver%%.*}" minor="${cuda_ver#*.}"
            if (( major > 12 || (major == 12 && minor >= 6) )); then echo "cu126"
            elif (( major == 12 && minor >= 4 )); then echo "cu124"
            elif (( major == 12 )); then echo "cu121"
            elif (( major == 11 && minor >= 8 )); then echo "cu118"
            else echo "cu121"
            fi
            return
        fi
    elif command -v rocm-smi >/dev/null 2>&1; then
        echo "rocm"
        return
    fi
    echo "cpu"
}

RESOLVED_CUDA="$(detect_cuda_mode)"

if [[ "$DRY_RUN" == true ]]; then
    cat <<EOF
[DRY RUN] Resolved Configuration:
  Config File:       ${CONFIG_FILE}
  Profiles:          ${PROFILES}
  Env Mode:          $( [[ -n "$CONDA_ENV" ]] && echo "conda (${CONDA_ENV})" || echo "venv (${VENV_DIR})" )
  Compute Backend:   ${RESOLVED_CUDA}
  Installer:         ${INSTALLER_MODE}
  System Deps:       ${INSTALL_SYS_DEPS}
  Custom Req File:   ${CUSTOM_REQ_FILE:-<none>}
  Custom Engines:    ${CUSTOM_ENGINE_PATHS:-<none>}
  Log File:          ${LOG_FILE}
EOF
    exit 0
fi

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
        warn "Unsupported package manager. Ensure C/C++/Fortran, OpenMPI, HDF5, and FFTW are installed."
    fi
}

if [[ "$INSTALL_SYS_DEPS" == true ]]; then
    install_system_dependencies
fi

# Environment creation / activation
if [[ -n "$CONDA_ENV" ]]; then
    CONDA_BIN=$(command -v mamba || command -v conda || true)
    if [[ -z "$CONDA_BIN" ]]; then
        err "Neither mamba nor conda found in PATH."
        exit 1
    fi
    if [[ "$VERIFY_ONLY" == false ]]; then
        if ! "$CONDA_BIN" env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
            log "Creating Conda environment '${CONDA_ENV}'..."
            "$CONDA_BIN" create -y -n "$CONDA_ENV" python=3.11
        fi
    fi
    # shellcheck disable=SC1091
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
else
    if [[ "$VERIFY_ONLY" == false && ! -d "$VENV_DIR" ]]; then
        log "Creating virtual environment at ${VENV_DIR}..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

# Select installer
if [[ "$INSTALLER_MODE" == "uv" ]] || { [[ "$INSTALLER_MODE" == "auto" ]] && command -v uv >/dev/null 2>&1; }; then
    INSTALLER=(uv pip install)
    log "Using 'uv' for package installation."
else
    INSTALLER=(python -m pip install)
    if [[ "$VERIFY_ONLY" == false ]]; then
        python -m pip install --upgrade pip setuptools wheel
    fi
fi

EXTRA_PIP_FLAGS=()
[[ -n "$PYPI_INDEX_URL" ]] && EXTRA_PIP_FLAGS+=(--index-url "$PYPI_INDEX_URL")
[[ -n "$PYPI_EXTRA_INDEX_URL" ]] && EXTRA_PIP_FLAGS+=(--extra-index-url "$PYPI_EXTRA_INDEX_URL")

if [[ "$VERIFY_ONLY" == false ]]; then
    if [[ "$SKIP_BACKENDS" == false ]]; then
        log "Installing PyTorch (${RESOLVED_CUDA})..."
        case "$RESOLVED_CUDA" in
            cpu)  "${INSTALLER[@]}" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu ;;
            rocm) "${INSTALLER[@]}" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2 ;;
            *)    "${INSTALLER[@]}" torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${RESOLVED_CUDA}" ;;
        esac

        log "Installing JAX (${RESOLVED_CUDA})..."
        if [[ "$RESOLVED_CUDA" == "cpu" || "$RESOLVED_CUDA" == "rocm" ]]; then
            "${INSTALLER[@]}" "jax[cpu]"
        else
            "${INSTALLER[@]}" -U "jax[cuda12]"
        fi

        if [[ "$RESOLVED_CUDA" == cu* ]]; then
            log "Installing CuPy (${RESOLVED_CUDA})..."
            if [[ "$RESOLVED_CUDA" == "cu118" ]]; then
                "${INSTALLER[@]}" cupy-cuda11x
            else
                "${INSTALLER[@]}" cupy-cuda12x
            fi
        fi
    fi

    # Install modular requirement profiles
    declare -A PROFILE_MAP=(
        [core]="${SCRIPT_DIR}/requirements/core.txt"
        [classical]="${SCRIPT_DIR}/requirements/classical_ml.txt"
        [dl]="${SCRIPT_DIR}/requirements/deep_learning.txt"
        [nonstandard]="${SCRIPT_DIR}/requirements/non_standard_ml.txt"
        [hpc]="${SCRIPT_DIR}/requirements/hpc.txt"
        [physics]="${SCRIPT_DIR}/requirements/comp_physics.txt"
        [custom]="${SCRIPT_DIR}/requirements/custom.txt"
    )

    if [[ "$PROFILES" == "all" ]]; then
        SELECTED_PROFILES=(core classical dl nonstandard hpc physics custom)
    else
        IFS=',' read -ra SELECTED_PROFILES <<< "$PROFILES"
    fi

    for prof in "${SELECTED_PROFILES[@]}"; do
        req_path="${PROFILE_MAP[$prof]:-}"
        if [[ -n "$req_path" && -f "$req_path" ]]; then
            log "Installing profile '${prof}' (${req_path})..."
            "${INSTALLER[@]}" "${EXTRA_PIP_FLAGS[@]}" -r "$req_path"
        else
            warn "Unknown or missing profile '${prof}', skipping."
        fi
    done

    if [[ -n "$CUSTOM_REQ_FILE" && -f "$CUSTOM_REQ_FILE" ]]; then
        log "Installing custom requirements file: ${CUSTOM_REQ_FILE}..."
        "${INSTALLER[@]}" "${EXTRA_PIP_FLAGS[@]}" -r "$CUSTOM_REQ_FILE"
    fi

    if [[ -n "$CUSTOM_ENGINE_PATHS" ]]; then
        IFS=',' read -ra ENGINE_DIRS <<< "$CUSTOM_ENGINE_PATHS"
        for eng_path in "${ENGINE_DIRS[@]}"; do
            log "Installing custom engine (editable): ${eng_path}..."
            "${INSTALLER[@]}" -e "$eng_path"
        done
    fi

    if [[ "$REGISTER_JUPYTER" == true ]]; then
        log "Registering Jupyter kernel '${JUPYTER_KERNEL_NAME}'..."
        python -m ipykernel install --user --name "$JUPYTER_KERNEL_NAME" --display-name "$JUPYTER_DISPLAY_NAME" || true
    fi
fi

log "Running verification suite..."
python "${SCRIPT_DIR}/scripts/verify_env.py" --profiles "$PROFILES"
log "Setup complete! Log saved to: ${LOG_FILE}"
