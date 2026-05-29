# mmengine cu12 (torch 2.1.0 + cu121) task runner.
#
#   just sync        # provision .venv (cu12 deps) + install this mmengine source editable
#   just smoke       # run the mmengine GPU smoke in that env
#   just env-doctor  # print python/torch/mmengine/gpu state

VENV := ".venv"
PY := justfile_directory() + "/" + VENV + "/bin/python"

default:
    @just --list

list:
    @just --list

# Provision the cu12 env (deps) and make this mmengine source importable.
# mmengine is pure Python, so instead of a fragile setuptools build we add the
# repo root to the venv's import path via a .pth file (develop-style). Its
# runtime deps are installed by `uv sync` from pyproject.
sync:
    uv sync
    printf '%s\n' "{{ justfile_directory() }}" > "{{ VENV }}/lib/python3.10/site-packages/_cu12_src.pth"
    @echo "Synced: cu12 deps + mmengine source on path (.pth)."

# Read-only environment triage (imports from /tmp to avoid source shadowing).
env-doctor:
    @echo "=== gpu ==="
    @nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"
    @echo ""
    @echo "=== python / packages ==="
    @if [ -x "{{ PY }}" ]; then \
        "{{ PY }}" --version; \
        for pkg in torch mmengine numpy; do \
            (cd /tmp && "{{ PY }}" -c "import importlib; m=importlib.import_module('$pkg'); print('$pkg', getattr(m,'__version__','?'))") 2>/dev/null || echo "$pkg IMPORT_ERROR"; \
        done; \
        (cd /tmp && "{{ PY }}" -c "import torch; print('cuda_available', torch.cuda.is_available(), '| cuda', torch.version.cuda)"); \
    else \
        echo "{{ PY }} missing — run 'just sync' first."; \
    fi

# Run the mmengine GPU smoke (tiny BaseModule conv forward on cuda).
# Uses the .venv python directly (not `uv run`, which would re-sync and drop the
# editable install that is not declared in pyproject dependencies).
smoke OUT="/tmp/smoke_mmengine_cu12.json": sync
    "{{ PY }}" tools/cu12/smoke_mmengine.py --output-json "{{ OUT }}"
