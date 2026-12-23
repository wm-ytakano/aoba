# source config/tracer_eval/env.sh   (from a worktree or a plain checkout)
_TE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$_TE_ROOT" || return
# The venv lives in the main checkout; in a worktree that is three levels up (.claude/worktrees/<name>)
if [ -x "$_TE_ROOT/.venv/bin/python" ]; then _TE_VENV="$_TE_ROOT/.venv"; else _TE_VENV=/home/ytakano/projects/aoba/.venv; fi
export PATH=$_TE_VENV/bin:/usr/local/cuda-12.8/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.8
# Compute capability of this host's GPU (12.0 on the RTX 5090, 8.9 on the RTX 4090)
TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
export TORCH_CUDA_ARCH_LIST
export AOBA_REQUIRE_CUDA_KERNELS=1   # fail loudly instead of silently falling back to slow PyTorch ops
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AOBA_OUTPUT_DIR=/mnt/ssd/aoba_outputs
export PYTHONPATH="$_TE_ROOT/src"    # use this checkout's source whatever the venv's editable install points at
