# source config/tracer_eval/env.sh   (RTX 5090; the venv is shared with the main checkout)
_TE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$_TE_ROOT" || return
export PATH=/home/ytakano/projects/aoba/.venv/bin:/usr/local/cuda-12.8/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.8
export TORCH_CUDA_ARCH_LIST="12.0"
export AOBA_REQUIRE_CUDA_KERNELS=1   # fail loudly instead of silently falling back to slow PyTorch ops
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AOBA_OUTPUT_DIR=/mnt/ssd/aoba_outputs
export PYTHONPATH="$_TE_ROOT/src"    # the editable install in the venv points at the main checkout
