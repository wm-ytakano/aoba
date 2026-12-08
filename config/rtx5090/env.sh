# source config/rtx5090/env.sh  (RTX 5090 / sm_120, torch 2.11+cu128, nvcc 12.8)
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || return
source .venv/bin/activate            # puts ninja on PATH (needed for the fused CUDA kernels)
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=/usr/local/cuda-12.8/bin:$PATH
export TORCH_CUDA_ARCH_LIST="12.0"
export AOBA_REQUIRE_CUDA_KERNELS=1   # fail loudly instead of silently falling back to slow PyTorch ops
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AOBA_OUTPUT_DIR=/mnt/ssd/aoba_outputs  # run outputs + _mesh_cache
