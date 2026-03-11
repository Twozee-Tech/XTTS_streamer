#!/bin/bash
# run-tts.sh — Strix Halo GPU config for Chatterbox TTS

# Clear any conflicting env from other ROCm tools
unset PYTORCH_TUNABLEOP_ENABLED PYTORCH_TUNABLEOP_TUNING
unset PYTORCH_HIP_ALLOC_CONF PYTORCH_ALLOC_CONF
unset HSA_FORCE_FINE_GRAIN_PCIE

# ROCm paths
export HIP_VISIBLE_DEVICES=0
export ROCM_PATH=/opt/rocm
export PATH=$PATH:/opt/rocm/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib

# Strix Halo specific
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export HSA_FORCE_FINE_GRAIN_PCIE=1

# Memory allocator — prevent fragmentation on unified memory
export PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:512"
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:512"

# MIOpen — skip slow autotuning
export MIOPEN_FIND_MODE=FAST
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_USER_DB_PATH=/tmp/miopen_cache

# PyTorch ROCm architecture
export PYTORCH_ROCM_ARCH=gfx1151
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/venv/bin/activate"
python "$SCRIPT_DIR/tts.py" "$@"
