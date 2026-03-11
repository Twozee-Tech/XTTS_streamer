# Deploying Chatterbox TTS on AMD Strix Halo

## Overview

Chatterbox TTS (Resemble AI's open-source voice cloning model) runs natively on Strix Halo's Radeon 8060S iGPU using TheROCK nightly PyTorch builds. The 0.5B parameter model (~2GB weights) fits comfortably in unified memory, well under the ~15GB threshold where the gfx1151 hipMemcpy bottleneck kicks in.

**Bottom line: This is a strong match.** ~10s per clip on GPU vs ~90s on CPU (9x speedup). No discrete GPU or cloud required.

---

## Hardware Match

| Requirement | Strix Halo Capability |
|---|---|
| Chatterbox model size | ~0.5B params (~2GB weights) |
| GPU compute | 40 RDNA 3.5 CUs (gfx1151) |
| Memory | Up to 128GB unified DDR5 |
| hipMemcpy issue threshold | <15GB = no overhead |

The unified memory architecture means VRAM is shared with system RAM seamlessly. The entire model loads with room to spare for running alongside other workloads (LLMs, image gen, vision models).

---

## Performance (Radeon 8060S, 64GB VRAM allocation)

| Metric | GPU (gfx1151) | CPU |
|---|---|---|
| Model load | ~8s | ~8s |
| Generation (short phrase) | ~10s | ~90s |
| Generation (paragraph) | ~25s | ~5min |

---

## System Prerequisites

- **OS**: Fedora 43 or Ubuntu 24.04+ (with kernel fixes) or Ubuntu 26.04
- **Kernel**: Linux 6.18.4+ (critical — GPU compute fails without KFD driver patches)
- **Kernel params**: `iommu=pt amdgpu.gttsize=126976`
- **TTM config**: `amd-ttm --set 124` (or `ttm.pages_limit=32505856`)
- **BIOS**: Set VRAM reservation to 0.5GB (AMD recommends keeping it small)
- **Groups**: Add user to `video` and `render`
- **Python**: 3.12 specifically (3.13 breaks deps: `audioop` removed, `pkgutil.ImpImporter` removed)
- **ROCm**: 7.1.0+ system install at `/opt/rocm`

---

## Deployment Steps

### Step 1: Create Python 3.12 Virtual Environment

```bash
mkdir -p ~/projects/chatterbox-tts
cd ~/projects/chatterbox-tts
uv venv --python 3.12 venv
source venv/bin/activate
```

### Step 2: Install TheROCK Nightly PyTorch

**Do NOT use stock PyTorch wheels** — they lack gfx1151 kernels and will silently fall back to CPU with `HIP error: invalid device function`.

```bash
pip install torch torchvision torchaudio \
  --index-url https://rocm.nightlies.amd.com/v2/gfx1151/
```

Verify:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected output:

```
2.11.0a0+rocm7.11.0a
True
Radeon 8060S Graphics
```

Note: On ROCm builds, PyTorch exposes AMD GPUs through the `torch.cuda` namespace.

### Step 3: Install Chatterbox (relaxed dependencies)

Chatterbox pins `torch==2.6.0` and `numpy<1.26.0`, which conflict with Python 3.12 and TheROCK nightly torch. Install with `--no-deps`:

```bash
pip install chatterbox-tts --no-deps
pip install numpy scipy soundfile tokenizers \
  conformer einops encodec s3tokenizer \
  resemble-perth pyyaml safetensors \
  huggingface_hub transformers
```

### Step 4: Patch the Watermarker

The `resemble-perth` binary module is incompatible with TheROCK torch builds. `PerthImplicitWatermarker()` returns `None` silently.

Find the installed package:

```bash
CHATTERBOX_PATH=$(python -c "import chatterbox; print(chatterbox.__path__[0])")
```

Edit `$CHATTERBOX_PATH/tts.py`, find the watermarker initialization (~line 148):

```python
# Original:
self.watermarker = perth.PerthImplicitWatermarker()

# Replace with:
try:
    self.watermarker = perth.PerthImplicitWatermarker()
    if self.watermarker is None:
        raise TypeError("PerthImplicitWatermarker returned None")
except (TypeError, Exception):
    self.watermarker = perth.DummyWatermarker()
```

Falls back to a no-op watermarker. Fine for personal/local use.

### Step 5: Environment Variables

Create `run-tts.sh`:

```bash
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
export PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:512,expandable_segments:True"
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:512,expandable_segments:True"

# MIOpen — skip slow autotuning
export MIOPEN_FIND_MODE=FAST
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_USER_DB_PATH=/tmp/miopen_cache

# PyTorch ROCm architecture
export PYTORCH_ROCM_ARCH=gfx1151
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"

source ~/projects/chatterbox-tts/venv/bin/activate
python tts.py "$@"
```

#### Why These Variables Matter

| Variable | Purpose |
|---|---|
| `HSA_OVERRIDE_GFX_VERSION=11.5.1` | Tells HIP runtime to treat GPU as gfx1151. **Do NOT use 11.0.0** (wrong arch). |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | Enables fine-grained memory access. Critical for unified memory. |
| `MIOPEN_FIND_MODE=FAST` | Skips exhaustive kernel autotuning (30+ sec per convolution shape). |
| `PYTORCH_ROCM_ARCH=gfx1151` | Ensures JIT-compiled kernels target correct architecture. |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` | Enables experimental AOTriton kernels for RDNA 3.5 speedups. |

### Step 6: TTS Script

Create `tts.py`:

```python
#!/usr/bin/env python3
"""Chatterbox TTS on Strix Halo — voice cloning from a reference sample."""
import argparse
import time
from pathlib import Path

import torch
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to speak")
    parser.add_argument("--reference", required=True,
                        help="Path to voice reference audio (10-20s MP3/WAV)")
    parser.add_argument("--out", default="output.wav", help="Output WAV path")
    parser.add_argument("--exaggeration", type=float, default=0.5,
                        help="Voice expressiveness 0.0-1.0")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    args = parser.parse_args()

    ref = Path(args.reference)
    if not ref.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref}")

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load model
    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    model = ChatterboxTTS.from_pretrained(device=device)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    # Generate
    t0 = time.time()
    wav = model.generate(
        text=args.text,
        audio_prompt_path=str(ref),
        exaggeration=args.exaggeration,
        temperature=args.temperature,
        cfg_weight=args.cfg_weight,
    )
    print(f"Generated in {time.time() - t0:.1f}s")

    # Save (use soundfile, not torchaudio — avoids torchcodec build issues)
    wav_np = wav.squeeze(0).cpu().numpy()
    sf.write(args.out, wav_np, model.sr)
    duration = wav_np.shape[0] / model.sr
    print(f"Saved {args.out} ({duration:.1f}s audio)")


if __name__ == "__main__":
    main()
```

Note: Uses `soundfile` instead of `torchaudio.save()` — on torch 2.9+, `torchaudio.save()` requires `torchcodec` which is painful to build from source on TheROCK.

### Step 7: Run It

```bash
bash run-tts.sh --text "The quick brown fox jumped over the lazy dog." \
  --reference my-voice-sample.mp3 \
  --out cloned-output.wav \
  --exaggeration 0.5
```

First run downloads model weights (~2GB from HuggingFace). Subsequent runs load from cache in ~8s.

---

## Exaggeration Guide

| Value | Style | Use Case |
|---|---|---|
| 0.2-0.3 | Flat, authoritative | Narration, commands |
| 0.4-0.5 | Natural, balanced | General speech |
| 0.6-0.7 | Warm, expressive | Conversational, intimate |
| 0.8-0.9 | Highly emotional | Dramatic readings |

---

## Critical Gotchas

1. **Don't use stock PyTorch ROCm 6.4 wheels.** They lack gfx1151 kernels. You'll get `HIP error: invalid device function`. TheROCK nightlies are the fix.

2. **Don't use `HSA_OVERRIDE_GFX_VERSION=11.0.0`.** Maps to the wrong architecture. Use `11.5.1`.

3. **`torchaudio.save()` requires `torchcodec` on torch 2.9+.** Building from source on TheROCK is painful. Use `soundfile` instead.

4. **Chatterbox pins old dependencies.** `torch==2.6.0` and `numpy<1.26.0` are incompatible with Python 3.12 and TheROCK. Install with `--no-deps`.

5. **Clear MIOpen cache between torch upgrades.** Stale caches cause silent performance degradation: `rm -rf /tmp/miopen_cache ~/.config/miopen/`

6. **`GPU_MAX_ALLOC_PERCENT` is deprecated.** On torch 2.9+ it causes `Unknown allocator backend` errors. Use `PYTORCH_HIP_ALLOC_CONF` instead.

7. **Watermarker binary incompatibility.** `resemble-perth` returns `None` silently on TheROCK builds. Patch to fall back to `DummyWatermarker()`.

---

## Alternatives for Different TTS Use Cases

| Model | Params | Voice Cloning | ROCm Status | Notes |
|---|---|---|---|---|
| **Chatterbox** | 0.5B | Yes (from 10-20s sample) | Works via TheROCK | Best open-source cloning quality |
| **Orpheus TTS** (via Ollama) | 3B | No (8 preset voices) | Works | Smaller, faster, emotion tags |
| **Fish Speech** | - | Yes (multi-speaker) | Experimental | Low-latency, ROCm WIP |
| **Piper** | - | No | CPU only | Lightweight bulk synthesis |

---

## Strix Halo Toolboxes Integration

The [Strix Halo AI Toolboxes](https://strix-halo-toolboxes.com/#about) project doesn't have a dedicated Chatterbox toolbox yet, but the containerized Toolbx/Distrobox approach transfers directly. The real value of Strix Halo's 128GB unified memory is running Chatterbox alongside other workloads (LLMs via llama.cpp, image/video gen via ComfyUI) simultaneously without model swapping.

---

## Sources

- [Strix Halo AI Toolboxes](https://strix-halo-toolboxes.com/#about)
- [AMD ROCm Strix Halo Optimization Guide](https://rocm.docs.amd.com/en/latest/how-to/system-optimization/strixhalo.html)
- [Chatterbox TTS — Resemble AI](https://github.com/resemble-ai/chatterbox)
- [Chatterbox TTS Server (ROCm support)](https://github.com/devnen/Chatterbox-TTS-Server)
- [TheROCk gfx1151 PyTorch Wheels](https://github.com/ROCm/TheRock/discussions/655)
- [gfx1151 hipMemcpy Performance Issue](https://github.com/pytorch/pytorch/issues/171687)
- [Voice Cloning on AMD Strix Halo (Medium — Bkpaine)](https://medium.com/@bkpaine1/voice-cloning-on-amd-strix-halo-running-chatterbox-tts-with-native-gpu-acceleration-fa4a3db5e82c)
- [bitsandbytes gfx1151 Issues](https://github.com/ROCm/TheRock/issues/2945)

*Compiled March 2026. Tested configuration: AMD Ryzen AI MAX+ 395, Radeon 8060S, Ubuntu 24.04, ROCm 7.1.0, TheROCK nightly PyTorch 2.11.0a0+rocm7.11.0a.*
