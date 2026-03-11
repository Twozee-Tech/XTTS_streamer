# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a documentation repository for deploying **Chatterbox TTS** (Resemble AI's open-source voice cloning model) on **AMD Strix Halo** hardware (Radeon 8060S iGPU, gfx1151 architecture) using TheROCK nightly PyTorch builds.

There is no source code to build or test — this repo contains two markdown files:
- `findings_chatterbox.md` — Technical reference guide (step-by-step deployment, all gotchas)
- `article.md` — Medium article version of the same content (narrative format)

## Key Technical Context

**The core problem this documents:** Standard PyTorch ROCm 6.4 wheels lack gfx1151 kernels. TheROCK nightly builds (`--index-url https://rocm.nightlies.amd.com/v2/gfx1151/`) are required.

**Critical constraints:**
- Python **3.12** only — 3.13 removes `audioop` and `pkgutil.ImpImporter`, breaking dependencies
- Install `chatterbox-tts --no-deps` — it pins `torch==2.6.0` and `numpy<1.26.0` which conflict with Python 3.12 and TheROCK
- Use `soundfile` not `torchaudio.save()` — torchaudio.save() requires `torchcodec` on torch 2.9+ which is painful to build
- `HSA_OVERRIDE_GFX_VERSION=11.5.1` not `11.0.0` — wrong arch otherwise
- `GPU_MAX_ALLOC_PERCENT` is deprecated on torch 2.9+; use `PYTORCH_HIP_ALLOC_CONF`
- `resemble-perth` watermarker returns `None` on TheROCK — requires patching `$CHATTERBOX_PATH/tts.py` ~line 148 to fall back to `DummyWatermarker()`
- Clear MIOpen cache after torch upgrades: `rm -rf /tmp/miopen_cache ~/.config/miopen/`

**Hardware target:** AMD Ryzen AI MAX+ 395, Radeon 8060S, 128GB unified DDR5, ROCm 7.1.0, Ubuntu 24.04, Linux 6.18+
