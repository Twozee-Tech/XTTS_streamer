#!/usr/bin/env python3
"""XTTS v2 — Polish voice cloning from a reference sample."""
import argparse
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to speak")
    parser.add_argument("--reference", required=True,
                        help="Path to voice reference audio (6-30s WAV/MP3)")
    parser.add_argument("--out", default="output_xtts.wav", help="Output WAV path")
    parser.add_argument("--language", default="pl", help="Language code (default: pl)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    args = parser.parse_args()

    ref = Path(args.reference)
    if not ref.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref}")

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    from TTS.api import TTS
    t0 = time.time()
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    tts.tts_to_file(
        text=args.text,
        speaker_wav=str(ref),
        language=args.language,
        file_path=args.out,
    )
    print(f"Generated in {time.time() - t0:.1f}s")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
