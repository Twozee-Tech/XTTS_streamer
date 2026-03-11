#!/usr/bin/env python3
"""F5-TTS — multilingual voice cloning from a reference sample."""
import argparse
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to speak")
    parser.add_argument("--reference", required=True,
                        help="Path to voice reference audio (WAV/MP3)")
    parser.add_argument("--ref-text", default="",
                        help="Transcript of reference audio (optional, improves quality)")
    parser.add_argument("--out", default="output_f5.wav", help="Output WAV path")
    parser.add_argument("--model", default="F5TTS_v1_Base",
                        help="Model: F5TTS_v1_Base or E2TTS_Base")
    args = parser.parse_args()

    ref = Path(args.reference)
    if not ref.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref}")

    t0 = time.time()
    from f5_tts.api import F5TTS
    tts = F5TTS(model=args.model)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    wav, sr, _ = tts.infer(
        ref_file=str(ref),
        ref_text=args.ref_text,
        gen_text=args.text,
        file_wave=args.out,
    )
    print(f"Generated in {time.time() - t0:.1f}s")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
