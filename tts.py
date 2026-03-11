#!/usr/bin/env python3
"""Chatterbox TTS on Strix Halo — voice cloning from a reference sample."""
import argparse
import time
from pathlib import Path

import torch
import soundfile as sf

# Chatterbox is English-only — Polish diacritics cause garbled output.
# Transliterate to ASCII so the model pronounces words intelligibly.
_PL_MAP = str.maketrans(
    "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ",
    "acelnoszzACELNOSZZ",
)

def transliterate_pl(text: str) -> str:
    return text.translate(_PL_MAP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to speak")
    parser.add_argument("--reference", required=True,
                        help="Path to voice reference audio (10-20s MP3/WAV)")
    parser.add_argument("--out", default="output.wav", help="Output WAV path")
    parser.add_argument("--exaggeration", type=float, default=0.5,
                        help="Voice expressiveness 0.0-1.0 (0.3=flat, 0.5=normal, 0.7=expressive)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode")
    parser.add_argument("--no-transliterate", action="store_true",
                        help="Disable automatic Polish diacritic transliteration")
    args = parser.parse_args()

    text = args.text
    if not args.no_transliterate:
        transliterated = transliterate_pl(text)
        if transliterated != text:
            print(f"Transliterated: {transliterated}")
        text = transliterated

    ref = Path(args.reference)
    if not ref.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref}")

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    model = ChatterboxTTS.from_pretrained(device=device)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    wav = model.generate(
        text=text,
        audio_prompt_path=str(ref),
        exaggeration=args.exaggeration,
        temperature=args.temperature,
        cfg_weight=args.cfg_weight,
    )
    print(f"Generated in {time.time() - t0:.1f}s")

    # Use soundfile, not torchaudio.save() — avoids torchcodec build issues on torch 2.9+
    wav_np = wav.squeeze(0).cpu().numpy()
    sf.write(args.out, wav_np, model.sr)
    duration = wav_np.shape[0] / model.sr
    print(f"Saved {args.out} ({duration:.1f}s audio)")


if __name__ == "__main__":
    main()
