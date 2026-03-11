# TTS na AMD Strix Halo (ROCm / gfx1151)

Kolekcja skryptów i serwerów TTS działających na AMD Ryzen AI MAX+ 395 (Radeon 8060S, gfx1151)
przy użyciu TheROCK nightly PyTorch builds.

## Porównanie modeli

| Model | Język | Klonowanie głosu | Interfejs | Szybkość |
|-------|-------|-----------------|-----------|----------|
| **XTTS v2** | wielojęzyczny (13+) | tak (5s sample) | FastAPI server (port 5002) | ~120ms TTFB |
| **Chatterbox** | EN | tak (5s sample) | skrypt / REST | średnia |
| **F5-TTS** | EN, ZH | tak (3s sample) | skrypt | szybka |

---

## Uruchamianie serwerów

### XTTS v2 server (FastAPI ze streamingiem)

```bash
# Z zewnątrz toolboxa:
~/xtts-server.sh

# Logi:
tail -f /tmp/xtts-server.log

# Zatrzymanie:
kill $(cat /tmp/xtts-server.pid)
```

### Chatterbox / F5 (skrypty jednorazowe)

```bash
bash ~/Projects/chatterbox/run-tts.sh
bash ~/Projects/chatterbox/run-f5.sh
bash ~/Projects/chatterbox/run-xtts.sh
```

---

## XTTS v2 API

Serwer startuje na `http://localhost:5002`.

### GET /health

```bash
curl http://localhost:5002/health
```

```json
{
  "status": "ok",
  "model": "tts_models/multilingual/multi-dataset/xtts_v2",
  "device": "cuda",
  "voices_loaded": ["ania", "marek"]
}
```

### GET /voices

```bash
curl http://localhost:5002/voices
```

```json
[
  {"name": "ania", "has_cache": true},
  {"name": "marek", "has_cache": false}
]
```

### POST /voices/{name} — rejestracja głosu

```bash
curl -X POST http://localhost:5002/voices/ania \
  -F "file=@/path/to/ania_sample.wav"
```

```json
{"name": "ania", "status": "registered", "cache_saved": true}
```

### DELETE /voices/{name}

```bash
curl -X DELETE http://localhost:5002/voices/ania
```

### POST /v1/audio/speech — batch WAV

```bash
curl -X POST http://localhost:5002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Dzień dobry, to jest test.", "voice": "ania", "language": "pl"}' \
  -o speech.wav
```

### POST /v1/audio/speech/stream — streaming PCM

```bash
curl -X POST http://localhost:5002/v1/audio/speech/stream \
  -H "Content-Type: application/json" \
  -d '{"input": "Tekst do wypowiedzenia", "voice": "ania", "language": "pl"}' \
  --output - | aplay -r 24000 -f FLOAT_LE -c 1
```

#### Odtwarzanie w czasie rzeczywistym (przez sox):

```bash
curl -sX POST http://localhost:5002/v1/audio/speech/stream \
  -H "Content-Type: application/json" \
  -d '{"input": "Witaj świecie!", "voice": "ania", "language": "pl"}' \
  | sox -t raw -r 24000 -e floating-point -b 32 -c 1 - -d
```

#### Zapis do pliku WAV ze streamu:

```bash
curl -sX POST http://localhost:5002/v1/audio/speech/stream \
  -H "Content-Type: application/json" \
  -d '{"input": "To jest nagranie.", "voice": "ania", "language": "pl"}' \
  | sox -t raw -r 24000 -e floating-point -b 32 -c 1 - output.wav
```

---

## Jak dodać nowy głos

1. Przygotuj plik WAV: mono, 16–48 kHz, min. 5 sekund czystej mowy, bez muzyki/szumów.

2. Zarejestruj głos:
   ```bash
   curl -X POST http://localhost:5002/voices/moj_glos \
     -F "file=@moj_sample.wav"
   ```

3. Embeddingi są automatycznie obliczane i zapisywane do `voices/moj_glos.pt`.
   Przy kolejnym starcie serwera głos ładuje się automatycznie z cache.

4. Użyj głosu:
   ```bash
   curl -X POST http://localhost:5002/v1/audio/speech \
     -H "Content-Type: application/json" \
     -d '{"input": "Test nowego głosu.", "voice": "moj_glos", "language": "pl"}' \
     -o test.wav
   ```

---

## Struktura plików

```
~/Projects/chatterbox/
├── xtts_server.py          # FastAPI server XTTS v2
├── run-xtts-server.sh      # startuje server (wewnątrz toolboxa)
├── run-xtts.sh             # jednorazowy skrypt XTTS
├── run-tts.sh              # Chatterbox
├── run-f5.sh               # F5-TTS
├── voices/                 # głosy (auto-tworzone)
│   ├── <name>.wav          # plik referencyjny
│   └── <name>.pt           # pre-computed embeddings
├── venv-xtts/              # virtualenv z XTTS + TheROCK torch
└── findings_chatterbox.md  # techniczny przewodnik deployment

~/xtts-server.sh            # uruchamia server z zewnątrz toolboxa
```

---

## Szczegóły techniczne

Pełna dokumentacja: [`findings_chatterbox.md`](findings_chatterbox.md)

Kluczowe:
- Python 3.12 (nie 3.13 — brakuje `audioop`)
- `HSA_OVERRIDE_GFX_VERSION=11.5.1` wymagane dla gfx1151
- `chatterbox-tts` instalować z `--no-deps` (konflikt wersji torch/numpy)
- TheROCK nightly: `--index-url https://rocm.nightlies.amd.com/v2/gfx1151/`
- Streaming: raw PCM float32, 24000 Hz, mono
