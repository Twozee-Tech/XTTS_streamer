#!/usr/bin/env python3
"""
XTTS v2 FastAPI server with sliding-window streaming, sentence-level streaming,
batch TTS, and voice management.

v2: adds true PCM chunk-by-chunk streaming via sliding-window HiFi-GAN decode.
"""

import asyncio
import io
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional, Generator

logging.basicConfig(
    filename="/tmp/xtts-server-v2.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("xtts-v2")

import torch
import torch.nn.functional as F
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from pydantic import BaseModel
from TTS.api import TTS

# ── Config ────────────────────────────────────────────────────────────────────
VOICES_DIR = Path(__file__).parent / "voices"
VOICES_DIR.mkdir(exist_ok=True)

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Sliding-window streaming config
STREAM_CHUNK_SIZE = 12          # GPT tokens per chunk (~0.56s audio)
STREAM_CONTEXT_LATENTS = 3      # latents carried from previous chunk
STREAM_CROSSFADE_SAMPLES = 1024 # ~43ms crossfade at chunk boundaries
PAUSE_SAMPLES = 2400            # 100ms silence between sentences at 24kHz

# ── App & state ───────────────────────────────────────────────────────────────
app = FastAPI(title="XTTS v2 Server", version="2.0.0")

tts: Optional[TTS] = None
tts_model = None
voice_cache: dict = {}  # name → {gpt_cond_latent, speaker_embedding}
inference_lock = asyncio.Lock()  # serialize GPU access — model is not thread-safe


def load_voice_from_disk(name: str) -> bool:
    """Load pre-computed embeddings from .pt file into voice_cache."""
    pt_path = VOICES_DIR / f"{name}.pt"
    if pt_path.exists():
        data = torch.load(pt_path, map_location=device, weights_only=True)
        voice_cache[name] = data
        return True
    return False


@app.on_event("startup")
async def startup():
    global tts, tts_model
    print(f"Loading {MODEL_NAME} on {device}...")
    tts = TTS(MODEL_NAME).to(device)
    tts_model = tts.synthesizer.tts_model
    print("Model loaded.")

    # Pre-load all cached voices
    loaded = 0
    for pt_file in VOICES_DIR.glob("*.pt"):
        name = pt_file.stem
        if load_voice_from_disk(name):
            loaded += 1
    print(f"Loaded {loaded} voice(s) from cache.")


# ── Request schemas ───────────────────────────────────────────────────────────
class SpeechRequest(BaseModel):
    input: str
    voice: str
    language: str = "pl"
    speed: float = 1.0


# ── Web UI ───────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def ui():
    return """<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XTTS v2</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #0f1117; color: #e0e0e0; min-height: 100vh; padding: 2rem; }
  h1 { font-size: 1.4rem; font-weight: 600; margin-bottom: 1.5rem; color: #fff; }
  h2 { font-size: 1rem; font-weight: 600; margin-bottom: 0.75rem; color: #aaa; text-transform: uppercase; letter-spacing: .05em; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; max-width: 900px; }
  .card { background: #1a1d27; border: 1px solid #2a2d3a; border-radius: 10px; padding: 1.25rem; }
  label { display: block; font-size: .85rem; color: #888; margin-bottom: .35rem; }
  textarea, select, input[type=text], input[type=number] {
    width: 100%; background: #0f1117; border: 1px solid #2a2d3a; border-radius: 6px;
    color: #e0e0e0; padding: .5rem .75rem; font-size: .9rem; outline: none;
  }
  textarea { resize: vertical; min-height: 100px; }
  textarea:focus, select:focus, input:focus { border-color: #5865f2; }
  .row { display: flex; gap: .75rem; margin-top: .75rem; }
  .row > * { flex: 1; }
  button {
    width: 100%; margin-top: 1rem; padding: .6rem 1rem; border: none; border-radius: 6px;
    font-size: .9rem; font-weight: 600; cursor: pointer; transition: background .15s;
  }
  .btn-primary { background: #5865f2; color: #fff; }
  .btn-primary:hover { background: #4752c4; }
  .btn-primary:disabled { background: #2a2d3a; color: #555; cursor: not-allowed; }
  .btn-danger { background: #ed4245; color: #fff; font-size: .8rem; padding: .35rem .6rem;
    width: auto; margin: 0; border-radius: 5px; }
  .btn-danger:hover { background: #c03537; }
  audio { width: 100%; margin-top: 1rem; }
  .status { margin-top: .75rem; font-size: .82rem; color: #888; min-height: 1.2em; }
  .status.ok { color: #43b581; }
  .status.err { color: #ed4245; }
  .voice-list { list-style: none; margin-top: .5rem; }
  .voice-list li { display: flex; align-items: center; justify-content: space-between;
    padding: .4rem .6rem; border-radius: 5px; font-size: .88rem; }
  .voice-list li:hover { background: #22263a; }
  .badge { font-size: .7rem; padding: .1rem .4rem; border-radius: 3px; margin-left: .4rem; }
  .badge-ok { background: #1a3a2a; color: #43b581; }
  .badge-no { background: #3a1a1a; color: #ed4245; }
  .upload-area { border: 2px dashed #2a2d3a; border-radius: 8px; padding: 1rem;
    text-align: center; cursor: pointer; font-size: .85rem; color: #666; transition: border-color .15s; }
  .upload-area:hover, .upload-area.drag { border-color: #5865f2; color: #aaa; }
  .upload-area input { display: none; }
  .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid #444;
    border-top-color: #5865f2; border-radius: 50%; animation: spin .7s linear infinite; margin-right: .4rem; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<h1>XTTS v2 — synteza mowy</h1>
<div class="grid">

  <!-- TTS -->
  <div class="card">
    <h2>Synteza</h2>
    <label>Tekst</label>
    <textarea id="text" placeholder="Wpisz tekst do wypowiedzenia..."></textarea>
    <div class="row">
      <div>
        <label>Głos</label>
        <select id="voice"><option value="">— wybierz —</option></select>
      </div>
      <div>
        <label>Język</label>
        <select id="lang">
          <option value="pl">pl</option>
          <option value="en">en</option>
          <option value="de">de</option>
          <option value="fr">fr</option>
          <option value="es">es</option>
          <option value="it">it</option>
          <option value="pt">pt</option>
          <option value="ru">ru</option>
          <option value="zh-cn">zh</option>
          <option value="ja">ja</option>
          <option value="ko">ko</option>
          <option value="ar">ar</option>
          <option value="hu">hu</option>
        </select>
      </div>
    </div>
    <button class="btn-primary" id="btnGenerate" onclick="generate()">Generuj audio</button>
    <div class="status" id="ttsStatus"></div>
    <audio id="player" controls style="display:none"></audio>
  </div>

  <!-- Voices -->
  <div class="card">
    <h2>Głosy</h2>
    <ul class="voice-list" id="voiceList"><li style="color:#555;font-size:.85rem">Ładowanie...</li></ul>

    <div style="margin-top:1.25rem">
      <label>Dodaj nowy głos</label>
      <input type="text" id="newVoiceName" placeholder="nazwa (bez spacji)" style="margin-bottom:.6rem">
      <div class="upload-area" id="dropZone" onclick="document.getElementById('fileInput').click()">
        <input type="file" id="fileInput" accept=".wav" onchange="fileSelected(this)">
        <span id="dropLabel">Kliknij lub upuść plik WAV</span>
      </div>
      <button class="btn-primary" id="btnUpload" onclick="uploadVoice()" style="margin-top:.75rem" disabled>
        Załaduj głos
      </button>
      <div class="status" id="uploadStatus"></div>
    </div>
  </div>

</div>

<script>
let selectedFile = null;

// ── Drag & drop ───────────────────────────────────────────────────────────────
const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag');
  const f = e.dataTransfer.files[0];
  if (f && f.name.endsWith('.wav')) setFile(f);
});

function fileSelected(input) { if (input.files[0]) setFile(input.files[0]); }
function setFile(f) {
  selectedFile = f;
  document.getElementById('dropLabel').textContent = f.name;
  document.getElementById('btnUpload').disabled = false;
}

// ── Load voices ───────────────────────────────────────────────────────────────
async function loadVoices() {
  const res = await fetch('/voices');
  const voices = await res.json();
  const sel = document.getElementById('voice');
  const list = document.getElementById('voiceList');

  sel.innerHTML = '<option value="">— wybierz —</option>';
  voices.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v.name; opt.textContent = v.name;
    sel.appendChild(opt);
  });

  if (voices.length === 0) {
    list.innerHTML = '<li style="color:#555;font-size:.85rem">Brak zarejestrowanych głosów</li>';
    return;
  }
  list.innerHTML = '';
  voices.forEach(v => {
    const li = document.createElement('li');
    li.innerHTML = `
      <span>${v.name}<span class="badge ${v.has_cache ? 'badge-ok' : 'badge-no'}">${v.has_cache ? 'cache' : 'no cache'}</span></span>
      <button class="btn-danger" onclick="deleteVoice('${v.name}')">Usuń</button>
    `;
    list.appendChild(li);
  });
}

// ── Upload voice ──────────────────────────────────────────────────────────────
async function uploadVoice() {
  const name = document.getElementById('newVoiceName').value.trim().replace(/\\s+/g, '_');
  if (!name) { setStatus('uploadStatus', 'Podaj nazwę głosu.', 'err'); return; }
  if (!selectedFile) { setStatus('uploadStatus', 'Wybierz plik WAV.', 'err'); return; }

  const btn = document.getElementById('btnUpload');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Obliczanie embeddingów...';
  setStatus('uploadStatus', '', '');

  const fd = new FormData();
  fd.append('file', selectedFile, selectedFile.name);

  try {
    const res = await fetch(`/voices/${encodeURIComponent(name)}`, { method: 'POST', body: fd });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch(_) { throw new Error(text || res.statusText); }
    if (!res.ok) throw new Error(data.detail || res.statusText);
    setStatus('uploadStatus', `Głos "${data.name}" zarejestrowany.`, 'ok');
    document.getElementById('newVoiceName').value = '';
    document.getElementById('dropLabel').textContent = 'Kliknij lub upuść plik WAV';
    selectedFile = null;
    loadVoices();
  } catch(e) {
    setStatus('uploadStatus', 'Błąd: ' + e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Załaduj głos';
  }
}

// ── Delete voice ──────────────────────────────────────────────────────────────
async function deleteVoice(name) {
  if (!confirm(`Usunąć głos "${name}"?`)) return;
  await fetch(`/voices/${encodeURIComponent(name)}`, { method: 'DELETE' });
  loadVoices();
}

// ── Generate audio ────────────────────────────────────────────────────────────
async function generate() {
  const text = document.getElementById('text').value.trim();
  const voice = document.getElementById('voice').value;
  const lang = document.getElementById('lang').value;
  if (!text) { setStatus('ttsStatus', 'Wpisz tekst.', 'err'); return; }
  if (!voice) { setStatus('ttsStatus', 'Wybierz głos.', 'err'); return; }

  const btn = document.getElementById('btnGenerate');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Generowanie...';
  setStatus('ttsStatus', '', '');

  const player = document.getElementById('player');
  player.style.display = 'none';
  if (player.src) URL.revokeObjectURL(player.src);

  try {
    const res = await fetch('/v1/audio/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: text, voice, language: lang })
    });
    if (!res.ok) {
      const text = await res.text();
      let detail;
      try { detail = JSON.parse(text).detail; } catch(_) { detail = text; }
      throw new Error(detail || res.statusText);
    }
    const blob = await res.blob();
    player.src = URL.createObjectURL(blob);
    player.style.display = 'block';
    player.play();
    setStatus('ttsStatus', 'Gotowe.', 'ok');
  } catch(e) {
    setStatus('ttsStatus', 'Błąd: ' + e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Generuj audio';
  }
}

function setStatus(id, msg, cls) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.className = 'status' + (cls ? ' ' + cls : '');
}

loadVoices();
</script>
</body>
</html>"""


# ── Voice management ──────────────────────────────────────────────────────────
@app.get("/voices")
async def list_voices():
    """List all registered voices."""
    voices = []
    for wav_file in VOICES_DIR.glob("*.wav"):
        name = wav_file.stem
        pt_exists = (VOICES_DIR / f"{name}.pt").exists()
        voices.append({"name": name, "has_cache": pt_exists})
    return voices


@app.post("/voices/{name}")
async def register_voice(name: str, file: UploadFile = File(...)):
    """Upload a WAV reference and compute embeddings."""
    if not file.filename.endswith(".wav"):
        raise HTTPException(400, "Only WAV files accepted")

    wav_path = VOICES_DIR / f"{name}.wav"
    pt_path = VOICES_DIR / f"{name}.pt"

    # Save uploaded WAV
    contents = await file.read()
    wav_path.write_bytes(contents)

    # Compute conditioning latents
    try:
        gpt_cond_latent, speaker_embedding = tts_model.get_conditioning_latents(
            audio_path=str(wav_path)
        )
    except Exception as e:
        wav_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Failed to compute embeddings: {e}")

    # Save to disk and cache
    data = {"gpt_cond_latent": gpt_cond_latent, "speaker_embedding": speaker_embedding}
    torch.save(data, pt_path)
    voice_cache[name] = data

    return {"name": name, "status": "registered", "cache_saved": True}


@app.delete("/voices/{name}")
async def delete_voice(name: str):
    """Remove a voice and its cached embeddings."""
    wav_path = VOICES_DIR / f"{name}.wav"
    pt_path = VOICES_DIR / f"{name}.pt"

    if not wav_path.exists() and not pt_path.exists():
        raise HTTPException(404, f"Voice '{name}' not found")

    wav_path.unlink(missing_ok=True)
    pt_path.unlink(missing_ok=True)
    voice_cache.pop(name, None)

    return {"name": name, "status": "deleted"}


# ── TTS helpers ───────────────────────────────────────────────────────────────
def _get_voice_latents(voice_name: str):
    """Return cached latents or load from disk. Raises 404 if missing."""
    if voice_name not in voice_cache:
        if not load_voice_from_disk(voice_name):
            raise HTTPException(404, f"Voice '{voice_name}' not found. Register it first via POST /voices/{voice_name}")
    return voice_cache[voice_name]["gpt_cond_latent"], voice_cache[voice_name]["speaker_embedding"]


def _wav_header(sample_rate: int = 24000, channels: int = 1, bits: int = 32) -> bytes:
    """WAV header with data_size=0xFFFFFFFF — ffmpeg streaming trick."""
    import struct
    byte_rate = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF,       # total size unknown
        b"WAVE",
        b"fmt ", 16,               # PCM chunk size
        3,                         # format: IEEE float
        channels, sample_rate,
        byte_rate, block_align, bits,
        b"data", 0xFFFFFFFF,       # data size unknown
    )


# ── Sliding-window streaming (O(n) HiFi-GAN decode) ─────────────────────────
def _sliding_window_stream_sentence(
    model,
    sent: str,
    language: str,
    gpt_cond_latent: torch.Tensor,
    speaker_embedding: torch.Tensor,
    speed: float = 1.0,
    chunk_size: int = STREAM_CHUNK_SIZE,
    ctx_latents: int = STREAM_CONTEXT_LATENTS,
    crossfade_samples: int = STREAM_CROSSFADE_SAMPLES,
) -> Generator[bytes, None, dict]:
    """
    Blocking generator: streams PCM float32 chunks for a single sentence
    using sliding-window HiFi-GAN decode. O(n) total cost.

    Yields PCM bytes. Returns stats dict via GeneratorExit or StopIteration.
    """
    length_scale = 1.0 / max(speed, 0.05)
    sent = sent.strip().lower()
    text_tokens = torch.IntTensor(
        model.tokenizer.encode(sent, lang=language)
    ).unsqueeze(0).to(model.device)

    assert text_tokens.shape[-1] < model.args.gpt_max_text_tokens, (
        "Text too long for XTTS (max 400 tokens)"
    )

    fake_inputs = model.gpt.compute_embeddings(
        gpt_cond_latent.to(model.device), text_tokens
    )
    gpt_gen = model.gpt.get_generator(
        fake_inputs=fake_inputs,
        top_k=50, top_p=0.85, temperature=0.75,
        do_sample=True, num_beams=1, num_return_sequences=1,
        length_penalty=1.0, repetition_penalty=10.0,
        output_attentions=False, output_hidden_states=True,
        return_dict_in_generate=True,
    )

    context_latents = []   # carried from previous chunk
    new_latents = []
    prev_tail = None       # last crossfade_samples of audio from prev chunk
    chunk_idx = 0
    total_samples = 0
    is_end = False

    while not is_end:
        try:
            _token, latent = next(gpt_gen)
            new_latents.append(latent)
        except StopIteration:
            is_end = True

        if not is_end and len(new_latents) < chunk_size:
            continue

        if not new_latents:
            break

        # Build window: context + new
        window = context_latents + new_latents
        n_ctx = len(context_latents)
        n_total = len(window)

        gpt_latents = torch.cat(window, dim=0).unsqueeze(0)
        if length_scale != 1.0:
            gpt_latents = F.interpolate(
                gpt_latents.transpose(1, 2), scale_factor=length_scale, mode="linear"
            ).transpose(1, 2)

        t_dec = time.monotonic()
        wav = model.hifigan_decoder(
            gpt_latents, g=speaker_embedding.to(model.device)
        ).cpu().squeeze().numpy().astype("float32")
        dt_dec = time.monotonic() - t_dec

        # Trim context audio (proportional — HiFi-GAN is purely convolutional)
        if n_ctx > 0 and n_total > 0:
            ctx_samples = int(len(wav) * n_ctx / n_total)
            new_audio = wav[ctx_samples:]
        else:
            new_audio = wav

        # Crossfade with previous chunk's tail
        if prev_tail is not None and len(new_audio) >= crossfade_samples:
            fade_in = np.linspace(0.0, 1.0, crossfade_samples, dtype="float32")
            fade_out = 1.0 - fade_in
            new_audio[:crossfade_samples] = (
                new_audio[:crossfade_samples] * fade_in + prev_tail * fade_out
            )

        # Hold back tail for next crossfade (unless last chunk)
        if not is_end and len(new_audio) > crossfade_samples:
            prev_tail = new_audio[-crossfade_samples:].copy()
            output = new_audio[:-crossfade_samples]
        else:
            # Last chunk or short audio — yield everything
            output = new_audio
            prev_tail = None

        chunk_idx += 1
        total_samples += len(output)
        logger.debug(
            "  chunk #%d: ctx=%d new=%d → %d samples (%.3fs) decode=%.3fs",
            chunk_idx, n_ctx, len(new_latents), len(output),
            len(output) / 24000.0, dt_dec,
        )

        yield output.tobytes()

        # Slide: keep last ctx_latents as context for next chunk
        context_latents = new_latents[-ctx_latents:] if len(new_latents) >= ctx_latents else new_latents[:]
        new_latents = []


def _sliding_window_stream_blocking(
    model,
    text: str,
    language: str,
    gpt_cond_latent: torch.Tensor,
    speaker_embedding: torch.Tensor,
    speed: float = 1.0,
    chunk_size: int = STREAM_CHUNK_SIZE,
) -> Generator[bytes, None, None]:
    """
    Blocking generator: splits text into sentences, streams each with
    sliding-window decode, inserts silence between sentences.
    """
    from TTS.tts.layers.xtts.tokenizer import split_sentence

    lang_base = language.split("-")[0]
    char_limit = min(60, model.tokenizer.char_limits.get(lang_base, 250))
    sentences = split_sentence(text, lang_base, char_limit)
    logger.info("chunked_stream: %d sentence(s), chunk_size=%d", len(sentences), chunk_size)

    t0 = time.monotonic()
    total_samples = 0
    total_chunks = 0

    for i, sent in enumerate(sentences):
        ts = time.monotonic()
        sent_samples = 0

        for pcm_bytes in _sliding_window_stream_sentence(
            model, sent, language, gpt_cond_latent, speaker_embedding,
            speed=speed, chunk_size=chunk_size,
        ):
            n = len(pcm_bytes) // 4  # float32 = 4 bytes
            sent_samples += n
            total_chunks += 1
            yield pcm_bytes

        elapsed = time.monotonic() - ts
        total_samples += sent_samples
        logger.info(
            "chunked sent #%d/%d: %d samples (%.1fs) in %.2fs (%.1fx RT) text=%r",
            i + 1, len(sentences), sent_samples, sent_samples / 24000.0,
            elapsed, (sent_samples / 24000.0) / max(elapsed, 0.001), sent[:60],
        )

        # Silence between sentences
        if i < len(sentences) - 1:
            yield np.zeros(PAUSE_SAMPLES, dtype="float32").tobytes()

    wall = time.monotonic() - t0
    logger.info(
        "chunked_stream done: %d chunks, %d sent, %d samples (%.1fs) in %.1fs (%.1fx RT)",
        total_chunks, len(sentences), total_samples, total_samples / 24000.0,
        wall, (total_samples / 24000.0) / max(wall, 0.001),
    )


# ── Async bridge: thread → asyncio.Queue → StreamingResponse ────────────────
async def _chunked_stream_async(
    model, text, language, gpt_cond_latent, speaker_embedding, speed, chunk_size,
    wav_header: bytes = None,
):
    """
    Async generator that bridges the blocking sliding-window generator
    to FastAPI's StreamingResponse via asyncio.Queue.
    """
    loop = asyncio.get_event_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=4)
    SENTINEL = object()

    def _producer():
        try:
            for chunk in _sliding_window_stream_blocking(
                model, text, language, gpt_cond_latent, speaker_embedding,
                speed=speed, chunk_size=chunk_size,
            ):
                loop.call_soon_threadsafe(q.put_nowait, chunk)
        except Exception as e:
            loop.call_soon_threadsafe(q.put_nowait, e)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, SENTINEL)

    async with inference_lock:
        if wav_header:
            yield wav_header

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        while True:
            item = await q.get()
            if item is SENTINEL:
                break
            if isinstance(item, Exception):
                logger.exception("chunked_stream producer error")
                raise item
            yield item

        await asyncio.to_thread(thread.join)


# ── Stream endpoint (sentence-level + chunked) ──────────────────────────────
@app.post("/v1/audio/speech/stream")
async def stream_speech(
    body: SpeechRequest,
    format: str = "pcm",
    mode: str = "sentence",
    chunk_size: int = STREAM_CHUNK_SIZE,
):
    """
    Streaming TTS endpoint.

    ?mode=sentence  (default) — sentence-level batch streaming (~2s first audio)
    ?mode=chunked   — sliding-window token-level streaming (~0.8s first audio)
    ?format=pcm     (default) — raw PCM float32 mono 24kHz
    ?format=wav     — WAV header + PCM (ffmpeg/go2rtc compatible)
    ?chunk_size=12  — GPT tokens per chunk (chunked mode only)
    """
    logger.info(
        "stream_speech: voice=%s lang=%s len=%d format=%s mode=%s chunk_size=%d",
        body.voice, body.language, len(body.input), format, mode, chunk_size,
    )
    gpt_cond_latent, speaker_embedding = _get_voice_latents(body.voice)
    wav_header = _wav_header() if format == "wav" else None
    media_type = "audio/wav" if format == "wav" else "audio/pcm"

    if mode == "chunked":
        return StreamingResponse(
            _chunked_stream_async(
                tts_model, body.input, body.language,
                gpt_cond_latent, speaker_embedding,
                speed=body.speed, chunk_size=chunk_size,
                wav_header=wav_header,
            ),
            media_type=media_type,
            headers={"X-Sample-Rate": "24000", "X-Channels": "1"},
        )

    # ── Sentence-level streaming (default) ────────────────────────────────────
    from TTS.tts.layers.xtts.tokenizer import split_sentence

    language = body.language.split("-")[0]
    stream_char_limit = min(60, tts_model.tokenizer.char_limits[language])
    sentences = split_sentence(body.input, language, stream_char_limit)
    logger.info("stream_speech(sentence): split into %d sentence(s)", len(sentences))

    total_samples = 0

    async def generate():
        nonlocal total_samples
        t0 = time.monotonic()

        if wav_header:
            yield wav_header
        try:
            for i, sent in enumerate(sentences):
                ts = time.monotonic()
                async with inference_lock:
                    out = await asyncio.to_thread(
                        tts_model.inference,
                        text=sent,
                        language=body.language,
                        gpt_cond_latent=gpt_cond_latent,
                        speaker_embedding=speaker_embedding,
                        speed=body.speed,
                        enable_text_splitting=False,
                    )
                audio = torch.tensor(out["wav"]).cpu().numpy().astype("float32")
                elapsed = time.monotonic() - ts
                total_samples += len(audio)
                logger.info(
                    "stream sent #%d/%d: %d samples (%.1fs audio) in %.2fs (%.1fx RT) text=%r",
                    i + 1, len(sentences), len(audio), len(audio) / 24000.0, elapsed,
                    (len(audio) / 24000.0) / max(elapsed, 0.001), sent[:60],
                )
                yield audio.tobytes()
                if i < len(sentences) - 1:
                    yield np.zeros(PAUSE_SAMPLES, dtype="float32").tobytes()

            wall = time.monotonic() - t0
            logger.info(
                "stream_speech done: %d sent, %d samples (%.1fs audio) in %.1fs wall (%.1fx RT)",
                len(sentences), total_samples, total_samples / 24000.0, wall,
                (total_samples / 24000.0) / max(wall, 0.001),
            )
        except Exception:
            logger.exception("stream_speech FAILED")
            raise

    return StreamingResponse(
        generate(),
        media_type=media_type,
        headers={"X-Sample-Rate": "24000", "X-Channels": "1"},
    )


# ── Batch endpoint ───────────────────────────────────────────────────────────
@app.post("/v1/audio/speech")
async def batch_speech(body: SpeechRequest):
    """
    Batch TTS: returns a complete WAV file.
    Uses inference() — same code path as CLI tts_to_file(), stable on gfx1151.
    """
    import soundfile as sf

    try:
        gpt_cond_latent, speaker_embedding = _get_voice_latents(body.voice)

        logger.info("batch_speech: voice=%s lang=%s len=%d", body.voice, body.language, len(body.input))
        async with inference_lock:
            out = await asyncio.to_thread(
                tts_model.inference,
                text=body.input,
                language=body.language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                speed=body.speed,
                enable_text_splitting=True,
            )
        audio = torch.tensor(out["wav"]).cpu().numpy().astype("float32")

        buf = io.BytesIO()
        sf.write(buf, audio, samplerate=24000, format="WAV", subtype="FLOAT")
        buf.seek(0)

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=speech.wav"},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("batch_speech FAILED")
        raise HTTPException(500, "TTS inference failed — see /tmp/xtts-server-v2.log")


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok" if tts_model is not None else "loading",
        "model": MODEL_NAME,
        "device": device,
        "version": "2.0.0",
        "voices_loaded": list(voice_cache.keys()),
        "stream_modes": ["sentence", "chunked"],
    }


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("xtts_server_v2:app", host="0.0.0.0", port=5003, reload=False)
