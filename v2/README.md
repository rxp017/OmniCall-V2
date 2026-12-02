# OmniCall v2 — Sub-1000 ms Local-First Multilingual Telecalling Pipeline

**Built by:** Rajashekar Reddy Danda & **Bhargav** (Co-Builder)  
**Target Hardware:** Single NVIDIA GeForce RTX 3070 (`GA104-300`, `sm_86`, 8 GiB GDDR6)  
**Languages:** Telugu (`te`), Hindi (`hi`), and English (`en`) + Tenglish / Hinglish code-switching  
**Domain:** HITAM College `< 75%` Student Attendance Parent Notification & Q&A

> **ESTIMATED vs. MEASURED Honesty Notice:**  
> All latency and VRAM figures in this repository (`v2/VRAM_BUDGET.md` and `v2/LATENCY_BUDGET.md`) are explicitly marked **`ESTIMATED`** from first-principles hardware math (cited from the *NVIDIA Ampere GA102/GA104 GPU Architecture Whitepaper v2.1*). No heavy model downloads or GPU inference were executed on the development laptop. `--dry-run` records are tagged `"metric_mode": "DRY_RUN_MOCK"`, while live runs on the RTX 3070 write `"metric_mode": "MEASURED"` nanosecond telemetry to `logs/latency_runs.jsonl`.

---

## 1. Audit Notes on Existing `omnicall` (v1) & `voice_broadcast_demo`

Neither existing project ran 100% locally at conversational phone speed:
1. **`voice_broadcast_demo` (Reference Domain Logic):** Uses cloud Twilio Programmable Voice + `deep-translator` + cloud Google TTS. We ported its clean HITAM `< 75%` attendance filter, `+91` mobile normalization, `{Parent_Name}` / `{Student_Name}` / `{Attendance}%` prompt slots, and `< 12 s` early-hangup classification (`Answered but not listened` vs `Informed`) into `v2/config.py` and `v2/fsm.py`.
2. **`omnicall` v1 (`11–14 s` turnaround on RTX 4050):**
   - Used cloud Google Gemini Flash (`1.6–2.1 s` TTFT) and autoregressive `ai4bharat/indic-parler-tts` (`7.3–10.8 s` first chunk), plus an `800 ms` energy-VAD silence wait and half-duplex mic muting in `sip_server.py`.
   - **Critical bugs caught in cached `DictionLabs/indic-conformer-600m-multilingual/model_onnx.py`:**
     1. `vocab.json` and `language_masks.json` only include the **22 scheduled Indian languages** (`te`, `hi`, etc.) — passing `"en"` raises `KeyError: 'en'`.
     2. `IndicASRModel.__init__` loaded **28 separate ONNX `InferenceSession`s on CUDA** (including 26 unused RNN-T sessions) and left `encoder.onnx` in **FP32 (`~2.4 GB`)**.
     3. In `v2/stt.py`, we load **only** the 2 CTC graphs (`encoder.fp16.onnx` + `ctc_decoder.fp16.onnx`) with a bounded `256 MiB` ORT CUDA arena (`1.38 GiB` total) for `te`/`hi`, and pair it with CTranslate2 `Systran/faster-whisper-small.en` (`int8_float16`, `0.35 GiB`) for `en`.

---

## 2. Architecture & Hardware Budgets (`ESTIMATED`)

```mermaid
flowchart LR
    SIP["SIP/RTP (8k u-law)\nor Asterisk AudioSocket"] --> DSP["Stateful 8->16k\nPolyphase FIR"]
    DSP --> VAD["CPU Silero VAD v5\n(200 ms hangover,\n0 MiB VRAM)"]
    VAD -- "SPEECH_START\n(Barge-In!)" --> EPOCH["Atomic turn_epoch++\nCancel LLM + Flush RTP"]
    VAD -- "SPEECH_CHUNK / END" --> STT["Streaming STT Router\nte/hi: IndicConformer CTC FP16\nen: faster-whisper small.en"]
    STT --> FSM{"Deterministic FSM\n(HITAM <75% Script)"}
    FSM -- "Hot-Path (~1-2 ms)" --> CHUNK["Clause Chunker\n([.?!।,] or 5-6 words)"]
    FSM -- "Free-Form Question" --> LLM["Local llama-server\nGemma 3 4B Q4_K_M\n(KV Slot Reuse)"]
    LLM --> CHUNK
    CHUNK --> TTS["Fast TTS Router\nen: Kokoro-82M (neutral/indian)\nte/hi: Piper VITS ONNX"]
    TTS --> SIP
```

| Budget Metric | Target Ceiling | Derived v2 Envelope (`ESTIMATED`) | Proof Document |
| :--- | :--- | :--- | :--- |
| **Total GPU VRAM (RTX 3070 8 GiB)** | `≤ 6.50 GiB` (`≥ 1.50 GiB` free) | **`5.33 GiB`** (`Q8_0` KV) / **`5.58 GiB`** (`FP16` KV) | [VRAM_BUDGET.md](VRAM_BUDGET.md) |
| **FSM Hot-Path Latency (`en` / `hi` / `te`)** | `P50 ≤ 1000 ms`, `P95 ≤ 1500 ms` | **P50: `370–371 ms`** \| **P95 (`1.3×`): `698–711 ms`** | [LATENCY_BUDGET.md](LATENCY_BUDGET.md) |
| **Free-Form LLM Latency (`en`)** | `P50 ≤ 1000 ms`, `P95 ≤ 1500 ms` | **P50: `479 ms`** \| **P95 (`1.3×`): `969 ms`** | [LATENCY_BUDGET.md](LATENCY_BUDGET.md) |
| **Free-Form LLM Latency (`hi`, ~2.5× tok)** | `P50 ≤ 1000 ms`, `P95 ≤ 1500 ms` | **P50: `516 ms`** \| **P95 (`1.3×`): `1,095 ms`** | [LATENCY_BUDGET.md](LATENCY_BUDGET.md) |
| **Free-Form LLM Latency (`te`, ~3.0× tok)** | `P50 ≤ 1000 ms`, `P95 ≤ 1500 ms` | **P50: `525 ms`** \| **P95 (`1.3×`): `1,128 ms`** | [LATENCY_BUDGET.md](LATENCY_BUDGET.md) |

---

## 3. Verified Model Repositories & License Audit

| Role | Hugging Face Repository | License | Commercial Status / Notes |
| :--- | :--- | :--- | :--- |
| **Indic STT (`te`, `hi`)** | `DictionLabs/indic-conformer-600m-multilingual` (mirror of `ai4bharat/indic-conformer-600m-multilingual`) | **MIT** | Commercial OK |
| **English STT (`en`)** | `Systran/faster-whisper-small.en` | **MIT** | Commercial OK |
| **VAD (CPU)** | `snakers4/silero-vad` | **MIT** | Commercial OK |
| **Fallback LID (CPU)** | `speechbrain/lang-id-voxlingua107-ecapa` | **Apache-2.0** | Commercial OK (used only when `language_hint=None`) |
| **Default Local LLM** | `google/gemma-3-4b-it` (`bartowski/google_gemma-3-4b-it-GGUF` `Q4_K_M`) | **Gemma Terms of Use** | Commercial OK subject to Google Gemma Terms |
| **Fast Alt Local LLM** | `meta-llama/Llama-3.2-3B-Instruct` (`Q4_K_M`) | **Llama 3.2 Community** | Commercial OK (< 700M MAU) |
| *Evaluated Alt LLM* | *`Qwen/Qwen2.5-3B-Instruct`* | **`qwen-research` (NC)** | **FLAGGED NON-COMMERCIAL — Not selected** |
| **English (& Opt Hindi) TTS** | `hexgrad/Kokoro-82M` (`onnx-community/Kokoro-82M-v1.0-ONNX`) | **Apache-2.0** | Commercial OK (`af_heart` neutral default; `hf_alpha` when `ENGLISH_VOICE_ACCENT=indian`) |
| **Telugu TTS** | `rhasspy/piper-voices` (`te_IN-padmavathi-medium`) | **CC-BY-4.0** (`MODEL_CARD`) | Commercial OK with attribution (AI4Bharat IndicVoices-R) |
| **Hindi TTS** | `rhasspy/piper-voices` (`hi_IN-priyamvada-medium`) | **Check `MODEL_CARD`** | **FLAGGED:** Some `hi_IN` Piper checkpoints inherit IITM IndicTTS / CC-BY-NC-SA dataset terms; set `HI_TTS_BACKEND=kokoro` for pure Apache-2.0 Hindi |
| *Excluded TTS* | *`facebook/mms-tts-tel`, `facebook/mms-tts-hin`* | **`CC-BY-NC 4.0`** | **EXCLUDED (Strict Non-Commercial)** |

---

## 4. Safe Local Verification (No GPU / No Downloads)

From the repository root (`omnicall_ultra`):

```powershell
# 1. Syntax & bytecode verification across all v2 modules
python -m py_compile v2/__init__.py v2/config.py v2/telemetry.py v2/audio.py v2/vad.py v2/lid.py v2/stt.py v2/fsm.py v2/chunker.py v2/llm.py v2/tts.py v2/transport_sip.py v2/pipeline.py v2/cli.py

# 2. Run unit test suite (FSM race guards, barge-in cancellation, codecs, chunker)
python -m unittest discover -s tests -v

# 3. Run deterministic multi-turn --dry-run across Telugu, Hindi, and English
python -m v2.cli --dry-run
```

---

## 5. Deploying & Measuring Live Latency on the RTX 3070 (8 GB)

1. **Install Pinned Dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements-v2.txt
   ```
2. **Convert Cached `IndicConformer-600M` Encoder from FP32 (`2.4 GB`) to FP16 (`1.2 GB`):**
   ```powershell
   python -m v2.cli --convert-stt-fp16
   ```
3. **Launch `llama-server` (`llama.cpp` CUDA build) with Persistent KV Slot Caching:**
   ```powershell
   llama-server.exe -m .\models_cache\llm\gemma-3-4b-it-Q4_K_M.gguf `
     -ngl 99 -c 4096 -np 1 -ctk q8_0 -ctv q8_0 --cache-reuse 64 `
     --host 127.0.0.1 --port 8080
   ```
4. **Start OmniCall v2 Telephony Server (MicroSIP UDP `5080`/`10000` or Asterisk AudioSocket TCP `9092`):**
   ```powershell
   # MicroSIP raw SIP/RTP (Neutral English voice, natural Indian Telugu/Hindi voices)
   python -m v2.cli --transport sip --lang te --english-accent neutral

   # Asterisk AudioSocket
   python -m v2.cli --transport audiosocket --lang hi
   ```
5. **Inspect Real `MEASURED` Stage Breakdown:**
   Every live turn appends nanosecond timestamps (`t_last_voiced`, `t_vad_end`, `t_rtp_resampled`, `t_stt_done`, `t_fsm_or_llm_ttft`, `t_first_clause`, `t_tts_first_chunk`, `t_playout_sent`) to `logs/latency_runs.jsonl`.
