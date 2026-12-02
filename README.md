# OmniCall V2 — Sub-1000 ms Local-First Multilingual Voice Pipeline

[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10%E2%80%933.14-3776AB?logo=python&logoColor=white)](#7-quickstart--verification)
[![Target GPU](https://img.shields.io/badge/GPU-RTX%203070%208GB%20(sm__86)-76B900?logo=nvidia&logoColor=white)](#4-hardware-budgets-rtx-3070-8-gb--estimated)
[![Languages](https://img.shields.io/badge/Languages-Telugu%20%7C%20Hindi%20%7C%20English-FF6F00)](#5-verified-model-stack--license-audit)
[![Telephony](https://img.shields.io/badge/Telephony-SIP%2FRTP%20%2B%20Asterisk%20AudioSocket-00897B)](#8-live-rtx-3070-deployment-guide-microsip--asterisk)
[![100% Local](https://img.shields.io/badge/Inference-100%25%20Local--First-success)](#2-why-omnicall-v2-1114-s-v1-vs-sub-1-s-v2)

**OmniCall V2** is a real-time, full-duplex, **100% local-first** multilingual telecalling voice agent supporting **Telugu (`te`)**, **Hindi (`hi`)**, and **English (`en`)** (including spoken **Tenglish** and **Hinglish** code-switching) within **`≤ 6.50 GiB` VRAM** on a single **NVIDIA GeForce RTX 3070 (8 GB)**.

Built for automated **HITAM College `< 75%` student attendance parent notifications and live academic Q&A**, OmniCall V2 replaces slow cloud/autoregressive components with a streaming local pipeline engineered for **`≤ 1000 ms` P50** and **`≤ 1500 ms` P95** end-of-speech-to-first-audio turnaround.

* **Authors:** **Rajashekar Reddy Danda** & **Bhargav** *(Co-Builder)*

> [!IMPORTANT]
> **ESTIMATED vs. MEASURED Metric Transparency**  
> Every latency and VRAM figure documented in this README, [v2/LATENCY_BUDGET.md](v2/LATENCY_BUDGET.md), and [v2/VRAM_BUDGET.md](v2/VRAM_BUDGET.md) is explicitly labeled **`ESTIMATED`** — derived from first-principles hardware math using constants from the official *NVIDIA Ampere GA102/GA104 GPU Architecture Whitepaper (v2.1)*. Zero multi-GB downloads or GPU benchmarks were run on the development laptop. Mock runs write `"metric_mode": "DRY_RUN_MOCK"`, while live calls on the RTX 3070 record `"metric_mode": "MEASURED"` nanosecond stage telemetry to `logs/latency_runs.jsonl`.

---

## Table of Contents
1. [Key Capabilities](#1-key-capabilities)
2. [Why OmniCall V2? (`11–14 s` V1 vs. Sub-1 s V2)](#2-why-omnicall-v2-1114-s-v1-vs-sub-1-s-v2)
3. [System Architecture & Attendance State Machine](#3-system-architecture--attendance-state-machine)
4. [Hardware Budgets (RTX 3070 8 GB — `ESTIMATED`)](#4-hardware-budgets-rtx-3070-8-gb--estimated)
5. [Verified Model Stack & License Audit](#5-verified-model-stack--license-audit)
6. [Repository Structure](#6-repository-structure)
7. [Quickstart & Safe Local Verification (Zero GPU)](#7-quickstart--safe-local-verification-zero-gpu)
8. [Live RTX 3070 Deployment Guide (MicroSIP & Asterisk)](#8-live-rtx-3070-deployment-guide-microsip--asterisk)
9. [Configuration Reference (`.env`)](#9-configuration-reference-env)

---

## 1. Key Capabilities

- **Sub-Second Full-Duplex Turnaround:** Streaming 8 kHz → 16 kHz polyphase FIR resampling, `200 ms` CPU Silero VAD v5 end-pointing, incremental partial STT, KV-cached local LLM token streaming, clause-boundary splitting, and fast non-autoregressive TTS.
- **Instant Barge-In & Epoch Cancellation:** Speaking over the assistant immediately increments an atomic `turn_epoch`, cancels in-flight `llama-server` SSE generation, drops queued TTS synthesis chunks, and flushes outbound RTP/AudioSocket playout buffers.
- **Zero-Token Hot-Path FSM (`~1–2 ms`):** Handles ~75–80% of structured parent responses (`CONFIRM_PARENT`, `ACKNOWLEDGE`, `REPEAT`, `CALLBACK_REQUEST`, `DECLINE`, `UNCLEAR`) deterministically in Telugu, Hindi, English, Tenglish, and Hinglish without invoking the LLM, guarded against stale-transcript `DECLINE` race conditions.
- **Configurable Voice Accent Control:** Natural Indian voices for Telugu (`te_IN-padmavathi-medium`) and Hindi (`hi_IN-priyamvada-medium` / `hf_alpha`), paired with a neutral non-Indian English voice by default (`ENGLISH_VOICE_ACCENT=neutral` → `af_heart`, switchable to `indian` → `hf_alpha`).
- **Pluggable Telephony Transports:** Native RFC 3261 / RFC 3550 `PCMU/8000` SIP/RTP server (drop-in for **MicroSIP**) plus TCP **Asterisk AudioSocket** (`slin16`), compatible across Python 3.10 through Python 3.14+ via a built-in ITU-T G.711 μ-law NumPy LUT codec.
- **Nanosecond Telemetry (`logs/latency_runs.jsonl`):** Stamps `time.perf_counter_ns()` across 8 pipeline boundaries on every turn for reproducible P50/P95 benchmarking.

---

## 2. Why OmniCall V2? (`11–14 s` V1 vs. Sub-1 s V2)

In V1 (`omnicall`), a single caller turn took **`11–14 seconds`**, making natural phone conversation impossible. Auditing V1 and `voice_broadcast_demo` exposed five compounding bottlenecks — all resolved in V2:

| Stage | OmniCall V1 (`MEASURED` on RTX 4050) | Bottleneck Root Cause Found in Audit | OmniCall V2 Redesign (`ESTIMATED` on RTX 3070) |
| :--- | :--- | :--- | :--- |
| **VAD End-Pointing** | `800 ms` fixed energy wait | Half-duplex mic lock (`is_agent_speaking`) + 40-frame silence wait | **`201.5 ms` P50** — Full-duplex CPU Silero VAD v5 (`0 MiB` VRAM) |
| **Speech-to-Text (STT)** | `1,600 – 2,300 ms` | Full-utterance wait; `model_onnx.py` loaded **28 ONNX sessions** in FP32 (`2.4 GB`) and lacked `'en'` in `vocab.json` (`KeyError: 'en'`) | **`34 – 45 ms` P50** — Streaming prefix + bounded tail pass; loads **only 2 FP16 CTC sessions** (`te`/`hi`) + `faster-whisper-small.en` (`int8_float16`) for `en` |
| **Brain (Intent / LLM)** | `1,600 – 2,100 ms` TTFT | Cloud network roundtrip to Google Gemini Flash on every turn | **`2 ms`** (FSM hot-path) or **`36 – 44 ms` TTFT + `75 – 113 ms` 1st clause** (`Gemma 3 4B Q4_K_M` via local `llama-server` w/ pinned KV cache) |
| **Text-to-Speech (TTS)** | `7,300 – 10,800 ms` | Autoregressive `ai4bharat/indic-parler-tts` audio-token decoding | **`75 – 85 ms` P50** — Non-autoregressive `Kokoro-82M` FP16 ONNX (`en`) + `Piper VITS` ONNX (`te`/`hi`) |
| **End-to-End Turnaround** | **`11,000 – 14,000 ms`** | Cloud dependency + sequential full-sentence blocking | **`370 – 525 ms` P50** \| **`698 – 1,128 ms` P95 (`1.3×` jitter)** |

---

## 3. System Architecture & Attendance State Machine

### 3.1 Streaming Full-Duplex Audio & Barge-In Pipeline

```mermaid
flowchart LR
    Caller(["Caller Phone\n(MicroSIP / Asterisk)"]) -- "8 kHz G.711 u-law\nor slin16 (20 ms)" --> Ingress["Transport + Stateful\n8->16 kHz FIR Upsampler\n(v2/transport_sip.py, v2/audio.py)"]
    Ingress -- "32 ms (512 samp)" --> VAD["CPU Silero VAD v5\nmin_silence = 200 ms\n(v2/vad.py)"]
    VAD -- "SPEECH_START\n(Barge-In)" --> Cancel["Atomic turn_epoch++\nAbort LLM SSE + Flush RTP\n(v2/pipeline.py)"]
    VAD -- "SPEECH_CHUNK +\nSPEECH_END" --> STT["Streaming STT Router\nte/hi: IndicConformer CTC FP16\nen: faster-whisper small.en\n(v2/stt.py, v2/lid.py)"]
    STT --> FSM{"Deterministic FSM\nHITAM <75% Script\n(v2/fsm.py)"}
    FSM -- "Scripted Intent\n(~75% turns, 0 tok)" --> Chunker["Clause Chunker\n[.?!।,] or 5-6 words\n(v2/chunker.py)"]
    FSM -- "Free-Form Question" --> LLM["Local llama-server\nGemma 3 4B IT (Q4_K_M)\nPinned KV Slot 0 (v2/llm.py)"]
    LLM -- "SSE Tokens" --> Chunker
    Chunker --> TTS["Fast TTS Router\nen: Kokoro-82M (neutral/indian)\nte/hi: Piper VITS ONNX\n(v2/tts.py)"]
    TTS -- "8 kHz RTP\n20 ms Playout" --> Caller
```

### 3.2 HITAM `< 75%` Attendance Notification FSM (`v2/fsm.py`)

Every transition checks `turn_epoch > last_applied_epoch` under a lock, preventing stale transcripts from mutating call state after a barge-in or `DECLINE` hangup:

```mermaid
stateDiagram-v2
    [*] --> GREETING: Call Connected (Play Trilingual Greeting)
    GREETING --> WAIT_REPLY: CONFIRM_PARENT -> Play Attendance Notice ({Student_Name}, {Attendance}%)
    GREETING --> WAIT_REPLY: QUESTION -> Route to Local LLM Brain
    GREETING --> GOODBYE: DECLINE (Wrong Number / Stop Calling)
    GREETING --> GOODBYE: CALLBACK_REQUEST (Busy / Call Later)

    WAIT_REPLY --> WAIT_REPLY: REPEAT -> Replay Last Prompt
    WAIT_REPLY --> WAIT_REPLY: QUESTION -> Stream Local LLM Answer
    WAIT_REPLY --> WAIT_REPLY: UNCLEAR (<= 2 retries) -> Polite Clarify
    WAIT_REPLY --> GOODBYE: ACKNOWLEDGE (Will Visit Campus / Noted)
    WAIT_REPLY --> GOODBYE: CALLBACK_REQUEST -> Schedule Callback
    WAIT_REPLY --> GOODBYE: DECLINE -> Immediate Polite Hangup
    WAIT_REPLY --> GOODBYE: UNCLEAR (> 2 retries) -> SMS Fallback Notice
    GOODBYE --> [*]
```

---

## 4. Hardware Budgets (RTX 3070 8 GB — `ESTIMATED`)

Derived from official **NVIDIA Ampere GA102/GA104 GPU Architecture Whitepaper (`v2.1`)** constants for the **GeForce RTX 3070 (`GA104-300`, `sm_86`)**: `46 SMs`, `5,888 CUDA Cores`, `184 3rd-Gen Tensor Cores`, `1,725 MHz` boost clock, **`448.0 GB/s`** GDDR6 bandwidth, and **`40.6 TFLOPS`** dense FP16 Tensor Core compute with FP32 accumulate *(2:4 sparse TFLOPS explicitly excluded)*.

### 4.1 Co-Resident GPU VRAM Ledger (`≤ 6.50 GiB` Hard Ceiling)
Full byte-level derivations are in **[v2/VRAM_BUDGET.md](v2/VRAM_BUDGET.md)**:

| Subsystem | Co-Resident Component | Precision | VRAM (`MiB`) | VRAM (`GiB`) |
| :--- | :--- | :--- | ---: | ---: |
| **Local LLM Weights** | `Gemma 3 4B IT` (`text-only`, `-ngl 99`) | `Q4_K_M` | `2,376.0` | `2.320` |
| **LLM KV + Compute** | `n_ctx = 4096` (`Q8_0` KV = `289 MiB` + `148 MiB` compute) | `Q8_0` / `FP16` | `437.0` | `0.427` |
| **Indic STT (`te`, `hi`)** | `IndicConformer-600M` CTC (`encoder.fp16.onnx` + `256 MiB` ORT arena) | `FP16` | `1,413.4` | `1.380` |
| **English STT (`en`)** | `faster-whisper-small.en` + CTranslate2 workspace | `int8_float16` | `362.0` | `0.354` |
| **VAD + Fallback LID** | Silero VAD v5 + SpeechBrain VoxLingua107 ECAPA-TDNN | `FP32` (**CPU**) | `0.0` | `0.000` |
| **Fast TTS Router** | `Kokoro-82M` FP16 ONNX (`en`/`hi` CUDA) + `Piper VITS` (`te`/`hi` **CPU**) | `FP16` + CPU | `285.0` | `0.278` |
| **CUDA Contexts (×2)** | `llama-server` (`220 MiB`) + Python ORT/CT2 (`360 MiB`) | WDDM / cuDNN | `580.0` | `0.566` |
| **Total Co-Resident VRAM** | **Leaves `2.67 GiB` (`2,738.6 MiB`) free on 8.00 GiB RTX 3070** | — | **`5,453.4 MiB`** | **`5.326 GiB`** |

### 4.2 End-to-End Turnaround Latency (`P50 ≤ 1000 ms`, `P95 ≤ 1500 ms`)
Explicitly accounts for the `200 ms` Silero VAD silence hangover, **2×–3× Indic subword token inflation** in Hindi/Telugu (`18–22` tokens per clause at P95), pessimistic utilization ($\eta = 0.45$, $\text{MFU} = 0.20$), and a **`1.3×` OS/CUDA scheduling jitter multiplier**. Full derivations are in **[v2/LATENCY_BUDGET.md](v2/LATENCY_BUDGET.md)**:

| Path / Language | P50 (`ESTIMATED`) | P95 w/ Strict `1.3×` Multiplier (`ESTIMATED`) | Budget Status |
| :--- | ---: | ---: | :--- |
| **Deterministic FSM Hot-Path (`en` / `hi` / `te`)** | **`370 – 371 ms`** | **`698 – 711 ms`** | **PASS** (`≤ 1000 / 1500 ms`) |
| **Free-Form Local LLM Question — English (`en`)** | **`479.1 ms`** | **`969.4 ms`** | **PASS** (`≤ 1000 / 1500 ms`) |
| **Free-Form Local LLM Question — Hindi (`hi`, ~2.5× tok)** | **`515.8 ms`** | **`1,095.3 ms`** | **PASS** (`≤ 1000 / 1500 ms`) |
| **Free-Form Local LLM Question — Telugu (`te`, ~3.0× tok)** | **`525.2 ms`** | **`1,127.9 ms`** | **PASS** (`≤ 1000 / 1500 ms`) |

---

## 5. Verified Model Stack & License Audit

| Component | Model / Hugging Face Repository | License | Commercial Status & Notes |
| :--- | :--- | :--- | :--- |
| **Indic STT (`te`, `hi`)** | [`DictionLabs/indic-conformer-600m-multilingual`](https://huggingface.co/DictionLabs/indic-conformer-600m-multilingual) *(mirror of `ai4bharat/indic-conformer-600m-multilingual`)* | **MIT** | Commercial OK |
| **English STT (`en`)** | [`Systran/faster-whisper-small.en`](https://huggingface.co/Systran/faster-whisper-small.en) | **MIT** | Commercial OK |
| **Streaming VAD** | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) | **MIT** | Commercial OK (runs on CPU) |
| **Spoken LID Fallback** | [`speechbrain/lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | **Apache-2.0** | Commercial OK (runs on CPU only if `language_hint=None`) |
| **Default Local LLM** | [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it) (`Q4_K_M` GGUF) | **Gemma Terms of Use** | Commercial OK under Google Gemma Terms |
| **Fast Alt Local LLM** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (`Q4_K_M` GGUF) | **Llama 3.2 Community** | Commercial OK (`< 700M` MAU) |
| **English (& Opt Hindi) TTS** | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) (`kokoro-onnx`) | **Apache-2.0** | Commercial OK (`af_heart` neutral default; `hf_alpha` when `ENGLISH_VOICE_ACCENT=indian`) |
| **Telugu TTS** | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) (`te_IN-padmavathi-medium`) | **CC-BY-4.0** | Commercial OK with attribution (`IndicVoices-R` `MODEL_CARD`) |
| **Hindi TTS** | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) (`hi_IN-priyamvada-medium`) | **Check `MODEL_CARD`** | **Flagged:** Several `hi_IN` Piper checkpoints inherit IITM IndicTTS / `CC-BY-NC-SA` dataset terms; set `HI_TTS_BACKEND=kokoro` for pure **Apache-2.0** Hindi |
| *Audited & Excluded* | *`Qwen/Qwen2.5-3B-Instruct` (`qwen-research`), `facebook/mms-tts-tel`/`hin` (`CC-BY-NC 4.0`)* | **Non-Commercial** | **Explicitly flagged and excluded from OmniCall V2** |

---

## 6. Repository Structure

```text
OmniCall-V2/
├── README.md                  # Architecture, budgets, quickstart, and RTX 3070 guide
├── requirements-v2.txt        # Pinned production dependencies (CUDA 12.x / RTX 3070)
├── .env.example               # Safe configuration template (never commit .env!)
├── .gitignore                 # Excludes .env, models_cache/, .venv/, logs/, *.jsonl
├── v2/
│   ├── __init__.py            # Package metadata & author credits
│   ├── config.py              # Validated PipelineConfig & HITAM AttendanceCallContext
│   ├── audio.py               # ITU-T G.711 u-law NumPy LUT + stateful 8->16 kHz FIR upsampler
│   ├── vad.py                 # CPU Silero VAD v5 endpointing (200 ms hangover + barge-in)
│   ├── lid.py                 # Language hint routing, Tenglish/Hinglish detector & CPU ECAPA LID
│   ├── stt.py                 # 2-session FP16 IndicConformer CTC + faster-whisper small.en + tail stitcher
│   ├── fsm.py                 # Trilingual HITAM <75% FSM with monotonic turn_epoch race guard
│   ├── llm.py                 # Local llama-server SSE client (KV slot 0) + disabled Gemini fallback
│   ├── chunker.py             # Streaming clause splitter ([.?!।,] + 5/6-word Indic-aware cap)
│   ├── tts.py                 # Kokoro-82M (neutral/indian en) + Piper VITS ONNX (te/hi) router
│   ├── telemetry.py           # time.perf_counter_ns() stage instrumentation -> JSONL logger
│   ├── transport_sip.py       # Full-duplex MicroSIP SIP/RTP + Asterisk AudioSocket + DryRun transport
│   ├── pipeline.py            # Full-duplex session coordinator & atomic turn_epoch cancellation
│   ├── cli.py                 # Unified CLI (--dry-run, --transport sip|audiosocket, --convert-stt-fp16)
│   ├── LATENCY_BUDGET.md      # First-principles stage-by-stage P50/P95 derivations (RTX 3070)
│   ├── VRAM_BUDGET.md         # First-principles byte-exact VRAM proof (<= 6.50 GiB)
│   └── README.md              # Module-level technical notes
└── tests/
    └── test_v2_pipeline.py    # Unit tests: codecs, chunker, FSM epoch race fix, barge-in flush
```

---

## 7. Quickstart & Safe Local Verification (Zero GPU)

You can verify compilation, all unit tests, trilingual FSM/LLM routing, barge-in queue flushing, and nanosecond JSONL telemetry on **any laptop (CPU-only, zero model downloads, `< 0.2 s` runtime)** requiring only `numpy`:

```powershell
# 1. Bytecode compile check across all modules
python -m py_compile v2/__init__.py v2/config.py v2/telemetry.py v2/audio.py v2/vad.py v2/lid.py v2/stt.py v2/fsm.py v2/chunker.py v2/llm.py v2/tts.py v2/transport_sip.py v2/pipeline.py v2/cli.py tests/test_v2_pipeline.py

# 2. Run unit test suite (G.711 u-law, FIR resampler, Indic chunker, FSM decline race guard, barge-in)
python -m unittest discover -s tests -v

# 3. Run full trilingual (te / hi / en) --dry-run simulation & write logs/latency_runs.jsonl
python -m v2.cli --dry-run
```

---

## 8. Live RTX 3070 Deployment Guide (MicroSIP & Asterisk)

### Step 1 — Create Environment & Install Pinned Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-v2.txt
Copy-Item .env.example .env
```

### Step 2 — Prepare Local Model Weights (`./models_cache/`)
1. **IndicConformer-600M (`te`, `hi` STT):** Copy or point `OMNICALL_MODELS_CACHE` to your cached `DictionLabs/indic-conformer-600m-multilingual` directory, then run the one-time FP32 → FP16 ONNX converter (`2.4 GB → 1.2 GB`):
   ```powershell
   python -m v2.cli --convert-stt-fp16
   ```
2. **English STT (`en`):** Pre-cache `Systran/faster-whisper-small.en` into `./models_cache/`.
3. **TTS Assets (`Kokoro-82M` & `Piper`):**
   - Place `kokoro-v1.0.fp16.onnx` and `voices-v1.0.bin` under `./models_cache/kokoro/`.
   - Place `te_IN-padmavathi-medium.onnx` (+ `.onnx.json`) and `hi_IN-priyamvada-medium.onnx` (+ `.onnx.json`) under `./models_cache/piper/`.

### Step 3 — Start Local `llama-server` (`llama.cpp` CUDA Build)
Run `Gemma 3 4B IT (Q4_K_M)` fully offloaded to the RTX 3070 with `Q8_0` KV cache and persistent prompt-slot reuse:
```powershell
llama-server.exe `
  -m .\models_cache\llm\gemma-3-4b-it-Q4_K_M.gguf `
  -ngl 99 -c 4096 -np 1 -ctk q8_0 -ctv q8_0 --cache-reuse 64 `
  --host 127.0.0.1 --port 8080
```

### Step 4 — Launch OmniCall V2 Telephony Server

#### Option A: MicroSIP Softphone (Raw SIP/RTP — Default)
```powershell
# Telugu default, neutral non-Indian English voice
python -m v2.cli --transport sip --lang te --english-accent neutral
```
- Open **MicroSIP** → *Add Account*: SIP Server `127.0.0.1:5080`, Domain `127.0.0.1:5080`, Username `100`, Transport `UDP` → Dial any extension (e.g., `999`) to talk in full-duplex!

#### Option B: Asterisk PBX (`AudioSocket` TCP)
```powershell
python -m v2.cli --transport audiosocket --lang hi
```
- Dialplan example (`extensions.conf`):
  ```ini
  exten => 999,1,Answer()
   same => n,AudioSocket(40325ec2-5efd-4bd3-805f-53576e581d13,127.0.0.1:9092)
   same => n,Hangup()
  ```

### Step 5 — Collect Real `MEASURED` Benchmarks
Inspect `logs/latency_runs.jsonl` after live calls to compute P50 and P95 across `vad_hangover_ms`, `stt_tail_ms`, `fsm_or_llm_ttft_ms`, `llm_first_clause_ms`, `tts_first_chunk_ms`, `playout_dispatch_ms`, and `e2e_total_including_vad_ms`.

---

## 9. Configuration Reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEFAULT_LANGUAGE` | `te` | Default call language (`te`, `hi`, or `en`) |
| `ENGLISH_VOICE_ACCENT` | `neutral` | `neutral` (`af_heart` non-Indian) or `indian` (`hf_alpha`) for English TTS |
| `HI_TTS_BACKEND` | `piper` | `piper` (`hi_IN-priyamvada-medium`) or `kokoro` (`hf_alpha`, Apache-2.0) |
| `PIPER_USE_CUDA` | `false` | Keep Piper on CPU (`0 MiB` VRAM, ~75 ms) or move to CUDA (`+95 MiB` VRAM) |
| `VAD_MIN_SILENCE_MS` | `200` | Silero VAD silence hangover in ms (validated range `160..300`) |
| `LLAMA_SERVER_URL` | `http://127.0.0.1:8080` | Local `llama-server` HTTP/SSE endpoint |
| `LLM_MAX_TOKENS` | `55` | Hard cap keeping phone replies crisp (1–2 sentences) |
| `ENABLE_GEMINI_FALLBACK` | `false` | Strictly disabled unless opted in for cloud failover if `llama-server` is down |
| `ENABLE_BACKCHANNEL` | `false` | Optional `"సరే"` / `"जी"` / `"Okay"` clip (never counted as first-reply latency) |
| `SIP_PORT` / `RTP_PORT` | `5080` / `10000` | UDP ports for MicroSIP SIP signaling and `PCMU/8000` RTP audio |
| `AUDIOSOCKET_PORT` | `9092` | TCP port for Asterisk `AudioSocket` |

---

## Credits
Designed and built by **Rajashekar Reddy Danda** and **Bhargav** for **HITAM College, Hyderabad**.
