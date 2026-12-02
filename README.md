# OmniCall v2 — Sub-1000 ms Local-First Multilingual Telecalling Pipeline

[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10%E2%80%933.14-3776AB?logo=python&logoColor=white)](#7-quickstart--safe-local-verification-zero-gpu)
[![Target GPU](https://img.shields.io/badge/Target_GPU-NVIDIA_RTX_3070_8GB-76B900?logo=nvidia&logoColor=white)](#4-first-principles-hardware-budgets-rtx-3070-8-gb--estimated)
[![Languages](https://img.shields.io/badge/Languages-Telugu_%7C_Hindi_%7C_English-FF6F00)](#3-multilingual-hitam-75-attendance-fsm)
[![VRAM Ceiling](https://img.shields.io/badge/VRAM_Envelope-5.33_GiB_%E2%89%A4_6.50_GiB-00897B)](v2/VRAM_BUDGET.md)
[![Latency Target](https://img.shields.io/badge/Target_Latency-P50_%E2%89%A4_1000ms_%7C_P95_%E2%89%A4_1500ms-1E88E5)](v2/LATENCY_BUDGET.md)

**Built by:** **Rajashekar Reddy Danda** & **Bhargav** *(Co-Builder)*  
**Domain:** Automated real-time academic parent telecalling for **HITAM College (`< 75%` Attendance Alerts & Live Parent Q&A)** across **Telugu (`te`)**, **Hindi (`hi`)**, and **English (`en`)** — including natural **Tenglish** and **Hinglish** code-switching.

> [!IMPORTANT]
> **Metric Honesty Policy (`ESTIMATED` vs. `MEASURED`):**  
> Every latency and GPU memory number in this repository is explicitly labeled **`ESTIMATED`** and derived mathematically from first principles using hardware constants from the *NVIDIA Ampere GA102/GA104 GPU Architecture Whitepaper (v2.1)*. Zero multi-GB model downloads or GPU benchmarks were fabricated on a development laptop. Running `--dry-run` stamps `"metric_mode": "DRY_RUN_MOCK"`, while live calls on the RTX 3070 log `"metric_mode": "MEASURED"` nanosecond stage timings to `logs/latency_runs.jsonl`.

---

## 1. Why OmniCall v2? (From 11–14 Seconds Down to Sub-Second)

In **OmniCall v1**, a single voice turn took **11–14 seconds** end-to-end, making natural phone conversation impossible:

| Pipeline Stage | OmniCall v1 Bottleneck (Measured on RTX 4050) | OmniCall v2 Architecture (RTX 3070 8 GB) | OmniCall v2 Envelope (`ESTIMATED`) |
| :--- | :--- | :--- | :--- |
| **Audio & VAD** | Half-duplex mic lock + `800 ms` fixed RMS silence wait | Full-duplex streaming + CPU **Silero VAD v5** (`200 ms` hangover) + instant **Barge-In** | `224 ms` P50 \| `252 ms` P95 |
| **Ear (STT)** | Full-utterance FP32 `IndicConformer-600M` (`1.6–2.3 s`) + 28 ONNX sessions + `KeyError: 'en'` | Streaming prefix chunks + **CTC-only FP16 ONNX** (`te`/`hi`) + **`faster-whisper-small.en`** (`int8_float16` for `en`) | `34–45 ms` P50 \| `58–75 ms` P95 |
| **Brain (Intent / LLM)** | Cloud Google Gemini Flash on every turn (`1.6–2.1 s` TTFT) | **Hot-path Deterministic FSM** (`~1–2 ms`, `0` tokens for ~75% of turns) + local **`llama-server` Gemma 3 4B `Q4_K_M`** with pinned KV slot reuse | **FSM:** `2 ms` P50<br>**LLM (TTFT + 1st Clause):** `111–157 ms` P50 |
| **Mouth (TTS)** | Autoregressive `ai4bharat/indic-parler-tts` (`7.3–10.8 s` first chunk) | Clause chunker (`[.?!।,]` or 5–6 words) → **Kokoro-82M** (`en` neutral/indian) + **Piper VITS ONNX** (`te`/`hi`) | `75–85 ms` P50 \| `174–182 ms` P95 |
| **Total Turnaround** | **`~11,000 – 14,000 ms`** | **Full-Duplex Local Streaming Pipeline** | **FSM:** `370 ms` P50 \| `711 ms` P95 (`1.3×`)<br>**LLM:** `479–525 ms` P50 \| `969–1128 ms` P95 (`1.3×`) |

### Key Bugs Caught & Fixed During v1 Audit
1. **Eliminated `KeyError: 'en'` in `IndicConformer-600M`:** Inspecting `vocab.json` and `language_masks.json` inside `DictionLabs/indic-conformer-600m-multilingual` revealed that it supports **only the 22 scheduled Indian languages** (`te`, `hi`, etc.) and lacks an `'en'` key. OmniCall v2 routes `te`/`hi` to `IndicConformer-600M` and `en` to `Systran/faster-whisper-small.en` (`int8_float16`, `362 MiB` VRAM).
2. **Eliminated 28-Session CUDA ONNX Bloat:** v1's upstream `model_onnx.py` initialized **28 separate `onnxruntime.InferenceSession`s on CUDA** (including 26 unused RNN-T decoder/per-language joint graphs) and left `encoder.onnx` in **FP32 (`~2.4 GB`)**. `v2/stt.py` loads **only** the 2 non-autoregressive CTC graphs (`encoder.fp16.onnx` + `ctc_decoder.fp16.onnx`) inside a bounded `256 MiB` ORT CUDA arena (`1.38 GiB` total).
3. **Python 3.13 / 3.14 `audioop` Safety:** Because `audioop` was removed in Python 3.13+, `v2/audio.py` includes a vectorized ITU-T G.711 μ-law lookup table alongside `audioop-lts` fallback so raw SIP/RTP framing works out-of-the-box on Python 3.10 through 3.14+.

---

## 2. System Architecture & Full-Duplex Barge-In

```mermaid
flowchart LR
    Caller[("Caller Phone\nMicroSIP (8k PCMU)\nor Asterisk AudioSocket")] --> Ingress["Stateful 8->16 kHz\nPolyphase FIR\n(v2/audio.py)"]
    Ingress --> VAD["CPU Silero VAD v5\n32 ms frames, 200 ms hangover\n(v2/vad.py — 0 MiB VRAM)"]
    VAD -- "SPEECH_START\n(Instant Barge-In)" --> Epoch["Atomic turn_epoch++\nAbort LLM SSE + Cancel TTS\n+ Flush RTP Playout Queue"]
    VAD -- "SPEECH_CHUNK / END" --> STT["Streaming STT Router\nte/hi: IndicConformer CTC FP16\nen: faster-whisper small.en\n(v2/stt.py)"]
    STT --> LID["Script & Code-Switch\nAnalyzer + Optional CPU LID\n(v2/lid.py)"]
    LID --> FSM{"Epoch-Guarded\nHITAM <75% FSM\n(v2/fsm.py)"}
    FSM -- "Scripted Intent (~75%)\n0 LLM Tokens (~1-2 ms)" --> Chunker["Clause Chunker\n[.?!।,] or 5-6 words\n(v2/chunker.py)"]
    FSM -- "Free-Form Question" --> LLM["Local llama-server\nGemma 3 4B IT Q4_K_M\ncache_prompt=true, max_tokens=55\n(v2/llm.py)"]
    LLM --> Chunker
    Chunker --> TTS["Fast TTS Router\nen: Kokoro-82M (neutral/indian)\nte/hi: Piper VITS ONNX\n(v2/tts.py)"]
    TTS --> Playout["8 kHz G.711 u-law\n20 ms RTP / slin16 Playout\n(v2/transport_sip.py)"]
    Playout --> Caller
```

### Atomic `turn_epoch` Barge-In & Race Protection
- Every session maintains a thread-safe monotonic integer `turn_epoch`.
- If the parent interrupts while the bot is speaking (`SPEECH_START`), `bump_epoch_and_cancel()` immediately increments `turn_epoch`, sets the active `cancel_event` (closing any in-flight `llama-server` SSE stream), invalidates older epochs inside `AttendanceFSM`, and flushes all queued 20 ms outbound RTP packets.
- **Voice Accent Control (`ENGLISH_VOICE_ACCENT`):** Telugu (`te`) and Hindi (`hi`) always use natural Indian voices, while English (`en`) defaults to a neutral non-Indian voice (`ENGLISH_VOICE_ACCENT=neutral` → Kokoro `af_heart`), switchable via config or CLI (`--english-accent indian` → `hf_alpha`).

---

## 3. Multilingual HITAM `< 75%` Attendance FSM

Ported and expanded from the HITAM attendance notification workflow (`voice_broadcast_demo`), `v2/fsm.py` resolves common telecalling turns deterministically in **~1–2 ms (`0` LLM tokens)** across Telugu script, Devanagari, English, Romanized **Tenglish**, and Romanized **Hinglish**:

```mermaid
stateDiagram-v2
    [*] --> GREETING: Call Answered
    GREETING --> WAIT_REPLY: CONFIRM_PARENT -> Plays ATTENDANCE_NOTICE ({Parent_Name}, {Student_Name}, {Attendance}%)
    GREETING --> GOODBYE: DECLINE / CALLBACK_REQUEST
    WAIT_REPLY --> WAIT_REPLY: REPEAT (Replays Notice)
    WAIT_REPLY --> WAIT_REPLY: QUESTION (Streams Local LLM Answer)
    WAIT_REPLY --> WAIT_REPLY: UNCLEAR (<= 2 Polite Retries)
    WAIT_REPLY --> GOODBYE: ACKNOWLEDGE / CALLBACK_REQUEST / DECLINE / Max UNCLEAR (SMS Fallback)
    GOODBYE --> [*]
```

- **Decline-State Race Fix:** Once a caller says *"wrong number"* / *"రాంగ్ నంబర్"* / *"गलत नंबर"* (`DECLINE → GOODBYE`) or interrupts (`turn_epoch` increments), stale transcripts arriving from an earlier `turn_epoch` are deterministically rejected and can never reopen or corrupt call state.
- **Call Outcome Classification:** Retains the `< 12 s` early-hangup heuristic (`Answered but not listened to the call` vs `Informed`).

---

## 4. First-Principles Hardware Budgets (RTX 3070 8 GB — `ESTIMATED`)

Full derivations with exact formulas and citations from the **NVIDIA Ampere GA102/GA104 GPU Architecture Whitepaper (`v2.1`)** (`GA104-300`, `46` SMs, `5,888` CUDA cores, `184` 3rd-Gen Tensor Cores, `1,725 MHz` boost, `448.0 GB/s` GDDR6, `40.6 TFLOPS` dense FP16 Tensor Core w/ FP32 accumulate) live in:
- **[`v2/VRAM_BUDGET.md`](v2/VRAM_BUDGET.md)** — Byte-level weight, KV cache, ONNX arena, and dual-process CUDA context ledger.
- **[`v2/LATENCY_BUDGET.md`](v2/LATENCY_BUDGET.md)** — Stage-by-stage P50 & P95 math modeling **2×–3× Indic token inflation** and **`1.3×` P95 scheduling/jitter compounding**.

### VRAM Summary (`≤ 6.50 GiB` Hard Ceiling on `8.00 GiB` RTX 3070)

| Co-Resident Component | Runtime / Precision | GPU VRAM (`MiB`) | GPU VRAM (`GiB`) |
| :--- | :--- | ---: | ---: |
| **Local LLM (`Gemma 3 4B IT`, text-only)** | `llama-server` `Q4_K_M` (`-ngl 99`) | `2,376.0` | `2.320` |
| **LLM KV Cache (`n_ctx=4096`) + Compute** | `Q8_0` KV (`289 MiB`) + `148 MiB` scratch | `437.0` | `0.427` |
| **Indic STT (`te`, `hi`)** | `IndicConformer-600M` CTC `FP16` + `256 MiB` ORT arena | `1,413.4` | `1.380` |
| **English STT (`en`)** | `faster-whisper-small.en` (`int8_float16` CTranslate2) | `362.0` | `0.354` |
| **VAD + Fallback LID** | Silero VAD v5 + VoxLingua107 ECAPA (`CPU`) | `0.0` | `0.000` |
| **Fast TTS Router (`en` + `hi` GPU, `te` CPU)** | `Kokoro-82M` `FP16` ONNX + CPU `Piper` VITS | `285.0` | `0.278` |
| **Windows WDDM CUDA Contexts (×2 Procs)** | `llama-server` (`220 MiB`) + Python ORT/CT2 (`360 MiB`) | `580.0` | `0.566` |
| **Total Co-Resident GPU VRAM (`ESTIMATED`)** | **Leaves `2.67 GiB` (`2,739 MiB`) Free for Windows DWM** | **`5,453.4 MiB`** | **`5.326 GiB`** |

### End-to-End Latency Summary (`Last Voiced Frame → First Playout Packet`, `ESTIMATED`)

| Call Path & Language | P50 Total (`Target ≤ 1000 ms`) | P95 Strict `1.3×` Total (`Cap ≤ 1500 ms`) | Status |
| :--- | ---: | ---: | :--- |
| **Deterministic FSM Hot-Path (`en` / `hi` / `te`)** | **`370 – 371 ms`** | **`698 – 711 ms`** | **PASS** |
| **Free-Form LLM Question — English (`en`)** | **`479.1 ms`** | **`969.4 ms`** | **PASS** |
| **Free-Form LLM Question — Hindi (`hi`, ~2.5× tok/word)** | **`515.8 ms`** | **`1,095.3 ms`** | **PASS** |
| **Free-Form LLM Question — Telugu (`te`, ~3.0× tok/word)** | **`525.2 ms`** | **`1,127.9 ms`** | **PASS** |

---

## 5. Verified Model Repositories & License Compliance

| Subsystem | Hugging Face Repository | Verified License | Commercial Notes |
| :--- | :--- | :--- | :--- |
| **Indic STT (`te`, `hi`)** | [`DictionLabs/indic-conformer-600m-multilingual`](https://huggingface.co/DictionLabs/indic-conformer-600m-multilingual) | **MIT** | Commercial OK (mirror of `ai4bharat/indic-conformer-600m-multilingual`) |
| **English STT (`en`)** | [`Systran/faster-whisper-small.en`](https://huggingface.co/Systran/faster-whisper-small.en) | **MIT** | Commercial OK |
| **Streaming VAD** | [`snakers4/silero-vad`](https://huggingface.co/snakers4/silero-vad) | **MIT** | Commercial OK |
| **Fallback Audio LID** | [`speechbrain/lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | **Apache-2.0** | Commercial OK |
| **Default Local LLM** | [`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it) (`Q4_K_M` GGUF) | **Gemma Terms** | Commercial OK subject to Google Gemma Terms of Use |
| **Fast Alt Local LLM** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (`Q4_K_M`) | **Llama 3.2** | Commercial OK (< 700M MAU) |
| **English / Opt Hindi TTS** | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) | **Apache-2.0** | Commercial OK (`af_heart` neutral / `hf_alpha` Indian) |
| **Telugu TTS** | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) (`te_IN-padmavathi-medium`) | **CC-BY-4.0** | Commercial OK with attribution (`IndicVoices-R` `MODEL_CARD`) |
| **Hindi TTS** | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) (`hi_IN-priyamvada-medium`) | **Per-Voice `MODEL_CARD`** | **Flagged:** Check per-voice `MODEL_CARD` (some `hi_IN` voices cite IITM IndicTTS academic terms); set `HI_TTS_BACKEND=kokoro` for pure Apache-2.0 Hindi |

> [!WARNING]
> **Explicitly Flagged Non-Commercial Models (Not Used by Default):**  
> - `Qwen/Qwen2.5-3B-Instruct` uses the **`qwen-research` (Non-Commercial)** license (unlike 1.5B/7B).  
> - `facebook/mms-tts-tel` and `facebook/mms-tts-hin` use **`CC-BY-NC 4.0` (Non-Commercial)** and are excluded from OmniCall v2.

---

## 6. Repository Structure

```text
OmniCall-V2/
├── README.md                  # Architecture overview, math summary, and deployment guide
├── requirements-v2.txt        # Pinned production dependencies for RTX 3070 (CUDA 12.x)
├── .env.example               # Safe configuration template (never commit .env!)
├── .gitignore                 # Excludes .env, models_cache/, .venv/, logs/, and *.jsonl
├── v2/
│   ├── __init__.py            # Package metadata & authorship
│   ├── config.py              # Validated PipelineConfig & HITAM AttendanceCallContext
│   ├── audio.py               # ITU-T G.711 u-law LUT codec + 8->16 kHz polyphase FIR DSP
│   ├── vad.py                 # CPU Silero VAD v5 streaming endpoint (160-300 ms hangover)
│   ├── lid.py                 # Roster hint + Tenglish/Hinglish detector + CPU VoxLingua107
│   ├── stt.py                 # Bounded-VRAM IndicConformer CTC FP16 + faster-whisper-small.en
│   ├── fsm.py                 # Epoch-guarded HITAM <75% attendance FSM (te / hi / en)
│   ├── llm.py                 # Local llama-server SSE client (KV reuse) + opt Gemini fallback
│   ├── chunker.py             # Streaming clause splitter ([.?!।,] & 5/6-word ceiling)
│   ├── tts.py                 # Kokoro-82M (neutral/indian en) + Piper VITS ONNX (te/hi)
│   ├── telemetry.py           # Nanosecond time.perf_counter_ns() JSONL stage logger
│   ├── transport_sip.py       # Full-duplex MicroSIP SIP/RTP + Asterisk AudioSocket TCP
│   ├── pipeline.py            # Atomic turn_epoch barge-in orchestrator
│   ├── cli.py                 # CLI runner (--dry-run, --transport sip|audiosocket)
│   ├── LATENCY_BUDGET.md      # Full first-principles P50/P95 latency derivations
│   ├── VRAM_BUDGET.md         # Full first-principles <= 6.50 GiB VRAM proof
│   └── README.md              # Module-level technical reference
└── tests/
    └── test_v2_pipeline.py    # Unit tests (codecs, chunker, FSM race guard, barge-in)
```

---

## 7. Quickstart & Safe Local Verification (Zero GPU)

You can verify syntax, unit tests, trilingual FSM/LLM routing, live barge-in queue flushing, and nanosecond JSONL telemetry on **any** machine with only `numpy` installed (no GPU, no network, no model downloads):

```powershell
# 1. Bytecode compile check across all modules
python -m py_compile v2/__init__.py v2/config.py v2/telemetry.py v2/audio.py v2/vad.py v2/lid.py v2/stt.py v2/fsm.py v2/chunker.py v2/llm.py v2/tts.py v2/transport_sip.py v2/pipeline.py v2/cli.py tests/test_v2_pipeline.py

# 2. Run automated unit tests (5/5 tests in ~0.1s)
python -m unittest discover -s tests -v

# 3. Run full 3-language (te / hi / en) mock call suite + barge-in check
python -m v2.cli --dry-run
```

---

## 8. Live Deployment on NVIDIA GeForce RTX 3070 (8 GB)

### Step 1 — Environment & Pinned Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-v2.txt
Copy-Item .env.example .env
```

### Step 2 — Prepare Local Model Cache (`./models_cache`)
1. **Indic STT (`te`, `hi`):** Copy or point `OMNICALL_MODELS_CACHE` at your cached `DictionLabs/indic-conformer-600m-multilingual` snapshot, then convert its FP32 encoder (`2.4 GB`) to FP16 (`1.2 GB`) once:
   ```powershell
   python -m v2.cli --convert-stt-fp16
   ```
2. **TTS Assets:**
   - Place `kokoro-v1.0.fp16.onnx` and `voices-v1.0.bin` in `models_cache/kokoro/`.
   - Place `te_IN-padmavathi-medium.onnx` (+ `.onnx.json`) and `hi_IN-priyamvada-medium.onnx` (+ `.onnx.json`) in `models_cache/piper/`.

### Step 3 — Start Local `llama-server` (`llama.cpp` CUDA)
```powershell
llama-server.exe -m .\models_cache\llm\gemma-3-4b-it-Q4_K_M.gguf `
  -ngl 99 -c 4096 -np 1 -ctk q8_0 -ctv q8_0 --cache-reuse 64 `
  --host 127.0.0.1 --port 8080
```

### Step 4 — Launch Telephony Transport (MicroSIP or Asterisk)
```powershell
# Option A: Raw SIP/RTP Server for MicroSIP (UDP 127.0.0.1:5080, RTP 10000)
python -m v2.cli --transport sip --lang te --english-accent neutral

# Option B: Switch English calls to Indian accent
python -m v2.cli --transport sip --lang en --english-accent indian

# Option C: Asterisk AudioSocket TCP Server (TCP 127.0.0.1:9092)
python -m v2.cli --transport audiosocket --lang hi
```

### Step 5 — Collect Real `MEASURED` Benchmarks
Inspect `logs/latency_runs.jsonl` after live calls to compare real `MEASURED` P50/P95 stage latencies (`vad_hangover_ms`, `stt_tail_ms`, `fsm_or_llm_ttft_ms`, `llm_first_clause_ms`, `tts_first_chunk_ms`, `playout_dispatch_ms`, `e2e_total_including_vad_ms`) against [`v2/LATENCY_BUDGET.md`](v2/LATENCY_BUDGET.md).

---

## Credits

Designed and built by **Rajashekar Reddy Danda** and **Bhargav** for real-time local-first multilingual academic telecalling at HITAM.
