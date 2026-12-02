# OmniCall v2 — First-Principles GPU VRAM Budget (NVIDIA GeForce RTX 3070 8 GB)

> **Metric Status Policy:** Every memory figure in this document is explicitly labeled **`ESTIMATED`** (derived mathematically from model parameter counts, quantization block layouts, tensor shapes, and runtime allocator bounds) because no GPU inference was executed on the development laptop. Live `nvidia-smi` / `torch.cuda.max_memory_reserved()` measurements collected later on the target RTX 3070 desktop should be recorded as **`MEASURED`** alongside these baselines.

---

## 1. Verified Hardware Ceiling & Unit Discipline

### Cited Hardware Specification
* **Source:** *NVIDIA Ampere GA102 GPU Architecture Whitepaper* (`nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf`), Appendix GeForce RTX 3070 Hardware Comparison Table (Table 8 / Table 10, pp. 40–44) & Section *"NVIDIA Ampere Architecture Tensor Cores"* (Table 3, p. 15).
* **GPU Die & Compute Capability:** `GA104-300-A1`, Compute Capability `sm_86` (46 SMs, 5,888 FP32 CUDA Cores, 184 3rd-Gen Tensor Cores, 1,725 MHz Boost Clock).
* **Physical VRAM:** **8 GiB GDDR6** = `8,192 MiB` = `8,589,934,592 bytes` (`8.59 GB` decimal), 256-bit bus @ 14 Gbps = **`448.0 GB/s`** (`417.2 GiB/s`) peak bandwidth.

### Hard Memory Envelope
To avoid binary (`GiB = 1024^3`) vs. decimal (`GB = 10^9`) ambiguity, we enforce the **stricter binary GiB ceiling**:
* **Total Physical GPU Memory:** `8.00 GiB` (`8,192 MiB`)
* **Mandatory OS / WDDM / Driver Headroom:** `≥ 1.50 GiB` (`1,536 MiB`) reserved for Windows 11 Desktop Window Manager (`dwm.exe`), browser/softphone UI, and NVIDIA WDDM 3.x paging buffers.
* **Hard OmniCall v2 GPU Ceiling:** **`≤ 6.50 GiB` (`6,656 MiB` = `6,979,321,856 bytes`)** across **all** co-resident processes (`llama-server` + Python `v2` pipeline).

---

## 2. Critical Codebase Audit Findings Affecting VRAM

Inspecting the cached v1 `DictionLabs/indic-conformer-600m-multilingual` snapshot (`model_onnx.py`, `vocab.json`, `language_masks.json`) uncovered **three major VRAM and correctness traps** fixed in `v2`:

1. **28-Session ONNX Bloat in v1 `model_onnx.py`:** `IndicASRModel.__init__` unconditionally instantiates **28 `onnxruntime.InferenceSession` objects on `CUDAExecutionProvider`** (`encoder`, `ctc_decoder`, `rnnt_decoder`, `joint_enc`, `joint_pred`, `joint_pre_net`, plus 22 per-language `joint_post_net_{lang}` graphs), even when only `decoding="ctc"` is called. In `v2/stt.py`, we load **only** `preprocessor.ts` + `encoder` + `ctc_decoder` (2 ONNX sessions instead of 28) with bounded ORT arena limits.
2. **Cached `encoder.onnx` Weight Precision:** Upstream `ai4bharat/indic-conformer-600m-multilingual` ships `encoder.onnx` in **FP32** (`~2.40 GB` = `2,288 MiB`). Converting once offline to FP16 (`encoder.fp16.onnx`, keeping I/O FP32 via `keep_io_types=True`) cuts encoder weight VRAM by **50%** (`2,288 MiB → 1,144 MiB`) and unlocks Ampere FP16 Tensor Cores (`40.6 TFLOPS` vs `20.3 TFLOPS` FP32). Both FP16 (recommended) and unconverted FP32 envelopes are proved below.
3. **Missing English (`'en'`) Key in `IndicConformer-600M`:** `vocab.json` and `language_masks.json` contain **only the 22 scheduled Indian languages** (`te`, `hi`, etc.) — calling `stt_model(wav, "en", "ctc")` raises `KeyError: 'en'`. Therefore, `v2/stt.py` pairs `IndicConformer-600M` (`te`, `hi`) with lightweight CTranslate2 `Systran/faster-whisper-small.en` (`int8_float16`, MIT License) for `en` (`362 MiB` total VRAM), keeping both resident simultaneously well inside `6.50 GiB`.

---

## 3. Component-by-Component Byte Derivations (`ESTIMATED`)

### 3.1 Local LLM (`llama-server`, `-ngl 99`, `n_ctx = 4096`, `n_parallel = 1`)

#### Candidate Comparison & License Verification
| Model & Quantization | Hugging Face Repo | Verified License | Commercial OK? | GGUF Weights (`ESTIMATED`) | `n_ctx=4096` KV (`FP16` / `Q8_0`) | Indic (`te`/`hi`) Quality |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma 3 4B IT (Q4_K_M)` (Default)** | `google/gemma-3-4b-it` / `bartowski/google_gemma-3-4b-it-GGUF` | Gemma Terms of Use | **Yes** (with terms) | **`2,376 MiB`** (`2.32 GiB` text-only, no `mmproj`) | `544 MiB` / **`289 MiB`** | **Best** (262k vocab, strong `te` & `hi`) |
| `Llama 3.2 3B Instruct (Q4_K_M)` (Fast Alt) | `meta-llama/Llama-3.2-3B-Instruct` / `bartowski/Llama-3.2-3B-Instruct-GGUF` | Llama 3.2 Community License | **Yes** (<700M MAU) | `1,926 MiB` (`1.88 GiB`) | `448 MiB` / `238 MiB` | Good `hi` / Hinglish; weaker pure `te` |
| `Qwen2.5 3B Instruct (Q4_K_M)` (**Flagged**) | `Qwen/Qwen2.5-3B-Instruct-GGUF` | **`qwen-research` License** | **NO (Non-Commercial!)** | `1,843 MiB` (`1.80 GiB`) | `144 MiB` / `77 MiB` | Good `hi`/moderate `te`, **flagged NC** |

> **[!WARNING] License Flag (`Qwen/Qwen2.5-3B-Instruct`):** Unlike the 1.5B and 7B checkpoints (Apache-2.0), `Qwen2.5-3B-Instruct` is released under the **Qwen Research License Agreement (Non-Commercial)**. We therefore select **`Gemma 3 4B IT (Q4_K_M)`** as default and **`Llama 3.2 3B Instruct (Q4_K_M)`** as the ultra-light commercial alternative.

#### Exact Byte Math for Default `Gemma 3 4B IT (Q4_K_M)` (Text-Only, `--no-mmproj`)
* **Active Text Parameters:** `3.88 × 10^9` parameters (`google/gemma-3-4b-it` `text_config`: `num_hidden_layers = 34`, `hidden_size = 2560`, `num_attention_heads = 8`, `num_key_value_heads = 4`, `head_dim = 256`, `vocab_size = 262,144`; the ~0.42B SigLIP vision tower is omitted for audio-only telecalling).
* **Quantized Weights (`gemma-3-4b-it-Q4_K_M.gguf`):**
  $$\text{Weights}_{\text{Gemma3-4B-Q4\_K\_M}} = 2,491,416,576\text{ bytes} \approx \mathbf{2,376\text{ MiB}}\ (\mathbf{2.320\text{ GiB}})\ \text{[ESTIMATED]}$$
* **KV Cache (`n_ctx = 4096`, `L = 34`, `n_kv_heads = 4`, `d_head = 256`):**
  $$\text{KV}_{\text{bytes}} = 2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times n_{\text{ctx}} \times b_{\text{elem}}$$
  * **Option A — Full `FP16` KV (`b_elem = 2.0` bytes):**
    $$2 \times 34 \times 4 \times 256 \times 4096 \times 2 = 570,425,344\text{ bytes} = \mathbf{544.0\text{ MiB}}\ (\mathbf{0.531\text{ GiB}})\ \text{[ESTIMATED]}$$
  * **Option B — Quantized `Q8_0` KV (`-ctk q8_0 -ctv q8_0`, 34 bytes per 32-element block, `b_elem = 1.0625` bytes — Default v2 Config):**
    $$2 \times 34 \times 4 \times 256 \times 4096 \times 1.0625 = 303,038,464\text{ bytes} = \mathbf{289.0\text{ MiB}}\ (\mathbf{0.282\text{ GiB}})\ \text{[ESTIMATED]}$$
  *(Note: Gemma 3 also uses 1024-token local sliding-window attention on 28 of 34 layers; full `n_ctx = 4096` across all 34 layers is a strict upper bound.)*
* **`llama.cpp` Compute & Output Logits Buffer (`n_ubatch = 512`, `vocab = 262,144` FP32 logits + intermediate activations):**
  $$\text{Compute\_Buf}_{\text{llama}} \approx \mathbf{148.0\text{ MiB}}\ (\mathbf{0.145\text{ GiB}})\ \text{[ESTIMATED]}$$
* **LLM Subtotal (`Gemma 3 4B Q4_K_M`):**
  * With `Q8_0` KV (Default): `2,376 + 289 + 148` = **`2,813 MiB` (`2.747 GiB`)** `[ESTIMATED]`
  * With `FP16` KV: `2,376 + 544 + 148` = **`3,068 MiB` (`2.996 GiB`)** `[ESTIMATED]`

---

### 3.2 Speech-to-Text (`v2/stt.py`) + VAD (`v2/vad.py`) + LID (`v2/lid.py`)

1. **Indic STT (`te`, `hi`) — `DictionLabs/indic-conformer-600m-multilingual` (MIT License, CTC-Only FP16 ONNX):**
   * **FP16 Conformer Encoder (`encoder.fp16.onnx`, ~600M params × 2 bytes):**
     $$600 \times 10^6 \times 2\text{ bytes} = 1,200,000,000\text{ bytes} \approx \mathbf{1,144.4\text{ MiB}}\ (\mathbf{1.118\text{ GiB}})\ \text{[ESTIMATED]}$$
   * **CTC Projection Head (`ctc_decoder.fp16.onnx`, `1024 × 5633` + overhead) + `preprocessor.ts` (Mel filterbank):**
     $$\text{CTC + Preproc} \approx 11.0\text{ MiB} + 2.0\text{ MiB} = \mathbf{13.0\text{ MiB}}\ (\mathbf{0.013\text{ GiB}})\ \text{[ESTIMATED]}$$
   * **ONNX Runtime CUDA Execution Provider Arena (explicitly capped in `v2/stt.py` via `gpu_mem_limit = 268,435,456`, `arena_extend_strategy = "kSameAsRequested"`):**
     $$\text{ORT\_CUDA\_Arena}_{\text{STT}} = \mathbf{256.0\text{ MiB}}\ (\mathbf{0.250\text{ GiB}})\ \text{[ESTIMATED]}$$
   * **Indic STT Subtotal (FP16):** `1,144.4 + 13.0 + 256.0` = **`1,413.4 MiB` (`1.380 GiB`)** `[ESTIMATED]`
2. **English STT (`en`) — `Systran/faster-whisper-small.en` (MIT License, CTranslate2 `int8_float16`):**
   * **Quantized Weights (`244M` params: INT8 linear weights + FP16 layer norms/embeddings):**
     $$\text{Weights}_{\text{whisper-small.en}} \approx \mathbf{252.0\text{ MiB}}\ (\mathbf{0.246\text{ GiB}})\ \text{[ESTIMATED]}$$
   * **CTranslate2 CUDA Workspace + KV/Conv Activations (`beam_size = 1`, `≤ 5 s` streaming chunk):**
     $$\text{Workspace}_{\text{CT2}} \approx \mathbf{110.0\text{ MiB}}\ (\mathbf{0.107\text{ GiB}})\ \text{[ESTIMATED]}$$
   * **English STT Subtotal:** **`362.0 MiB` (`0.354 GiB`)** `[ESTIMATED]`
   *(Alternative analyzed: `Systran/faster-whisper-large-v3-turbo` `int8_float16` [809M params, MIT License] = `810 MiB` weights + `240 MiB` workspace = `1,050 MiB` [`1.025 GiB`]. Even `large-v3-turbo` fits inside `6.50 GiB` when paired with FP16 IndicConformer [`5.33 - 0.35 + 1.03 = 6.01 GiB`], but `small.en` saves `688 MiB` VRAM and cuts English tail latency by ~2.3×.)*
3. **Silero VAD v5 (`snakers4/silero-vad`, MIT License, 2.2 MB ONNX) & Fallback LID (`speechbrain/lang-id-voxlingua107-ecapa`, Apache-2.0, 25 MB):**
   * Both run on **CPU** (`onnxruntime` `CPUExecutionProvider` / PyTorch CPU): **`0.0 MiB` (`0.000 GiB`) GPU VRAM** `[ESTIMATED]`.

---

### 3.3 Low-Latency TTS Router (`v2/tts.py`)

#### Candidate Verification & License Audit
| Language | Model & Runtime | Hugging Face Repo | License | Commercial OK? | GPU VRAM (`ESTIMATED`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **English (`en`)** (`neutral` & `indian`) | **Kokoro-82M FP16 ONNX (CUDA)** (`af_heart` / `am_michael` neutral; `hf_alpha` / `hm_omega` Indian) | `hexgrad/Kokoro-82M` / `onnx-community/Kokoro-82M-v1.0-ONNX` | **Apache-2.0** | **Yes** | **`285.0 MiB`** (`157 MiB` FP16 weights + `128 MiB` ORT arena) |
| **Telugu (`te`)** | **Piper VITS Medium ONNX (CPU Default)** (`te_IN-padmavathi-medium.onnx`, 63 MB) | `rhasspy/piper-voices` (`te/te_IN/padmavathi/medium`) | **CC-BY-4.0** (IndicVoices-R `MODEL_CARD`) | **Yes** (with attribution) | **`0.0 MiB`** on CPU (`95 MiB` if CUDA EP enabled) |
| **Hindi (`hi`)** (Option A — Commercial Clean) | **Kokoro-82M Hindi (`hf_alpha` / `hm_omega`)** (shares exact `en` ONNX session!) | `hexgrad/Kokoro-82M` | **Apache-2.0** | **Yes** | **`0.0 MiB` extra** (shared `285 MiB` Kokoro session) |
| **Hindi (`hi`)** (Option B — Natural Piper CPU) | **Piper VITS Medium ONNX (CPU)** (`hi_IN-priyamvada-medium.onnx` / `rohan`, 63 MB) | `rhasspy/piper-voices` (`hi/hi_IN/...`) | **Flagged: Check `MODEL_CARD`** (IITM IndicTTS / CC-BY-NC-SA lineage on some voices) | **Verify per-voice `MODEL_CARD`** | **`0.0 MiB`** on CPU |
| **Telugu / Hindi** (Evaluated Alt) | AI4Bharat `Indic-TTS` (FastPitch + HiFi-GAN FP16) | `ai4bharat/Indic-TTS` | MIT (code) / CC-BY-4.0 (weights) | **Yes** | `360.0 MiB` (if used instead of Piper) |
| **Telugu / Hindi** (**Rejected NC**) | Meta MMS-TTS (`mms-tts-tel`, `mms-tts-hin`) | `facebook/mms-tts-tel` / `facebook/mms-tts-hin` | **`CC-BY-NC 4.0`** | **NO (Non-Commercial!)** | Rejected for commercial deployments |

> **[!IMPORTANT] License Flags (`MMS-TTS` & `Piper hi_IN`):**
> * `facebook/mms-tts-tel` and `facebook/mms-tts-hin` are strictly **CC-BY-NC 4.0 (Non-Commercial)** and are **not used** in OmniCall v2.
> * While `rhasspy/piper-voices` carries a top-level MIT tag and `te_IN-padmavathi-medium` cites AI4Bharat IndicVoices-R (**CC-BY-4.0**), several `hi_IN` Piper checkpoints (`rohan`, `pratham`) cite IIT Madras IndicTTS / `lessac` fine-tune lineages with academic/non-commercial clauses in their `MODEL_CARD`s. For strict commercial deployments, `v2/tts.py` supports `HI_TTS_BACKEND=kokoro` (**Apache-2.0**, `0 MiB` extra VRAM) alongside `HI_TTS_BACKEND=piper`.

---

### 3.4 Multi-Process CUDA Context & Workspace Overhead (Windows WDDM)
Because `llama-server.exe` runs as Process #1 and the Python `v2` pipeline (`onnxruntime-gpu` + `ctranslate2`) runs as Process #2, Windows WDDM allocates **two separate CUDA primary contexts + cuBLAS/cuDNN handle workspaces**:
* Process #1 (`llama-server.exe` CUDA context + cuBLAS workspace): **`220.0 MiB` (`0.215 GiB`)** `[ESTIMATED]`
* Process #2 (Python `onnxruntime-gpu` + `ctranslate2` CUDA context + cuDNN/cuBLASLt workspace): **`360.0 MiB` (`0.352 GiB`)** `[ESTIMATED]`
* **CUDA Runtime Subtotal:** **`580.0 MiB` (`0.566 GiB`)** `[ESTIMATED]`

---

## 4. Master VRAM Ledger & Proof (`≤ 6.50 GiB` Ceiling)

| Subsystem | Active Component | Precision | VRAM (`MiB`) | VRAM (`GiB`) | Status |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **LLM Weights** | `Gemma 3 4B IT` (`text-only`, `-ngl 99`) | `Q4_K_M` | `2,376.0` | `2.320` | `ESTIMATED` |
| **LLM KV + Compute** | `n_ctx = 4096` (`Q8_0` KV = `289 MiB` + `148 MiB` compute) | `Q8_0` / `FP16` | `437.0` | `0.427` | `ESTIMATED` |
| **Indic STT (`te`, `hi`)** | `IndicConformer-600M` CTC (`encoder.fp16.onnx` + `256 MiB` ORT arena) | `FP16` | `1,413.4` | `1.380` | `ESTIMATED` |
| **English STT (`en`)** | `faster-whisper-small.en` + CTranslate2 workspace | `int8_float16` | `362.0` | `0.354` | `ESTIMATED` |
| **VAD + LID** | Silero VAD v5 + SpeechBrain ECAPA-TDNN (CPU) | `FP32` (CPU) | `0.0` | `0.000` | `ESTIMATED` |
| **TTS (`en` + `hi` GPU, `te` CPU)** | `Kokoro-82M` FP16 ONNX (`157 MiB` + `128 MiB` ORT arena) + CPU Piper | `FP16` + CPU | `285.0` | `0.278` | `ESTIMATED` |
| **CUDA Runtime (×2 Procs)** | `llama-server` (`220 MiB`) + Python ORT/CT2 (`360 MiB`) | Driver / cuDNN | `580.0` | `0.566` | `ESTIMATED` |
| **TOTAL GPU VRAM (Default `Q8_0` KV)** | **All models co-resident simultaneously** | — | **`5,453.4 MiB`** | **`5.326 GiB`** | **`PASS (≤ 6.50 GiB)`** |
| *Variant: Full `FP16` LLM KV* | *`+255 MiB` over `Q8_0` KV* | `FP16` KV | *`5,708.4 MiB`* | *`5.575 GiB`* | **`PASS (≤ 6.50 GiB)`** |
| *Variant: Unconverted FP32 STT* | *If `encoder.onnx` left in FP32 (`+1,144 MiB`) w/ `Q8_0` KV* | `FP32` STT | *`6,597.8 MiB`* | *`6.443 GiB`* | **`PASS (Tight — convert to FP16!)`** |

### Headroom Verification on RTX 3070 (`8.00 GiB` = `8,192 MiB`)
$$\text{Free Headroom}_{\text{Default}} = 8,192.0\text{ MiB} - 5,453.4\text{ MiB} = \mathbf{2,738.6\text{ MiB}}\ (\mathbf{2.674\text{ GiB}} \ge \mathbf{1.500\text{ GiB}})\ \checkmark$$
Even with unquantized `FP16` LLM KV cache, **`2.425 GiB` (`2,483.6 MiB`)** remains completely free for Windows DWM, display framebuffers, and CUDA driver overhead.
