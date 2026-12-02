# OmniCall Ultra (`v2`)

Sub-1000 ms local-first multilingual (`te` / `hi` / `en`) telecalling voice pipeline engineered for a single **NVIDIA GeForce RTX 3070 (8 GB VRAM)** by **Rajashekar Reddy Danda** and **Bhargav**.

## Key Documents
- **[v2 Architecture & Quickstart (`v2/README.md`)](v2/README.md)**
- **[First-Principles Latency Proof (`v2/LATENCY_BUDGET.md`)](v2/LATENCY_BUDGET.md)** (`P50 ≤ 1000 ms`, `P95 ≤ 1500 ms` across `en`, `hi`, `te`)
- **[First-Principles VRAM Proof (`v2/VRAM_BUDGET.md`)](v2/VRAM_BUDGET.md)** (`5.33 GiB ≤ 6.50 GiB` ceiling)

## Quick Local Verification (Zero GPU / Zero Downloads)
```powershell
python -m v2.cli --dry-run
python -m unittest discover -s tests -v
```
