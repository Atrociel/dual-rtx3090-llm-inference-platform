# Qwen3.6-35B-A3B — Benchmarks

Measured performance on dual RTX 3090s using vLLM. All throughput values are **real tokens from API usage accounting** unless noted.

## Current Production Configuration (validated 2026-08-03) — NO MTP

> **2026-08-03: MTP rolled back.** vLLM 0.26 MTP spec-decode is NOT output-identical to
> greedy (correctness A/B: 67.5% vs 75.0% on 40 HumanEval; 5/40 outputs diverged). Production
> runs **no-MTP** (see `troubleshooting/cuda-issues.md` Issue 10). Fresh no-MTP numbers:
> single 145.6 tok/s · 4-way 447.5 tok/s agg (real tokens, 08-03).

| Setting | Value |
|---------|-------|
| **Model** | Qwen3.6-35B-A3B (pack-quantized 4-bit, compressed-tensors) |
| **Hardware** | 2× RTX 3090 24 GB (Z690 Taichi, PCIe Gen5 x8 bifurcation) |
| **vLLM version** | 0.26.0 (V1 engine) |
| **CUDA** | 13.3 (venv) |
| **Driver** | 595.84 |
| **Parallelism** | TP=2 (`--tensor-parallel-size 2`) |
| **KV cache** | FP8 |
| **Attention** | FlashInfer |
| **CUDA graphs** | Enabled + `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` |
| **GPU memory util** | 0.80 |
| **max-num-seqs / batched-tokens** | 32 / 32768 |
| **Speculative decoding** | MTP (`--spec-method mtp`, built into Qwen3.6-35B — no external draft) |
| **Spec tokens** | **3** (sweep verdict 08-02: optimal; N=4 collapses at 32-way, N=5 errors ≥16-way) |

Launch: `deployment/start-vllm.sh` (mirrored in `~/Desktop/VLLM.sh`)

## Latest Results (2026-08-02, MTP spec-3 — SUPERSEDED 08-03, correctness bug)

### Single-Request Decode (real API tokens)

| Metric | Value |
|--------|-------|
| 200-tok single (40 req) | **215.7 tok/s** avg (min 205.5 / max 222.2) — +59% vs no-MTP 135.4 |
| 100 / 200 / 500 tok profile (08-01, 0.74 arm) | 194.3 / 211.4 / 197.8 tok/s |
| Latency 1-way | 927 ms avg / 962 ms P95 (vs 1,477/1,593 no-MTP) |

### Concurrency Scaling (2026-08-02, MTP spec-3, real tokens, 40 req per level)

| Concurrent | Aggregate tok/s | Δ vs no-MTP | Per-worker avg (min/max) | Latency avg / P95 |
|------------|----------------|-------------|--------------------------|-------------------|
| 1 | **215.7** | +59% | 215.8 (205.5/222.2) | 927 / 962 ms |
| 2 | 346.9 | +45% | 176.4 (101.4/191.8) | 1,152 / 1,166 ms |
| 4 | **606.3** | +39% | 152.4 (142.6/166.7) | 1,314 / 1,384 ms |
| 8 | **927.2** | +26% | 118.3 (105.6/134.1) | 1,694 / 1,776 ms |
| 16 | 1,310.0 | +18% | 95.8 (83.4/118.5) | 2,109 / 2,357 ms |
| 32 | **1,576.4** | +13% | 68.8 (39.7/84.3) | 3,158 / 4,993 ms |

**0 errors at every level.** MTP wins at every concurrency level; the gain shrinks as concurrency rises (as speculative overlap shrinks). Acceptance: **71.0%, 2.13 tokens accepted per draft** (vLLM `/metrics`). Test: `benchmarks/concurrency-scaling-test.py`, data in `benchmarks/concurrency-scaling-results.json` + `benchmarks/spec-tokens-sweep-summary.json`.

### Prompt Processing / Prefill (2026-08-02, cache-free unique prompts, real tokens)

| Target | Actual tokens | TTFT | Prefill tok/s | Δ vs no-MTP TTFT |
|--------|---------------|------|---------------|------------------|
| 1K | 1,000 | 0.180s | 5,568 | 1.07× |
| 8K | 8,062 | 1.067s | 7,554 | 1.35× |
| 32K | 31,974 | 5.016s | 6,375 | **5.67×** |
| 64K | 64,068 | 12.978s | 4,937 | **5.78×** |
| 128K | 127,956 | 36.377s | 3,518 | **5.90×** |
| 256K | 255,988 | 110.942s | 2,307 | 1.51× |

**True 256K prefill survives under MTP at 0.80** (no OOM; the ~170 MiB headroom projection was pessimistic). **The prefill regression is MTP-path overhead and N-invariant** — measured ~6× at 32K–128K for every spec-token value 1–5 (see sweep section below). For prefill-sensitive workloads (long documents), drop `--spec-method mtp --spec-tokens 3` — the no-MTP config is one flag-removal away (git history).

## Latest Results (2026-08-01, no-MTP baseline — SUPERSEDED by MTP 08-02)

### Single-Request Decode (real API tokens, 5 runs each)

| Output target | Avg tok/s | Min | Max |
|---------------|-----------|-----|-----|
| 100 tok | **150.6** | 146.0 | 151.7 |
| 200 tok | **146.3** | 144.3 | 149.3 |
| 500 tok | **143.5** | 142.8 | 144.6 |

### Sustained Continuous Load — 10 Minute Burn Test

4 concurrent workers, continuous requests, 200-token completions, 1,292 requests, **0 errors**.

| Metric | Value |
|--------|-------|
| **Total requests** | **1,292** — 0 errors |
| **Duration** | 603 seconds |
| **Per-request throughput** | **104.0 tok/s** (real tokens) |
| **Aggregate throughput** | **415.9 tok/s** (4 workers × 104.0) |
| **Latency avg / P50 / P95 / P99** | 1,867 / 1,860 / 1,902 / 2,299 ms |
| **Latency max** | 2,308 ms |
| **GPU 0** | 77°C @ 287W, 99% util |
| **GPU 1** | 69°C @ 203W, 99% util |
| **System power** | ~590W (incl. ~100W overhead) |
| **Throughput/hr** | ~1.5M tokens |
| **Operating cost** | **€0.043 per 1M tokens** (€0.065/hr @ €0.11/kWh) |

Per-worker balance was perfect: all 4 workers at 323 requests each, 59.2 tok/s word-rate (104 real), 1,867 ms avg latency.

### Concurrency Scaling (2026-08-01, real tokens, 40 req per level)

| Concurrent | Aggregate tok/s | Per-worker avg | Per-worker min/max | Latency avg / P95 |
|------------|----------------|----------------|--------------------|-------------------|
| 1 | 135.4 | 135.7 | — | 1,477 / 1,593 ms |
| 2 | 238.7 | 119.4 | 115.4 / 124.3 | 1,675 / 1,688 ms |
| 4 | 435.0 | 108.8 | 100.2 / 117.5 | 1,838 / 1,863 ms |
| 8 | 737.0 | 92.2 | 81.0 / 103.9 | 2,169 / 2,207 ms |
| 16 | 1,105.6 | 81.4 | 68.7 / 96.3 | 2,475 / 2,587 ms |
| 32 | **1,394.9** | 63.1 | 52.0 / 75.2 | 3,333 / 3,654 ms |

**0 errors at every level, server alive throughout.** Scaling is near-linear: 32× concurrency → 10.3× aggregate throughput (1395 vs 135 tok/s). Per-worker degradation is graceful (135.7 → 63.1 tok/s). The 4-worker burst here (435 agg) is higher than the 10-min burn (416 agg) — burst vs sustained. Test: `benchmarks/concurrency-scaling-test.py`, data in `benchmarks/concurrency-scaling-results.json`.

### Latency Distribution (4-worker burn)

P50=1,860ms · P95=1,902ms · P99=2,299ms · max=2,308ms. Tail is tight: P99 is only +23% over median.

## Prompt Processing / Prefill (2026-08-01, streaming, real tokens)

| Target | Actual tokens | TTFT | Prefill tok/s |
|--------|---------------|------|---------------|
| 1K | 1,015 | 0.17s | 6,005 |
| 8K | 8,019 | 0.79s | 10,153 |
| 32K | 32,015 | 0.88s | 36,224 |
| 64K | 64,016 | 2.24s | 28,533 |
| 128K | 128,017 | 6.17s | 20,766 |
| 256K | 256,016 | 73.6s | 3,480 |

**Server alive after every length. True 256K prefill survived** with GPU memory peaking at 23,143 MiB of 24,576 MiB — 1.4 GiB headroom. This is the test that killed the 0.95 config (see Troubleshooting).

## Experiment History

### 2026-07-20 — First sustained burn (PP=2, vLLM 0.22)

- `sustained-burn-results.json`: 20 sequential requests, 200-tok output, **117.3-117.6 tok/s** single-request, 1,714-1,812 ms latency, 62-67°C thermal plateau
- `sustained-burn-results-uncapped.json` (initial): 1,108 req / 605s / 0 errors, 49.9 tok/s per-request word-rate (~87.6 real), 2,182 ms avg latency
- GPU 1 hardware ceiling documented (~200W, GDDR6X memory junction throttling — common on previously-mined 3090s)

### 2026-07-27 — Comprehensive benchmark v2 (TP=2, gpu-mem 0.90)

- Single-request: 100 tok → 142.4 tok/s, 200 tok → 147.7, 500 tok → 144.5
- Concurrent: 2 → 234.9 agg, 4 → 435.1 agg, 8 → 784.5 agg
- Max concurrency: 64 workers, 0 errors
- Context scaling (streaming): 1K TTFT 88ms → 262K TTFT 24.3s
- Latency (150 tok): P50 1,070ms, P99 1,089ms
- Efficiency: 0.41 tok/s/W, €0.0753/1M tokens

### 2026-07-27 — gpu-mem 0.95 attempt: **EngineDeadError at 262K prefill**

The server died during the 262K context test — ~0 MiB headroom per card, attention intermediates spike ~476 MiB outside the KV pool. This is why the 0.90/0.95 numbers above were never committed as stable.

### 2026-07-29 — fp8 KV cache + 0.95 retry

bf16 KV cache at 0.95 crashed; fp8 KV at 0.95 loaded but fragile ("alive but at the wall" — 24.97 GiB > 24.0 GiB accounting, activation spikes would OOM). Confirmed fp8 KV cache is mandatory at high utilization.

### 2026-08-01 — Current config (TP=2, fp8 KV, flashinfer, gpu-mem 0.80) ✅ COMMITTED

All numbers in the top sections. The 0.80 utilization is the OOM fix — leaves 1.4-4.3 GiB headroom and survives true 256K prefill.

### 2026-08-02 — MTP spec-tokens sweep (1–5) → promoted spec-3 ✅ COMMITTED

Sweep at 0.80+MTP: for each N ∈ {1..5}, boot → decode sweep 1–32-way → cache-free prefill probe (32K/128K) → `/metrics` acceptance.

| N | 1-way | 4-way | 8-way | 16-way | 32-way | acc% | tok/draft | TTFT 32K | TTFT 128K |
|---|-------|-------|-------|--------|--------|------|-----------|----------|-----------|
| 1 | 171.5 | 539.2 | 873.0 | 1207.2 | 1640.5 | 87.8 | 0.88 | 5.82s | 37.29s |
| 2 | 182.9 | 514.2 | 915.3 | 1252.8 | 1539.4 | 78.0 | 1.56 | 6.09s | 36.41s |
| **3** | **215.7** | **606.3** | **927.2** | **1310.0** | **1576.4** | 71.0 | 2.13 | 5.50s | 37.22s |
| 4 | 195.3 | 555.9 | 919.2 | 1205.7 | 1208.1 | 61.5 | 2.46 | 6.33s | 36.33s |
| 5 | 212.9 | 602.5 | 930.3 | **0 (40 err)** | **0 (40 err)** | — | — | 6.17s | 36.43s |

Findings:
- **Spec-3 optimal**: best decode at every level, stable at 32-way. N=4 collapses at 32-way (−13% vs no-MTP). N=5 instant connection-level errors ≥16-way (40/40 in <1s).
- **Prefill regression is N-invariant** (~6× at 32K–128K for every N) — it's MTP-path overhead, not tunable by spec-token count. The 08-01 headroom hypothesis (Ahmed) was **refuted** by the same-memory A/B: 0.80+MTP vs 0.80 no-MTP = 5.67–5.90× regression at 32K–128K.
- Acceptance quality drops as N grows (87.8% → 61.5%) but accepted-tokens-per-draft rises (0.88 → 2.46); spec-3's 2.13/draft is the sweet spot.
- Data: `benchmarks/spec-tokens-sweep-summary.json`, arms in `prefill-scaling-results-{074-mtp,080-mtp,080-nomtp}.json`, `concurrency-scaling-results-074-mtp-spec3.json`.
- **Benchmark tooling fixes** (same commit): `prefill-scaling-test.py` now hard-fails when `transformers` is unavailable (the silent word-count fallback produced 1.5×-oversized prompts → HTTP 400 at 256K) and builds **unique seeded-random prompts per row** (repeating text let rows hit each other's prefix cache — measured a physically impossible 1.6s 128K TTFT).
- **Launcher**: `deployment/start-vllm.sh` + `~/Desktop/VLLM.sh` promoted to MTP spec-3; specdecode test launcher retained as `deployment/start-vllm-specdecode-test.sh`.

## Measurement Note — Word Count vs Token Count

Early burn scripts counted `len(text.split())` (words) and labeled it tok/s. On this model, **1.754 tokens per word** (200 API tokens = 114 words). All early "tok/s" values understate real throughput by ~1.75×:

- Old burn 49.9 "tok/s" → ~87.6 real tok/s
- Old burn 59.3 "tok/s" (07-27) → ~104 real tok/s
- Old aggregate 237 "tok/s" → ~416 real tok/s

Corrected values are used throughout this document and the README.

## Stability Verdict

Throughput variance <1.5% under sustained load (58.7-59.6 tok/s word-rate across 10 min), thermal plateau reached within ~3 min with no drift, 0 errors in 1,292 requests. System is stable for 24/7 production inference.

## Reproducing

```bash
# Start server (current config)
./deployment/start-vllm.sh

# 10-min sustained burn (decode)
python3 benchmarks/sustained-burn-continuous.py

# Prefill scaling 1K-256K
/home/ahmed/vllm/bin/python3 benchmarks/prefill-scaling-test.py

# Full suite
python3 benchmarks/comprehensive-benchmark-v2.py
```
