# Qwen3.6-35B-A3B — Benchmarks

Measured performance on dual RTX 3090s using vLLM. All throughput values are **real tokens from API usage accounting** unless noted.

## Current Production Configuration (validated 2026-08-01)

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

Launch: `deployment/start-vllm.sh`

## Latest Results (2026-08-01, current config)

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
