# Performance Tuning Guide

Methodology and parameter exploration for optimizing LLM inference on dual RTX 3090s.

## Tuning Philosophy

Consumer GPU inference tuning is a constrained optimization problem:

```
maximize(throughput, context_length)
subject to: VRAM ≤ 48 GB, PCIe bandwidth ≤ Gen5 x8 (~32 GB/s)
```

Every parameter adjustment trades one resource against another. The goal is finding a stable operating point, not the theoretical maximum.

## Config Evolution — The Full Story

This platform went through **four major configs**, each fixing a real problem:

| Config | Date | Result | Why it ended |
|--------|------|--------|--------------|
| TP=2 (V0 engine) | initial | 28 tok/s | PCIe all-reduce bottleneck, deadlock-prone |
| **PP=2** (V0/V1) | 07-20 | **112-117 tok/s** | Superseded — see below |
| TP=2 (V1, 0.90/0.95) | 07-27 | 143-151 tok/s single | **OOM/EngineDeadError at 262K prefill** |
| **TP=2 (V1, 0.80)** ✅ | 08-01 | **150.6 single / 416 agg** | Current production |

### Why TP=2 finally won (on the V1 engine)

The original 28 tok/s TP=2 result was on **vLLM's V0 engine** with `--enforce-eager` and custom all-reduce disabled — a config that paid the full PCIe all-reduce tax per layer. The **V1 engine** (vLLM 0.26) reschedules work, and with FlashInfer + FP8 KV + CUDA graphs, TP=2 now delivers **143-151 tok/s single-request** — *faster than PP=2 ever was* (112-117 tok/s). The V0-era analysis is preserved in `parallelism-comparison.md`.

PP=2's remaining niche: simpler debugging (single activation transfer) and old-vLLM compatibility. It is no longer the production config.

## Parameter Exploration (current data)

### GPU Memory Utilization — THE critical knob

| Setting | Headroom | 262K prefill | Verdict |
|---------|----------|--------------|---------|
| 0.95 | ~0 MiB | ❌ **EngineDeadError** (07-27) | Fatal |
| 0.90 | ~1.3 GiB | ⚠️ works short-term, risky | Superseded |
| **0.80** | 1.4-4.3 GiB | ✅ **survives true 256K** (08-01) | **Current** |
| 0.75 | ~6 GB | ✅ | Conservative option |

**0.80 is the validated sweet spot.** At 0.95 the server died at 262K prefill — GDN-attention intermediates spike ~476 MiB outside the KV pool and with ~0 MiB free, the engine dies. 0.80 leaves 1.4 GiB at peak 256K prefill (23,143 / 24,576 MiB measured) and ~4.3 GiB at idle.

### Parallelism Strategy

| Strategy | Engine | Generation | Context | Notes |
|----------|--------|-----------|---------|-------|
| TP=2 (original) | V0 | 28 tok/s | 16K | All-reduce bottleneck, deadlocks |
| **PP=2** | V0/V1 | 112-117 tok/s | 262K | Beat V0-TP by 4×; superseded |
| **TP=2 (current)** | **V1** | **143-151 tok/s** | 262K | **Fastest ever measured** |

### Attention Backend

| Backend | Result | Notes |
|---------|--------|-------|
| **FlashInfer** | 36,224 tok/s prefill @32K | Fastest on Ampere, good with variable-length |
| SDP (default) | ~20-30% slower | PyTorch native |
| FlashAttention | comparable to SDP | vLLM built-in |

FlashInfer is mandatory for the prefill numbers in `qwen-results.md` (6K → 36K tok/s range).

### KV Cache Dtype

| KV dtype | Bytes/token | Memory | Accuracy |
|----------|------------|--------|----------|
| FP32 | 4 | 1× | Reference |
| FP16/bf16 | 2 | 2× | ~identical |
| **FP8** (current) | 1 | **4× savings** | ~99.9% preserved |

FP8 is the difference between 262K context fitting or not. bf16 at 0.95 (07-29 attempt) crashed; fp8 at 0.95 loaded but was fragile. **fp8 + 0.80 is the validated pair.**

### CUDA Graphs + Memory Profiler

CUDA graphs enabled (no `--enforce-eager`) — ~10% gain. **Requires `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`**: without it, vLLM over-reserves ~2.63 GiB for graphs, shrinking the KV cache budget and pushing you toward OOM.

### max-num-seqs / max-num-batched-tokens

| Config | Use | Result |
|--------|-----|--------|
| 4 / 8192 | PP=2-era agent serving | Old default |
| **32 / 32768** | **current** | **416 tok/s agg sustained (4 workers); 1,395 tok/s at 32-way burst** |
| 64 / 65536 | 0.90-era | Contributed to OOM at 262K (too-big attention intermediates) |

The 32/32768 combo saturates both GPUs without the prefill-OOM risk of 64/65536. Measured concurrency scaling (2026-08-01, real tokens, 40 req/level): 1→135, 2→239, 4→435, 8→737, 16→1,106, 32→**1,395 tok/s** aggregate — near-linear scaling, 0 errors at every level (`benchmarks/concurrency-scaling-results.json`).

### Speculative Decoding (MTP) — 2026-08-02 sweep verdict

Qwen3.6-35B has **MTP built in** (`mtp_num_hidden_layers:1`, shared base weights, ~360 MiB/GPU) — no external draft model needed. Enable: `--spec-method mtp --spec-tokens 3`.

Sweep (0.80+MTP, spec-tokens 1–5):

| N | Decode 1-way | 8-way | 32-way | acc% | tok/draft | TTFT 32K | TTFT 128K |
|---|--------------|-------|--------|------|-----------|----------|-----------|
| 1 | 171.5 | 873.0 | 1640.5 | 87.8 | 0.88 | 5.82s | 37.29s |
| 2 | 182.9 | 915.3 | 1539.4 | 78.0 | 1.56 | 6.09s | 36.41s |
| **3** | **215.7** | **927.2** | **1576.4** | 71.0 | 2.13 | 5.50s | 37.22s |
| 4 | 195.3 | 919.2 | 1208.1 | 61.5 | 2.46 | 6.33s | 36.33s |
| 5 | 212.9 | 930.3 | **0 (40 err)** | — | — | 6.17s | 36.43s |

Verdicts:
- **spec-3 is the sweet spot** — best decode at every concurrency, stable at 32-way. Higher N buys marginal 8-way gain but N=4 collapses at 32-way (−13% vs no-MTP) and N=5 errors out ≥16-way (instant connection-level, 40/40 <1s).
- **Decode gain shrinks with concurrency**: +59% single → +13% at 32-way (speculation overlap per step shrinks under batching).
- **Prefill regression ~6× at 32K–128K is N-INVARIANT** — it's MTP forward-path overhead, not tunable via spec-token count, and not a memory-headroom effect (same-memory A/B proved it). 256K still survives (110.9s TTFT, no OOM).
- **Workload guidance**: MTP for interactive/chat/decode-heavy loads; drop `--spec-method mtp --spec-tokens 3` for long-document prefill-heavy workloads.
- Benchmark hygiene (learned the hard way): prefill tests MUST use unique per-row prompts (repeating text = prefix-cache contamination → impossible TTFTs) and MUST run with the venv python (system python lacks transformers → silent 1.5×-oversized prompts).

## Observed Bottlenecks

| Bottleneck | Impact | Mitigation |
|------------|--------|------------|
| PCIe bandwidth (Gen5 x8, no NVLink) | Managed | V1 engine hides all-reduce; TP=2 now fine |
| VRAM capacity | Hard cap 48 GB | 4-bit weights, FP8 KV, 0.80 util |
| KV/attention intermediates at long prefill | OOM risk | 0.80 util + 32K batched tokens |
| GPU 1 hardware ceiling (~200W) | Thermal cap | Doesn't bottleneck — GPU0 is the hot stage |
| MoE routing overhead | ~2% | FlashInfer variable-length handling |

## Recommended Tuning Process

1. **Start with production config** in `deployment/start-vllm.sh` (TP=2, fp8, flashinfer, 0.80)
2. **Benchmark** — see `benchmarks/benchmark-command.md`
3. **Verify long-context safety** — run `prefill-scaling-test.py` (256K row must not kill the server)
4. **Adjust context length** — 262K supported; drop to 32K for more concurrency
5. **Tune memory utilization only in 0.05 steps** — 0.85+ needs re-validation at 256K
6. **Document every change** — record what changed, what broke, what worked

## Before/After Summary

| Metric | TP=2 V0 | PP=2 V1 | **TP=2 V1 0.80 (current)** |
|--------|---------|---------|----------------------------|
| Generation (single) | 28 tok/s | 112.6 tok/s | **150.6 tok/s** |
| Aggregate (4-worker) | ~48 tok/s | 200 tok/s (word-rate) | **415.9 tok/s** (real) |
| Prefill @32K | ~700 tok/s | ~1,962 tok/s | **36,224 tok/s** |
| 256K prefill | ❌ (16K max) | untested | ✅ **survives, 73.6s TTFT** |
| Max context | 16,384 | 262,144 | **262,144** |
| GPU memory used | ~20 GB each | ~17 GB each | **19.7 GB each** (0.80 reserve) |
| Cost/1M tokens | — | €0.08 (word-rate) | **€0.043** (real) |
| Tool calling | ❌ | ✅ qwen3_coder | ✅ qwen3_coder |
