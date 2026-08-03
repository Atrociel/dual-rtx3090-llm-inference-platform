# CUDA Issues Log

A record of CUDA-related problems encountered during deployment and their solutions.

## Issue 1: AWQ + MoE dtype Mismatch

**Symptom**: vLLM engine crashes during model warm-up with errors like:
```
RuntimeError: expected scalar type BFloat16 but found Float
```
or silently fails on the first inference request.

**Root Cause**: vLLM v0.22.0's automatic dtype detection selects `torch.float16` as the default, but the AWQ quantization path and MoE routing operations expect `bfloat16`. The mismatch occurs during fused MoE kernel execution.

**Solution**: Explicitly set `--dtype bfloat16` in the launch command. This forces all engine operations to use bfloat16 precision consistently.

```bash
# ❌ Wrong — auto-detect picks float16
vllm serve ~/models/qwen3.6-35b-a3b-awq

# ✅ Correct — explicit bfloat16
vllm serve ~/models/qwen3.6-35b-a3b-awq --dtype bfloat16
```

## Issue 2: CUDA Out of Memory (OOM) During Long Context

**Symptom**: vLLM starts successfully but crashes during inference with long prompts or high concurrency:
```
CUDA out of memory. Tried to allocate ... MiB
```

**Root Cause**: KV cache grows proportionally to context length and batch size. At `gpu-memory-utilization=0.95`, only ~2.4 GB of headroom remains — insufficient for KV cache spikes during prefill.

**Solution**: Reduce `gpu-memory-utilization` to 0.85 (leaves ~7.2 GB headroom) and cap `max-model-len` at 32,768 for production.

**Progressive tuning**:
1. Start at 0.80 and 16K context
2. Increase context to 32K, keep 0.80
3. Slowly raise utilization: 0.80 → 0.82 → 0.85
4. Test with your actual workload before calling it stable

## Issue 3: CUDA 12.0 + Driver 595 Compatibility

**Symptom**: vLLM fails to load CUDA kernels with cryptic errors about missing symbols or incompatible versions.

**Root Cause**: The vLLM venv may have multiple CUDA stubs or conflicting CUDA paths. Specifically, `~/vllm-venv/lib/python3.12/site-packages/nvidia/cu13/` provides an alternative CUDA toolkit that can conflict with the system-installed CUDA 12.0.

**Solution**: Explicitly set CUDA environment variables when launching:

```bash
export CUDA_HOME=/home/ahmed/vllm-venv/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

Alternatively, let vLLM auto-detect by **not** setting CUDA_HOME — the venv's CUDA package is self-contained.

## Issue 4: `trust_remote_code` Warning

**Symptom**: Warning during model loading about `trust_remote_code` being required:
```
Trusting remote code is required for this model
```

**Solution**: Add `--trust-remote-code` flag. This is required for Qwen models that include custom modeling code:

```bash
vllm serve ... --trust-remote-code
```

## Issue 5: FP8 Model Loading Failure

**Symptom**: The FP8 quantized model variant fails to load or produces garbled output.

**Root Cause**: The FP8 path requires specific CUDA compute capability (8.9+) or explicit kernel selection. RTX 3090s (compute capability 8.6) support FP8 but may need specific vLLM build flags.

**Solution**: Used a separate launch script (`~/launch-vllm-fp8.sh`) with `--dtype auto` to let vLLM select the appropriate kernel path for the FP8 model.

## Issue 6: Python Environment Path Confusion

**Symptom**: `pip install vllm` in `~/vllm-venv` (Python 3.12) works, but the system has multiple Python versions (3.11, 3.12) leading to activation issues.

**Root Cause**: The system's `pip` resolves to Python 3.12 while a separate `~/vllm/` venv exists with Python 3.11, creating confusion about which environment is active.

**Solution**: 
- Always use full path: `source ~/vllm/bin/activate`
- Verify: `which python` and `python --version` before running vLLM
- Use the wrapper script `./deployment/start-vllm.sh` which explicitly sources the correct environment

## Issue 7: EngineDeadError at 262K Prefill (gpu-mem 0.95)

**Symptom**: Server runs fine for short prompts, but dies during a 256K+ context prefill. The API server logs `EngineCore encountered an issue` / `EngineDeadError`, then shuts down. A 262K-context benchmark kills it every time.

**Root Cause**: `--gpu-memory-utilization 0.95` leaves ~0 MiB headroom per card. GDN-attention (`chunk_gated_delta_rule_fwd_h`) allocates intermediate tensors (~476 MiB spikes) *outside* the KV cache pool during long-prompt prefill. With no free VRAM, the allocation fails and the engine dies. Memory math: weights 11.3 + activations 7.85 + CUDA graphs 2.59 + non-torch 0.08 GiB ≈ 24.97 GiB > 24.0 GiB — it only worked on short prompts because activation memory isn't fully resident at idle.

**Solution**: Lower to `--gpu-memory-utilization 0.80` — leaves 1.4 GiB headroom at peak 256K prefill (23,143 / 24,576 MiB measured) and ~4.3 GiB at idle. Validated 2026-08-01: true 256K prefill survives.

## Issue 8: CUDA Graph Memory Over-Estimation

**Symptom**: KV cache pool smaller than expected; OOM at lower utilization than the math suggests. vLLM startup shows `CUDA graph pool memory: 2.59 GiB (actual), 2.63 GiB (estimated)` with a warning that the estimated value isn't accounted for in KV cache allocation.

**Root Cause**: vLLM's memory profiler over-estimates CUDA graph memory (~2.63 GiB vs 2.59 GiB actual). Without correction, KV cache allocation under-reserves VRAM, pushing long-context prefills toward OOM.

**Solution**: Set `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` in the launch environment. This uses the actual measured value. Included in `deployment/start-vllm.sh`.

## Issue 9: Benchmark "tok/s" Is Actually Words/s

**Symptom**: Burn-test tok/s values don't match single-request benchmarks; aggregate throughput looks ~1.75× too low.

**Root Cause**: The original `sustained-burn-continuous.py` computed `len(text.split())` — the *word count* of output text — and labeled it tok/s. On this model, **200 API tokens = 114 words** (factor **1.754 tokens/word**), so all word-rate values understate real throughput by ~1.75×.

**Solution**: Count via `usage.completion_tokens` / `usage.prompt_tokens` from the API response, or apply the 1.754 factor to historical word-rate data. Corrected values are used in the README and `benchmarks/qwen-results.md`.

## Issue 10: MTP Speculative Decoding — Correctness Bug + Pitfalls (Qwen3.6-35B)

> **STATUS (2026-08-03): MTP is DISABLED in production.** Root cause of a real
> **output-correctness bug**, not just a perf trade-off. A/B on 40 HumanEval problems
> (same 40 prompts, chat format, temp 0): **MTP 27/40 (67.5%) vs no-MTP 30/40 (75.0%)**.
> Per-problem diff: 5/40 outputs **diverged** from the no-MTP greedy result (4 wrong under
> MTP, 1 wrong without). Spec-decode with rejection sampling is contractually **required to be
> bit-identical to greedy at temp 0** — it is not in vLLM 0.26. This corrupts code/agent output
> ~12% of the time, so decode speed does not justify it. **Reverted to no-MTP production; reported upstream.**
>
> Also invalidates earlier HumanEval/MBPP baselines (48.2% / 50.0%) which ran on the MTP server —
> re-measure needed for the true model baseline.

Three further traps, all hit in production:

1. **External draft model auto-detection mismatch (vLLM 0.26)**: `qwen3-0.6b` has vocab 151,936 vs target 248,320 → rejected. `qwen3.5-2b` matches vocab (248,044) BUT its config has `mtp_*` fields → vLLM auto-detects it as a Qwen3_5MTP module, silently overrides `--spec-method draft_model`, then fails loading dense weights into the MoE-shaped MTP predictor: `no module or parameter named 'layers.0.mlp.down_proj' in Qwen3_5MultiTokenPredictor`. **Fix: no external draft at all** — Qwen3.6-35B has MTP built in; use `--spec-method mtp` with no `--spec-model`.
2. **spec-tokens 5 instability**: boots fine, decodes fine at ≤8-way, but at 16/32-way concurrency every request fails instantly (connection-level, 40/40 in <1s, not timeouts). N=4 also degrades at 32-way (−13% vs no-MTP). **Use spec-tokens 3** (full sweep data in `benchmarks/qwen-results.md`).
3. **Prefill regression is real and N-invariant**: MTP costs ~6× TTFT at 32K–128K for every spec-token value (same-memory A/B proved it's the MTP forward path, not headroom). 256K prefill still survives at gpu-mem 0.80 (110.9s TTFT).

## Quick Reference — CUDA Diagnostics

```bash
# Check CUDA version
nvcc --version

# Check driver version
nvidia-smi | grep "Driver Version"

# Check GPU topology
nvidia-smi topo -m

# Monitor GPU memory in real-time
watch -n 1 nvidia-smi

# Check what CUDA libraries are loaded by vLLM
cat /proc/$(pgrep -f vllm | head -1)/maps 2>/dev/null | grep cuda
```
