# Benchmark Methodology

## How These Numbers Were Measured

The benchmarks use vLLM's OpenAI-compatible API endpoint with direct HTTP requests. This measures real-world latency as experienced by client applications (Hermes Agent, Free Claude Code), not synthetic throughput.

## Token Accounting — Read This First

Two counting methods exist in this repo's history:

1. **API token counts (correct)** — `usage.completion_tokens` / `usage.prompt_tokens` from the response. Used by `comprehensive-benchmark-v2.py` (non-streaming paths), `prefill-scaling-test.py`, and the single-request probes.
2. **Word counts (wrong, historical)** — `len(text.split())` on output text. The original `sustained-burn-continuous.py` used this. On this model the factor is **1.754 tokens/word** (200 API tokens = 114 words). Historical burn "tok/s" values understate real throughput by ~1.75×.

When comparing any numbers, verify which method produced them. The README and `qwen-results.md` use corrected (real token) values.

## Prerequisites

- vLLM server running with the current production config (`deployment/start-vllm.sh`)
- Server responds on `http://localhost:8000/v1/completions` (and `/v1/chat/completions`)

## Benchmark Scripts

| Script | What it measures | Token counting | Runtime |
|--------|-----------------|----------------|---------|
| `sustained-burn-continuous.py` | 10-min continuous decode, 4 workers, GPU telemetry | ⚠️ word-count (historical; factor 1.754 for real tok/s) | 10 min |
| `prefill-scaling-test.py` | TTFT + prefill rate at 1K/8K/32K/64K/128K/256K | ✅ real (stream_options.include_usage + tokenizer-exact prompts) | ~2 min |
| `concurrency-scaling-test.py` | Aggregate/per-worker throughput at 1/2/4/8/16/32 concurrent | ✅ real (usage.completion_tokens) | ~4 min |
| `comprehensive-benchmark-v2.py` | Single/concurrent throughput, max concurrency, context, latency, fairness, efficiency | ✅ real (non-streaming) | ~15-20 min |
| `comprehensive-benchmark.py` | Legacy single/concurrent throughput | ✅ real | ~5 min |

## Quick Benchmark (latest suite)

```bash
# 1. Prefill scaling (needs the vLLM venv python for transformers tokenizer)
/home/ahmed/vllm/bin/python3 benchmarks/prefill-scaling-test.py

# 2. Single-request + concurrent + efficiency
python3 benchmarks/comprehensive-benchmark-v2.py

# 3. 10-min sustained burn (decode only)
python3 benchmarks/sustained-burn-continuous.py
```

## Manual Single-Request Probe

For a quick, token-accurate decode measurement:

```python
import time, json, urllib.request, statistics

MODEL = '/home/ahmed/models/qwen3.6-35b-a3b-awq'
URL = 'http://localhost:8000/v1/completions'
PROMPT = "Write a detailed essay about transformer architectures."

def probe(max_tokens=200, n=5):
    runs = []
    for _ in range(n):
        body = json.dumps({"model": MODEL, "prompt": PROMPT,
                           "max_tokens": max_tokens, "temperature": 0}).encode()
        req = urllib.request.Request(URL, data=body,
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read())
        dt = time.time() - t0
        ct = d['usage']['completion_tokens']   # REAL tokens
        runs.append(ct / dt)
    return statistics.mean(runs), min(runs), max(runs)

print(f"200-tok decode: avg={probe()[0]:.1f} tok/s")
```

## Prefill Measurement (TTFT)

TTFT requires streaming. Use `prefill-scaling-test.py` — it builds prompts with the real tokenizer (`Qwen2Tokenizer`) to hit exact token targets, uses `stream_options.include_usage` for accurate counts, and checks server aliveness after every length so an OOM (like the historical 262K EngineDeadError) is caught and reported instead of hanging.

## Config Comparison Benchmarking

To compare configs:

```bash
# 1. Start config A
./deployment/start-vllm.sh

# 2. Run the suite, save output
python3 benchmarks/comprehensive-benchmark-v2.py > results-a.txt

# 3. Stop, change config, start config B, repeat
# 4. Diff
diff results-a.txt results-b.txt
```

Always record the full launch command with results — vLLM resolved config can differ from what you pass (e.g., quantization auto-detection, engine choice).
