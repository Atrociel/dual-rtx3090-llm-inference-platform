#!/usr/bin/env python3
"""Focused context-scaling / prefill test — measures TTFT and prefill tok/s at
target lengths 1K/8K/32K/64K/128K/256K against a live vLLM server.

Differs from comprehensive-benchmark-v2.py:
  - Accurate token accounting via stream_options.include_usage (usage.prompt_tokens)
  - Server-alive check after every length (catches EngineDeadError/OOM)
  - Prefill tok/s = actual_prompt_tokens / ttft
  - Writes JSON results file
"""
import json, time, urllib.request, sys, subprocess, statistics, random, os

MODEL = '/home/ahmed/models/qwen3.6-35b-a3b-awq'
BASE = 'http://localhost:8000'
OUTPUT = '/home/ahmed/dual-rtx3090-llm-inference-platform/benchmarks/prefill-scaling-results.json'
# Targets overridable via env (e.g. PREFILL_TARGETS=32000,128000 for probes)
TARGETS = [int(x) for x in os.environ.get(
    'PREFILL_TARGETS', '1000,8000,32000,64000,128000,256000').split(',')]

# Random word pool for per-row UNIQUE prompts (kills cross-row prefix-cache hits)
WORD_POOL = ("the quick brown fox jumps over lazy dog system model tensor parallel "
             "memory cache attention kernel scheduler batch latency throughput "
             "inference server request token stream decode prefill quantization "
             "weight activation gradient optimization training dataset evaluation "
             "accuracy bandwidth power thermal cluster network storage engine "
             "worker device gpu driver module process thread queue protocol "
             "endpoint api client auth header payload response error retry "
             "timeout backoff circuit breaker health metric log trace dashboard "
             "alert threshold policy config secret key rotation backup restore "
             "snapshot volume container image registry deployment release version "
             "patch upgrade rollback migrate").split()

# Load real tokenizer for exact prompt construction
try:
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    print(f"Tokenizer loaded: {type(_tok).__name__}", flush=True)
except Exception as e:
    print(f"FATAL: tokenizer unavailable ({e}); refusing to run with word-count "
          f"fallback — it produces ~1.5x oversized prompts (silent benchmark corruption). "
          f"Run with the venv python that has transformers.", flush=True)
    sys.exit(1)

def server_alive():
    try:
        urllib.request.urlopen(f'{BASE}/health', timeout=5)
        return True
    except Exception:
        return False

def build_prompt(target_tokens, tokenizer, seed=None):
    """Build a UNIQUE prompt per seed hitting `target_tokens` (within 2%).

    Content is randomly sampled from WORD_POOL with a per-seed RNG, so every
    benchmark row is a distinct prompt with no shared prefix. Cross-row prefix
    cache hits corrupt TTFT (observed: 128K row measured 1.6s because the 64K
    row's KV was still cached — physically impossible for fresh prefill).
    """
    rng = random.Random(seed if seed is not None else target_tokens)
    def gen(wc):
        return " ".join(rng.choice(WORD_POOL) for _ in range(wc))
    wc = int(target_tokens * 0.67)
    prompt = gen(wc)
    for _ in range(6):
        n = len(tokenizer.encode(prompt))
        if abs(n - target_tokens) / target_tokens < 0.02:
            break
        wc = max(1, int(wc * target_tokens / n))
        prompt = gen(wc)
    return prompt

def prefill_measure(target):
    """Stream one request, measure TTFT, return actual tokens + ttft."""
    prompt = build_prompt(target, _tok)
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt + "\n\nSummarize in one sentence."}],
        "max_tokens": 20,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f'{BASE}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    ttft = None
    actual_in = None
    first_byte = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            line = line.decode('utf-8').strip()
            if not line.startswith('data: '):
                continue
            data_str = line[6:]
            if data_str == '[DONE]':
                break
            chunk = json.loads(data_str)
            if ttft is None and chunk.get('choices'):
                ttft = time.perf_counter() - t0
            usage = chunk.get('usage')
            if usage and usage.get('prompt_tokens'):
                actual_in = usage['prompt_tokens']
    total = time.perf_counter() - t0
    return {'target': target, 'actual_prompt_tokens': actual_in, 'ttft_s': round(ttft, 3) if ttft else None,
            'total_s': round(total, 3), 'prefill_tok_s': round(actual_in / ttft, 1) if (ttft and actual_in) else None}

def gpu_mem():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5)
        return [int(x) for x in r.stdout.split()]
    except Exception:
        return []

if not server_alive():
    print("ERROR: server not alive at start"); sys.exit(1)

print(f"=== Prefill Scaling Test — {MODEL} ===")
print(f"Targets: {TARGETS}")
results = []
for i, tgt in enumerate(TARGETS):
    print(f"\n[{tgt:>6d} tok target] prefill...", flush=True)
    try:
        r = prefill_measure(tgt)
        results.append(r)
        mem = gpu_mem()
        print(f"  actual={r['actual_prompt_tokens']} tok | TTFT={r['ttft_s']}s | "
              f"prefill={r['prefill_tok_s']} tok/s | GPU mem={mem} MiB", flush=True)
    except Exception as e:
        results.append({'target': tgt, 'error': str(e)})
        print(f"  ERROR: {e}", flush=True)
    alive = server_alive()
    print(f"  server alive: {alive}", flush=True)
    if not alive:
        print(f"  → SERVER DIED at {tgt} tok. Aborting.")
        results[-1]['server_died'] = True
        break
    time.sleep(2)  # cooldown between large prefills

out = {'test_params': {'model': MODEL, 'targets': TARGETS, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')},
       'results': results}
with open(OUTPUT, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {OUTPUT}")
print(json.dumps(out, indent=2))
