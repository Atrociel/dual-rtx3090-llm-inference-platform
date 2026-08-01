#!/usr/bin/env python3
"""Concurrency scaling sweep — 1..32 parallel workers, real token accounting.

Measures aggregate tok/s, per-worker tok/s, latency and errors at each
concurrency level against a live vLLM server. Uses usage.completion_tokens
(real tokens, NOT word counts).
"""
import json, time, threading, urllib.request, statistics, sys, subprocess

MODEL = '/home/ahmed/models/qwen3.6-35b-a3b-awq'
BASE = 'http://localhost:8000'
PROMPT = "Write a detailed essay about the evolution of transformer architectures in deep learning, covering attention mechanisms, multi-head attention, positional encodings, and the transition from encoder-decoder to decoder-only models."
LEVELS = [1, 2, 4, 8, 16, 32]
REQS_PER_LEVEL = 40   # 40 requests per level → stable averages
MAX_TOKENS = 200
OUTPUT = '/home/ahmed/dual-rtx3090-llm-inference-platform/benchmarks/concurrency-scaling-results.json'

def server_alive():
    try:
        urllib.request.urlopen(f'{BASE}/health', timeout=5)
        return True
    except Exception:
        return False

def worker(level_reqs, results, lock, wid):
    while True:
        with lock:
            if not level_reqs:
                return
            req = level_reqs.pop(0)
        t0 = time.perf_counter()
        try:
            body = json.dumps({"model": MODEL, "prompt": PROMPT,
                               "max_tokens": MAX_TOKENS, "temperature": 0}).encode()
            r = urllib.request.Request(f'{BASE}/v1/completions', data=body,
                                       headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(r, timeout=180) as resp:
                d = json.loads(resp.read())
            dt = time.perf_counter() - t0
            ct = d['usage']['completion_tokens']
            with lock:
                results.append({'worker': wid, 'tok': ct, 'tok_s': ct/dt, 'latency_ms': dt*1000})
        except Exception as e:
            with lock:
                results.append({'worker': wid, 'error': str(e)})

def sweep(level):
    reqs = list(range(REQS_PER_LEVEL))
    results = []
    lock = threading.Lock()
    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(reqs, results, lock, i))
               for i in range(level)]
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in results if 'error' not in r]
    errs = [r for r in results if 'error' in r]
    total_tok = sum(r['tok'] for r in ok)
    agg = total_tok / wall if wall > 0 else 0
    per_worker = [r['tok_s'] for r in ok]
    lats = [r['latency_ms'] for r in ok]
    return {
        'concurrency': level, 'requests': len(results), 'errors': len(errs),
        'wall_s': round(wall, 2), 'total_tokens': total_tok,
        'aggregate_tok_s': round(agg, 1),
        'per_worker_avg_tok_s': round(statistics.mean(per_worker), 1) if per_worker else 0,
        'per_worker_min_tok_s': round(min(per_worker), 1) if per_worker else 0,
        'per_worker_max_tok_s': round(max(per_worker), 1) if per_worker else 0,
        'latency_avg_ms': round(statistics.mean(lats), 0) if lats else 0,
        'latency_p95_ms': round(sorted(lats)[int(len(lats)*0.95)-1], 0) if lats else 0,
    }

if not server_alive():
    print("ERROR: server not alive"); sys.exit(1)

print(f"=== Concurrency Scaling Sweep (1-32) — {MODEL} ===")
print(f"REQS_PER_LEVEL={REQS_PER_LEVEL}, max_tokens={MAX_TOKENS}\n")
all_results = []
for level in LEVELS:
    r = sweep(level)
    all_results.append(r)
    print(f"  {level:>2d} concurrent: {r['requests']} req, {r['errors']} err | "
          f"agg={r['aggregate_tok_s']:>6.1f} tok/s | per-wkr avg={r['per_worker_avg_tok_s']:>6.1f} | "
          f"lat avg={r['latency_avg_ms']:.0f}ms p95={r['latency_p95_ms']:.0f}ms", flush=True)
    if not server_alive():
        print(f"  → SERVER DIED at concurrency={level}. Aborting.")
        break
    time.sleep(2)

out = {'test_params': {'model': MODEL, 'levels': LEVELS, 'reqs_per_level': REQS_PER_LEVEL,
                       'max_tokens': MAX_TOKENS, 'token_counting': 'api usage.completion_tokens',
                       'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')},
       'results': all_results}
with open(OUTPUT, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {OUTPUT}")
