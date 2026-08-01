#!/usr/bin/env python3
"""
Comprehensive benchmark v2 — TP=2 config
Covers: single-request throughput, concurrent throughput, max concurrency,
        context scaling, efficiency, latency distribution, tail behavior, fairness.
"""
import time, json, urllib.request, threading, sys, subprocess, math, statistics

MODEL = '/home/ahmed/models/qwen3.6-35b-a3b-awq'
BASE = 'http://localhost:8000'
RESULTS = {}

def vllm_chat(messages, max_tokens=100, temperature=0.0, stream=False):
    """Single chat completions request with timing. Returns dict with metrics."""
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream
    }).encode()
    req = urllib.request.Request(f'{BASE}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    try:
        if stream:
            # Streaming mode: measure TTFT
            resp = urllib.request.urlopen(req, timeout=300)
            first_token = None
            chunks = []
            ttf = None
            for line in resp:
                line = line.decode('utf-8').strip()
                if line.startswith('data: '):
                    data_str = line[6:]
                    if data_str == '[DONE]':
                        break
                    try:
                        chunk = json.loads(data_str)
                        if not first_token:
                            first_token = time.perf_counter()
                            ttf = first_token - t0
                        choices = chunk.get('choices', [])
                        if choices and choices[0].get('delta', {}).get('content'):
                            chunks.append(choices[0]['delta']['content'])
                    except:
                        pass
            t1 = time.perf_counter()
            output = ''.join(chunks)
            # For streaming, vllm doesn't return usage, so estimate
            out_tokens = len(output.split())
            return {
                'output': output,
                'in_tokens': 0,
                'out_tokens': out_tokens,
                'latency': t1 - t0,
                'ttft': ttf,
                'gen_tok_s': out_tokens / (t1 - t0) if (t1 - t0) > 0 else 0,
            }
        else:
            resp = urllib.request.urlopen(req, timeout=300)
            t1 = time.perf_counter()
            data = json.loads(resp.read())
            usage = data.get('usage', {})
            out_tokens = usage.get('completion_tokens', 0)
            in_tokens = usage.get('prompt_tokens', 0)
            total_latency = t1 - t0
            return {
                'output': data['choices'][0]['message']['content'] if data.get('choices') else '',
                'in_tokens': in_tokens,
                'out_tokens': out_tokens,
                'latency': total_latency,
                'ttft': None,
                'gen_tok_s': out_tokens / total_latency if total_latency > 0 else 0,
            }
    except Exception as e:
        return {'error': str(e), 'out_tokens': 0, 'latency': 0, 'gen_tok_s': 0, 'ttft': None, 'in_tokens': 0}

def get_gpu_stats():
    """Return GPU memory, power, temp from nvidia-smi."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,power.draw,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        gpus = []
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                gpus.append({
                    'index': parts[0],
                    'mem_used_mb': int(float(parts[1])),
                    'mem_total_mb': int(float(parts[2])),
                    'power_w': float(parts[3]) if parts[3] else 0,
                    'temp_c': int(float(parts[4])),
                })
        return gpus
    except Exception as e:
        return [{'error': str(e)}]

def print_header(s):
    print(f"\n{'='*60}")
    print(f"  {s}")
    print(f"{'='*60}")

def wait_for_server():
    """Wait until vLLM server is ready."""
    for i in range(30):
        try:
            urllib.request.urlopen(f'{BASE}/v1/models', timeout=5)
            return True
        except:
            time.sleep(2)
    return False

def generate_prompt(token_count):
    """Generate a prompt of roughly `token_count` tokens by using repeated text."""
    # ~1.5 tokens per word for English, so ~0.67 words per token
    word_count = int(token_count * 0.67)
    words = "machine learning artificial intelligence deep neural network transformer " * (word_count // 9 + 1)
    return words[:word_count * 6]  # rough char estimate

def percentile(data, p):
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_data[int(k)]
    return sorted_data[f] * (c - k) + sorted_data[c] * (k - f)

# ============================================================
# MAIN BENCHMARK
# ============================================================
print("=" * 70)
print("COMPREHENSIVE BENCHMARK v2 — TP=2 (Qwen3.6-35B-AWQ)")
print("=" * 70)

if not wait_for_server():
    print("ERROR: vLLM server not reachable at", BASE)
    sys.exit(1)
print(f"\nServer: {BASE}")
print(f"Model: {MODEL}")

# Grab baseline GPU stats
gpus_baseline = get_gpu_stats()
print(f"Baseline GPU: {json.dumps(gpus_baseline)}")

# ============================================================
# 1. SINGLE-REQUEST THROUGHPUT (100, 200, 500 tokens)
# ============================================================
print_header("1. Single-Request Throughput")
short_prompt = [{"role": "user", "content": "Write a detailed paragraph about artificial intelligence advancements."}]
single_results = {}
for max_tok in [100, 200, 500]:
    runs = []
    for i in range(5):
        r = vllm_chat(short_prompt, max_tokens=max_tok)
        if 'error' in r:
            print(f"  ERROR: {r['error']}")
            continue
        runs.append(r)
        prompt_tok = r.get('in_tokens', 0)
        print(f"  {max_tok:>3d} tok target — Run {i+1}: {r['out_tokens']:>3d} tok out, {r['latency']:.3f}s = {r['gen_tok_s']:.1f} tok/s (prompt: {prompt_tok} tok)")
    if runs:
        avg = statistics.mean(r['gen_tok_s'] for r in runs)
        single_results[max_tok] = {
            'avg_tok_s': round(avg, 1),
            'min_tok_s': round(min(r['gen_tok_s'] for r in runs), 1),
            'max_tok_s': round(max(r['gen_tok_s'] for r in runs), 1),
            'avg_latency': round(statistics.mean(r['latency'] for r in runs), 3),
            'runs': len(runs),
        }
        print(f"  → AVG: {single_results[max_tok]['avg_tok_s']} tok/s  (min={single_results[max_tok]['min_tok_s']}, max={single_results[max_tok]['max_tok_s']})")

# ============================================================
# 2. CONCURRENT THROUGHPUT (2, 4, 8 parallel)
# ============================================================
print_header("2. Concurrent Throughput")
concurrent_results = {}

for concurrency in [2, 4, 8]:
    results_lock = threading.Lock()
    worker_results = []

    def worker_fn(wid, max_tok):
        r = vllm_chat([{"role": "user", "content": "Write a detailed paragraph about artificial intelligence."}], max_tokens=max_tok)
        with results_lock:
            worker_results.append({**r, 'worker': wid})

    t0 = time.perf_counter()
    threads = []
    for wid in range(concurrency):
        t = threading.Thread(target=worker_fn, args=(wid, 200))
        threads.append(t)
    for t in threads: t.start()
    for t in threads: t.join()
    wall_time = time.perf_counter() - t0

    total_out = sum(r['out_tokens'] for r in worker_results)
    errors = sum(1 for r in worker_results if 'error' in r)
    per_worker = [r['gen_tok_s'] for r in worker_results if 'error' not in r]

    concurrent_results[concurrency] = {
        'wall_time_s': round(wall_time, 3),
        'total_out_tokens': total_out,
        'aggregate_tok_s': round(total_out / wall_time, 1),
        'per_worker_avg_tok_s': round(statistics.mean(per_worker), 1) if per_worker else 0,
        'per_worker_min_tok_s': round(min(per_worker), 1) if per_worker else 0,
        'errors': errors,
    }
    print(f"  {concurrency} concurrent workers:")
    print(f"    Wall time: {wall_time:.3f}s")
    print(f"    Total output: {total_out} tokens")
    print(f"    Aggregate: {concurrent_results[concurrency]['aggregate_tok_s']} tok/s")
    print(f"    Per-worker avg: {concurrent_results[concurrency]['per_worker_avg_tok_s']} tok/s")
    print(f"    Per-worker min: {concurrent_results[concurrency]['per_worker_min_tok_s']} tok/s")
    if errors:
        print(f"    ERRORS: {errors}")
    print(f"    Degradation vs single: {concurrent_results[concurrency]['per_worker_avg_tok_s'] / single_results[200]['avg_tok_s'] * 100:.0f}%")

# ============================================================
# 3. MAX CONCURRENCY BEFORE OOM
# ============================================================
print_header("3. Max Concurrency Before OOM / Failure")
max_ok = 0
for concurrency in [1, 2, 4, 8, 16, 32, 48, 64]:
    results_lock = threading.Lock()
    worker_results = []

    def ramp_worker(wid, delay):
        time.sleep(delay * 0.05)
        try:
            r = vllm_chat([{"role": "user", "content": "Say hello"}], max_tokens=20)
            with results_lock:
                worker_results.append({**r, 'worker': wid})
        except Exception as e:
            with results_lock:
                worker_results.append({'worker': wid, 'error': str(e), 'out_tokens': 0})

    t0 = time.perf_counter()
    threads = []
    for wid in range(concurrency):
        t = threading.Thread(target=ramp_worker, args=(wid, wid))
        threads.append(t)
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.perf_counter() - t0

    errors = sum(1 for r in worker_results if 'error' in r)
    completed = sum(1 for r in worker_results if 'error' not in r)
    total_out = sum(r['out_tokens'] for r in worker_results if 'error' not in r)

    print(f"  {concurrency:>2d} workers: {completed} completed, {errors} errors, {total_out} tok out, {wall:.2f}s wall")

    if errors > 0 or completed < concurrency:
        print(f"  → FAILED at concurrency={concurrency}")
        max_ok = concurrency // 2 or 1
        # Check if server is still alive
        alive = False
        try:
            urllib.request.urlopen(f'{BASE}/v1/models', timeout=5)
            alive = True
        except:
            pass
        print(f"  → Server alive after test: {alive}")
        break
    max_ok = concurrency
    # Brief cooldown
    time.sleep(1)

# ============================================================
# 4. CONTEXT SCALING (1K, 8K, 32K, 64K, 128K, 262K)
# ============================================================
print_header("4. Context Scaling (TTFT + tok/s at various lengths)")
context_results = {}
context_lengths = [1000, 8000, 32000, 64000, 128000, 262000]

for ctx_len in context_lengths:
    prompt_text = generate_prompt(ctx_len)
    prompt_msg = [{"role": "user", "content": prompt_text + "\n\nSummarize the above in one sentence."}]
    
    # Use streaming to get TTFT
    r = vllm_chat(prompt_msg, max_tokens=50, stream=True)
    if 'error' in r and r['error']:
        print(f"  {ctx_len:>6d} tok prompt: ERROR — {r['error']}")
        context_results[ctx_len] = {'error': r['error']}
        continue
    
    actual_in = len(prompt_text.split())  # rough estimate for stream mode
    context_results[ctx_len] = {
        'ttft_ms': round(r['ttft'] * 1000, 1) if r['ttft'] else None,
        'latency_s': round(r['latency'], 3),
        'out_tokens': r['out_tokens'],
        'gen_tok_s': round(r['gen_tok_s'], 1),
    }
    print(f"  {ctx_len:>6d} tok prompt: TTFT={context_results[ctx_len]['ttft_ms']}ms, gen={context_results[ctx_len]['gen_tok_s']} tok/s, {r['out_tokens']} tok out in {r['latency']:.2f}s")
    
    # Brief cooldown between large prompts
    if ctx_len >= 64000:
        print(f"  (cooldown 5s after large context...)")
        time.sleep(5)

# ============================================================
# 5. LATENCY DISTRIBUTION (100 requests, measure per-run)
# ============================================================
print_header("5. Latency Distribution (P50/P95/P99)")
latency_samples = []
for i in range(100):
    r = vllm_chat([{"role": "user", "content": "Write a concise paragraph about machine learning."}], max_tokens=150)
    if 'error' not in r:
        latency_samples.append(r['latency'])
    if (i+1) % 25 == 0:
        print(f"  {i+1}/100 requests completed...")

# Initialize defaults so summary doesn't crash
lat_p50 = lat_p95 = lat_p99 = lat_min = lat_max = lat_avg = 0
if latency_samples:
    lat_p50 = percentile(latency_samples, 50)
    lat_p95 = percentile(latency_samples, 95)
    lat_p99 = percentile(latency_samples, 99)
    lat_min = min(latency_samples)
    lat_max = max(latency_samples)
    lat_avg = statistics.mean(latency_samples)
    print(f"  Samples: {len(latency_samples)}")
    print(f"  Min:     {lat_min*1000:.0f} ms")
    print(f"  Avg:     {lat_avg*1000:.0f} ms")
    print(f"  P50:     {lat_p50*1000:.0f} ms")
    print(f"  P95:     {lat_p95*1000:.0f} ms")
    print(f"  P99:     {lat_p99*1000:.0f} ms")
    print(f"  Max:     {lat_max*1000:.0f} ms")

# ============================================================
# 6. FAIRNESS — Long request + short requests simultaneously
# ============================================================
print_header("6. Fairness — Does a long request starve others?")

def long_worker():
    return vllm_chat([{"role": "user", "content": "Write a very long detailed essay about the history of computing, covering all major eras from mechanical calculators to modern AI accelerators. Discuss key figures like Turing, von Neumann, Shockley, Noyce, Moore, and others."}], max_tokens=500)

def short_worker():
    return vllm_chat([{"role": "user", "content": "What is 2+2?"}], max_tokens=10)

results_lock = threading.Lock()
fairness_results = {'long': [], 'short': []}

def run_long():
    r = long_worker()
    with results_lock:
        fairness_results['long'].append(r)

def run_short():
    r = short_worker()
    with results_lock:
        fairness_results['short'].append(r)

# Start 1 long + 4 short simultaneously
t0 = time.perf_counter()
threads = [threading.Thread(target=run_long)]
for _ in range(4):
    threads.append(threading.Thread(target=run_short))
for t in threads: t.start()
for t in threads: t.join()
wall = time.perf_counter() - t0

if fairness_results['long'] and fairness_results['short']:
    long_r = fairness_results['long'][0]
    short_r = fairness_results['short']
    short_latencies = [r['latency'] for r in short_r]
    print(f"  Long request (500 tok): {long_r['out_tokens']} tok in {long_r['latency']:.3f}s = {long_r['gen_tok_s']:.1f} tok/s")
    print(f"  Short requests (4 concurrent):")
    for i, r in enumerate(short_r):
        print(f"    Short {i+1}: {r['out_tokens']} tok in {r['latency']*1000:.0f}ms = {r['gen_tok_s']:.1f} tok/s")
    print(f"  Short avg latency: {statistics.mean(short_latencies)*1000:.0f} ms")
    print(f"  Short max latency: {max(short_latencies)*1000:.0f} ms")
    unstarved = all(r['latency'] < 5.0 for r in short_r)
    print(f"  Short requests completed during long: {'ALL OK' if unstarved else 'STARVATION DETECTED'}")

# ============================================================
# 7. EFFICIENCY — Tokens/Watt & Cost/1M
# ============================================================
print_header("7. Efficiency: Tokens/Watt & Cost/1M")
gpus_final = get_gpu_stats()
total_power = sum(g['power_w'] for g in gpus_final if 'power_w' in g)
system_overhead = 100  # estimated CPU, RAM, mobo, etc.
total_system_watts = total_power + system_overhead

# Use sustained burn aggregate throughput (243 tok/s avg from 4 workers)
sustained_agg = 242.7
print(f"  GPU 0 power: {gpus_final[0]['power_w']:.0f} W")
print(f"  GPU 1 power: {gpus_final[1]['power_w']:.0f} W")
print(f"  GPUs total: {total_power:.0f} W")
print(f"  System overhead (est): {system_overhead} W")
print(f"  Total system power: {total_system_watts:.0f} W")

tok_per_watt = sustained_agg / total_system_watts
print(f"  Aggregate throughput: {sustained_agg} tok/s")
print(f"  Tokens per watt: {tok_per_watt:.2f} tok/s/W")
print(f"  Tokens per kWh: {tok_per_watt * 3600:.0f} tok/kWh")

# Cost calculation
bulgaria_rate = 0.11  # €0.10-0.12/kWh, use midpoint
hourly_cost = total_system_watts / 1000 * bulgaria_rate
tokens_per_hour = sustained_agg * 3600
cost_per_1m = (hourly_cost / tokens_per_hour) * 1_000_000
print(f"")
print(f"  Electricity rate (Bulgaria): €{bulgaria_rate}/kWh")
print(f"  Hourly cost: €{hourly_cost:.3f}")
print(f"  Tokens per hour: {tokens_per_hour:.0f}")
print(f"  Cost per 1M tokens: €{cost_per_1m:.4f}")
print(f"")
print(f"  Comparison vs API providers (per 1M tokens):")
print(f"    Local (Qwen3.6-35B): €{cost_per_1m:.4f}  (~${cost_per_1m*1.10:.4f})")
print(f"    OpenAI GPT-4o-mini:  $0.15 (input) + $0.60 (output)")
print(f"    OpenAI GPT-4o:       $2.50 (input) + $10.00 (output)")
print(f"    Anthropic Claude 4:  $3.00 (input) + $15.00 (output)")
api_cost = 5.0  # conservative API mid-point
ratio = api_cost / (cost_per_1m * 1.10)
print(f"    Your local setup is ~{ratio:.0f}× cheaper than cloud APIs")

# ============================================================
# 8. THERMAL — Final GPU temperatures
# ============================================================
print_header("8. Thermal — GPU Temperatures")
print(f"  GPU 0: {gpus_final[0].get('temp_c', '?')}°C @ {gpus_final[0].get('power_w', '?'):.0f}W")
print(f"  GPU 1: {gpus_final[1].get('temp_c', '?')}°C @ {gpus_final[1].get('power_w', '?'):.0f}W")
print(f"  (Sustained burn data at 10min: GPU0=75°C, GPU1=67°C)")

# ============================================================
# SUMMARY
# ============================================================
print_header("FINAL SUMMARY")

# Only include latency stats if we collected them
latency_block = {}
if lat_p50 != 0 or lat_p99 != 0:
    latency_block = {
        'latency_p50_ms': round(lat_p50*1000, 0),
        'latency_p95_ms': round(lat_p95*1000, 0),
        'latency_p99_ms': round(lat_p99*1000, 0),
    }

# Only include fairness if it ran
fairness_block = {}
if 'long_r' in locals() and fairness_results['long']:
    fairness_block = {
        'long_tok_s': round(long_r['gen_tok_s'], 1),
        'short_avg_ms': round(statistics.mean(short_latencies)*1000, 0),
        'short_max_ms': round(max(short_latencies)*1000, 0),
    }
