# Environment & Setup Notes

## Virtual Environment

The inference server runs from a dedicated Python virtual environment:

```
~/vllm/      ← Primary vLLM environment (Python 3.11, vLLM 0.26.0)
```

### Setup

```bash
python3 -m venv ~/vllm
source ~/vllm/bin/activate
pip install --upgrade pip
pip install vllm   # 0.26.0 confirmed
```

> **Note**: The venv path is `~/vllm/` — earlier docs referenced `~/vllm-venv/` which did not exist. Always check the actual location with `pip show vllm | grep Location`.

## Model Storage

Models are stored in `~/models/`:

```
~/models/
├── qwen3.6-35b-a3b-awq/     ← Symlink to HuggingFace cache
│   (→ ~/.cache/huggingface/hub/...)
├── qwen-coder/                ← Qwen coding model
├── skyreels/                  ← Video generation model
└── triposr/                   ← 3D reconstruction model
```

The primary inference model is **Qwen3.6-35B-A3B-AWQ**:
- **Source**: HuggingFace — `np-deploys/Qwen3.6-35B-A3B-AWQ-4bit`
- **Format**: AWQ (Activation-Aware Weight Quantization), 4-bit
- **Architecture**: Qwen3.5 MoeForConditionalGeneration
- **Parameters**: ~35B total, ~20B active (MoE)
- **File format**: safetensors (5 shards: model-00001 to model-00005)

## HuggingFace Setup

```bash
huggingface-cli login  # Required for gated models
```

## CUDA Configuration

- **CUDA 13.3** in the vLLM venv (via `nvidia/cu13` site-packages)
- **NVIDIA Driver 595.84** loaded
- **CUDA_HOME**: Set to vLLM venv's CUDA stubs when needed:

```bash
export CUDA_HOME=/home/ahmed/vllm/lib/python3.11/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

⚠️ Inconsistent CUDA paths have been a source of bugs — see `troubleshooting/cuda-issues.md`.

## Launch Methods

### Production (current)

```bash
# Repo copy (canonical, annotated)
./deployment/start-vllm.sh

# Live launcher used today
~/Desktop/VLLM.sh
```

Both launch identical configs: TP=2, fp8 KV, flashinfer, gpu-mem 0.80, 262K ctx, prefix caching, tool calling, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`, port 8000.

> **Note**: Not yet systemd-managed — currently started manually. A `vllm.service` unit is the recommended next step for auto-start on boot.

## Client Integration

### Free Claude Code (FCC)

Located at `~/free-claude-code/`, configured in `.env`:

```
MODEL="vllm//home/ahmed/models/qwen3.6-35b-a3b-awq"
ANTHROPIC_AUTH_TOKEN=***
ENABLE_NETWORK_PROBE_MOCK=true
```

### Direct API Access

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/ahmed/models/qwen3.6-35b-a3b-awq",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 100
  }'
```

## Logging

- **Server log**: `~/vllm-server.log`
- **PID file**: `~/vllm.pid` or `~/vllm-fix.pid`
- **Ollama log** (if running): `~/ollama.log`

## Experimental Configurations

These have been tested but are not the primary running config:

| Variant | Config File | Notes |
|---------|------------|-------|
| FP8 | `~/launch-vllm-fp8.sh` | Port 8009, lower memory, faster prefill |
| High context | `~/start-vllm.sh` (tuned) | 32K+ context with chunked prefill |
| MTP speculative | *(disabled — see ~/run-vllm-moe.sh history)* | vLLM 0.26 MTP has an output-correctness bug (not greedy-identical); rolled back 08-03 |
| Docker | `deployment/docker-compose.yml` | Containerized deployment (not currently used) |
