# minivllm

A minimal vLLM-style LLM inference engine built from scratch for study - paged KV cache, a batching scheduler, pluggable attention backends, and an OpenAI-compatible server (Paged KV cache: WIP).

## Quick start

```bash
# Install (CUDA torch + triton pulled in automatically)
pip install -e ".[dev,server]"

# Download the model (~1GB)
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./qwen2.5-0.5b

# Chat
python examples/chat.py --model ./qwen2.5-0.5b

# Run tests
export MINIVLLM_TEST_MODEL=./qwen2.5-0.5b
pytest tests/ -v

# Quick benchmark smoke test
python benchmarks/bench_generate.py --model ./qwen2.5-0.5b --backends naive sdpa

# OpenAI-compatible server
python -m minivllm.server.api --model ./qwen2.5-0.5b
```

## Benchmarks

One request on an idle engine, same deterministic prompts for every runtime. Plug the laptop in and close other GPU work first.

```bash
export MINIVLLM_TEST_MODEL=./qwen2.5-0.5b

# miniVLLM
MINIVLLM_ATTENTION_BACKEND=sdpa MINIVLLM_TRITON_RMSNORM=0 \
python benchmarks/bench_sweep.py \
  --model "$MINIVLLM_TEST_MODEL" \
  --backends sdpa --dtype bfloat16 --kv-cache simple \
  --max-batch-size 1 --max-len 4224 \
  --lengths 128 512 2048 4096 --max-new-tokens 128 \
  --fixed-length --seed 42 --warmups 5 --repeats 10

# Hugging Face Transformers, eager, SDPA, in its own process
python benchmarks/bench_hf.py \
  --model "$MINIVLLM_TEST_MODEL" --dtype bfloat16 \
  --lengths 128 512 2048 4096 --max-new-tokens 128 \
  --fixed-length --seed 42 --warmups 5 --repeats 10

# Are the BF16 outputs right? Untimed, judged against HF FP32, exits nonzero if not
python benchmarks/compare_hf_logits.py --model "$MINIVLLM_TEST_MODEL"
```

`--fixed-length` ignores EOS so that every trial runs exactly `max-new-tokens - 1` decode forwards. A shorter trial is reported as incomplete and left out of the medians. Both sweeps exit nonzero unless every length got all its valid trials.

| Metric | Definition |
| --- | --- |
| TTFT | request submitted to first token id on the host, in ms |
| decode/s | decode forwards / time from first to last token id. The first token comes from prefill, so 128 tokens are 127 forwards |
| TPOT | the inverse, ms per decode forward |
| request ms | request submitted to last token id on the host |
| peak alloc / reserved | PyTorch allocator peaks within a trial, not total device usage |

Tokenization, detokenization and stream callbacks are not timed. Each run writes `benchmarks/results/<timestamp>-<runtime>/`: raw `trials.jsonl`, `summary.json`, exact prompt ids, and the command, revision and environment in `run.json`.
