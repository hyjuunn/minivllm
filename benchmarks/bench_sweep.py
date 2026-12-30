"""
benchmarks/bench_sweep.py - prefill/decode scaling of one request on an idle engine

quick look:
  python benchmarks/bench_sweep.py --model ./qwen2.5-0.5b
  python benchmarks/bench_sweep.py --model ./qwen2.5-0.5b \
      --backends naive sdpa --lengths 256 1024 4096

the numbers to quote come from the controlled run in the README
metric definitions: GenerationResult in minivllm/engine/llm_engine.py
"""
import argparse
import os

import torch
from transformers import AutoTokenizer

import bench_common as bc
from minivllm import EngineConfig, LLMEngine, SamplingParams
from minivllm.attention.backend import get_attention_backend


def effective_config(engine: LLMEngine) -> dict:
    """read back from the live objects, not from the flags"""
    k = engine.cache.k
    p = next(engine.model.parameters())
    triton_norm = os.environ.get("MINIVLLM_TRITON_RMSNORM", "0") == "1" and p.is_cuda
    return {
        "attention_backend": type(engine.backend).__name__,
        "rmsnorm": "triton" if triton_norm else "reference",
        "model_dtype": str(p.dtype).removeprefix("torch."),
        "device": p.device.type,
        "cache": type(engine.cache).__name__,
        "cache_dtype": str(k.dtype).removeprefix("torch."),
        "slots": k.shape[1],
        "max_len": k.shape[3],
        "cache_mib": engine.cache.memory_bytes() / bc.MIB,
    }


def check_labels(engine: LLMEngine, backend: str, rmsnorm: str, dtype: str, slots: int, max_len: int) -> dict:
    """env vars can override the flags. refuse to measure one thing and print another"""
    got = effective_config(engine)
    want = {"rmsnorm": rmsnorm, "slots": slots, "max_len": max_len, "cache": "SimpleKVCache"}
    if backend != "auto":
        want["attention_backend"] = _backend_class(backend)
    if dtype != "auto":
        want["model_dtype"] = want["cache_dtype"] = dtype
    wrong = {key: (v, got[key]) for key, v in want.items() if got[key] != v}
    if wrong:
        raise bc.MislabeledRun("; ".join(f"{key}: asked for {w}, running {g}" for key, (w, g) in wrong.items())
                               + ". Check MINIVLLM_* environment variables")
    return got


def _backend_class(name: str) -> str:
    # get_attention_backend obeys the env var, which is exactly what must not leak in here
    saved = os.environ.pop("MINIVLLM_ATTENTION_BACKEND", None)
    try:
        return type(get_attention_backend(name)).__name__
    finally:
        if saved is not None:
            os.environ["MINIVLLM_ATTENTION_BACKEND"] = saved


def make_runner(engine: LLMEngine, max_new: int, fixed_length: bool):
    params = SamplingParams(temperature=0, max_new_tokens=max_new)

    def run(prompt_ids):
        if not fixed_length:
            return engine.generate(prompt_ids, params)
        with bc.ignore_eos(engine):
            return engine.generate(prompt_ids, params)
    return run


def main():
    ap = argparse.ArgumentParser()
    bc.add_common_args(ap)
    ap.add_argument("--backends", nargs="+", default=["naive", "sdpa"])
    ap.add_argument("--rmsnorm", default="reference", choices=["reference", "triton"],
                    help="what the run is expected to use. MINIVLLM_TRITON_RMSNORM is what switches it")
    ap.add_argument("--kv-cache", default="simple")
    ap.add_argument("--max-batch-size", type=int, default=1, help="cache slots. one request only ever uses one")
    ap.add_argument("--max-len", type=int, default=None,
                    help="cache capacity, shared by all lengths. default: longest prompt + max-new-tokens")
    args = bc.parse_args(ap)
    max_len = max(args.lengths) + args.max_new_tokens if args.max_len is None else args.max_len
    if max(args.lengths) + args.max_new_tokens > max_len:
        ap.error(f"--max-len {max_len} cannot hold {max(args.lengths)} + {args.max_new_tokens} tokens")
    if not torch.cuda.is_available():
        raise SystemExit("bench_sweep needs CUDA")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = {n: bc.make_prompt_ids(tokenizer, n, args.seed) for n in args.lengths}
    recorder = bc.Recorder(bc.results_dir(args, "minivllm"),
                           {"runtime": "miniVLLM", "args": vars(args), **bc.provenance(args.model)}, prompts)

    summaries = []
    for backend in args.backends:
        config = {}

        def build():
            engine = LLMEngine(EngineConfig(
                model_dir=args.model, attention_backend=backend, dtype=args.dtype, kv_cache=args.kv_cache,
                max_batch_size=args.max_batch_size, max_len=max_len))
            config.update(check_labels(engine, backend, args.rmsnorm, args.dtype, args.max_batch_size, max_len))
            recorder._write(f"effective-{backend}.json", config)
            return make_runner(engine, args.max_new_tokens, args.fixed_length)

        bc.print_header()
        summaries += bc.run_cases({"runtime": "miniVLLM", "backend": backend}, build, prompts, args.max_new_tokens,
                                  args.fixed_length, args.warmups, args.repeats, recorder)
    bc.finish(recorder, summaries, args.repeats)


if __name__ == "__main__":
    main()
