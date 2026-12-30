"""
benchmarks/bench_hf.py - the same sweep on Hugging Face Transformers, eager mode

same prompts, greedy policy, lengths, warmups and timing boundaries as bench_sweep.py
the decode loop is written out instead of calling generate(), so t0/t1/t2 mean the same thing.
run it in its own process, the two models should not share VRAM

  python benchmarks/bench_hf.py --model ./qwen2.5-0.5b --dtype bfloat16 \
      --lengths 128 512 2048 4096 --max-new-tokens 128 --fixed-length --warmups 5 --repeats 10
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import bench_common as bc
from minivllm import GenerationResult


@torch.inference_mode()
def generate(model, prompt_ids: list[int], max_new: int, eos_ids: set[int], seen: dict) -> GenerationResult:
    """prefill once, then one token per forward. every id reaches the host before the next step"""
    out = []
    t0 = time.perf_counter()
    res = model(torch.tensor([prompt_ids], device=model.device), use_cache=True, logits_to_keep=1)
    tok = res.logits[:, -1].argmax(dim=-1).tolist()[0]
    t1 = t2 = time.perf_counter()
    seen.update(prefill_logits_positions=res.logits.shape[1], cache=type(res.past_key_values).__name__)

    forwards, reason = 0, None
    while True:
        if tok in eos_ids:
            reason = "stop"
            break
        out.append(tok)
        if len(out) >= max_new:
            reason = "length"
            break
        res = model(torch.tensor([[tok]], device=model.device), past_key_values=res.past_key_values,
                    use_cache=True, logits_to_keep=1)
        tok = res.logits[:, -1].argmax(dim=-1).tolist()[0]
        t2 = time.perf_counter()
        forwards += 1
    return GenerationResult(text="", token_ids=out, prompt_len=len(prompt_ids), prefill_time=t1 - t0,
                            decode_time=t2 - t1, decode_forwards=forwards, finish_reason=reason)


def main():
    ap = argparse.ArgumentParser()
    bc.add_common_args(ap)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    args = bc.parse_args(ap)
    if not torch.cuda.is_available():
        raise SystemExit("bench_hf needs CUDA")

    dtype = torch.bfloat16 if args.dtype == "auto" else getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = {n: bc.make_prompt_ids(tokenizer, n, args.seed) for n in args.lengths}
    recorder = bc.Recorder(bc.results_dir(args, "hf"),
                           {"runtime": "HF", "args": vars(args), **bc.provenance(args.model)}, prompts)

    def build():
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation=args.attn).to("cuda").eval()
        if model.dtype != dtype or model.config._attn_implementation != args.attn:
            raise bc.MislabeledRun(f"running {model.dtype} / {model.config._attn_implementation}")
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        seen = {}

        def run(prompt_ids):
            first = not seen
            res = generate(model, prompt_ids, args.max_new_tokens, set() if args.fixed_length else eos, seen)
            if first:
                recorder._write("effective-hf.json", {
                    "attention": model.config._attn_implementation, "model_dtype": str(model.dtype),
                    "device": model.device.type, "compiled": False, **seen})
            return res
        return run

    bc.print_header()
    summaries = bc.run_cases({"runtime": "HF", "backend": args.attn}, build, prompts, args.max_new_tokens,
                             args.fixed_length, args.warmups, args.repeats, recorder)
    bc.finish(recorder, summaries, args.repeats)


if __name__ == "__main__":
    main()
