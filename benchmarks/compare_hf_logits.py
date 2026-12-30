"""
benchmarks/compare_hf_logits.py - are the BF16 outputs we time also right?

never timed. two checks:
1. forced: every model is fed the same continuation (HF FP32 greedy), so the logits stay
   comparable even after a top-1 flip. BF16 is judged against HF FP32: rounding alone moves
   logits, so our BF16 error only means something next to HF's own BF16 error
2. real prompts: FP32 greedy with normal eos handling must give the same ids as HF

exits nonzero when either fails. the limits are below

  python benchmarks/compare_hf_logits.py --model ./qwen2.5-0.5b
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import bench_common as bc
from bench_hf import generate as hf_generate
from minivllm import EngineConfig, LLMEngine, SamplingParams
from minivllm.engine.forward_batch import ForwardBatch

REAL_PROMPTS = ["What is the capital of France? Answer in one sentence.",
                "Write a Python function that reverses a string.",
                "바다에 대해 한 문장으로 말해줘."]

# measured on Qwen2.5-0.5B, RTX 4060 Laptop, seeds 1-5 x 128/512/2048 tokens x 48 positions
#
# FP32: worst |d| 4.7e-5. same limit as tests/test_correctness.py, 20x above that and far
# below any BF16 error. a top-1 flip within it needs a tie, so top-1 needs no limit of its own
FP32_MAX_ABS = 1e-3
# BF16: our error / HF BF16's error on the same length, both against HF FP32
#   correct engine            max |d| 0.40-1.78   mean |d| 0.62-1.32
#   one kv row lost                   7.95-43.7            5.32-54.0
#   decode rope off by one            0.87-11.1            1.00-3.13
#   RMSNorm in BF16                   0.70-3.01            0.60-2.37
# the last two overlap with a correct engine. FP32 catches the rope bug anyway, but a small
# precision loss that exists only in BF16, like the RMSNorm one, can pass
# top-1 is reported, not judged: HF BF16 itself drops to 92% against HF FP32
BF16_MAX_RATIO = 3.0
BF16_MEAN_RATIO = 2.0


def load_hf(args, dtype):
    return AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to("cuda").eval()


def load_mini(args, dtype):
    return LLMEngine(EngineConfig(model_dir=args.model, dtype=dtype, attention_backend="sdpa",
                                  max_batch_size=1, max_len=max(args.lengths) + args.steps))


@torch.inference_mode()
def forced_hf(model, prompt, cont, keep):
    res = model(torch.tensor([prompt], device="cuda"), use_cache=True, logits_to_keep=1)
    top, kept = [], {}
    for i in range(len(cont)):
        logits = res.logits[0, -1]
        top.append(logits.argmax())
        if i in keep:
            kept[i] = logits.float().cpu()
        if i + 1 < len(cont):
            res = model(torch.tensor([[cont[i]]], device="cuda"), past_key_values=res.past_key_values,
                        use_cache=True, logits_to_keep=1)
    return torch.stack(top).tolist(), kept


@torch.inference_mode()
def forced_mini(engine, prompt, cont, keep):
    hidden = engine.model(torch.tensor([prompt], device="cuda"),
                          ForwardBatch.for_prefill(len(prompt), slot=0, device="cuda"), engine.cache)
    top, kept = [], {}
    for i in range(len(cont)):
        logits = engine.model.compute_logits(hidden[:, -1])[0]
        top.append(logits.argmax())
        if i in keep:
            kept[i] = logits.float().cpu()
        if i + 1 < len(cont):
            hidden = engine.model(torch.tensor([[cont[i]]], device="cuda"),
                                  ForwardBatch.for_decode([len(prompt) + i], [0], "cuda"), engine.cache)
    return torch.stack(top).tolist(), kept


def compare(got, ref):
    (top, kept), (ref_top, ref_kept) = got, ref
    if not all(t.isfinite().all() for t in [*kept.values(), *ref_kept.values()]):
        # NaN slips through max() and any <= check, so never compute with it
        return {"finite": False, "max_abs": None, "mean_abs": None, "top1_agree": None,
                "first_divergence": None, "ref_top2_margin_at_misses": {}}
    diffs = {i: (kept[i] - ref_kept[i]).abs() for i in kept}
    miss = [i for i, (a, b) in enumerate(zip(top, ref_top)) if a != b]
    # how sure the reference was where we first disagreed
    margins = {i: (lambda v: (v[0] - v[1]).item())(ref_kept[i].topk(2).values) for i in miss if i in ref_kept}
    return {"finite": True, "max_abs": max(d.max().item() for d in diffs.values()),
            "mean_abs": sum(d.mean().item() for d in diffs.values()) / len(diffs),
            "top1_agree": 1 - len(miss) / len(top), "first_divergence": miss[0] if miss else None,
            "ref_top2_margin_at_misses": margins}


def failures(results: dict) -> list[str]:
    """results[model][length] from compare(). empty means the logits are fine"""
    out = [f"{name} {n}: NaN or Inf in the logits"
           for name, rows in results.items() for n, r in rows.items() if not r["finite"]]
    for n, r in results["miniVLLM FP32"].items():
        if r["finite"] and r["max_abs"] > FP32_MAX_ABS:
            out.append(f"miniVLLM FP32 {n}: max |d| {r['max_abs']:.2e} > {FP32_MAX_ABS:.0e}")
    for n, r in results["miniVLLM BF16"].items():
        hf = results["HF BF16"][n]
        if not (r["finite"] and hf["finite"]):
            continue
        for key, limit in (("max_abs", BF16_MAX_RATIO), ("mean_abs", BF16_MEAN_RATIO)):
            if r[key] > limit * hf[key]:
                out.append(f"miniVLLM BF16 {n}: {key} {r[key]:.2e} > {limit:g} x HF BF16's {hf[key]:.2e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 2048, 4096])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="default: benchmarks/results/<timestamp>-logits.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = {n: bc.make_prompt_ids(tok, n, args.seed) for n in args.lengths}
    real = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
            for p in REAL_PROMPTS]
    real = [tok.encode(p, add_special_tokens=False) for p in real]
    # every position: 128 x 151936 floats is 74MB on the host, and misses need their margin
    keep = set(range(args.steps))

    results, real_ids = {}, {}
    model = load_hf(args, torch.float32)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    cont = {n: hf_generate(model, p, args.steps, set(), {}).token_ids for n, p in prompts.items()}
    real_ids["hf"] = [hf_generate(model, p, 200, eos, {}) for p in real]
    ref = {n: forced_hf(model, prompts[n], cont[n], keep) for n in prompts}
    del model
    bc.free_cuda()

    runs = [("miniVLLM FP32", lambda: load_mini(args, "float32"), forced_mini),
            ("miniVLLM BF16", lambda: load_mini(args, "bfloat16"), forced_mini),
            ("HF BF16", lambda: load_hf(args, torch.bfloat16), forced_hf)]
    print(f"\nvs HF FP32 (BF16 mini-HF: directly against each other), {args.steps} forced positions\n{'model':>14} {'input':>6} {'max |d|':>9} "
          f"{'mean |d|':>9} {'top-1':>7} {'first miss':>10} {'worst margin at a miss':>23}")

    def report(name, n, got, against):
        r = compare(got, against)
        results.setdefault(name, {})[n] = r
        if not r["finite"]:
            print(f"{name:>14} {n:>6} NaN or Inf", flush=True)
            return
        margin = max(r["ref_top2_margin_at_misses"].values(), default=None)
        print(f"{name:>14} {n:>6} {r['max_abs']:>9.2e} {r['mean_abs']:>9.2e} {r['top1_agree']:>7.1%} "
              f"{str(r['first_divergence']):>10} {'-' if margin is None else format(margin, '.3f'):>23}", flush=True)

    mini16 = {}
    for name, load, forced in runs:
        m = load()
        if name == "miniVLLM FP32":
            real_ids["mini"] = [m.generate(p, SamplingParams(temperature=0, max_new_tokens=200)) for p in real]
        for n in prompts:
            got = forced(m, prompts[n], cont[n], keep)
            report(name, n, got, ref[n])
            if name == "miniVLLM BF16":
                mini16[n] = got
            elif name == "HF BF16":
                report("BF16 mini-HF", n, mini16[n], got)
        del m
        bc.free_cuda()

    print("\nreal prompts, FP32 greedy, normal eos")
    checks = []
    for p, a, b in zip(REAL_PROMPTS, real_ids["mini"], real_ids["hf"]):
        same = (a.token_ids, a.finish_reason) == (b.token_ids, b.finish_reason)
        checks.append({"prompt": p, "same": same, "n_out": len(a.token_ids), "finish_reason": a.finish_reason})
        print(f"  {'same' if same else 'DIFFERENT'}: {len(a.token_ids)} ids, {a.finish_reason} | {p}")

    failed = failures(results) + [f"FP32 output differs from HF: {c['prompt']}" for c in checks if not c["same"]]
    out = args.out or bc.REPO / "benchmarks/results" / f"{time.strftime('%Y%m%d-%H%M%S')}-logits.json"
    bc.Path(out).parent.mkdir(parents=True, exist_ok=True)
    bc.Path(out).write_text(json.dumps({"args": vars(args), **bc.provenance(args.model),
                                        "forced": results, "real_prompts": checks, "failures": failed}, indent=2, allow_nan=False))
    print(f"\nresults: {out}")
    if failed:
        raise SystemExit("logits check failed\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
