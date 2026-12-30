"""
benchmarks/bench_common.py - what bench_sweep.py and bench_hf.py must agree on

prompts, trial validity, metrics, aggregation, provenance, result files
no model code here, so everything is testable on cpu
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
MIB = 1024 ** 2

METRICS = ["ttft_ms", "prefill_tps", "decode_tps", "tpot_ms", "request_ms",
           "resident_mib", "peak_alloc_mib", "peak_reserved_mib"]


class MislabeledRun(RuntimeError):
    """what is loaded is not what the results would claim"""


# ---- prompts ----

def make_prompt_ids(tokenizer, n: int, seed: int) -> list[int]:
    """n valid non-special ids. a function of (tokenizer, n, seed) only, so every runtime gets the same"""
    special = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    ids = [i for i in range(tokenizer.vocab_size) if i not in special]
    rng = random.Random(f"minivllm-{seed}-{n}")
    return [rng.choice(ids) for _ in range(n)]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()[:16]


# ---- one trial ----

def row_from_result(res) -> dict:
    """GenerationResult -> metrics. the definitions live in GenerationResult"""
    ms = lambda s: None if s is None else s * 1000
    return {
        "n_out": len(res.token_ids),
        "decode_forwards": res.decode_forwards,
        "finish_reason": res.finish_reason,
        "output_digest": digest(res.token_ids),
        "ttft_ms": ms(res.ttft),
        "prefill_tps": res.prefill_tps,
        "decode_tps": res.decode_tps,
        "tpot_ms": ms(res.tpot),
        "request_ms": ms(res.latency),
    }


def classify(row: dict, max_new: int, fixed_length: bool) -> str:
    """a fixed-length trial that came out short measured a different amount of work"""
    if fixed_length and (row["n_out"], row["decode_forwards"]) != (max_new, max_new - 1):
        return "incomplete"
    return "ok"


def measure(run, prompt_ids: list[int]) -> dict:
    """run(prompt_ids) -> GenerationResult, with memory stats around it"""
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
    row = row_from_result(run(prompt_ids))
    if cuda:
        row["resident_mib"] = resident / MIB
        row["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / MIB
        row["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
    return row


# ---- aggregation ----

def percentile(xs: list[float], q: float) -> float:
    """linear interpolation between closest ranks"""
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(trials: list[dict]) -> dict:
    """
    each metric was computed inside its own trial, only then are trials combined
    errors and incomplete trials are counted, never averaged in
    """
    ok = [t for t in trials if t["status"] == "ok"]
    out = {
        "n_trials": len(trials),
        "n_valid": len(ok),
        "n_error": sum(t["status"] == "error" for t in trials),
        "n_incomplete": sum(t["status"] == "incomplete" for t in trials),
        # greedy on the same ids should give one distinct output
        "n_distinct_outputs": len({t["output_digest"] for t in ok}),
        "metrics": {},
    }
    for m in METRICS:
        xs = [t[m] for t in ok if t.get(m) is not None]
        out["metrics"][m] = {
            "n": len(xs), "median": percentile(xs, 0.5), "min": min(xs),
            "p25": percentile(xs, 0.25), "p75": percentile(xs, 0.75), "max": max(xs),
        } if xs else None
    return out


# ---- provenance ----

def _sh(*cmd) -> str | None:
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_telemetry() -> dict | None:
    """a snapshot between trials, never during one. None when nvidia-smi is unavailable"""
    keys = ["pstate", "power.draw", "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem",
            "temperature.gpu", "clocks_event_reasons.active", "memory.used"]
    out = _sh("nvidia-smi", f"--query-gpu={','.join(keys)}", "--format=csv,noheader")
    return dict(zip(keys, out.splitlines()[0].split(", "))) if out else None


def _ac_online() -> bool | None:
    for supply in Path("/sys/class/power_supply").glob("*"):
        try:
            if (supply / "type").read_text().strip() == "Mains":
                return (supply / "online").read_text().strip() == "1"
        except OSError:
            pass
    return None


def _source_digest() -> str | None:
    """fingerprint of uncommitted code: the tracked diff plus every untracked source file"""
    diff = _sh("git", "diff", "HEAD", "--", "minivllm", "benchmarks")
    new = _sh("git", "ls-files", "--others", "--exclude-standard", "--", "minivllm", "benchmarks")
    if diff is None or new is None:
        return None
    h = hashlib.sha256(diff.encode())
    for f in sorted(new.splitlines()):
        h.update(f.encode() + (REPO / f).read_bytes())
    return h.hexdigest()[:16]


def model_revision(model_dir: str) -> str | None:
    """commit hash that `hf download --local-dir` leaves behind"""
    try:
        return next((Path(model_dir) / ".cache/huggingface/download").glob("*.safetensors.metadata")
                    ).read_text().split()[0]
    except (StopIteration, OSError, IndexError):
        return None


def provenance(model_dir: str) -> dict:
    import transformers
    try:
        import triton
        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    status = _sh("git", "status", "--porcelain")
    return {
        "command": [Path(sys.executable).name] + sys.argv,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_revision": _sh("git", "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "source_digest": _source_digest(),
        "model_revision": model_revision(model_dir),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "triton": triton_version,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "driver": _sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "power_profile": _sh("powerprofilesctl", "get"),
        "ac_online": _ac_online(),
        "loadavg": os.getloadavg(),
        "env_overrides": {k: v for k, v in sorted(os.environ.items())
                          if k.startswith(("MINIVLLM_", "PYTORCH_", "CUDA_"))},
    }


# ---- result files ----

class Recorder:
    """
    run.json      config + provenance
    prompts.json  exact ids per length
    trials.jsonl  one line per timed trial, appended as it happens
    warmups.jsonl same shape, kept apart so nothing can average them in
    summary.json  rewritten after every finished case
    """

    def __init__(self, out_dir, run: dict, prompts: dict[int, list[int]]):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.summaries = []
        self._write("run.json", run)
        self._write("prompts.json", {n: {"digest": digest(ids), "ids": ids} for n, ids in prompts.items()}, None)

    def _write(self, name, obj, indent=2):
        # allow_nan=False: NaN and Infinity are not JSON
        text = json.dumps(obj, indent=indent, allow_nan=False)
        tmp = self.dir / (name + ".tmp")
        tmp.write_text(text + "\n")
        tmp.replace(self.dir / name)

    def trial(self, row: dict, warmup: bool = False):
        with open(self.dir / ("warmups.jsonl" if warmup else "trials.jsonl"), "a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    def case(self, summary: dict):
        self.summaries.append(summary)
        self._write("summary.json", self.summaries)


# ---- the sweep ----

def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_cases(label: dict, build, prompts: dict[int, list[int]], max_new: int, fixed_length: bool,
              warmups: int, repeats: int, recorder: Recorder) -> list[dict]:
    """
    build() -> run(prompt_ids) -> GenerationResult

    a trial that raises may leave memory or state behind, so the runtime is rebuilt and
    warmed up again before the next one. a second error gives up on that length only
    """
    summaries = []
    run = None

    def attempt(n, kind, i):
        nonlocal run
        row = {**label, "prompt_len": n, "kind": kind, "trial": i}
        try:
            if run is None:
                run = build()
                free_cuda() # loading leftovers would show up as reserved memory
            row |= measure(run, prompts[n])
            row["status"] = classify(row, max_new, fixed_length)
        except MislabeledRun:
            raise
        except Exception as e:
            row |= {"status": "error", "error": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"}
            if not isinstance(e, torch.cuda.OutOfMemoryError):
                traceback.print_exc()
        if row["status"] == "error":
            # outside the except block: the traceback keeps the failed tensors alive
            run = None
            free_cuda()
        recorder.trial(row, warmup=kind == "warmup")
        return row

    def warm(n):
        return all(attempt(n, "warmup", i)["status"] != "error" for i in range(warmups))

    for n in prompts:
        trials, before = [], None
        ready = warm(n)
        if ready:
            before = gpu_telemetry()
            for i in range(repeats):
                trials.append(attempt(n, "timed", i))
                if trials[-1]["status"] == "error":
                    if sum(t["status"] == "error" for t in trials) > 1 or not warm(n):
                        break
        s = {**label, "prompt_len": n, "warmup_failed": not ready, **summarize(trials),
             "telemetry_before": before, "telemetry_after": gpu_telemetry()}
        recorder.case(s)
        summaries.append(s)
        print_row(s)
    run = None
    free_cuda()
    return summaries


def finish(recorder: Recorder, summaries: list[dict], repeats: int):
    """last call of a benchmark. exits nonzero unless every case got all its valid trials"""
    print(f"\nresults: {recorder.dir}")
    short = [f"{s['runtime']} {s['backend']} {s['prompt_len']}: {s['n_valid']}/{repeats} valid"
             for s in summaries if s["n_valid"] < repeats]
    if short:
        raise SystemExit("baseline incomplete\n  " + "\n  ".join(short))


HEADER = (f"{'runtime':>9} {'backend':>7} {'input':>6} {'valid':>6} {'TTFT ms':>9} {'decode/s':>9} "
          f"{'TPOT ms':>8} {'request ms':>11} {'peak MiB alloc/reserved':>24}")


def print_header():
    print("\nmedians over valid timed trials\n" + HEADER + "\n" + "-" * len(HEADER), flush=True)


def print_row(s: dict):
    def med(m, spec):
        v = s["metrics"][m]
        return "N/A" if v is None else format(v["median"], spec)
    note = f"  errors={s['n_error']} incomplete={s['n_incomplete']}" if s["n_error"] or s["n_incomplete"] else ""
    note += "  WARMUP FAILED" if s["warmup_failed"] else ""
    peak = f"{med('peak_alloc_mib', '.0f')} / {med('peak_reserved_mib', '.0f')}"
    print(f"{s['runtime']:>9} {s['backend']:>7} {s['prompt_len']:>6} {s['n_valid']:>3}/{s['n_trials']:<2} "
          f"{med('ttft_ms', '.2f'):>9} {med('decode_tps', '.1f'):>9} {med('tpot_ms', '.3f'):>8} "
          f"{med('request_ms', '.1f'):>11} {peak:>24}{note}", flush=True)


# ---- cli shared by both benchmarks ----

def add_common_args(ap: argparse.ArgumentParser):
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--fixed-length", action="store_true",
                    help="ignore eos, so every trial does the same number of decode forwards")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmups", type=int, default=1, help="untimed runs before each length")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per length")
    ap.add_argument("--out-dir", default=None, help="default: benchmarks/results/<timestamp>")


def parse_args(ap: argparse.ArgumentParser) -> argparse.Namespace:
    args = ap.parse_args()
    if min(args.lengths) < 1 or args.max_new_tokens < 1 or args.repeats < 1 or args.warmups < 0:
        ap.error("lengths, max-new-tokens and repeats must be positive, warmups not negative")
    args.lengths = list(dict.fromkeys(args.lengths))
    return args


def results_dir(args, runtime: str) -> Path:
    if args.out_dir:
        return Path(args.out_dir)
    return REPO / "benchmarks/results" / f"{time.strftime('%Y%m%d-%H%M%S')}-{runtime}"


@contextlib.contextmanager
def ignore_eos(engine):
    """benchmark only: sampled eos ids are kept as ordinary output. restored even if a trial raises"""
    saved = engine.eos_ids
    engine.eos_ids = set()
    try:
        yield
    finally:
        engine.eos_ids = saved
