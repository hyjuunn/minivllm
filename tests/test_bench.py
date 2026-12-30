"""
tests/test_bench.py - the benchmark must not flatter or mislabel anything

cpu only, no model

run:
  pytest tests/test_bench.py -v
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import bench_common as bc
import bench_hf
import bench_sweep
import compare_hf_logits as cmp
from minivllm import EngineConfig, GenerationResult
from minivllm.attention.backend import get_attention_backend
from minivllm.kvcache.simple import SimpleKVCache


def _result(prefill=0.1, decode=1.0, n_out=4, forwards=3):
    return GenerationResult(text="", token_ids=list(range(n_out)), prompt_len=8, prefill_time=prefill,
                            decode_time=decode, decode_forwards=forwards, finish_reason="length")


def _trial(status="ok", **kw):
    return {**bc.row_from_result(_result(**kw)), "status": status}


# ---- aggregation ----

def test_percentiles():
    xs = [4, 1, 3, 2]
    assert [bc.percentile(xs, q) for q in (0, 0.25, 0.5, 0.75, 1)] == [1, 1.75, 2.5, 3.25, 4]
    assert bc.percentile([7], 0.25) == 7


def test_summary_never_mixes_trials():
    # the fastest prefill and the fastest decode are different trials. min + min never happened
    trials = [_trial(prefill=0.1, decode=3.0), _trial(prefill=0.3, decode=1.0), _trial(prefill=0.2, decode=2.5),
              _trial("incomplete", prefill=0.001, decode=0.001, n_out=1, forwards=0),
              {"status": "error", "error": "boom"}]
    s = bc.summarize(trials)
    assert (s["n_trials"], s["n_valid"], s["n_error"], s["n_incomplete"]) == (5, 3, 1, 1)
    request = s["metrics"]["request_ms"]
    assert request["min"] == pytest.approx(1300) and request["median"] == pytest.approx(2700)
    assert s["metrics"]["ttft_ms"]["min"] == pytest.approx(100), "an incomplete trial got averaged in"
    assert s["metrics"]["decode_tps"]["median"] == pytest.approx(3 / 2.5)


def test_undefined_metrics_are_null_not_nan(tmp_path, capsys):
    s = bc.summarize([_trial(decode=0.0, n_out=1, forwards=0)])
    assert s["metrics"]["decode_tps"] is None and s["metrics"]["tpot_ms"] is None
    bc.print_row({"runtime": "r", "backend": "b", "prompt_len": 8, "warmup_failed": False, **s})
    assert "N/A" in capsys.readouterr().out

    rec = bc.Recorder(tmp_path / "r", {}, {})
    rec.case(s)

    def refuse(c):
        raise AssertionError(f"{c} is not JSON")
    json.loads((tmp_path / "r/summary.json").read_text(), parse_constant=refuse)
    with pytest.raises(ValueError):
        rec.trial({"x": float("nan")})


def test_short_fixed_length_run_is_incomplete():
    full, short = _trial(n_out=128, forwards=127), _trial(n_out=90, forwards=90)
    assert bc.classify(full, 128, True) == "ok"
    assert bc.classify(short, 128, True) == "incomplete"
    assert bc.classify(short, 128, False) == "ok", "a natural eos is fine outside fixed-length runs"


# ---- prompts ----

class _Tok:
    vocab_size = 100
    all_special_ids = [3, 100]

    def get_added_vocab(self):
        return {"<x>": 7, "<|im_end|>": 100}


def test_prompts_are_reproducible_and_valid():
    a = bc.make_prompt_ids(_Tok(), 500, 42)
    assert a == bc.make_prompt_ids(_Tok(), 500, 42) and len(a) == 500
    assert a != bc.make_prompt_ids(_Tok(), 500, 43)
    assert not {3, 7} & set(a) and max(a) < 100


# ---- the sweep ----

def _sweep(tmp_path, script, warmups=1, repeats=4):
    """script(call_index) -> GenerationResult or raises. returns (builds, summaries, dir)"""
    builds, calls = [], iter(range(10_000))

    def build():
        builds.append(1)
        return lambda ids: script(next(calls))
    prompts = {8: [1] * 8, 16: [1] * 16}
    rec = bc.Recorder(tmp_path / "r", {}, prompts)
    out = bc.run_cases({"runtime": "t", "backend": "b"}, build, prompts, 4, True, warmups, repeats, rec)
    return len(builds), out, tmp_path / "r"


def _lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_warmups_stay_out_of_the_trials(tmp_path):
    builds, out, d = _sweep(tmp_path, lambda i: _result(), warmups=2, repeats=3)
    assert builds == 1 and [s["n_trials"] for s in out] == [3, 3]
    assert len(_lines(d / "trials.jsonl")) == 6 and len(_lines(d / "warmups.jsonl")) == 4


def test_error_rebuilds_rewarms_and_continues(tmp_path):
    def script(i):
        if i == 2:  # warmup, ok, boom
            raise torch.cuda.OutOfMemoryError("fake")
        return _result()
    builds, out, d = _sweep(tmp_path, script)
    assert builds == 2
    assert (out[0]["n_valid"], out[0]["n_error"]) == (3, 1) and out[1]["n_valid"] == 4
    assert len(_lines(d / "warmups.jsonl")) == 3, "a rebuilt runtime was timed cold"


def test_broken_length_does_not_stop_the_next(tmp_path, capsys):
    def script(i):
        if i == 0:
            raise RuntimeError("warmup dies")
        return _result()
    _, out, d = _sweep(tmp_path, script)
    assert out[0]["warmup_failed"] and out[0]["n_valid"] == 0 and out[1]["n_valid"] == 4
    assert len(json.loads((d / "summary.json").read_text())) == 2


def _case(n, **kw):
    return {"runtime": "t", "backend": "b", "prompt_len": n, "warmup_failed": False, "n_valid": 4, **kw}


@pytest.mark.parametrize("bad", [
    {"n_valid": 3},                             # an error or an incomplete trial
    {"n_valid": 0, "warmup_failed": True},
])
@pytest.mark.parametrize("bench", [bench_sweep, bench_hf])
def test_exit_status(tmp_path, monkeypatch, capsys, bench, bad):
    """both benchmarks fail unless every length got all its valid trials"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.AutoTokenizer, "from_pretrained", lambda _: _Tok())
    monkeypatch.setattr(bc, "provenance", lambda _: {})

    def main(name, cases):
        monkeypatch.setattr(bc, "run_cases", lambda *a: cases)
        monkeypatch.setattr(sys, "argv", ["x", "--model", "m", "--lengths", "8", "16", "--repeats", "4",
                                          "--out-dir", str(tmp_path / name)])
        bench.main()

    main("good", [_case(8), _case(16)])
    with pytest.raises(SystemExit) as e:
        main("bad", [_case(8, **bad), _case(16)])
    assert e.value.code not in (0, None)
    assert "results:" in capsys.readouterr().out.splitlines()[-1], "say where the partial results are"


# ---- logits criteria ----

def _forced(noise, steps=4, vocab=50):
    """(top-1 ids, logits per position) shaped like forced_hf / forced_mini output"""
    ref = torch.randn(steps, vocab, generator=torch.Generator().manual_seed(0))
    got = ref + noise * torch.randn(steps, vocab, generator=torch.Generator().manual_seed(1))
    return got.argmax(-1).tolist(), dict(enumerate(got))


def _results(fp32=1e-5, mini=0.05, hf=0.05):
    ref = _forced(0)
    pairs = {"miniVLLM FP32": (_forced(fp32), ref), "miniVLLM BF16": (_forced(mini), ref),
             "HF BF16": (_forced(hf), ref), "BF16 mini-HF": (_forced(mini), _forced(hf))}
    return {name: {128: cmp.compare(*p)} for name, p in pairs.items()}


def test_logits_within_tolerance_pass():
    assert cmp.failures(_results()) == []
    # bf16 noise may flip a near tie. that alone is not an error
    r = _results()
    r["miniVLLM BF16"][128]["top1_agree"] = 0.9
    assert cmp.failures(r) == []


def test_logits_out_of_tolerance_fail():
    assert "FP32" in cmp.failures(_results(fp32=1e-2))[0]
    assert "BF16" in cmp.failures(_results(mini=0.25))[0]
    # the same absolute error is fine when HF's own bf16 is that far off too
    assert cmp.failures(_results(mini=0.25, hf=0.25)) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("name", ["miniVLLM FP32", "miniVLLM BF16", "HF BF16"])
def test_non_finite_logits_fail(name, bad):
    got = _forced(0.05)
    got[1][2][7] = bad
    r = _results()
    r[name][128] = cmp.compare(got, _forced(0))
    assert any(name in f and "NaN or Inf" in f for f in cmp.failures(r))
    json.dumps(r, allow_nan=False)  # the report must still be writable


def test_non_finite_reference_fails():
    ref = _forced(0)
    ref[1][0][0] = float("nan")
    assert not cmp.compare(_forced(0), ref)["finite"]


# ---- overrides ----

def test_ignore_eos_is_restored():
    e = SimpleNamespace(eos_ids={5})
    with bc.ignore_eos(e):
        assert e.eos_ids == set()
    with pytest.raises(RuntimeError):
        with bc.ignore_eos(e):
            raise RuntimeError
    assert e.eos_ids == {5}


def test_fixed_length_runner_keeps_eos_ids_then_ordinary_requests_stop():
    from test_engine_cpu import A, B, EOS, P, _engine, _greedy
    e = _engine({P: A, A: B, B: EOS, EOS: A})
    r = bench_sweep.make_runner(e, 6, fixed_length=True)([P])
    assert r.token_ids == [A, B, EOS, A, B, EOS] and r.decode_forwards == 5
    r = e.generate([P], _greedy(6))
    assert r.token_ids == [A, B] and r.finish_reason == "stop"


def _live(backend="sdpa", dtype=torch.float32, slots=1):
    """just the parts of an engine that check_labels reads"""
    return SimpleNamespace(backend=get_attention_backend(backend), model=torch.nn.Linear(2, 2, dtype=dtype),
                           cache=SimpleKVCache(1, slots, 1, 32, 2, dtype, "cpu"))


def test_labels_match_what_is_loaded(monkeypatch):
    monkeypatch.delenv("MINIVLLM_ATTENTION_BACKEND", raising=False)
    want = ("sdpa", "reference", "float32", 1, 32)
    got = bench_sweep.check_labels(_live(), *want)
    assert got["attention_backend"] == "SDPAAttentionBackend" and got["slots"] == 1
    for wrong in (_live(dtype=torch.bfloat16), _live(slots=8)):
        with pytest.raises(bc.MislabeledRun):
            bench_sweep.check_labels(wrong, *want)
    with pytest.raises(bc.MislabeledRun, match="rmsnorm"):
        bench_sweep.check_labels(_live(), "sdpa", "triton", "float32", 1, 32)


def test_backend_env_override_is_caught(monkeypatch):
    monkeypatch.setenv("MINIVLLM_ATTENTION_BACKEND", "naive")
    live = _live("sdpa")    # asked for sdpa, the env var wins
    with pytest.raises(bc.MislabeledRun, match="attention_backend"):
        bench_sweep.check_labels(live, "sdpa", "reference", "float32", 1, 32)
    assert bc.provenance("none")["env_overrides"]["MINIVLLM_ATTENTION_BACKEND"] == "naive"


def test_mislabeled_run_aborts_the_sweep(tmp_path):
    def build():
        raise bc.MislabeledRun("nope")
    rec = bc.Recorder(tmp_path / "r", {}, {8: [1]})
    with pytest.raises(bc.MislabeledRun):
        bc.run_cases({"runtime": "t", "backend": "b"}, build, {8: [1]}, 4, True, 1, 1, rec)


def test_paged_flag_fails_clearly():
    with pytest.raises(ValueError, match="not wired"):
        EngineConfig(model_dir="none", kv_cache="paged")
