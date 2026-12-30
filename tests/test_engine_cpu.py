"""
tests/test_engine_cpu.py - counters, timing and failure paths of the real engine loop

the model is a lookup table (token -> next token), everything around it is real:
admission, scheduler, step(), sampling, generate(), EngineLoop
runs on cpu without a checkpoint

run:
  pytest tests/test_engine_cpu.py -v
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from minivllm import EngineConfig, GenerationResult, LLMEngine, SamplingParams
from minivllm.engine.llm_engine import load_eos_ids
from minivllm.engine.scheduler import Scheduler

P, A, B, C, D, EOS, X = range(7)
VOCAB = 8
MAX_LEN = 32


class TableModel:
    """hidden is the input token itself, logits are one-hot at table[token]"""

    def __init__(self, table):
        self.table = table
        self.forwards = 0
        self.fail_on = None     # callable(input_ids, batch) -> bool

    def __call__(self, input_ids, batch, cache):
        self.forwards += 1
        if self.fail_on and self.fail_on(input_ids, batch):
            raise RuntimeError("injected")
        return input_ids.unsqueeze(-1)

    def compute_logits(self, hidden):
        nxt = torch.tensor([self.table[t] for t in hidden[:, 0].tolist()])
        return F.one_hot(nxt, VOCAB).float()


class LetterTokenizer:
    def decode(self, ids):
        return "".join("pabcd$xx"[i] for i in ids)


def _engine(table=None, slots=2):
    """an LLMEngine without the weight loading in __init__"""
    e = LLMEngine.__new__(LLMEngine)
    e.cfg = EngineConfig(model_dir="none", max_len=MAX_LEN, max_batch_size=slots, device="cpu")
    e.device = "cpu"
    e.tokenizer = LetterTokenizer()
    e.eos_ids = {EOS}
    e.model = TableModel(table or {P: A, A: B, B: C, C: D, D: A, X: X})
    e.cache = None
    e.scheduler = Scheduler(slots)
    return e


def _greedy(n):
    return SamplingParams(temperature=0, max_new_tokens=n)


def _assert_all_slots_work(engine):
    """nothing left behind, and every slot can still carry a request"""
    s, n = engine.scheduler, engine.cfg.max_batch_size
    assert not s.running and not s.waiting
    assert sorted(s.free_slots) == list(range(n)), f"slots leaked or duplicated: {s.free_slots}"
    engine.model.fail_on = None
    seqs = [engine.add_request([P], _greedy(3)) for _ in range(n)]
    used = set()
    while engine.has_unfinished():
        engine.step()
        used |= {q.slot for q in s.running}
    assert used == set(range(n))
    assert all(q.output_token_ids == [A, B, C] for q in seqs)


# ---- counters ----

@pytest.mark.parametrize("table,prompt_len,limit,ids,forwards,reason", [
    ({P: EOS}, 4, 8, [], 0, "stop"),
    ({P: A}, 4, 1, [A], 0, "length"),
    ({P: A, A: B, B: C, C: D}, 4, 4, [A, B, C, D], 3, "length"),
    ({P: A, A: B, B: EOS}, 4, 8, [A, B], 2, "stop"),
    ({P: A}, MAX_LEN - 1, 8, [A], 0, "length"),
    ({P: A, A: B, B: EOS}, 1, 8, [A, B], 2, "stop"),    # one-token prompt is still a prefill
], ids=["eos-on-prefill", "limit-1", "limit-4", "eos-after-2", "context-full", "one-token-prompt"])
@pytest.mark.parametrize("stream", [False, True])
def test_decode_forwards(table, prompt_len, limit, ids, forwards, reason, stream):
    e = _engine(table)
    pieces = []
    r = e.generate([P] * prompt_len, _greedy(limit), stream_cb=pieces.append if stream else None)

    assert (r.token_ids, r.decode_forwards, r.finish_reason) == (ids, forwards, reason)
    assert e.model.forwards == 1 + forwards
    if stream:
        assert "".join(pieces) == r.text
    if forwards == 0:
        assert r.decode_time == 0 and r.decode_tps is None and r.tpot is None
        assert "N/A" in r.summary()
    assert r.prefill_time > 0
    assert (r.ttft is None) == (not ids)


def test_decode_forwards_are_per_sequence():
    """another request's prefill must not count, whoever drives the loop"""
    e = _engine()
    a = e.add_request([P], _greedy(4))
    b = e.add_request([P], _greedy(2))
    r = e.generate([P], _greedy(3))     # waits for a slot first
    assert (a.decode_forwards, b.decode_forwards, r.decode_forwards) == (3, 1, 2)
    assert r.token_ids == [A, B, C]


@pytest.mark.parametrize("n", [0, -1])
def test_rejects_non_positive_limit(n):
    e = _engine()
    with pytest.raises(ValueError, match="max_new_tokens"):
        e.add_request([P], _greedy(n))
    _assert_all_slots_work(e)


# ---- timing ----

def test_stream_callback_time_is_left_out():
    e = _engine()
    nap = 0.02
    r = e.generate([P], _greedy(6), stream_cb=lambda _: time.sleep(nap))
    # 6 callbacks slept 120ms in total. the table model itself takes well under 1ms a step
    assert r.latency < 2 * nap, f"callback time leaked into the engine timing: {r.latency:.3f}s"


@pytest.mark.parametrize("limit", [1, 3])
def test_queueing_is_not_subtracted_from_decode(monkeypatch, limit):
    """streaming overhead while still waiting for a slot predates t1, so it is not decode time"""
    ticks = iter(range(10_000))
    monkeypatch.setattr("minivllm.engine.llm_engine.time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    e = _engine(slots=1)
    busy = e.add_request([P], _greedy(6))
    e.step()
    r = e.generate([P], _greedy(limit), stream_cb=lambda _: None)

    assert busy.is_finished and r.decode_forwards == limit - 1
    # the clock ticks once per reading: one step reads it once, the stall around a callback twice
    assert r.decode_time == 2 * (limit - 1), "only stalls between t1 and t2 may be subtracted"


def test_rates_follow_the_definitions():
    r = GenerationResult(text="", token_ids=[A] * 128, prompt_len=512, prefill_time=0.5,
                         decode_time=2.0, decode_forwards=127, finish_reason="length")
    assert (r.ttft, r.latency, r.prefill_tps) == (0.5, 2.5, 1024)
    assert r.decode_tps == 63.5 and r.tpot == 2.0 / 127


# ---- failures ----

def test_failed_prefill_spares_the_others():
    e = _engine(slots=2)
    ok = e.add_request([P], _greedy(4))
    bad = e.add_request([X], _greedy(4))
    waiting = e.add_request([P], _greedy(4))
    e.model.fail_on = lambda ids, _: ids[0, 0] == X

    e.step()
    with pytest.raises(RuntimeError, match="injected"):
        e.step()
    assert bad.is_finished and bad.finish_reason == "error" and bad.slot is None
    assert e.scheduler.running == [ok] and list(e.scheduler.waiting) == [waiting]

    while e.has_unfinished():
        e.step()
    assert ok.output_token_ids == waiting.output_token_ids == [A, B, C, D]
    _assert_all_slots_work(e)


def test_failed_decode_spares_the_waiting():
    e = _engine(slots=2)
    pair = [e.add_request([P], _greedy(4)) for _ in range(2)]
    waiting = e.add_request([P], _greedy(4))
    e.step()
    e.step()
    e.model.fail_on = lambda ids, _: len(ids) == 2
    with pytest.raises(RuntimeError, match="injected"):
        e.step()
    assert all(s.finish_reason == "error" for s in pair)
    assert pair[0].decode_forwards == 0, "a forward that raised was counted"
    assert not e.scheduler.running and list(e.scheduler.waiting) == [waiting]

    while e.has_unfinished():
        e.step()
    assert waiting.output_token_ids == [A, B, C, D]
    _assert_all_slots_work(e)


def test_callback_error_releases_the_request():
    e = _engine()

    def boom(_):
        raise KeyError("callback")
    with pytest.raises(KeyError):
        e.generate([P], _greedy(4), stream_cb=boom)
    _assert_all_slots_work(e)


# ---- config ----

@pytest.mark.parametrize("kind", ["paged", "typo"])
def test_unsupported_cache_is_refused(kind):
    with pytest.raises(ValueError, match="kv_cache"):
        EngineConfig(model_dir="none", kv_cache=kind)


@pytest.mark.parametrize("field", ["max_batch_size", "max_len"])
@pytest.mark.parametrize("n", [0, -1])
def test_non_positive_sizes_are_refused(field, n):
    with pytest.raises(ValueError, match=field):
        EngineConfig(model_dir="none", **{field: n})


# ---- eos ----

@pytest.mark.parametrize("gen_config,want", [
    ({"eos_token_id": [5, 6]}, {5, 6}),
    ({"eos_token_id": 6}, {6}),
    ({"eos_token_id": 0}, {0}),
    ({"temperature": 0.7}, {5, 7}),     # no eos in it: tokenizer eos + <|im_end|>
    (None, {5, 7}),                     # no file
], ids=["list", "int", "id-zero", "without-eos", "no-file"])
def test_eos_ids_follow_generation_config(tmp_path, gen_config, want):
    if gen_config is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps(gen_config))
    tok = SimpleNamespace(eos_token_id=5, convert_tokens_to_ids=lambda t: 7)
    assert load_eos_ids(str(tmp_path), tok) == want


def test_stops_at_any_eos_id():
    e = _engine({P: A, A: X})
    e.eos_ids = {EOS, X}
    r = e.generate([P], _greedy(6))
    assert (r.token_ids, r.finish_reason) == ([A], "stop")


# ---- server loop ----

async def _drain(outbox):
    msgs = []
    while True:
        msgs.append(await asyncio.wait_for(outbox.get(), timeout=5))
        if msgs[-1][0] != "token":
            return msgs


def test_engine_loop_survives_a_failed_step(capsys):
    from minivllm.server.engine_loop import EngineLoop
    e = _engine(slots=2)
    e.model.fail_on = lambda ids, _: ids[0, 0] == X
    loop = EngineLoop(e)

    async def main():
        ok, bad = loop.submit([P], _greedy(4)), loop.submit([X], _greedy(4))
        loop.start()
        first = await asyncio.gather(_drain(ok), _drain(bad))
        return first + [await _drain(loop.submit([P], _greedy(2)))]

    ok, bad, later = asyncio.run(main())
    assert ok == [("token", t) for t in (A, B, C, D)] + [("done", "length")]
    assert [kind for kind, _ in bad] == ["failed"]
    assert later == [("token", A), ("token", B), ("done", "length")]
    assert loop.thread.is_alive()
    assert "injected" in capsys.readouterr().err, "the traceback should reach the server log"


def test_engine_loop_drops_everyone_when_the_scheduler_breaks(capsys):
    from minivllm.server.engine_loop import EngineLoop
    e = _engine()
    good = e.scheduler.schedule

    def broken():
        e.scheduler.schedule = good
        raise RuntimeError("scheduler")
    e.scheduler.schedule = broken
    loop = EngineLoop(e)

    async def main():
        outs = [loop.submit([P], _greedy(4)) for _ in range(3)]
        loop.start()
        return await asyncio.gather(*map(_drain, outs))

    assert all(m == [("failed", "engine step failed")] for m in asyncio.run(main()))
    _assert_all_slots_work(e)


def test_api_reports_engine_failure(monkeypatch):
    api = pytest.importorskip("minivllm.server.api")
    monkeypatch.setattr(api, "engine", SimpleNamespace(tokenizer=LetterTokenizer()))

    async def main():
        outbox = asyncio.Queue()
        outbox.put_nowait(("failed", "engine step failed"))
        with pytest.raises(api.HTTPException) as e:
            await api._complete(outbox, [P], None)
        assert e.value.status_code == 500

        # mid-stream the status line is already sent
        outbox.put_nowait(("failed", "engine step failed"))
        return [line async for line in api._stream(outbox, ("token", A))]

    lines = asyncio.run(main())
    assert json.loads(lines[-2][len("data: "):])["error"]["message"] == "engine step failed"
    assert lines[-1] == "data: [DONE]\n\n"
    assert not any('"finish_reason": "' in line for line in lines), "a broken reply claims it finished"
