"""
tests/test_paged.py - PagedKVCache must be indistinguishable from SimpleKVCache

the block bookkeeping and cache tests run on cpu without a model
the last test drives the real model and needs MINIVLLM_TEST_MODEL

run:
  export MINIVLLM_TEST_MODEL=./qwen2.5-0.5b
  pytest tests/test_paged.py -v
"""
import gc
import os
import random
from dataclasses import replace

import pytest
import torch

from minivllm.attention import get_attention_backend
from minivllm.engine.forward_batch import ForwardBatch
from minivllm.engine.sequence import Sequence
from minivllm.kvcache.paged import BlockAllocator, BlockManager, PagedKVCache
from minivllm.kvcache.simple import SimpleKVCache
from minivllm.sampling.sampler import SamplingParams

MODEL_DIR = os.environ.get("MINIVLLM_TEST_MODEL")

BLOCK = 16
# stale data left in the pool. big enough that reading one such row wrecks the output
POISON = 1e3


def _seq(n):
    return Sequence(list(range(n)), SamplingParams())


def _shuffled_manager(num_blocks, seed=0):
    """hand out blocks in random order, so tables are neither contiguous nor sorted"""
    m = BlockManager(num_blocks, BLOCK)
    random.Random(seed).shuffle(m.allocator.free_blocks)
    return m


def _with_tables(batch, seqs, device):
    n = max(len(s.block_table) for s in seqs)
    tables = [s.block_table + [0] * (n - len(s.block_table)) for s in seqs]
    return replace(batch, block_tables=torch.tensor(tables, device=device))


def _paged(n_layers, kvh, d, num_blocks, dtype, device):
    cache = PagedKVCache(n_layers, kvh, d, num_blocks, BLOCK, dtype, device)
    cache.k.fill_(POISON)
    cache.v.fill_(POISON)
    return cache


# ---- block bookkeeping ----

def test_allocator_is_all_or_nothing():
    a = BlockAllocator(4)
    got = a.allocate(3)
    assert len(set(got)) == 3
    with pytest.raises(ValueError):
        a.allocate(2)
    assert len(a.free_blocks) == 1, "a failed allocate took blocks anyway"
    a.free(got)
    assert sorted(a.allocate(4)) == [0, 1, 2, 3]


@pytest.mark.parametrize("n,blocks", [(1, 1), (15, 1), (16, 1), (17, 2), (31, 2), (32, 2), (33, 3)])
def test_blocks_needed_at_boundaries(n, blocks):
    assert BlockManager(8, BLOCK).blocks_needed(_seq(n)) == blocks


def test_grow_keeps_order_and_release_returns_every_block():
    m = _shuffled_manager(6)
    a, b = _seq(16), _seq(1)
    m.grow(a)
    m.grow(b)
    first = list(a.block_table)
    a.append_token(0)
    m.grow(a)
    assert a.block_table[:1] == first and len(a.block_table) == 2
    assert not set(a.block_table) & set(b.block_table), "two sequences share a block"

    m.release(a)
    m.release(a)
    m.release(b)
    assert sorted(m.allocator.free_blocks) == list(range(6))


# ---- cache on random k/v ----

@pytest.mark.parametrize("lens", [[15], [16], [17], [15, 16, 17], [31, 33, 1], [32, 5, 48]])
@pytest.mark.parametrize("backend", ["naive", "sdpa"])
def test_attention_matches_simple(backend, lens):
    """prefill each sequence, then decode them together across block boundaries"""
    H, KVH, D, STEPS = 4, 2, 8, 20
    gen = torch.Generator().manual_seed(0)
    rand = lambda b, h, t: torch.randn(b, h, t, D, generator=gen)

    attn = get_attention_backend(backend)
    simple = SimpleKVCache(1, len(lens), KVH, 128, D, torch.float32, "cpu")
    paged = _paged(1, KVH, D, 32, torch.float32, "cpu")
    manager = _shuffled_manager(32)
    seqs = [_seq(n) for n in lens]

    def check(batch, members, what):
        for s in members:
            manager.grow(s)
        T = batch.positions.shape[1]
        q, k, v = rand(len(members), H, T), rand(len(members), KVH, T), rand(len(members), KVH, T)
        want = attn.forward(q, k, v, simple, 0, batch)
        got = attn.forward(q, k, v, paged, 0, _with_tables(batch, members, "cpu"))
        assert torch.allclose(got, want, atol=1e-5), f"{what}: diff {(got - want).abs().max():.2e}"

    for slot, s in enumerate(seqs):
        check(ForwardBatch.for_prefill(s.total_len, slot, "cpu"), [s], f"prefill {slot}")
    for step in range(STEPS):
        for s in seqs:
            s.append_token(0)
        batch = ForwardBatch.for_decode([s.total_len - 1 for s in seqs], list(range(len(seqs))), "cpu")
        check(batch, seqs, f"decode step {step}")


def test_write_touches_only_its_own_rows():
    cache = _paged(2, 2, 8, 6, torch.float32, "cpu")
    s = _seq(17)
    s.block_table = [4, 1]
    batch = _with_tables(ForwardBatch.for_prefill(17, 0, "cpu"), [s], "cpu")
    ones = torch.ones(1, 2, 17, 8)
    cache.update(1, batch, ones, ones)

    want = torch.full_like(cache.k, POISON)
    want[1, 4] = 1
    want[1, 1, 0] = 1
    assert torch.equal(cache.k, want) and torch.equal(cache.v, want)


def test_short_block_table_is_rejected():
    cache = _paged(1, 2, 8, 6, torch.float32, "cpu")
    s = _seq(17)
    s.block_table = [4]
    batch = _with_tables(ForwardBatch.for_prefill(17, 0, "cpu"), [s], "cpu")
    x = torch.zeros(1, 2, 17, 8)
    with pytest.raises(AssertionError, match="block table too short"):
        cache.update(0, batch, x, x)


# ---- real model ----

@pytest.mark.skipif(MODEL_DIR is None, reason="MINIVLLM_TEST_MODEL=<model path> setup needed")
@pytest.mark.parametrize("backend", ["naive", "sdpa"])
def test_model_logits_match_simple(backend):
    from minivllm import EngineConfig, LLMEngine
    engine = LLMEngine(EngineConfig(model_dir=MODEL_DIR, dtype="float32",
                                    attention_backend=backend, max_len=64, max_batch_size=3))
    try:
        c, dev = engine.model_cfg, engine.device
        paged = _paged(c.n_layers, c.n_kv_heads, c.head_dim, 12, engine.dtype, dev)
        manager = _shuffled_manager(12)
        text = engine.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 5)
        seqs = [Sequence(text[:n], SamplingParams()) for n in (15, 16, 30)]

        def logits(ids, batch, members):
            for s in members:
                manager.grow(s)
            want = engine.model(ids, batch, engine.cache)
            got = engine.model(ids, _with_tables(batch, members, dev), paged)
            want, got = (engine.model.compute_logits(h[:, -1]) for h in (want, got))
            diff = (got - want).abs().max().item()
            assert diff < 1e-3, f"[{backend}] logit diff {diff:.2e}"
            assert torch.equal(got.argmax(-1), want.argmax(-1))
            return want.argmax(-1).tolist()

        with torch.inference_mode():
            for slot, s in enumerate(seqs):
                ids = torch.tensor([s.prompt_token_ids], device=dev)
                s.append_token(logits(ids, ForwardBatch.for_prefill(ids.shape[1], slot, dev), [s])[0])
            for _ in range(20):
                ids = torch.tensor([[s.last_token] for s in seqs], device=dev)
                batch = ForwardBatch.for_decode([s.total_len - 1 for s in seqs], [0, 1, 2], dev)
                for s, tok in zip(seqs, logits(ids, batch, seqs)):
                    s.append_token(tok)
    finally:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
