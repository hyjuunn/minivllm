"""
engine/llm_engine.py - main engine

add_request() queues a new sequence
step() runs one scheduler iteration: one prefill, or one batched decode
over every running sequence
generate() is a single-req wrapper over add_request + step
"""

import json
import os
import time
from dataclasses import dataclass

import torch

from minivllm.attention import get_attention_backend
from minivllm.config import EngineConfig, ModelConfig
from minivllm.kvcache.simple import SimpleKVCache
from minivllm.loader.weights import load_model
from minivllm.sampling.sampler import SamplingParams, sample
from minivllm.engine.detokenizer import IncrementalDecoder
from minivllm.engine.forward_batch import ForwardBatch
from minivllm.engine.scheduler import Scheduler, SchedulerOutput
from minivllm.engine.sequence import Sequence


@dataclass
class GenerationResult:
    """
    t0 request submitted, t1 first sampled id on the host, t2 last sampled id on the host
    (a terminating eos counts as sampled). time spent in stream_cb is left out
    """
    text: str
    token_ids: list
    prompt_len: int
    prefill_time: float     # t1 - t0, includes sampling the first token
    decode_time: float      # t2 - t1
    decode_forwards: int    # not len(token_ids): the first token comes from prefill
    finish_reason: str

    @property
    def ttft(self) -> float | None:
        """None when prefill sampled eos: nothing visible came out"""
        return self.prefill_time if self.token_ids else None

    @property
    def latency(self) -> float:
        return self.prefill_time + self.decode_time

    @property
    def prefill_tps(self) -> float:
        return self.prompt_len / self.prefill_time

    @property
    def decode_tps(self) -> float | None:
        """decode forwards per second, None without any"""
        return self.decode_forwards / self.decode_time if self.decode_forwards else None

    @property
    def tpot(self) -> float | None:
        """seconds per decode forward, None without any"""
        return self.decode_time / self.decode_forwards if self.decode_forwards else None

    def summary(self) -> str:
        rate = f"{self.decode_tps:.1f} tok/s" if self.decode_forwards else "N/A"
        return (f"prefill {self.prompt_len} tok / {self.prefill_time:.2f}s | "
                f"decode {self.decode_forwards} fwd / {self.decode_time:.2f}s = {rate} | "
                f"{len(self.token_ids)} tok out ({self.finish_reason})")


def load_eos_ids(model_dir: str, tokenizer) -> set[int]:
    """ids that end a reply. generation_config.json decides, as in HF generate()"""
    path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(path):
        with open(path) as f:
            eos = json.load(f).get("eos_token_id")
        if eos is not None:
            return set(eos) if isinstance(eos, list) else {eos}

    # not shipped with every checkpoint: tokenizer eos, plus the chat end marker
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    return {i for i in ids if isinstance(i, int) and i >= 0}


class LLMEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.dtype = cfg.resolve_dtype(self.device)
        self.model_cfg = ModelConfig.from_pretrained(cfg.model_dir)

        # tokenizer from transformers
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir)

        self.backend = get_attention_backend(cfg.attention_backend)
        print(f"[minivllm] device={self.device} dtype={self.dtype} "
              f"backend={type(self.backend).__name__}")

        self.model = load_model(self.model_cfg, cfg, self.backend, self.device, self.dtype)

        self.eos_ids = load_eos_ids(cfg.model_dir, self.tokenizer)

        # scheduler and cache
        self.scheduler = Scheduler(cfg.max_batch_size)
        self.cache = self._new_cache(batch=cfg.max_batch_size)

    def _new_cache(self, batch: int = 1) -> SimpleKVCache:
        # TODO: PagedKVCache. EngineConfig rejects anything but "simple" until then
        c = self.model_cfg
        cache = SimpleKVCache(c.n_layers, batch, c.n_kv_heads,
                              self.cfg.max_len, c.head_dim, self.dtype, self.device)
        return cache

    def add_request(self, prompt_token_ids: list, params: SamplingParams | None = None) -> Sequence:
        """add a new request to scheduler"""
        arrival_time = time.perf_counter()
        if params is None:
            params = SamplingParams()
        if len(prompt_token_ids) == 0:
            raise ValueError("prompt_token_ids is empty")
        if len(prompt_token_ids) >= self.cfg.max_len:
            raise ValueError(f"prompt_token_ids is too long: {len(prompt_token_ids)} >= {self.cfg.max_len}")
        if params.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {params.max_new_tokens}")
        seq = Sequence(prompt_token_ids, params, arrival_time=arrival_time)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq: Sequence):
        """drop a request, waiting or running. no-op once it finished"""
        self.scheduler.abort(seq)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def _prepare_inputs(self, out: SchedulerOutput) -> tuple[torch.Tensor, ForwardBatch]:
        # Prepare the input tensors and forward batch for the model
        if out.is_prefill:
            # prefill has one sequence
            seq = out.seqs[0]
            input_ids = torch.tensor([seq.prompt_token_ids], device=self.device)
            batch = ForwardBatch.for_prefill(input_ids.shape[1], slot=seq.slot, device=self.device)
        else:
            # decode has multiple
            seqs = out.seqs
            input_ids = torch.tensor([[seq.last_token] for seq in seqs], device=self.device)
            batch = ForwardBatch.for_decode(positions=[seq.total_len - 1 for seq in seqs], 
                                            slots=[seq.slot for seq in seqs], 
                                            device=self.device)
        return input_ids, batch

    def _sample(self, seqs: list[Sequence], logits: torch.Tensor) -> list[int]:
        # for every ith sequence in seqs, cut ith row of logits and sample next with its params
        toks = []
        for i, seq in enumerate(seqs):
            toks.append(sample(logits[i:i+1], seq.params))
        return torch.cat(toks).tolist()

    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        """
        run one step of engine

        if the forward raises, the sequences in it finish with reason "error" and give
        their slots back, then the exception propagates. everyone else is untouched
        """
        # ask scheduler
        out = self.scheduler.schedule()
        # if nothing to run, return empty
        if out is None:
            return []
        try:
            # prepare inputs
            input_ids, batch = self._prepare_inputs(out)
            hidden = self.model(input_ids, batch, self.cache)
            logits = self.model.compute_logits(hidden[:, -1])
            # sample tokens
            next_toks = self._sample(out.seqs, logits)
        except BaseException: # ctrl+c must not leak slots either
            for seq in out.seqs:
                self.scheduler.finish(seq, reason="error")
            raise

        # .tolist() in _sample already waited for the gpu, so this is when the ids arrived
        now = time.perf_counter()
        for seq, tok in zip(out.seqs, next_toks):
            if out.is_prefill:
                seq.first_token_time = now
            else:
                seq.decode_forwards += 1
            seq.last_token_time = now
            # check for EOS
            if tok in self.eos_ids:
                self.scheduler.finish(seq, reason="stop")
            else:
                seq.append_token(tok)
                # if max_new_tokens is reached
                if len(seq.output_token_ids) >= seq.params.max_new_tokens:
                    self.scheduler.finish(seq, reason="length")
                # if max_len is reached (slot is full)
                elif seq.total_len >= self.cfg.max_len:
                    self.scheduler.finish(seq, reason="length")
        return out.seqs

    def generate(self, prompt_token_ids: list, params: SamplingParams, stream_cb=None) -> GenerationResult:
        # add initial req to scheduler
        seq = self.add_request(prompt_token_ids, params)
        # create incremental decoder only if stream_cb
        decoder = IncrementalDecoder(self.tokenizer) if stream_cb else None
        # count streamed tokens
        sent = 0
        # time the caller's stream_cb kept the engine waiting
        stalled = 0.0

        try:
            while not seq.is_finished:
                self.step()
                # nothing to stream while queued. first_token_time is where decode_time starts
                if decoder is None or seq.first_token_time is None:
                    continue
                t = time.perf_counter()
                for tok in seq.output_token_ids[sent:]:
                    piece = decoder.add(tok)
                    if piece:
                        stream_cb(piece)
                sent = len(seq.output_token_ids)
                # after the last token nothing is waiting on us anymore
                if not seq.is_finished:
                    stalled += time.perf_counter() - t
        finally:
            # stream_cb or a step raised
            if not seq.is_finished:
                self.abort(seq)

        if decoder is not None:
            piece = decoder.finalize()
            if piece:
                stream_cb(piece)

        # return result
        return GenerationResult(
            text=self.tokenizer.decode(seq.output_token_ids),
            token_ids=seq.output_token_ids,
            prompt_len=len(seq.prompt_token_ids),
            prefill_time=seq.first_token_time - seq.arrival_time,
            decode_time=seq.last_token_time - seq.first_token_time - stalled,
            decode_forwards=seq.decode_forwards,
            finish_reason=seq.finish_reason,
        )

    def chat(self, user_message: str, params: SamplingParams = None,
             stream_cb=None) -> GenerationResult:
        """method for chat template"""
        params = params or SamplingParams()
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            add_generation_prompt=True, tokenize=False)
        
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self.generate(ids, params, stream_cb=stream_cb)
