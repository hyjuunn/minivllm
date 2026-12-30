"""
engine_loop.py - engine loop to run LLMEngine in a separate thread
"""

import asyncio
import queue
import threading
import traceback

from minivllm.engine.llm_engine import LLMEngine


class EngineLoop:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, prompt_ids, params) -> asyncio.Queue:
        outbox = asyncio.Queue()
        loop = asyncio.get_running_loop()
        self.inbox.put(("add", prompt_ids, params, outbox, loop))
        return outbox

    def abort(self, outbox):
        self.inbox.put(("abort", outbox))

    def _send(self, outbox, loop, msg):
        loop.call_soon_threadsafe(outbox.put_nowait, msg)

    def _admit(self, ticket, live):
        ids, params, outbox, loop = ticket
        try:
            seq = self.engine.add_request(ids, params)
        except ValueError as e:
            self._send(outbox, loop, ("error", str(e)))
            return
        live[seq.seq_id] = [seq, outbox, loop, 0]

    def _handle(self, ticket, live):
        if ticket[0] == "add":
            self._admit(ticket[1:], live)
        elif ticket[0] == "abort":
            outbox = ticket[1]
            for seq_id, entry in live.items():
                if entry[1] is outbox:
                    self.engine.abort(entry[0])
                    del live[seq_id]
                    break
    
    def _fail(self, live):
        """a step raised: tell the clients it took down, keep serving the rest"""
        # the engine finished whoever was in that forward
        dead = [entry for entry in live.values() if entry[0].is_finished]
        if not dead:
            # nobody to blame, so retrying could fail forever. drop everyone
            dead = list(live.values())
        for seq, outbox, loop, _ in dead:
            self.engine.abort(seq)
            self._send(outbox, loop, ("failed", "engine step failed"))
            del live[seq.seq_id]

    def _run(self):
        # main engine thread loop
        live = {} # seq_id -> [seq, outbox, loop, sent]

        while True:
            # if nothing to do, sleep till next ticket
            if not self.engine.has_unfinished():
                ticket = self.inbox.get()
                self._handle(ticket, live)

            # register remaining tickets
            while True:
                try:
                    ticket = self.inbox.get_nowait()
                except queue.Empty:
                    break
                self._handle(ticket, live)

            # step + distribute
            try:
                output = self.engine.step()
            except Exception:
                traceback.print_exc()
                self._fail(live)
                continue
            for seq in output:
                entry = live[seq.seq_id]
                _, outbox, loop, sent = entry

                for tok in seq.output_token_ids[sent:]:
                    self._send(outbox, loop, ("token", tok))
                entry[3] = len(seq.output_token_ids)

                if seq.is_finished:
                    self._send(outbox, loop, ("done", seq.finish_reason))
                    del live[seq.seq_id]
