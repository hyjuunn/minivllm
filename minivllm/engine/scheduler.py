"""
engine/scheduler.py

prefill-first: waiting seq gets a free kv cache slot and is
prefilled alone
otherwise, every running seq decodes together
"""
from dataclasses import dataclass
from collections import deque

from minivllm.engine.sequence import Sequence, SeqStatus


@dataclass
class SchedulerOutput:
    is_prefill: bool
    seqs: list[Sequence]


class Scheduler:
    def __init__(self, max_batch_size: int = 8):
        self.free_slots: list[int] = list(range(max_batch_size))
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.max_batch_size = max_batch_size

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput | None:
        """decide sequence list to run this step"""
        if self.waiting and self.free_slots:
            # pop front from waiting
            seq = self.waiting.popleft()
            # assign slot
            seq.slot = self.free_slots.pop()
            # add to running
            self.running.append(seq)
            seq.status = SeqStatus.RUNNING
            return SchedulerOutput(is_prefill=True, seqs=[seq])
        
        elif self.running:
            return SchedulerOutput(is_prefill=False, seqs=list(self.running))
        
        return None 

    def finish(self, seq: Sequence, reason: str):
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        # remove from running
        self.running.remove(seq)
        # recover free slot
        self.free_slots.append(seq.slot)
        seq.slot = None

    def abort(self, seq: Sequence):
        if seq.status == SeqStatus.WAITING:
            self.waiting.remove(seq)
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "aborted"
        elif seq.status == SeqStatus.RUNNING:
            self.finish(seq, reason="aborted")

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)
    
