"""
kvcache/paged.py
"""

import torch


class BlockAllocator:
    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free_blocks: list[int] = list(range(num_blocks))

    def can_allocate(self, n: int) -> bool:
        return len(self.free_blocks) >= n

    def allocate(self, n: int) -> list[int]:
        if not self.can_allocate(n):
            raise ValueError(f"out of blocks: need {n}, have {len(self.free_blocks)}")
        blocks = []
        for _ in range(n):
            blocks.append(self.free_blocks.pop())
        return blocks

    def free(self, blocks: list[int]):
        self.free_blocks.extend(blocks)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)

    def blocks_needed(self, seq) -> int:
        """how many more blocks seq needs to hold total_len tokens"""
        total = (seq.total_len + self.block_size - 1) // self.block_size
        return total - len(seq.block_table)

    def can_grow(self, seq):
        return self.allocator.can_allocate(self.blocks_needed(seq))

    def grow(self, seq):
        blocks = self.allocator.allocate(self.blocks_needed(seq))
        seq.block_table.extend(blocks)

    def release(self, seq):
        self.allocator.free(seq.block_table)
        seq.block_table = []


class PagedKVCache:
    def __init__(self, n_layers, n_kv_heads, head_dim, num_blocks, block_size, dtype, device):
        shape = (n_layers, num_blocks, block_size, n_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.block_size = block_size

    def update(self, layer: int, batch, k, v):
        tables, positions = batch.block_tables, batch.positions

        #write
        blocks = tables.gather(1, )
