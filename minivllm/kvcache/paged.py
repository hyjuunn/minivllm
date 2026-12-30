"""
kvcache/paged.py - KV cache carved into fixed-size blocks

BlockAllocator hands out physical block ids
BlockManager   grows / releases the block table of each sequence (cpu only)
PagedKVCache   the k/v tensors. follows the block tables in ForwardBatch

TODO
- engine wiring + reserving blocks at admission, grow() can run out mid-decode
- attention that reads blocks in place. update() gathers a dense copy every step
- prefix caching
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
        """
        record k,v [B, KVH, T, D] for this step and return the cache rows 0..max_seq_len
        block_tables [B, N] maps logical block -> physical block, positions [B, T] picks the token
        """
        tables, positions, max_seq_len = batch.block_tables, batch.positions, batch.max_seq_len
        capacity = tables.shape[1] * self.block_size
        assert max_seq_len <= capacity, f"block table too short: {max_seq_len} > {capacity}"

        # write: position -> (physical block, offset inside it), both [B, T]
        blocks = tables.gather(1, positions // self.block_size)
        offsets = positions % self.block_size
        self.k[layer][blocks, offsets] = k.transpose(1, 2)
        self.v[layer][blocks, offsets] = v.transpose(1, 2)

        # read: [B, N, block_size, KVH, D] -> [B, N * block_size, KVH, D] -> [B, KVH, S, D]
        # table padding points at someone else's block. padding_mask hides those rows
        k_all = self.k[layer][tables].flatten(1, 2)[:, :max_seq_len]
        v_all = self.v[layer][tables].flatten(1, 2)[:, :max_seq_len]
        return k_all.transpose(1, 2), v_all.transpose(1, 2)

    def memory_bytes(self) -> int:
        """memory taken by the whole block pool"""
        return self.k.numel() * self.k.element_size() * 2
