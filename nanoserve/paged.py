"""Paged KV-cache: the memory-management idea at the heart of vLLM.

The problem (Phase 2's contiguous cache): every sequence reserves one slab big
enough for its longest possible length. A request allowed 1,024 new tokens that
stops after 40 leaves the rest of its slab reserved but unused. With many
sequences in flight, most of the KV memory is reserved-but-empty, and that caps
the batch size.

The fix borrows virtual memory from operating systems:

* GPU KV memory is one pool of fixed-size **blocks** (pages), each holding
  ``block_size`` tokens' keys and values for every layer.
* Each sequence has a **block table**: a list mapping its logical block i
  (tokens i*block_size .. (i+1)*block_size - 1) to some physical block in the
  pool. Physical blocks need not be adjacent or in order.
* Blocks are handed out **on demand** as a sequence grows, and returned to the
  free list the moment it finishes. The most a sequence can waste is the unused
  tail of its last block, under one block.

Writing a token's K/V goes through a **slot mapping**: token at position p of a
sequence goes to slot ``block_table[p // block_size] * block_size + p % block_size``.

Reading for attention (this file's PyTorch reference version) gathers each
sequence's blocks into a padded [B, K, S, D] tensor and masks the padding.
vLLM's CUDA kernel reads the blocks in place instead of copying them; a Triton
version of that is a Phase 5 candidate, and it will be tested against this one.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch

from nanoserve.config import ModelConfig


class OutOfBlocks(RuntimeError):
    """The pool has no free blocks. Phase 4's scheduler answers this by preempting."""


class BlockAllocator:
    """A free list of physical block ids."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = deque(range(num_blocks))

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks(f"all {self.num_blocks} KV blocks are in use")
        return self._free.popleft()

    def free(self, blocks: list[int]) -> None:
        self._free.extend(blocks)

    @property
    def num_free(self) -> int:
        return len(self._free)


@dataclass
class _BatchMeta:
    """Per-forward-pass indexing, built once by prepare() and shared by every layer."""

    positions: torch.Tensor  # [B, T] absolute positions (padding rows clamped)
    mask: torch.Tensor  # [B, 1, T, S] additive
    block_tables: torch.Tensor  # [B, max_blocks] physical block ids (padded with 0)
    write_rows: torch.Tensor  # [N] indices into the flattened [B*T] tokens that are real
    write_slots: torch.Tensor  # [N] destination slot of each real token
    last_token_index: torch.Tensor  # [B] index of each row's last real token


class PagedKVCache:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, device, dtype):
        self.cfg = cfg
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.device = torch.device(device)
        self.dtype = dtype
        # Block-major layout: [layer, block, slot-in-block, kv-head, dim]. One block's
        # tokens are adjacent in memory, so gathering a block is a contiguous copy.
        shape = (cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.allocator = BlockAllocator(num_blocks)
        self.block_tables: dict[int, list[int]] = {}  # seq id -> physical block ids
        self.seq_lens: dict[int, int] = {}  # seq id -> tokens stored
        self._meta: _BatchMeta | None = None

    @classmethod
    def from_memory_budget(cls, cfg: ModelConfig, budget_bytes: int, block_size: int, device, dtype):
        per_block = cls.block_bytes(cfg, block_size, dtype)
        return cls(cfg, max(1, budget_bytes // per_block), block_size, device, dtype)

    @staticmethod
    def block_bytes(cfg: ModelConfig, block_size: int, dtype) -> int:
        # K and V, all layers, all KV heads, block_size tokens.
        return 2 * cfg.num_layers * block_size * cfg.num_kv_heads * cfg.head_dim * (torch.finfo(dtype).bits // 8)

    # ------------------------------------------------------------------ bookkeeping

    def add_sequence(self, seq_id: int) -> None:
        if seq_id in self.block_tables:
            raise ValueError(f"sequence {seq_id} already exists")
        self.block_tables[seq_id] = []
        self.seq_lens[seq_id] = 0

    def free_sequence(self, seq_id: int) -> None:
        """Return all of a finished sequence's blocks to the pool at once."""
        self.allocator.free(self.block_tables.pop(seq_id))
        del self.seq_lens[seq_id]

    def blocks_needed(self, seq_id: int, n_new: int) -> int:
        """Extra blocks a sequence needs to store n_new more tokens."""
        total = math.ceil((self.seq_lens[seq_id] + n_new) / self.block_size)
        return max(0, total - len(self.block_tables[seq_id]))

    def can_append(self, seq_ids: list[int], n_new: list[int]) -> bool:
        need = sum(self.blocks_needed(s, n) for s, n in zip(seq_ids, n_new))
        return need <= self.allocator.num_free

    def _reserve(self, seq_id: int, n_new: int) -> None:
        for _ in range(self.blocks_needed(seq_id, n_new)):
            self.block_tables[seq_id].append(self.allocator.allocate())

    # ------------------------------------------------------------------ per forward pass

    def prepare(self, seq_ids: list[int], query_lens: list[int]) -> None:
        """Describe the next forward pass: row b appends query_lens[b] tokens to seq_ids[b].

        Rows can be at different lengths: a prefill of 300 tokens next to a decode
        of 1, a 20-token sequence next to a 2,000-token one. Shorter rows are padded
        to T = max(query_lens); padded tokens are never written to the cache and
        their outputs are ignored.

        Allocates any blocks the new tokens need (raises OutOfBlocks if the pool
        is exhausted; nothing is allocated in that case).
        """
        if not self.can_append(seq_ids, query_lens):
            raise OutOfBlocks(f"need more than the {self.allocator.num_free} free KV blocks")
        for s, n in zip(seq_ids, query_lens):
            self._reserve(s, n)

        B, T, bs = len(seq_ids), max(query_lens), self.block_size
        starts = [self.seq_lens[s] for s in seq_ids]
        ctx_lens = [st + n for st, n in zip(starts, query_lens)]
        max_blocks = max(len(self.block_tables[s]) for s in seq_ids)

        tables = torch.zeros(B, max_blocks, dtype=torch.long)
        positions = torch.zeros(B, T, dtype=torch.long)
        write_rows, write_slots = [], []
        for b, s in enumerate(seq_ids):
            table = self.block_tables[s]
            tables[b, : len(table)] = torch.tensor(table)
            for t in range(T):
                pos = starts[b] + min(t, query_lens[b] - 1)  # padding repeats the last real position
                positions[b, t] = pos
                if t < query_lens[b]:
                    write_rows.append(b * T + t)
                    write_slots.append(table[pos // bs] * bs + pos % bs)

        # Query (b, t) sits at positions[b, t] and may see keys 0 .. positions[b, t].
        # Keys past a sequence's own context are padding from the gather; this mask hides them too.
        S = max_blocks * bs
        key_pos = torch.arange(S)
        allowed = key_pos[None, None, :] <= positions[:, :, None]  # [B, T, S]
        mask = torch.zeros(B, 1, T, S).masked_fill(~allowed[:, None], float("-inf"))

        dev = self.device
        self._meta = _BatchMeta(
            positions=positions.to(dev),
            mask=mask.to(dev),
            block_tables=tables.to(dev),
            write_rows=torch.tensor(write_rows, dtype=torch.long, device=dev),
            write_slots=torch.tensor(write_slots, dtype=torch.long, device=dev),
            last_token_index=torch.tensor([n - 1 for n in query_lens], device=dev),
        )
        for s, c in zip(seq_ids, ctx_lens):
            self.seq_lens[s] = c

    # ------------------------------------------------------------------ the model calls these

    def begin_forward(self, B: int, T: int, start_pos: int, device):
        m = self._meta
        if m is None or m.positions.shape != (B, T):
            raise RuntimeError(f"call prepare() before a forward pass (got input {B}x{T})")
        return m.positions, m.mask

    @property
    def last_token_index(self) -> torch.Tensor:
        return self._meta.last_token_index

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, start_pos: int = 0):
        """Scatter the new K/V into their slots, then gather each row's blocks for attention.

        k, v: [B, K, T, D] for the new tokens -> returns [B, K, S, D] with S = max_blocks * block_size.
        """
        m = self._meta
        B, K, T, D = k.shape
        # Scatter: [B, K, T, D] -> [B*T, K, D], keep real tokens, write into the flat slot view.
        k_flat = k.transpose(1, 2).reshape(B * T, K, D)[m.write_rows]
        v_flat = v.transpose(1, 2).reshape(B * T, K, D)[m.write_rows]
        self.k[layer].view(-1, K, D)[m.write_slots] = k_flat
        self.v[layer].view(-1, K, D)[m.write_slots] = v_flat

        # Gather: [num_blocks, bs, K, D] indexed by [B, max_blocks] -> [B, max_blocks, bs, K, D].
        S = m.block_tables.shape[1] * self.block_size
        k_all = self.k[layer][m.block_tables].view(B, S, K, D).transpose(1, 2)
        v_all = self.v[layer][m.block_tables].view(B, S, K, D).transpose(1, 2)
        return k_all, v_all

    # ------------------------------------------------------------------ stats

    def used_tokens(self) -> int:
        return sum(self.seq_lens.values())

    def allocated_blocks(self) -> int:
        return self.num_blocks - self.allocator.num_free

    def utilization(self) -> float:
        """Fraction of allocated slots holding real tokens (1 - internal fragmentation)."""
        alloc = self.allocated_blocks() * self.block_size
        return self.used_tokens() / alloc if alloc else 1.0
