"""
DirectKV per-request contiguous CPU-pinned KV pool.

Each active request gets its own row in a shared pre-allocated
  [max_reqs, max_seqlen_pad, NH_kv, head_dim]  CPU-pinned bf16 tensor per layer.

Layout aligns with directkv_fwd requirements:
  K_cpu / V_cpu : [1, S_total, NH_kv, D]  (view of pool row, no copy)
  S_total must be a multiple of 64 (kernel constraint).
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_ALIGN = 64   # kernel tile size


def _pad64(n: int) -> int:
    return math.ceil(n / _ALIGN) * _ALIGN


class DirectKVRequestPool:
    """
    Shared pre-allocated CPU-pinned KV pool with per-request row assignment.

    One pool instance is created per layer. The pool shape is fixed at init:
      [max_reqs, max_seqlen_pad, NH_kv, head_dim]  CPU-pinned bf16

    Requests are assigned to rows via a free-list. The kernel can access
    any row as a [1, S_total, NH_kv, head_dim] view without any memory copy.
    """

    def __init__(
        self,
        max_reqs: int,
        max_seqlen: int,           # raw; padded up to multiple of 64 internally
        num_kv_heads: int,
        head_dim: int,
        num_layers: int,
        start_layer: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        allocate=torch.zeros,
        pin_memory: bool = True,
        zero_on_alloc: bool = True,
    ):
        # Users that zero what they read (the prefix backend clears each
        # tile's tail itself) can skip clearing whole rows on every alloc.
        self.zero_on_alloc  = zero_on_alloc
        self.max_reqs       = max_reqs
        self.max_seqlen_pad = _pad64(max_seqlen)
        self.num_kv_heads   = num_kv_heads
        self.head_dim       = head_dim
        self.num_layers     = num_layers
        self.start_layer    = start_layer
        self.dtype          = dtype

        row_bytes = self.max_seqlen_pad * num_kv_heads * head_dim * dtype.itemsize
        total_gb  = 2 * max_reqs * num_layers * row_bytes / 1024**3
        logger.info(
            f"[DirectKVPool] Allocating {max_reqs} req × {num_layers} layers × "
            f"2 (K+V) × [{self.max_seqlen_pad}, {num_kv_heads}, {head_dim}] "
            f"CPU-pinned bf16: {total_gb:.2f} GB"
        )

        # k_pool[li][row] = Tensor[max_seqlen_pad, NH_kv, D]  CPU-pinned
        shape = (max_reqs, self.max_seqlen_pad, num_kv_heads, head_dim)
        k_pool, v_pool = [], []
        try:
            for _ in range(num_layers):
                k_pool.append(allocate(shape, dtype=dtype, pin_memory=pin_memory))
                v_pool.append(allocate(shape, dtype=dtype, pin_memory=pin_memory))
        except BaseException:
            k_pool.clear()
            v_pool.clear()
            raise
        self.k_pool, self.v_pool = k_pool, v_pool
        self.bytes = int(2 * max_reqs * num_layers * row_bytes)

        # Free-list of row indices
        self._free: List[int] = list(range(max_reqs))
        self._req_to_row: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------

    def alloc(self, req_id: int) -> None:
        if req_id in self._req_to_row:
            return   # already allocated (idempotent)
        if not self._free:
            raise RuntimeError(
                f"[DirectKVPool] Out of rows (max_reqs={self.max_reqs}). "
                "Increase max_reqs or reduce --max-running-requests."
            )
        row = self._free.pop()
        self._req_to_row[req_id] = row
        # Zero out the row so stale KV from a previous request doesn't leak.
        for li in range(self.num_layers if self.zero_on_alloc else 0):
            self.k_pool[li][row].zero_()
            self.v_pool[li][row].zero_()

    def free(self, req_id: int) -> None:
        row = self._req_to_row.pop(req_id, None)
        if row is not None:
            self._free.append(row)

    # ------------------------------------------------------------------
    # Per-layer tensor access — O(1), no memory copy
    # ------------------------------------------------------------------

    def get_kv(
        self, req_id: int, layer_id: int, s_total: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (K_view, V_view) shaped [1, s_total, NH_kv, D] CPU-pinned.
        s_total must be a multiple of 64 and <= max_seqlen_pad.
        """
        row = self._req_to_row[req_id]
        li  = layer_id - self.start_layer
        K = self.k_pool[li][row, :s_total].unsqueeze(0)   # [1, s_total, NH, D]
        V = self.v_pool[li][row, :s_total].unsqueeze(0)
        return K, V

    def get_row_tensor(
        self, layer_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the full pool tensors for one layer (for CUDA graph max-shape descriptors)."""
        li = layer_id - self.start_layer
        return self.k_pool[li], self.v_pool[li]

    def row_of(self, req_id: int) -> int:
        return self._req_to_row[req_id]

    # ------------------------------------------------------------------
    # CUDA graph support: static max-shape views
    # ------------------------------------------------------------------

    def get_cuda_graph_kv(
        self, layer_id: int, max_bs: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (K, V) shaped [max_bs, max_seqlen_pad, NH_kv, D].
        Pointers are stable across decode steps — safe for TMA descriptor capture.
        """
        li = layer_id - self.start_layer
        return self.k_pool[li][:max_bs], self.v_pool[li][:max_bs]

    def __repr__(self) -> str:
        return (
            f"DirectKVRequestPool(max_reqs={self.max_reqs}, "
            f"max_seqlen_pad={self.max_seqlen_pad}, "
            f"layers={self.num_layers}, "
            f"free={len(self._free)})"
        )


class RequestRowLeases:
    """Execution rows live until the scheduler releases their request slots.

    Each assignment has its own lease object. A recycled numeric slot starts
    with an empty mapping even when it is assigned to the same execution row.
    """

    def __init__(self, rows, keep_released=False):
        self.rows = rows
        self.mappings = {}
        # keep_released: a released lease's row is parked with its mapping
        # until the next forward, so a request that comes back under a new
        # request slot keeps its row. SGLang moves a chunked prefill to a new
        # slot after every chunk; without this, each chunk reloaded all
        # earlier chunks from retained KV.
        self.keep_released = keep_released
        self.parked = []

    def bind(self, request_pool):
        alloc, free, clear = request_pool.alloc, request_pool.free, request_pool.clear
        allocated = set()

        def acquire(count):
            indices = alloc(count)
            if indices is not None:
                allocated.update(indices)
            return indices

        def release(indices):
            released = []
            for index in (indices,) if isinstance(indices, int) else indices:
                if index in allocated:
                    allocated.remove(index)
                    self.release(index)
                    released.append(index)
            return free(released)

        def reset():
            self.clear()
            allocated.clear()
            return clear()

        request_pool.alloc = acquire
        request_pool.free = release
        request_pool.clear = reset

    def prefix_to_load(self, index, slots, past):
        if index not in self.mappings:
            self.rows.alloc(index)
            self.mappings[index] = slots[:0]
        mapped = self.mappings[index]
        # cache_unfinished_req can replace duplicate slots with the radix
        # branch's canonical slots while keeping the request slot allocated.
        if len(mapped) >= past and torch.equal(mapped[:past], slots[:past]):
            return slots[:0]
        return slots[:past]

    def commit(self, index, slots):
        self.mappings[index] = slots.clone()

    def release(self, index):
        mapping = self.mappings.pop(index, None)
        row = self.rows._req_to_row.get(index)
        if self.keep_released and mapping is not None and len(mapping) and row is not None:
            del self.rows._req_to_row[index]
            self.parked.append((mapping, row))
        else:
            self.rows.free(index)

    def adopt(self, index, slots, past):
        """Give a new lease the parked row that already holds slots[:past]."""
        if index in self.mappings or past == 0:
            return False
        for i, (mapping, row) in enumerate(self.parked):
            if len(mapping) >= past and torch.equal(mapping[:past], slots[:past]):
                del self.parked[i]
                self.rows._req_to_row[index] = row
                self.mappings[index] = mapping
                return True
        return False

    def flush(self):
        """Return parked rows nobody adopted to the free list."""
        for _, row in self.parked:
            self.rows._free.append(row)
        self.parked.clear()

    def clear(self):
        for index in list(self.mappings):
            self.release(index)
        self.flush()


def load_row_prefix(row, retained, slots):
    if slots.numel():
        torch.index_select(retained, 0, slots, out=row[0, :len(slots)])


def publish_row_suffix(row, retained, slots, past):
    retained.index_copy_(0, slots[past:], row[0, past:len(slots)])


def cpu_kv_budget(tokens, rows, context, layers, heads, dim, itemsize, limit):
    """Bound the tensor payload of retained KV, rows and forward temporaries."""
    component = heads * dim * itemsize
    padded = _pad64(context)
    sizes = {
        "retained_bytes": 2 * (tokens + 1) * layers * component,
        "execution_row_bytes": 2 * rows * padded * layers * component,
        # One blocking D2H component at a time. Include int64 batch mappings,
        # saved mappings and index conversion workspace.
        "copy_buffer_bytes": context * component + 32 * rows * context,
    }
    sizes["total_cpu_kv_bytes"] = sum(sizes.values())
    if sizes["total_cpu_kv_bytes"] > limit:
        raise ValueError(
            f"DirectKV CPU KV needs {sizes['total_cpu_kv_bytes']} bytes, budget is "
            f"{limit}. Reduce --max-total-tokens, --max-running-requests or "
            "--context-length, or raise DIRECTKV_CPU_KV_MAX_BYTES."
        )
    return sizes
