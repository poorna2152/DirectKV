from types import SimpleNamespace
import weakref

import pytest
import torch

from directkv.directkv_pool import DirectKVTokenToKVPool
from directkv.directkv_request_pool import (
    DirectKVRequestPool,
    RequestRowLeases,
    cpu_kv_budget,
    load_row_prefix,
    publish_row_suffix,
)
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache


class Lifecycle:
    def __init__(self, size=8, disable=False):
        self.requests = ReqToTokenPool(1, 12, "cpu", False)
        self.retained = DirectKVTokenToKVPool(
            size, 1, torch.bfloat16, 1, 2, 2, pin_memory=False
        )
        self.allocator = TokenToKVPoolAllocator(size, torch.bfloat16, "cpu", self.retained)
        self.tree = RadixCache(self.requests, self.allocator, 1, disable=disable)
        self.rows = DirectKVRequestPool(1, 12, 1, 2, 2, pin_memory=False)
        self.leases = RequestRowLeases(self.rows)
        self.leases.bind(self.requests)

    def start(self, tokens, base):
        prefix, node, *_ = self.tree.match_prefix(tokens[:-1])
        self.tree.inc_lock_ref(node)
        req_index, = self.requests.alloc(1)
        new_slots = self.allocator.alloc(len(tokens) - len(prefix))
        slots = torch.cat((prefix, new_slots))
        self.requests.write((req_index, slice(len(slots))), slots.to(torch.int32))
        restore = self.leases.prefix_to_load(req_index, slots, len(prefix))
        for layer in range(2):
            row_kv = self.rows.get_kv(req_index, layer, len(slots))
            retained_kv = self.retained.get_kv_buffer(layer)
            for kind, (row, retained) in enumerate(zip(row_kv, retained_kv)):
                load_row_prefix(row, retained, restore)
                for pos in range(len(prefix), len(slots)):
                    row[0, pos].fill_(base + layer * 32 + kind * 16 + pos)
                publish_row_suffix(row, retained, slots, len(prefix))
        self.leases.commit(req_index, slots)
        return SimpleNamespace(
            req_pool_idx=req_index, prefix_indices=prefix, last_node=node,
            origin_input_ids=tokens, output_ids=[99], fill_ids=tokens, slots=slots,
        )

    def reset(self):
        self.tree.reset()
        self.requests.clear()
        self.allocator.clear()


def test_partial_match_split_retention_and_row_recycling():
    h = Lifecycle()
    a = h.start([1, 2, 3, 4], 10)
    assert h.tree.total_size() == 0
    h.tree.cache_finished_req(a)
    assert not h.leases.mappings
    assert h.tree.evictable_size() == 4

    b = h.start([1, 2, 9, 8], 100)
    assert b.req_pool_idx == a.req_pool_idx
    assert b.prefix_indices.tolist() == a.slots[:2].tolist()
    h.tree.evict(8)
    assert h.tree.protected_size() == 2
    assert h.tree.match_prefix([1, 2, 3, 4]).device_indices.tolist() == a.slots[:2].tolist()
    for layer in range(2):
        for kind, row in enumerate(h.rows.get_kv(b.req_pool_idx, layer, 4)):
            offset = layer * 32 + kind * 16
            expected = torch.tensor([10, 11, 102, 103], dtype=torch.bfloat16) + offset
            torch.testing.assert_close(row[0, :, 0, 0], expected)
    h.tree.cache_finished_req(b)
    h.tree.evict(8)
    assert h.allocator.available_size() == 8
    assert len(h.tree.match_prefix([1, 2]).device_indices) == 0

    c = h.start([1, 2, 9, 8], 20)
    assert len(c.prefix_indices) == 0
    assert c.slots.tolist() == a.slots.tolist()
    assert h.rows.get_kv(c.req_pool_idx, 0, 4)[0][0, 0, 0, 0] == 20


def test_unscheduling_and_duplicate_canonicalization():
    h = Lifecycle()
    a = h.start([1, 2, 3], 10)
    h.tree.cache_finished_req(a)
    b = h.start([1, 2, 3], 100)
    assert h.leases.prefix_to_load(b.req_pool_idx, b.slots, 3).numel() == 0

    h.tree.cache_unfinished_req(b)
    assert b.prefix_indices.tolist() == a.slots.tolist()
    for _ in range(2):
        # There is no execution while B is absent from the current batch.
        assert h.rows.get_kv(b.req_pool_idx, 0, 3)[0][0, 2, 0, 0] == 102
    restore = h.leases.prefix_to_load(b.req_pool_idx, b.prefix_indices, 3)
    row = h.rows.get_kv(b.req_pool_idx, 0, 3)[0]
    load_row_prefix(row, h.retained.get_key_buffer(0), restore)
    assert row[0, 2, 0, 0] == 12


@pytest.mark.parametrize("disable", [False, True])
def test_completion_after_cancel_and_repeated_reset(disable):
    h = Lifecycle(disable=disable)
    request = h.start([5, 6], 30)
    # The non-overlapped SGLang abort path marks the request finished after
    # the forward, then uses the ordinary completion/free operation.
    h.tree.cache_finished_req(request)
    h.requests.free(request.req_pool_idx)
    h.requests.free(request.req_pool_idx)
    assert h.requests.available_size() == 1
    for _ in range(2):
        h.reset()
        assert h.allocator.available_size() == 8
        assert not h.leases.mappings
        assert h.tree.total_size() == 0


def test_retraction_discards_uncached_suffix_and_drops_row():
    h = Lifecycle()
    original = h.start([1, 2, 3], 10)
    h.tree.cache_finished_req(original)
    req = h.start([1, 2, 8], 100)
    # Same release order as ScheduleBatch.retract_decode for page size one.
    h.allocator.free(req.slots[len(req.prefix_indices):])
    h.requests.free(req.req_pool_idx)
    h.tree.dec_lock_ref(req.last_node)
    assert not h.leases.mappings
    resumed = h.start([1, 2, 8], 40)
    assert resumed.prefix_indices.tolist() == original.slots[:2].tolist()
    assert h.rows.get_kv(resumed.req_pool_idx, 0, 3)[0][0, 2, 0, 0] == 42


def test_memory_budget_and_partial_allocation_failure():
    sizes = cpu_kv_budget(8, 1, 12, 2, 1, 2, 2, 10_000)
    assert sizes["retained_bytes"] == 144
    assert sizes["execution_row_bytes"] == 1024
    assert sizes["copy_buffer_bytes"] > 0
    with pytest.raises(ValueError, match="budget"):
        cpu_kv_budget(8, 1, 12, 2, 1, 2, 2, sizes["total_cpu_kv_bytes"] - 1)

    for create in (
        lambda allocate: DirectKVRequestPool(1, 12, 1, 2, 2, allocate=allocate, pin_memory=False),
        lambda allocate: DirectKVTokenToKVPool(
            8, 1, torch.bfloat16, 1, 2, 2, allocate=allocate, pin_memory=False
        ),
    ):
        allocated = []

        def allocate(shape, **kwargs):
            if len(allocated) == 3:
                raise MemoryError("injected allocation failure")
            tensor = torch.zeros(shape, **kwargs)
            allocated.append(weakref.ref(tensor))
            return tensor

        with pytest.raises(MemoryError, match="injected"):
            create(allocate)
        assert all(ref() is None for ref in allocated)


def test_forward_backend_reuses_prefix_and_matches_cold_attention():
    from collections import Counter
    from directkv.directkv_prefix_backend import DirectKVPrefixBackend

    def model_forward(h, tokens):
        h.retained.execution_rows = h.leases
        h.retained.stats = Counter()
        backend = DirectKVPrefixBackend(SimpleNamespace(token_to_kv_pool=h.retained))
        prefix, node, *_ = h.tree.match_prefix(tokens[:-1])
        h.tree.inc_lock_ref(node)
        index, = h.requests.alloc(1)
        past = len(prefix)
        slots = torch.cat((prefix, h.allocator.alloc(len(tokens) - past)))
        h.requests.write((index, slice(len(slots))), slots.to(torch.int32))
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False, is_decode=lambda: False),
            input_ids=torch.tensor(tokens[past:]),
            req_pool_indices=torch.tensor([index]),
            seq_lens=torch.tensor([len(tokens)]),
            extend_prefix_lens_cpu=[past], req_to_token_pool=h.requests,
        )
        backend.init_forward_metadata(batch)
        ids = torch.tensor(tokens[past:], dtype=torch.float32).view(-1, 1, 1)
        positions = torch.arange(past, len(tokens), dtype=torch.float32).view(-1, 1, 1)
        outputs = []
        for layer in range(2):
            # Deterministic, position-dependent model Q/K/V values for the
            # uncached suffix. A different offset catches cross-layer reads.
            k = torch.cat((ids / 10, positions / 4 + layer), dim=-1).bfloat16()
            v = torch.cat((ids / 5 + layer, positions / 10), dim=-1).bfloat16()
            q = torch.cat((ids / 7, positions / 8), dim=-1).bfloat16()
            outputs.append(backend.forward_extend(
                q, k, v, SimpleNamespace(layer_id=layer, scaling=0.707), batch
            ))
        req = SimpleNamespace(
            req_pool_idx=index, prefix_indices=prefix, last_node=node,
            origin_input_ids=tokens, output_ids=[99],
        )
        h.tree.cache_finished_req(req)
        return outputs, h.retained.stats

    warm, cold = Lifecycle(), Lifecycle(disable=True)
    model_forward(warm, [1, 3, 5, 7])
    target = [1, 3, 9, 8]
    actual, stats = model_forward(warm, target)
    expected, baseline = model_forward(cold, target)
    assert stats["prefill_prefix_tokens"] == 2
    assert stats["prefill_computed_tokens"] == 2
    assert baseline["prefill_computed_tokens"] == 4
    assert stats["prefix_copy_bytes"] == 32
    assert stats["sdpa_extend"] == 2
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want[-2:], atol=0.008, rtol=0.008)
