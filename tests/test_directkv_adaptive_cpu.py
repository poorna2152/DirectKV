"""Exercise physical tier ownership with the actual radix and logical allocator."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from directkv.directkv_tiers import Reservation, TieredKV, sdpa_workspace_bytes, select_backend
from test_directkv_prefix_cpu import Lifecycle


def tiered(capacity=4):
    state = Lifecycle()
    gpu = type(state.retained)(capacity, 1, torch.bfloat16, 1, 2, 2, pin_memory=False)
    state.retained.stats = Counter()
    state.retained.execution_rows = state.leases
    tiers = TieredKV(state.retained, gpu, capacity, 2, 0, 16, transfer_chunk=2)
    tiers.attach_allocator(state.allocator)
    return state, tiers


def make_gpu_prefix(state, tiers, tokens, value):
    req = state.start(tokens, 0)
    logical = req.slots.tolist()
    gpu_slots = tiers.prepare_gpu([], logical)
    assert not tiers.gpu_slots
    for layer in tiers.layers:
        for kind, buf in enumerate(tiers.gpu.get_kv_buffer(layer)):
            for i, logical_slot in enumerate(logical):
                buf[gpu_slots[logical_slot]].fill_(value + 10 * layer + 3 * kind + i)
    tiers.complete_forward("triton", logical)
    state.tree.cache_finished_req(req)
    return logical


def test_bidirectional_transfer_and_radix_slot_reuse():
    state, tiers = tiered()
    logical = make_gpu_prefix(state, tiers, [10, 11, 12, 13], 37)
    other = state.tree.match_prefix([10, 11, 12, 27])
    prefix = other.device_indices.tolist()
    assert prefix == logical[:3]
    state.tree.inc_lock_ref(other.last_device_node)
    tiers.ensure_cpu(prefix, release_idle=True)
    assert tiers.snapshot()["gpu_free_slots"] == 3
    assert tiers.stats["gpu_to_cpu_bytes"] == 3 * 16
    assert state.tree.match_prefix([10, 11, 12]).device_indices.tolist() == prefix
    for layer in tiers.layers:
        for kind, buf in enumerate(tiers.cpu.get_kv_buffer(layer)):
            expected = [37 + 10 * layer + 3 * kind + i for i in range(3)]
            assert buf[prefix, 0, 0].tolist() == expected

    tiers.active["request"] = Reservation("triton", 3, set(prefix))
    physical = tiers.prepare_gpu(prefix, [])
    tiers.complete_forward("triton", [])
    assert tiers.stats["cpu_to_gpu_bytes"] == 3 * 16
    for layer in tiers.layers:
        for host, device in zip(tiers.cpu.get_kv_buffer(layer), tiers.gpu.get_kv_buffer(layer)):
            torch.testing.assert_close(host[prefix], device[[physical[slot] for slot in prefix]])
    tiers.ensure_cpu(prefix, release_idle=True)
    assert tiers.snapshot()["gpu_free_slots"] == 0
    state.tree.evict(4)
    assert len(tiers.gpu_slots) == 3
    state.tree.dec_lock_ref(other.last_device_node)
    tiers.active.clear()
    state.tree.evict(4)
    assert tiers.snapshot()["gpu_free_slots"] == 4
    assert not tiers.cpu_valid
    assert state.allocator.alloc(8).tolist() == list(range(1, 9))


def test_reclaims_idle_gpu_prefix_and_handles_grouped_free():
    state, tiers = tiered(3)
    logical = make_gpu_prefix(state, tiers, [1, 2, 3], 17)
    new = state.allocator.alloc(2)
    tiers.prepare_gpu([], new.tolist())
    assert len(set(logical) & tiers.cpu_valid) == 2
    assert tiers.stats["gpu_slots_demoted"] == 2
    tiers.complete_forward("triton", new.tolist())
    state.allocator.free_group_begin()
    state.allocator.free(new)
    assert len(tiers.gpu_slots) == 3
    state.allocator.free_group_end()
    assert len(tiers.gpu_slots) == 1
    state.reset()
    assert tiers.snapshot()["gpu_free_slots"] == 3
    assert not tiers.cpu_valid


def test_failed_copy_has_no_published_destination(monkeypatch):
    state, tiers = tiered()
    logical = make_gpu_prefix(state, tiers, [1, 2], 17)

    def fail(*args, **kwargs):
        raise RuntimeError("transfer failed")

    copy = tiers._copy
    monkeypatch.setattr(tiers, "_copy", fail)
    with pytest.raises(RuntimeError, match="transfer"):
        tiers.ensure_cpu(logical, release_idle=True)
    assert not tiers.cpu_valid
    assert set(tiers.gpu_slots) == set(logical)
    monkeypatch.setattr(tiers, "_copy", copy)
    tiers.ensure_cpu(logical, release_idle=True)
    monkeypatch.setattr(tiers, "_copy", fail)
    with pytest.raises(RuntimeError, match="transfer"):
        tiers.prepare_gpu(logical, [])
    assert not tiers.gpu_slots
    assert len(tiers.gpu_free) == 4
    assert tiers.cpu_valid == set(logical)


def test_admission_reserves_decode_growth_and_workspace():
    state, tiers = tiered()
    slots = make_gpu_prefix(state, tiers, [1, 2, 3], 7)
    tiers.active["request"] = Reservation("triton", 3, {slots[0]})
    free, idle, reserved, hit = tiers.gpu_budget({slots[1]})
    assert (free, idle, reserved, hit) == (1, 1, 2, 1)
    assert select_backend(None, gpu_needed=2, gpu_available=free + idle - reserved,
                          cpu_fits=True, sdpa_fits=True) == "directkv"
    assert select_backend(None, gpu_needed=2, gpu_available=2,
                          cpu_fits=True, sdpa_fits=False) == "triton"
    assert select_backend(None, gpu_needed=2, gpu_available=1,
                          cpu_fits=True, sdpa_fits=False) is None
    assert select_backend("triton", gpu_needed=2, gpu_available=1,
                          cpu_fits=True, sdpa_fits=True) is None
    assert select_backend("directkv", gpu_needed=2, gpu_available=2,
                          cpu_fits=True, sdpa_fits=True) == "directkv"
    assert select_backend("directkv", gpu_needed=2, gpu_available=2,
                          cpu_fits=False, sdpa_fits=True) is None
    assert sdpa_workspace_bytes(65, 2, 32, 128, 2) > sdpa_workspace_bytes(64, 1, 32, 128, 2)


def test_scheduler_manual_selection_and_cohort_rotation(monkeypatch):
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler

    state, tiers = tiered()
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(reqs=[], batch_is_full=False),
        last_batch=None, chunked_req=None,
        server_args=SimpleNamespace(adaptive_force=None, adaptive_hbm_headroom_bytes=0,
                                    adaptive_sdpa_max_bytes=1000),
        max_running_requests=2, max_total_num_tokens=8, chunked_prefill_size=None,
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1000, 1000))
    controller = AdaptiveScheduler(tiers, scheduler)
    queue = [
        SimpleNamespace(rid=name, sampling_params=SimpleNamespace(
            custom_params={"directkv_backend": backend}, max_new_tokens=1),
            origin_input_ids=[1, 2], fill_ids=[1, 2], extend_input_len=2,
            prefix_indices=torch.empty(0, dtype=torch.long))
        for name, backend in [("a", "triton"), ("b", "directkv")]
    ]

    def get_batch():
        for req in queue:
            decision = controller.choose(req)
            if decision[0] == controller.backend:
                queue.remove(req)
                controller.admit(req, decision)
                return SimpleNamespace(reqs=[req])

    first = controller.next_batch(get_batch)
    assert first.reqs[0].rid == "a"
    controller.begin(first)
    scheduler.last_batch = first
    second = controller.next_batch(get_batch)
    assert second.reqs[0].rid == "b"
    controller.begin(second)
    assert controller.cohorts["triton"].last is first
    assert controller.reqs.keys() == {"a", "b"}
    controller.release(second.reqs[0])
    assert set(tiers.active) == {"a"}


def test_workspace_deferral_and_later_triton_admission(monkeypatch):
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler

    _, tiers = tiered(4)
    tiers.active["decoding"] = Reservation("triton", 3)
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(adaptive_force=None, adaptive_hbm_headroom_bytes=50,
                                    adaptive_sdpa_max_bytes=1000),
        max_running_requests=2, max_total_num_tokens=8, chunked_prefill_size=None,
    )
    req = SimpleNamespace(
        rid="queue", sampling_params=SimpleNamespace(custom_params=None, max_new_tokens=1),
        origin_input_ids=[1, 2], fill_ids=[1, 2], extend_input_len=2,
        prefix_indices=torch.empty(0, dtype=torch.long),
    )
    controller = AdaptiveScheduler(tiers, scheduler)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (50, 1000))
    assert controller.choose(req)[0] is None
    assert "queue" not in tiers.active
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1000, 1000))
    assert controller.choose(req)[0] == "directkv"
    tiers.active.clear()
    assert controller.choose(req)[0] == "triton"
