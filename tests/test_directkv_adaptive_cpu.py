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


def test_cohorts_share_forward_time(monkeypatch):
    """A slow DirectKV step is followed by Triton steps until their time catches up."""
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler
    import directkv.directkv_adaptive_scheduler as module

    _, tiers = tiered()
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(reqs=[], batch_is_full=False),
        last_batch=None, chunked_req=None, server_args=SimpleNamespace(),
        max_running_requests=2, max_total_num_tokens=8, chunked_prefill_size=None,
    )
    controller = AdaptiveScheduler(tiers, scheduler)
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    cost = {"triton": 1.0, "directkv": 5.0}
    tiers.active.update(t=SimpleNamespace(backend="triton"), d=SimpleNamespace(backend="directkv"))
    order = []

    def step():
        def get_batch():
            return SimpleNamespace(reqs=[SimpleNamespace(rid="t" if controller.backend == "triton" else "d",
                                                         finished=lambda: False)])
        batch = controller.next_batch(get_batch)
        controller.begin(batch)
        clock[0] += cost[controller.backend]
        controller.end(batch)
        order.append(controller.backend)

    for _ in range(12):
        step()
    # Alternation would give 6 + 6; time sharing gives Triton about 5x the steps.
    assert order.count("triton") >= 9
    assert order.count("directkv") >= 2
    # An idle cohort does not bank credit.
    controller.spent = {"triton": 100.0, "directkv": 0.0}
    controller.next_batch(lambda: None if controller.backend == "directkv" else
                          SimpleNamespace(reqs=[]))
    assert controller.spent["directkv"] == 100.0


def test_cost_aware_waits_for_triton_only_when_cheaper(monkeypatch):
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler
    import directkv.directkv_adaptive_scheduler as module

    monkeypatch.setenv("AGOS_COST_AWARE", "1")
    _, tiers = tiered()
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(reqs=[], batch_is_full=False), last_batch=None,
        chunked_req=None, server_args=SimpleNamespace(), max_running_requests=8,
        max_total_num_tokens=64, chunked_prefill_size=None,
    )
    controller = AdaptiveScheduler(tiers, scheduler)
    assert controller.cost_aware
    controller.step_time = {"triton": 0.02, "directkv": 0.12}

    def running(rid, remaining, span):
        controller.reqs[rid] = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=remaining + 3), output_ids=[0, 0, 0])
        tiers.active[rid] = SimpleNamespace(backend="triton", span=span)

    running("long", 50, 4)
    running("short", 5, 4)
    # Fits after "short" (5 tokens) frees 4 slots: 0.1 s wait.
    assert controller.triton_wait(needed=6, available=3) == pytest.approx(5 * 0.02)
    # Needs both: wait for the longer one.
    assert controller.triton_wait(needed=10, available=3) == pytest.approx(50 * 0.02)
    # Never fits: always DirectKV.
    assert controller.triton_wait(needed=100, available=3) == float("inf")
    assert controller.triton_wait(needed=2, available=3) == 0.0

    req = lambda tokens: SimpleNamespace(sampling_params=SimpleNamespace(max_new_tokens=tokens))
    # 64 tokens on DirectKV cost 64 * 0.1 s = 6.4 s extra: waiting 0.1 s or 1 s is cheaper.
    assert controller.waiting_is_cheaper(req(64), 6, 3)
    assert controller.waiting_is_cheaper(req(64), 10, 3)
    # 4 tokens cost 0.4 s extra: waiting 1 s is not cheaper; 0.1 s still is.
    assert not controller.waiting_is_cheaper(req(4), 10, 3)
    assert controller.waiting_is_cheaper(req(4), 6, 3)
    assert not controller.waiting_is_cheaper(req(64), 100, 3)

    # Decode step times follow measured steps; prefill steps are ignored.
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    decode = SimpleNamespace(is_decode=lambda: True)
    prefill = SimpleNamespace(is_decode=lambda: False)
    controller.backend = "directkv"
    for mode, cost in [(decode, 0.05)] * 30 + [(prefill, 5.0)]:
        controller.begin = lambda batch: setattr(controller, "step_started", clock[0])
        controller.begin(None)
        clock[0] += cost
        controller.end(SimpleNamespace(reqs=[], forward_mode=mode))
    assert controller.step_time["directkv"] == pytest.approx(0.05, rel=1e-2)


def test_cost_aware_is_off_by_default(monkeypatch):
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler

    monkeypatch.delenv("AGOS_COST_AWARE", raising=False)
    _, tiers = tiered()
    controller = AdaptiveScheduler(tiers, SimpleNamespace(server_args=SimpleNamespace()))
    assert not controller.cost_aware


def test_drop_mode_evicts_idle_radix_kv_instead_of_copying():
    """AGOS_RETAIN_IDLE_KV=0: free GPU slots by evicting unlocked radix leaves."""
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler

    state, tiers = tiered(3)
    logical = make_gpu_prefix(state, tiers, [1, 2, 3], 17)
    owner = SimpleNamespace(tiers=tiers, scheduler=SimpleNamespace(tree_cache=state.tree), _budget=None)
    tiers.evict_idle = lambda count: AdaptiveScheduler.evict_idle(owner, count)
    new = state.allocator.alloc(2)
    tiers.prepare_gpu([], new.tolist())
    assert tiers.stats["gpu_to_cpu_bytes"] == 0
    assert tiers.stats["gpu_slots_demoted"] == 0
    assert tiers.stats["gpu_slots_evicted"] == 3  # the whole leaf went
    assert not tiers.cpu_valid
    assert not set(logical) & tiers.gpu_slots.keys()
    assert state.tree.match_prefix([1, 2, 3])[0].numel() == 0


def test_drop_mode_falls_back_to_copy_for_locked_kv():
    """Idle GPU KV held by a running request's radix node cannot be evicted."""
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler

    state, tiers = tiered(3)
    logical = make_gpu_prefix(state, tiers, [1, 2, 3], 17)
    _, node, *_ = state.tree.match_prefix([1, 2, 3])
    state.tree.inc_lock_ref(node)  # e.g. a DirectKV request reusing this prefix
    owner = SimpleNamespace(tiers=tiers, scheduler=SimpleNamespace(tree_cache=state.tree), _budget=None)
    tiers.evict_idle = lambda count: AdaptiveScheduler.evict_idle(owner, count)
    new = state.allocator.alloc(2)
    tiers.prepare_gpu([], new.tolist())
    assert tiers.stats["gpu_slots_evicted"] == 0
    assert tiers.stats["gpu_slots_demoted"] == 2
    assert len(set(logical) & tiers.cpu_valid) == 2


def test_decode_fast_path_appends_one_slot():
    state, tiers = tiered(4)
    req = state.start([1, 2], 0)
    logical = req.slots.tolist()
    tiers.active["r"] = Reservation("triton", 3, set(logical))
    tiers.prepare_gpu([], logical)
    tiers.complete_forward("triton", logical)
    nxt = state.allocator.alloc(1).tolist()
    tiers.active["r"].slots.update(nxt)
    pending = tiers.prepare_gpu_decode(nxt)
    assert set(pending) == set(nxt) and set(pending.values()).isdisjoint(tiers.gpu_slots.values())
    tiers.complete_forward("triton", nxt)
    assert set(tiers.gpu_slots) == set(logical) | set(nxt)
    with pytest.raises(RuntimeError, match="overlap"):
        tiers.prepare_gpu_decode(nxt)


def test_request_rows_can_skip_zeroing_on_alloc():
    from directkv.directkv_request_pool import DirectKVRequestPool

    rows = DirectKVRequestPool(1, 12, 1, 2, 1, pin_memory=False, zero_on_alloc=False)
    rows.k_pool[0].fill_(5)
    rows.alloc(7)
    assert rows.k_pool[0].eq(5).all()
    zeroing = DirectKVRequestPool(1, 12, 1, 2, 1, pin_memory=False)
    zeroing.k_pool[0].fill_(5)
    zeroing.alloc(7)
    assert not zeroing.k_pool[0].any()


def test_released_row_is_adopted_by_the_next_chunk():
    from directkv.directkv_request_pool import DirectKVRequestPool, RequestRowLeases

    rows = DirectKVRequestPool(2, 12, 1, 2, 1, pin_memory=False, zero_on_alloc=False)
    leases = RequestRowLeases(rows, keep_released=True)
    first = torch.tensor([5, 6, 7, 8])
    assert leases.prefix_to_load(0, first, 0).numel() == 0
    leases.commit(0, first)
    row = rows.row_of(0)
    leases.release(0)  # SGLang frees the chunked request's slot ...
    assert 0 not in rows._req_to_row and len(rows._free) == 1
    nxt = torch.cat((first, torch.tensor([9, 10])))
    assert leases.adopt(1, nxt, 4)  # ... and gives it a new one
    leases.flush()
    assert rows.row_of(1) == row
    assert leases.prefix_to_load(1, nxt, 4).numel() == 0  # nothing to reload
    leases.release(1)
    assert not leases.adopt(2, torch.tensor([1, 2, 3, 4, 5]), 4)  # other prefix
    leases.flush()
    assert len(rows._free) == 2 and not leases.parked


def test_time_share_is_per_request(monkeypatch):
    """A cohort with more requests gets proportionally more forward time."""
    from directkv.directkv_adaptive_scheduler import AdaptiveScheduler
    import directkv.directkv_adaptive_scheduler as module

    _, tiers = tiered()
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(reqs=[], batch_is_full=False),
        last_batch=None, chunked_req=None, server_args=SimpleNamespace(),
        max_running_requests=8, max_total_num_tokens=8, chunked_prefill_size=None,
    )
    controller = AdaptiveScheduler(tiers, scheduler)
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    cost = {"triton": 1.0, "directkv": 3.0}
    size = {"triton": 1, "directkv": 6}
    tiers.active.update({f"{b}{i}": SimpleNamespace(backend=b) for b in size for i in range(size[b])})
    time_used = dict.fromkeys(size, 0.0)
    for _ in range(40):
        batch = controller.next_batch(lambda: SimpleNamespace(reqs=[
            SimpleNamespace(rid=f"{controller.backend}{i}", finished=lambda: False)
            for i in range(size[controller.backend])]))
        controller.begin(batch)
        clock[0] += cost[controller.backend]
        time_used[controller.backend] += cost[controller.backend]
        controller.end(batch)
    share = time_used["directkv"] / sum(time_used.values())
    assert 0.8 < share < 0.9  # 6/7 of the time, not 1/2
