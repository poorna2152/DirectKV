"""CPU-only tests using real scheduler/slot metadata and mocked tensor copies."""

from collections import Counter
import importlib
import logging
from pathlib import Path
import sys
import tempfile
from typing import List
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from directkv import directkv_tool_policy as tool
from directkv.patch_sglang import tool_ingress_patches


class ToolPolicyTest(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.hbm = 10000
        self.clock = lambda: self.now
        self.tree = NS(
            key=[101, 102, 103, 104],
            slots=[1, 4, 2, 3],
            match_prefix=self.match,
            cache_finished_req=lambda req: None,
        )
        self.args = NS(
            agos_policy="tool_aware", agos_hbm_pressure=0.8, agos_min_idle_s=2,
            agos_cpu_fraction=0.8, agos_short_output_tokens=32,
            agos_session_ttl_s=60, adaptive_force=None,
            adaptive_sdpa_max_bytes=10000, adaptive_hbm_headroom_bytes=0,
        )
        self.s = NS(server_args=self.args, tree_cache=self.tree, waiting_queue=[],
                    max_running_requests=4, max_total_num_tokens=30, chunked_prefill_size=None)
        fake_torch = NS(cuda=NS(mem_get_info=lambda: (self.hbm, self.hbm)))
        self.modules = patch.dict(sys.modules, {"torch": fake_torch, "directkv_tool_policy": tool})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.tiers_module = importlib.import_module("directkv.directkv_tiers")
        sys.modules["sglang.srt.mem_cache.directkv_tiers"] = self.tiers_module
        self.adaptive = importlib.import_module("directkv.directkv_adaptive_scheduler")
        cuda = patch.object(self.adaptive, "torch", fake_torch)
        cuda.start()
        self.addCleanup(cuda.stop)
        rows = NS(max_seqlen_pad=64, num_kv_heads=1, head_dim=1, dtype=NS(itemsize=2))
        cpu = NS(stats=Counter(), execution_rows=NS(rows=rows))
        self.t = self.tiers_module.TieredKV(cpu, None, 5, 1, 0, 8)
        self.copies = []
        self.t._copy = self.copy
        self.controller = self.adaptive.AdaptiveScheduler(self.t, self.s)
        self.p = self.controller.tool_policy
        self.p.clock = self.clock
        self.req = self.request(0)
        self.p.arrival(self.req)

    def match(self, key):
        matched = []
        for wanted, cached, slot in zip(key, self.tree.key, self.tree.slots):
            if wanted != cached:
                break
            matched.append(slot)
        return NS(device_indices=NS(tolist=lambda: matched))

    def request(self, turn, *, estimate=None, fallback=False):
        meta = {"agent_id": "agent", "round": turn}
        if estimate is not None:
            meta["expected_output_tokens"] = estimate
        if fallback:
            meta["use_generation_upper_bound"] = True
        return NS(
            rid=f"agent-{turn}", origin_input_ids=[101, 102, 103],
            output_ids=[104, 105], fill_ids=[101, 102, 103],
            extend_input_len=1, prefix_indices=NS(tolist=lambda: [1, 4] if turn else []),
            sampling_params=NS(max_new_tokens=1, custom_params={"agos": meta}),
        )

    def copy(self, slots, physical, to_cpu):
        if slots:
            self.copies.append((tuple(slots), tuple(physical), to_cpu))
            self.t.stats["gpu_to_cpu_bytes" if to_cpu else "cpu_to_gpu_bytes"] += len(slots) * 8

    def gpu(self, *ids):
        for slot in ids:
            self.t.gpu_slots[slot] = self.t.gpu_free.pop()

    def event(self, kind="tool_start", duration=30, **overrides):
        event = dict(event=kind, agent_id="agent", round=0, tool_call_id="tool",
                     completed_request_id=self.req.rid, expected_tool_duration_s=duration,
                     tool_type="search", **overrides)
        tool.validate_tool_event(event)
        self.p.event(event)

    def completed(self):
        self.tree.cache_finished_req(self.req)
        assert self.p.agents["agent"].key == (101, 102, 103, 104)

    def test_short_and_low_pressure_then_pressure_rises(self):
        self.completed()
        self.gpu(1, 2, 3, 4)
        self.event(duration=1)
        self.p.tick()
        self.assertFalse(self.copies)
        self.p.reset()
        self.p.arrival(self.req)
        self.completed()
        self.t.release_gpu(4)
        self.event()
        self.p.tick()
        self.assertFalse(self.copies)
        self.gpu(4)
        self.now += 0.2
        with self.assertLogs(tool.logger, logging.INFO) as logs:
            self.p.tick()
        self.assertEqual(self.copies[0][0], (1,))
        self.assertIn('"reclaimed": 1', logs.output[-1])
        self.assertEqual(self.match(list(self.tree.key)).device_indices.tolist(), [1, 4, 2, 3])

    def test_early_event_dual_copy_and_active_reader(self):
        self.gpu(1, 2, 3, 4, 5)
        self.t.cpu_valid.add(2)
        self.t.active["reader"] = self.tiers_module.Reservation("triton", 1, {1})
        self.event()
        self.p.tick()
        self.assertFalse(self.copies)
        self.completed()
        self.p.tick()
        self.assertIn(1, self.t.gpu_slots)
        self.assertNotIn(2, self.t.gpu_slots)
        self.assertNotIn(3, self.t.gpu_slots)
        self.assertEqual(self.copies[0][0], (3,))
        self.assertEqual(self.t.stats["gpu_to_cpu_bytes"], 8)
        self.assertEqual(self.t.stats["agos_reclaimed_slots"], 2)

    def test_end_arrival_duplicate_and_recycled_slots(self):
        self.gpu(1, 2, 3, 4)
        self.event()
        self.event("tool_end")
        self.event()  # stale start cannot undo tool_end
        self.completed()
        self.p.tick()
        self.assertFalse(self.copies)
        self.p.reset()
        self.p.arrival(self.req)
        self.completed()
        self.event()
        req = self.request(1, fallback=True)
        self.p.arrival(req)  # arrival cancels a pending action
        self.event()
        self.p.tick()
        self.assertFalse(self.copies)
        self.assertEqual(req._agos_return[2:], (1, "generation_upper_bound"))
        self.p.reset()
        self.p.arrival(self.req)
        self.completed()
        self.event()
        self.tree.key = [900, 901, 902, 903]  # same numeric slots now belong to other tokens
        self.p.tick()
        self.assertFalse(self.copies)
        self.assertEqual(len(self.t.gpu_slots), 4)

    def test_patched_native_queue_and_legacy_upgrade(self):
        # Exercise the generated wrappers on the pinned single-request and
        # bulk ingress signatures without importing a GPU scheduler.
        source = """class Scheduler:
    def handle_generate_request(self, req):
        return self._add_request_to_queue(req)
    def _add_request_to_queue(self, req: Req):
        self.waiting_queue.append(req)
        return req
    def _extend_requests_to_queue(self, reqs: List[Req], is_retracted: bool = False):
        if not is_retracted and self.adaptive_kv is not None and self.adaptive_kv.tool_policy is not None:
            for req in reqs:
                self.adaptive_kv.tool_policy.arrival(req)
        self.waiting_queue.extend(reqs)
    def abort_request(self, indexes):
        for i in indexes:
            req = self.waiting_queue.pop(i)
    def admit_example(self, req, adder, decision, res):
        for _ in (0,):
            if self.adaptive_kv is not None and req in adder.can_run_list:
                self.adaptive_kv.admit(req, decision)
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.py"
            path.write_text(source)
            tool_ingress_patches(path)
            patched = path.read_text()
            tool_ingress_patches(path)
            self.assertEqual(patched, path.read_text())
        namespace = {"Req": object, "List": List}
        exec(patched, namespace)
        scheduler = namespace["Scheduler"]()
        scheduler.waiting_queue = self.s.waiting_queue
        scheduler.adaptive_kv = self.controller
        self.p.reset()
        ordinary = self.request(0)
        untagged = self.request(0)
        untagged.sampling_params.custom_params = {}
        self.assertIs(scheduler.handle_generate_request(ordinary), ordinary)
        self.assertIs(scheduler.handle_generate_request(untagged), untagged)
        self.assertEqual(self.t.stats["agos_registered_turns"], 1)
        self.event()
        self.assertEqual(self.t.stats["agos_tool_events_applied_pending_publication"], 1)
        state = self.p.agents["agent"]
        scheduler._extend_requests_to_queue([ordinary], is_retracted=True)
        scheduler._extend_requests_to_queue([ordinary])
        self.assertIs(self.p.agents["agent"], state)
        self.assertEqual(state.phase, "waiting")
        self.assertEqual(self.t.stats["agos_registered_turns"], 1)
        scheduler.abort_request([0])
        self.assertTrue(state.ended)
        self.assertEqual(state.key, ())
        self.assertNotIn("agent", self.p.waiting)
        other = self.request(0)
        other.rid = "other-0"
        other.sampling_params.custom_params["agos"]["agent_id"] = "other"
        scheduler._extend_requests_to_queue([other])
        self.assertEqual(self.t.stats["agos_registered_agents"], 2)
        self.assertEqual(self.p.agents["other"].rid, other.rid)

    def test_event_correlation_records(self):
        base = dict(event="tool_start", agent_id="agent", round=0,
                    tool_call_id="tool", completed_request_id=self.req.rid,
                    expected_tool_duration_s=30, tool_type="search")
        self.p.event(dict(base, agent_id="unknown"))
        self.p.event(dict(base, round=2))
        self.p.event(dict(base, completed_request_id="wrong"))
        self.p.event(dict(base, event="tool_end"))
        self.p.event(base)
        self.completed()
        following = self.request(1, fallback=True)
        self.p.arrival(following)
        self.p.event(base)
        self.assertFalse(hasattr(following, "_agos_return"))
        for reason in ("unknown_agent", "future_turn", "request_mismatch",
                       "end_before_start", "duplicate_or_ended_start", "stale_turn"):
            self.assertEqual(self.t.stats[f"agos_tool_events_ignored_{reason}"], 1)
        self.assertEqual(self.t.stats["agos_tool_events_received"], 6)

    def test_cpu_only_and_pinned_have_no_reclaims(self):
        self.completed()
        self.t.cpu_valid.update({1, 2, 3, 4})
        self.gpu(1, 2, 3, 4)
        self.t.active["reader"] = self.tiers_module.Reservation("triton", 4, {1, 2, 3, 4})
        self.event()
        self.p.tick()
        self.assertEqual(self.t.stats["agos_offload_decisions_pinned"], 1)
        self.assertFalse(self.copies)
        self.t.active.clear()
        self.p.tick()
        self.now += 0.2
        self.p.tick()
        self.assertEqual(self.t.stats["agos_reclaimed_slots"], 1)
        self.assertFalse(self.copies)

        self.p.reset()
        self.p.arrival(self.req)
        self.completed()
        for slot in (1, 2, 3, 4):
            self.t.release_gpu(slot)
        self.gpu(5, 6, 7, 8)
        self.event()
        self.p.tick()
        self.assertEqual(self.t.stats["agos_offload_decisions_already_cpu"], 1)
        self.assertEqual(self.t.stats["agos_offloads_noop"], 1)
        self.assertFalse(self.copies)

    def test_failure_keeps_gpu_copy(self):
        self.completed()
        self.gpu(1, 2, 3, 4)
        self.t._copy = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("copy failed"))
        self.event()
        with self.assertLogs(tool.logger, logging.ERROR):
            self.p.tick()
        self.assertEqual(set(self.t.gpu_slots), {1, 2, 3, 4})
        self.assertFalse(self.t.cpu_valid)
        self.assertEqual(self.t.stats["agos_offload_errors"], 1)

    def test_selection_and_baselines(self):
        self.gpu(2, 3, 5, 6)
        self.t.cpu_valid.update({1, 4})
        self.completed()
        self.event()
        req = self.request(1, estimate=1)
        self.p.arrival(req)
        choose = lambda: self.controller.choose(req)[0]
        self.assertEqual(choose(), "directkv")
        self.args.agos_policy = "tool_offload"
        self.assertEqual(choose(), "triton")
        self.args.agos_policy = "tool_aware"
        req._agos_return = ("agent", "tool", 33, "workload_estimate")
        self.assertEqual(choose(), "triton")
        req._agos_return = ("agent", "tool", None, None)
        self.assertEqual(choose(), "triton")
        req._agos_return = ("agent", "tool", 1, "workload_estimate")
        self.t.cpu_valid.remove(1)
        self.assertEqual(choose(), "triton")
        self.t.cpu_valid.add(1)
        self.t.release_gpu(6)
        self.assertEqual(choose(), "triton")
        self.gpu(6)
        self.args.adaptive_force = "triton"
        self.assertEqual(choose(), "triton")
        req._directkv_backend = "directkv"
        self.assertEqual(choose(), "directkv")
        self.hbm = 0
        self.assertIsNone(choose())
        del req._directkv_backend
        self.args.adaptive_force = None
        self.assertEqual(choose(), "triton")
        self.t.active["reader"] = self.tiers_module.Reservation("triton", 4, {2, 3, 5, 6})
        self.assertIsNone(choose())
        self.hbm = 10000
        self.assertEqual(choose(), "directkv")
        self.args.agos_policy = "capacity"
        baseline = self.adaptive.AdaptiveScheduler(self.t, self.s)
        self.t.active.clear()
        self.assertIsNone(baseline.tool_policy)
        self.assertEqual(baseline.choose(req)[0], "triton")
        baseline.tool_event({"agent_id": "agent", "round": 1, "event": "session_end"})
        self.assertEqual(self.t.stats["agos_tool_events_ignored_capacity"], 1)

    def test_input_validation(self):
        for duration in [float("nan"), float("inf"), -1, True, "2"]:
            with self.assertRaises(ValueError):
                self.event(duration=duration)
        with self.assertRaises(ValueError):
            tool.validate_agent({"agent_id": "agent", "round": 1, "expected_output_tokens": -1})
        self.args.agos_cpu_fraction = 2
        with self.assertRaises(ValueError):
            tool.validate_config(self.args)


if __name__ == "__main__":
    unittest.main()
