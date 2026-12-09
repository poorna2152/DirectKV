"""Admission and homogeneous cohorts for SGLang's eager scheduler."""

from dataclasses import dataclass
import logging
import os
import time

import torch

from sglang.srt.mem_cache.directkv_tiers import (
    Reservation,
    sdpa_workspace_bytes,
    select_backend,
)

logger = logging.getLogger(__name__)
BACKENDS = ("triton", "directkv")


@dataclass
class Cohort:
    running: object
    last: object = None
    chunked: object = None


class AdaptiveScheduler:
    def __init__(self, tiers, scheduler):
        self.tiers = tiers
        self.reqs = {}
        self.scheduler = scheduler
        self.cohorts = None
        self.backend = None
        self.preference = "triton"
        self.tool_policy = None
        self.diagnostics = os.environ.get("AGOS_DIAGNOSTICS") == "1"
        self.last_progress = 0
        self.batch_started = None
        # Budget inputs shared by consecutive deferred requests within one
        # scheduler admission pass (next_batch); dropped whenever residency or
        # reservations can change. Calls outside a pass always recompute.
        self._budget = None
        self._in_pass = False
        # Forward time each cohort has received. The cohort with less time
        # runs next, so fast Triton steps are not held to one per slow
        # DirectKV step; equal time falls back to alternation.
        self.spent = dict.fromkeys(BACKENDS, 0.0)
        # AGOS_FAIR_SHARE=request (default): a cohort is charged its step
        # time divided by the requests the step served, so every request,
        # not every cohort, gets an equal share. With one Triton request and
        # six DirectKV requests, equal cohort time halved the six requests'
        # decode rate. AGOS_FAIR_SHARE=cohort restores equal cohort time.
        self.share_per_request = os.environ.get("AGOS_FAIR_SHARE", "request") != "cohort"
        self.step_started = None
        # Cost-aware capacity selection (AGOS_COST_AWARE=1): when a request
        # does not fit on Triton now, wait for Triton if that is expected to
        # be quicker than decoding on DirectKV. Decode step times are running
        # averages of this server's own steps; the priors only cover startup.
        self.cost_aware = os.environ.get("AGOS_COST_AWARE") == "1"
        self.step_time = {"triton": 0.025, "directkv": 0.12}
        # AGOS_RETAIN_IDLE_KV=0: when Triton needs GPU slots, evict idle radix
        # KV (as plain SGLang does) instead of copying it to CPU for later
        # reuse. Retaining it only pays off when finished requests' prefixes
        # come back, as in agent workloads; the copies cost GPU->CPU bandwidth
        # and CPU scatter time on the critical path otherwise.
        self.retain_idle = os.environ.get("AGOS_RETAIN_IDLE_KV", "1") != "0"
        if not self.retain_idle:
            tiers.evict_idle = self.evict_idle
        if hasattr(scheduler.server_args, "agos_policy"):
            from directkv_tool_policy import ToolPolicy, validate_config

            validate_config(scheduler.server_args)
            if scheduler.server_args.agos_policy != "capacity":
                self.tool_policy = ToolPolicy(scheduler, tiers)
                cache_finished_req = scheduler.tree_cache.cache_finished_req

                def cache_and_record(req):
                    cache_finished_req(req)
                    # Eager page-size-one RadixCache inserts precisely this key.
                    # The final emitted token has not been processed by attention.
                    if self.is_aborted(req):
                        self.aborted(req)
                    elif (req.sampling_params.custom_params or {}).get("agos"):
                        self.tool_policy.finish(req, tuple((req.origin_input_ids + req.output_ids)[:-1]))

                scheduler.tree_cache.cache_finished_req = cache_and_record
            else:
                logger.info("AgOS config %s", {
                    key: value for key, value in vars(scheduler.server_args).items()
                    if key.startswith("agos_")
                })

    def evict_idle(self, count):
        """Evict unlocked radix leaves (LRU) until count GPU slots are free."""
        tree = self.scheduler.tree_cache
        free = self.tiers.gpu_free
        while len(free) < count and tree.evictable_size() > 0:
            before = tree.evictable_size()
            tree.evict(count - len(free))
            if tree.evictable_size() >= before:
                break
        self._budget = None

    def trace(self, stage, **fields):
        from directkv_tool_policy import trace

        trace(stage, self.scheduler.server_args.agos_policy, time.monotonic(), **fields)

    @staticmethod
    def is_aborted(req):
        return getattr(getattr(req, "finished_reason", None), "is_error", False)

    def arrival(self, req, ingress, retracted=False):
        if self.is_aborted(req):
            self.aborted(req)
            return
        if self.diagnostics and (retracted or not hasattr(req, "_agos_enqueued_at")):
            req._agos_enqueued_at = time.monotonic()
            req._agos_prefill_defer = None
            identity = (req.sampling_params.custom_params or {}).get("agos", {})
            self.trace("enqueue", request=req.rid, agent=identity.get("agent_id"),
                       turn=identity.get("round"), ingress=ingress, retracted=retracted,
                       waiting=len(self.scheduler.waiting_queue), active=len(self.reqs))
        if self.tool_policy is not None:
            self.tool_policy.arrival(req, ingress, retracted)

    def aborted(self, req):
        if self.tool_policy is not None:
            self.tool_policy.abort(req)

    def tool_event(self, event):
        if self.tool_policy is not None:
            self.tool_policy.event(event)
        else:
            self.tiers.stats["agos_tool_events_received"] += 1
            self.tiers.stats["agos_tool_events_ignored"] += 1
            self.tiers.stats["agos_tool_events_ignored_capacity"] += 1
            if self.diagnostics:
                self.trace("tool_event_received", outcome="ignored", reason="capacity",
                           agent=event["agent_id"], turn=event["round"], event=event["event"],
                           request=event.get("completed_request_id"),
                           tool_call=event.get("tool_call_id"),
                           expected_duration_s=event.get("expected_tool_duration_s"))

    def queue_age(self, req):
        queued_at = getattr(req, "_agos_enqueued_at", None)
        return time.monotonic() - queued_at if queued_at is not None else None

    def prefill_deferred(self, req, result):
        if self.diagnostics:
            reason = str(result)
            if getattr(req, "_agos_prefill_defer", None) != reason:
                req._agos_prefill_defer = reason
                self.trace("defer", request=req.rid, reason=reason, source="prefill_adder",
                           cohort=self.backend, queue_age_s=self.queue_age(req))

    def progress(self, stage, **fields):
        now = time.monotonic()
        if stage == "idle" and now - self.last_progress < 1:
            return
        self.last_progress = now
        free, reclaimable, reserved, _ = self.tiers.gpu_budget(set())
        self.trace(stage, cohort=self.backend, waiting=len(self.scheduler.waiting_queue),
                   active=len(self.reqs), gpu_free=free, gpu_reclaimable=reclaimable,
                   gpu_reserved=reserved, **fields)

    def saturated(self):
        """Every request slot is taken (both cohorts), so nothing can be admitted."""
        return len(self.tiers.active) >= self.scheduler.max_running_requests

    def _budget_inputs(self):
        if self._budget is None or not self._in_pass:
            t = self.tiers
            resident = set(t.gpu_slots.keys())
            reserved = sum(req.span - len(req.slots & resident)
                           for req in t.active.values() if req.backend == "triton")
            hbm_free, _ = torch.cuda.mem_get_info()
            self._budget = (resident, resident - t.pinned(), len(t.gpu_free), reserved, hbm_free)
        return self._budget

    def next_batch(self, get_batch):
        self._budget = None
        self._in_pass = True
        try:
            return self._next_batch(get_batch)
        finally:
            self._in_pass = False
            self._budget = None

    def _next_batch(self, get_batch):
        s = self.scheduler
        if self.tool_policy is not None:
            self.tool_policy.tick()
        if self.cohorts is None:
            self.cohorts = {name: Cohort(type(s.running_batch)(reqs=[], batch_is_full=False))
                            for name in BACKENDS}
        elif self.backend is not None:
            self.cohorts[self.backend] = Cohort(s.running_batch, s.last_batch, s.chunked_req)

        order = sorted(BACKENDS, key=lambda name: (self.spent[name], name != self.preference))
        for backend in order:
            self.backend = backend
            cohort = self.cohorts[backend]
            s.running_batch, s.last_batch, s.chunked_req = cohort.running, cohort.last, cohort.chunked
            batch = get_batch()
            if batch is not None:
                self.preference = next(name for name in BACKENDS if name != backend)
                return batch
            self.cohorts[backend] = Cohort(s.running_batch, None, s.chunked_req)
            # An idle cohort earns no credit: when work returns it shares
            # time from now on instead of monopolizing the GPU to catch up.
            self.spent[backend] = max(self.spent.values())
        self.backend = None
        if self.diagnostics:
            self.progress("idle", reason="no_admissible_batch" if s.waiting_queue else "no_waiting_work")
        return None

    def choose(self, req):
        s, t = self.scheduler, self.tiers
        sa = s.server_args
        forced = (req.sampling_params.custom_params or {}).get("directkv_backend")
        forced = getattr(req, "_directkv_backend", None) or forced or sa.adaptive_force
        prefix = set(req.prefix_indices.tolist())
        # SGLang already clamps max_new_tokens to the remaining context.
        # Reserve the full remainder, including after a retraction resumes.
        span = len(req.origin_input_ids) + req.sampling_params.max_new_tokens
        # Same values as t.gpu_budget(prefix), without rebuilding the slot sets
        # for every waiting request.
        resident, unpinned, gpu_free, gpu_reserved, hbm_free = self._budget_inputs()
        gpu_idle = len(unpinned) - len(prefix & unpinned)
        gpu_hit = len(prefix & resident)
        gpu_needed = span - gpu_hit
        cpu_reserved = sum(r.span for r in t.active.values())
        logical_fits = (
            len(t.active) < s.max_running_requests
            and span + cpu_reserved <= s.max_total_num_tokens
        )
        rows = t.cpu.execution_rows.rows
        cpu_fits = logical_fits and span <= rows.max_seqlen_pad
        new = req.extend_input_len
        if s.chunked_prefill_size is not None:
            new = min(new, s.chunked_prefill_size)
        workspace = sdpa_workspace_bytes(
            span, new, rows.num_kv_heads, rows.head_dim, rows.dtype.itemsize,
        )
        workspace_budget = min(sa.adaptive_sdpa_max_bytes, max(
            0, hbm_free - sa.adaptive_hbm_headroom_bytes,
        ))
        chosen = select_backend(
            forced,
            gpu_needed=gpu_needed,
            gpu_available=gpu_free + gpu_idle - gpu_reserved if logical_fits else -1,
            cpu_fits=cpu_fits,
            sdpa_fits=workspace <= workspace_budget,
        )
        if (self.cost_aware and chosen == "directkv" and forced is None
                and logical_fits and self.waiting_is_cheaper(req, gpu_needed,
                                                             gpu_free + gpu_idle - gpu_reserved)):
            chosen = None
            t.stats["cost_deferred_admission"] += 1
        if self.tool_policy is not None:
            req._agos_preferred = self.tool_policy.prefer_directkv(
                req, prefix,
                logical_fits and gpu_needed <= gpu_free + gpu_idle - gpu_reserved,
                cpu_fits and workspace <= workspace_budget,
                forced,
            )
            if req._agos_preferred:
                chosen = "directkv"
        state = (chosen, gpu_free, gpu_idle, gpu_reserved, workspace_budget // (1024**2))
        if (chosen is None or chosen == self.backend) and (
            getattr(req, "_directkv_admission_state", None) != state
        ):
            req._directkv_admission_state = state
            if chosen is None:
                t.stats["deferred_admission"] += 1
                if self.diagnostics and time.monotonic() >= getattr(req, "_agos_next_defer_log", 0):
                    req._agos_next_defer_log = time.monotonic() + 1
                    self.trace("defer", request=req.rid, reason="adaptive_feasibility",
                               cohort=self.backend, queue_age_s=self.queue_age(req),
                               logical_fits=logical_fits, cpu_fits=cpu_fits,
                               gpu_needed=gpu_needed, gpu_free=gpu_free,
                               gpu_reclaimable=gpu_idle, gpu_reserved=gpu_reserved,
                               cuda_free_bytes=hbm_free, sdpa_bytes=workspace,
                               sdpa_budget_bytes=workspace_budget)
            logger.info(
                "Adaptive admission rid=%s selection=%s prefix=%d gpu_prefix=%d "
                "gpu_restore=%d uncached=%d decode_reserve=%d gpu_free=%d "
                "gpu_reclaimable=%d gpu_reserved=%d logical_reserved=%d "
                "sdpa_bytes=%d sdpa_budget=%d",
                req.rid, chosen or "defer", len(prefix), gpu_hit, len(prefix) - gpu_hit,
                req.extend_input_len, span - len(req.fill_ids), gpu_free, gpu_idle,
                gpu_reserved, cpu_reserved, workspace, workspace_budget,
            )
        if chosen is not None and chosen == self.backend:
            # The caller now tries to add the request, which can evict or reserve.
            self._budget = None
        return chosen, span, prefix

    def triton_wait(self, needed, available):
        """Seconds until running Triton requests free enough GPU slots (inf if never)."""
        deficit = needed - available
        if deficit <= 0:
            return 0.0
        running = []
        for rid, reservation in self.tiers.active.items():
            req = self.reqs.get(rid)
            if reservation.backend != "triton" or req is None:
                continue
            remaining = req.sampling_params.max_new_tokens - len(getattr(req, "output_ids", ()) or ())
            running.append((max(remaining, 0), reservation.span))
        for remaining, span in sorted(running):
            deficit -= span
            if deficit <= 0:
                return remaining * self.step_time["triton"]
        return float("inf")

    def waiting_is_cheaper(self, req, needed, available):
        tokens = req.sampling_params.max_new_tokens
        extra = tokens * max(0.0, self.step_time["directkv"] - self.step_time["triton"])
        return self.triton_wait(needed, available) < extra

    def admit(self, req, decision):
        backend, span, prefix = decision
        admission = "readmitted" if hasattr(req, "_directkv_backend") else "selected"
        req._directkv_backend = backend
        self.reqs[req.rid] = req
        self.tiers.active[req.rid] = Reservation(backend, span, prefix)
        self.tiers.stats[f"{admission}_{backend}"] += 1
        if self.diagnostics:
            identity = (req.sampling_params.custom_params or {}).get("agos", {})
            self.trace("admission", request=req.rid, agent=identity.get("agent_id"),
                       turn=identity.get("round"), backend=backend, outcome=admission,
                       prefix=len(prefix), queue_age_s=self.queue_age(req),
                       waiting=len(self.scheduler.waiting_queue), active=len(self.reqs))
        returning = getattr(req, "_agos_return", None)
        if self.tool_policy is not None and returning is not None:
            if getattr(req, "_agos_preferred", False):
                self.tiers.stats["agos_heuristic_directkv_admissions"] += 1
            self.tool_policy.log("admit", agent=returning[0], request=req.rid,
                                 turn=req.sampling_params.custom_params["agos"]["round"],
                                 tool_call=returning[1], backend=backend, outcome=admission,
                                 queue_age_s=self.queue_age(req))

    def begin(self, batch):
        self.step_started = time.monotonic()
        if self.diagnostics:
            self.batch_started = time.monotonic()
            if self.batch_started - self.last_progress >= 1:
                self.progress("batch_begin", batch_size=len(batch.reqs),
                              forward_mode=str(batch.forward_mode))
        self.tiers.current_reqs = [req.rid for req in batch.reqs]
        self.tiers.current_backend = self.backend
        if any(self.tiers.active[rid].backend != self.backend for rid in self.tiers.current_reqs):
            raise RuntimeError("Adaptive scheduler created a mixed-backend batch")

    def end(self, batch):
        if self.step_started is not None and self.backend in self.spent:
            # With the overlap scheduler disabled, process_batch_result has
            # synchronized, so host time covers the GPU work of this step.
            elapsed = time.monotonic() - self.step_started
            served = max(1, len(batch.reqs)) if self.share_per_request else 1
            self.spent[self.backend] += elapsed / served
            self.step_started = None
            mode = getattr(batch, "forward_mode", None)
            if mode is not None and mode.is_decode():
                self.step_time[self.backend] += 0.2 * (elapsed - self.step_time[self.backend])
            if mode is not None:
                phase = "decode" if mode.is_decode() else "extend"
                self.tiers.stats[f"step_{self.backend}_{phase}_seconds"] += elapsed
                self.tiers.stats[f"step_{self.backend}_{phase}_count"] += 1
        if self.diagnostics:
            elapsed = time.monotonic() - self.batch_started
            phase = "decode" if batch.forward_mode.is_decode() else "prefill"
            self.tiers.stats[f"agos_{phase}_host_batch_seconds"] += elapsed
            self.tiers.stats[f"agos_{phase}_host_batch_count"] += 1
            if elapsed >= 1:
                self.progress("batch_end", batch_size=len(batch.reqs),
                              forward_mode=str(batch.forward_mode), elapsed_s=elapsed)
        for req in batch.reqs:
            if req.finished():
                if self.is_aborted(req):
                    self.aborted(req)
                self.release(req)

    def release(self, req):
        self._budget = None
        self.tiers.active.pop(req.rid, None)
        self.reqs.pop(req.rid, None)

    def reset(self):
        self._budget = None
        self.spent = dict.fromkeys(BACKENDS, 0.0)
        self.cohorts = None
        self.backend = None
        self.reqs.clear()
        if self.tool_policy is not None:
            self.tool_policy.reset()
