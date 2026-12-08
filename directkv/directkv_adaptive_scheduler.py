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

    def next_batch(self, get_batch):
        s = self.scheduler
        if self.tool_policy is not None:
            self.tool_policy.tick()
        if self.cohorts is None:
            self.cohorts = {name: Cohort(type(s.running_batch)(reqs=[], batch_is_full=False))
                            for name in BACKENDS}
        elif self.backend is not None:
            self.cohorts[self.backend] = Cohort(s.running_batch, s.last_batch, s.chunked_req)

        first = self.preference
        second = next(name for name in BACKENDS if name != first)
        for backend in (first, second):
            self.backend = backend
            cohort = self.cohorts[backend]
            s.running_batch, s.last_batch, s.chunked_req = cohort.running, cohort.last, cohort.chunked
            batch = get_batch()
            if batch is not None:
                self.preference = next(name for name in BACKENDS if name != backend)
                return batch
            self.cohorts[backend] = Cohort(s.running_batch, None, s.chunked_req)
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
        gpu_free, gpu_idle, gpu_reserved, gpu_hit = t.gpu_budget(prefix)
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
        hbm_free, _ = torch.cuda.mem_get_info()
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
        return chosen, span, prefix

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
        self.tiers.active.pop(req.rid, None)
        self.reqs.pop(req.rid, None)

    def reset(self):
        self.cohorts = None
        self.backend = None
        self.reqs.clear()
        if self.tool_policy is not None:
            self.tool_policy.reset()
