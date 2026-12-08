"""Oracle tool events and residency decisions owned by the eager scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import os
import time

logger = logging.getLogger(__name__)
MODES = ("capacity", "tool_offload", "tool_aware")


def trace(stage, mode, now, **fields):
    logger.info("AgOS %s", json.dumps({
        "stage": stage, "mode": mode, "monotonic_s": now,
        "run_id": os.environ.get("AGOS_RUN_ID"), **fields,
    }, sort_keys=True))


def identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def tokens(value):
    return type(value) is int and value >= 0


def validate_agent(metadata):
    if not isinstance(metadata, dict) or not identifier(metadata.get("agent_id")):
        raise ValueError("agos requires a nonempty agent_id (at most 128 characters)")
    if not tokens(metadata.get("round")):
        raise ValueError("agos requires a nonnegative integer round")
    if "expected_output_tokens" in metadata and not tokens(metadata["expected_output_tokens"]):
        raise ValueError("expected_output_tokens must be a nonnegative integer")
    if "use_generation_upper_bound" in metadata and type(metadata["use_generation_upper_bound"]) is not bool:
        raise ValueError("use_generation_upper_bound must be a boolean")


def validate_tool_event(event):
    validate_agent(event)
    kind = event.get("event")
    if kind not in ("tool_start", "tool_end", "session_end"):
        raise ValueError("unknown AgOS event")
    if kind != "session_end" and not all(identifier(event.get(field)) for field in
                                           ("completed_request_id", "tool_call_id")):
        raise ValueError("tool events require completed_request_id and tool_call_id")
    if kind == "tool_start":
        duration = event.get("expected_tool_duration_s")
        try:
            valid_duration = type(duration) in (int, float) and duration >= 0 and math.isfinite(duration)
        except OverflowError:
            valid_duration = False
        if not valid_duration:
            raise ValueError("expected_tool_duration_s must be finite and nonnegative")
        if not identifier(event.get("tool_type")):
            raise ValueError("tool_type is required")
        if "expected_next_output_tokens" in event and not tokens(event["expected_next_output_tokens"]):
            raise ValueError("expected_next_output_tokens must be a nonnegative integer")


def validate_config(args):
    bounded = (args.agos_hbm_pressure, args.agos_cpu_fraction)
    if (args.agos_policy not in MODES or not all(0 <= x <= 1 for x in bounded)
            or not math.isfinite(args.agos_min_idle_s) or args.agos_min_idle_s < 0
            or not tokens(args.agos_short_output_tokens)
            or not math.isfinite(args.agos_session_ttl_s) or args.agos_session_ttl_s <= 0):
        raise ValueError("Invalid AgOS policy thresholds or mode")


@dataclass
class ToolEvent:
    payload: dict


@dataclass
class Agent:
    round: int
    rid: str
    touched: float
    phase: str = "inference"
    completed_request_id: str = ""
    key: tuple = ()
    call: str = ""
    tool: str = ""
    tool_started: bool = False
    started: float = 0
    duration: float = 0
    expected: int | None = None
    ended: bool = False


class ToolPolicy:
    def __init__(self, scheduler, tiers, clock=time.monotonic):
        self.scheduler, self.tiers, self.clock = scheduler, tiers, clock
        self.args = scheduler.server_args
        validate_config(self.args)
        self.reset()
        self.log("config", **{key: value for key, value in vars(self.args).items()
                              if key.startswith("agos_")})

    def reset(self):
        self.agents = {}
        self.waiting = set()
        self.next_check = self.next_cleanup = 0
        for counter in list(self.tiers.stats):
            if counter.startswith("agos_"):
                del self.tiers.stats[counter]

    def log(self, stage, **fields):
        trace(stage, self.args.agos_policy, self.clock(), **fields)

    def pressure(self):
        free, idle, reserved, _ = self.tiers.gpu_budget(set())
        capacity = self.tiers.capacity
        occupied = capacity - free
        return min(1.0, (occupied + reserved) / capacity) if capacity else 0.0, {
            "gpu_capacity": capacity, "occupied": occupied, "reserved": reserved, "available": free,
            "reclaimable": idle, "queued": len(self.scheduler.waiting_queue),
        }

    def arrival(self, req, ingress=None, retracted=False):
        metadata = (req.sampling_params.custom_params or {}).get("agos")
        if metadata is None:
            return
        name, number = metadata["agent_id"], metadata["round"]
        old = self.agents.get(name)
        now = self.clock()
        if retracted or old and number <= old.round:
            reason = "retracted" if retracted else (
                "duplicate" if number == old.round and req.rid == old.rid else
                "turn_conflict" if number == old.round else "stale_turn")
            self.log("agent_arrival", ingress=ingress, agent=name, request=req.rid,
                     turn=number, outcome="ignored", reason=reason)
            return
        self.waiting.discard(name)
        state = self.agents[name] = Agent(number, req.rid, now)
        self.tiers.stats["agos_registered_turns"] += 1
        if old is None:
            self.tiers.stats["agos_registered_agents"] += 1
        self.log("agent_arrival", ingress=ingress, agent=name, request=req.rid, turn=number,
                 outcome="registered", reason="new_turn")
        if (old and old.tool_started and not old.ended and number == old.round + 1
                and old.completed_request_id == old.rid):
            if old.phase == "waiting":
                self.log("tool_end", agent=name, request=old.rid, turn=old.round, tool_call=old.call,
                         elapsed_s=now - old.started, implicit=True)
            expected = metadata.get("expected_output_tokens", old.expected)
            source = "workload_estimate"
            if expected is None and metadata.get("use_generation_upper_bound"):
                expected = req.sampling_params.max_new_tokens
                source = "generation_upper_bound"
            req._agos_return = (name, old.call, expected, source)
            state.completed_request_id = old.completed_request_id

    def close(self, name, state, reason):
        state.phase = "ended"
        state.ended = True
        state.key = ()
        state.duration = 0
        state.touched = self.clock()
        self.waiting.discard(name)
        self.log("agent_closed", agent=name, request=state.rid, turn=state.round, reason=reason)

    def abort(self, req):
        metadata = (req.sampling_params.custom_params or {}).get("agos")
        if metadata:
            name = metadata["agent_id"]
            state = self.agents.get(name)
            if state is not None and state.rid == req.rid and not state.ended:
                self.close(name, state, "aborted")

    def finish(self, req, key):
        metadata = (req.sampling_params.custom_params or {}).get("agos")
        if not metadata:
            return
        name = metadata["agent_id"]
        state = self.agents.get(name)
        if state is None or state.rid != req.rid or state.ended:
            return
        state.key = key
        state.completed_request_id = req.rid
        state.touched = self.clock()
        if state.phase == "inference":
            state.phase = "ready"
        self.next_check = 0
        slots = set(self.scheduler.tree_cache.match_prefix(list(key)).device_indices.tolist())
        valid = len(slots & (self.tiers.cpu_valid | self.tiers.gpu_slots.keys()))
        outcome = "published" if valid else "no_valid_slots"
        self.tiers.stats[f"agos_prefixes_{outcome}"] += 1
        self.log("prefix_published", agent=name, request=req.rid, turn=state.round,
                 key_tokens=len(key), matched=len(slots), valid=valid, outcome=outcome,
                 reason="radix_inserted")

    def event(self, event):
        name, number, kind = event["agent_id"], event["round"], event["event"]
        state = self.agents.get(name)
        correlation = dict(agent=name, turn=number, event=kind,
                           request=event.get("completed_request_id") or (state.rid if state else None),
                           tool_call=event.get("tool_call_id"),
                           expected_duration_s=event.get("expected_tool_duration_s"))
        self.tiers.stats["agos_tool_events_received"] += 1

        def record(outcome, reason):
            self.tiers.stats[f"agos_tool_events_{outcome}"] += 1
            self.tiers.stats[f"agos_tool_events_{outcome}_{reason}"] += 1
            self.log("tool_event_received", outcome=outcome, reason=reason, **correlation)

        if state is None:
            return record("ignored", "unknown_agent")
        if number != state.round:
            return record("ignored", "stale_turn" if number < state.round else "future_turn")
        if state.ended:
            return record("ignored", "ended")
        now = self.clock()
        if kind == "session_end":
            self.close(name, state, "session_end")
            return record("applied", "session_end")
        call = event["tool_call_id"]
        if state.rid != event["completed_request_id"]:
            return record("ignored", "request_mismatch")
        if state.call and state.call != call:
            return record("ignored", "tool_call_mismatch")
        if kind == "tool_end":
            if state.phase != "waiting":
                # Tombstone an end delivered before its start so a delayed
                # start cannot trigger reclamation or mark the next turn as returning.
                if not state.call:
                    state.call = call
                    return record("ignored", "end_before_start")
                return record("ignored", "duplicate_end")
            self.log("tool_end", agent=name, request=state.rid, turn=number, tool_call=call,
                     elapsed_s=now - state.started, implicit=False)
            state.call, state.phase, state.touched = call, "ready", now
            self.waiting.discard(name)
            return record("applied", "tool_end")
        elif not state.call:
            state.call, state.phase, state.touched = call, "waiting", now
            state.tool_started = True
            state.tool, state.started = event["tool_type"], now
            state.duration = event["expected_tool_duration_s"]
            state.expected = event.get("expected_next_output_tokens")
            self.waiting.add(name)
            self.next_check = 0
            self.log("tool_start", agent=name, request=state.rid, turn=number, tool_call=call,
                     tool_type=state.tool, predicted_s=state.duration)
            return record("applied", "waiting" if state.completed_request_id == state.rid
                          else "pending_publication")
        return record("ignored", "duplicate_or_ended_start")

    def tick(self):
        now = self.clock()
        if now >= self.next_cleanup:
            self.next_cleanup = now + min(30, self.args.agos_session_ttl_s)
            for name, state in list(self.agents.items()):
                if now > max(state.touched, state.started + state.duration) + self.args.agos_session_ttl_s:
                    self.waiting.discard(name)
                    del self.agents[name]
        if not self.waiting or now < self.next_check or self.tiers.pending:
            return
        self.next_check = now + 0.1
        for name in sorted(self.waiting, key=lambda name: (
                -(self.agents[name].started + self.agents[name].duration), name)):
            state = self.agents[name]
            remaining = state.duration - (self.clock() - state.started)
            pressure, load = self.pressure()
            reason, eligible, pinned, invalid = "below_pressure", set(), 0, 0
            matched = cpu_only = gpu_only = dual = None
            if remaining < self.args.agos_min_idle_s or remaining <= 0:
                reason = "short_remaining"
                self.waiting.discard(name)
            elif state.completed_request_id != state.rid:
                reason = "awaiting_publication"
            elif pressure >= self.args.agos_hbm_pressure:
                # Match the committed token key afresh. No saved slot IDs or
                # eviction locks survive between scheduler turns.
                slots = set(self.scheduler.tree_cache.match_prefix(list(state.key)).device_indices.tolist())
                gpu = slots & self.tiers.gpu_slots.keys()
                cpu = slots & self.tiers.cpu_valid
                matched, dual = len(slots), len(cpu & gpu)
                cpu_only, gpu_only = len(cpu) - dual, len(gpu) - dual
                invalid = max(0, len(state.key) - len(cpu | gpu))
                eligible = gpu - self.tiers.pinned()
                pinned = len(gpu - eligible)
                reason = ("eligible" if eligible else "pinned" if pinned else
                          "empty_or_evicted" if not slots else "already_cpu" if cpu else "invalid")
                if not pinned and not eligible:
                    self.waiting.discard(name)
            target = 0
            if eligible:
                target = max(1, math.floor(load["occupied"] + load["reserved"]
                             - self.args.agos_hbm_pressure * self.tiers.capacity) + 1)
            decision = (reason, len(eligible), pinned, invalid, min(target, len(eligible)))
            if getattr(state, "decision", None) != decision:
                state.decision = decision
                self.tiers.stats[f"agos_offload_decisions_{reason}"] += 1
                if not eligible and name not in self.waiting:
                    self.tiers.stats["agos_offloads_noop"] += 1
                self.log("offload_decision", agent=name, request=state.rid, tool_call=state.call,
                         turn=state.round, tool_type=state.tool, remaining_s=remaining,
                         pressure=pressure, pressure_threshold=self.args.agos_hbm_pressure,
                         min_idle_s=self.args.agos_min_idle_s, matched=matched,
                         cpu_only=cpu_only, gpu_only=gpu_only, dual=dual, victim_target=target,
                         victims_requested=min(target, len(eligible)), reason=reason,
                         eligible=len(eligible), pinned=pinned, invalid=invalid, **load)
            if not eligible:
                continue
            # Reclaim only enough slots to bring unbounded pressure below the
            # threshold, or all eligible slots if reservations prevent that.
            # Reclaim already backed slots first to avoid needless D2H.
            chosen = sorted(eligible, key=lambda slot: (slot not in self.tiers.cpu_valid, slot))[:target]
            before = self.tiers.stats["gpu_to_cpu_bytes"]
            started = self.clock()
            try:
                self.tiers.ensure_cpu(chosen, release_idle=True)
            except Exception:
                self.waiting.discard(name)
                self.tiers.stats["agos_offload_errors"] += 1
                self.log("offload_complete", agent=name, request=state.rid, turn=state.round,
                         tool_call=state.call, outcome="error", reclaimed=0,
                         d2h_bytes=None, h2d_bytes=0, pinned=pinned, skipped=len(chosen),
                         migration_s=self.clock() - started)
                logger.exception("AgOS offload failed agent=%s request=%s", name, state.rid)
                continue
            reclaimed = len(set(chosen) - self.tiers.gpu_slots.keys())
            moved = self.tiers.stats["gpu_to_cpu_bytes"] - before
            outcome = ("noop" if not reclaimed else
                       "partial" if reclaimed < target or pinned else "success")
            self.tiers.stats["agos_reclaimed_slots"] += reclaimed
            self.tiers.stats["agos_proactive_d2h_bytes"] += moved
            self.tiers.stats[f"agos_offloads_{outcome}"] += 1
            self.log("offload_complete", agent=name, request=state.rid, tool_call=state.call,
                     turn=state.round, outcome=outcome, reclaimed=reclaimed, d2h_bytes=moved,
                     h2d_bytes=0, pinned=pinned, skipped=len(eligible) - reclaimed,
                     migration_s=self.clock() - started)
            if not pinned and reclaimed == len(eligible):
                self.waiting.discard(name)

    def prefer_directkv(self, req, prefix, triton_fits, directkv_fits, forced):
        returning = getattr(req, "_agos_return", None)
        if returning is None:
            return False
        agent, call, expected, source = returning
        cpu = prefix & self.tiers.cpu_valid
        gpu = prefix & self.tiers.gpu_slots.keys()
        fraction = len(cpu) / len(prefix) if prefix else 0
        pressure, load = self.pressure()
        prefer = (self.args.agos_policy == "tool_aware" and not forced and
                  triton_fits and directkv_fits and bool(prefix) and
                  fraction >= self.args.agos_cpu_fraction and expected is not None and
                  expected <= self.args.agos_short_output_tokens and pressure >= self.args.agos_hbm_pressure)
        if not forced:
            selected = "directkv" if prefer or directkv_fits and not triton_fits else (
                "triton" if triton_fits else None)
        else:
            selected = forced if (triton_fits if forced == "triton" else directkv_fits) else None
        reason = ("forced" if forced else "tool_heuristic" if prefer else
                  "capacity" if selected is not None else "neither_fits")
        outcome = (selected, reason, triton_fits, directkv_fits, len(cpu), len(gpu), len(cpu & gpu))
        if getattr(req, "_agos_selection", None) != outcome:
            req._agos_selection = outcome
            if self.args.agos_policy == "tool_aware" and not forced and triton_fits and directkv_fits:
                self.tiers.stats["agos_heuristic_selection_attempts"] += 1
            self.log("select", agent=agent, request=req.rid, tool_call=call, pressure=pressure,
                     turn=req.sampling_params.custom_params["agos"]["round"],
                     prefix=len(prefix), cpu_only=len(cpu - gpu), gpu_only=len(gpu - cpu),
                     dual=len(cpu & gpu), cpu_valid_fraction=fraction, expected=expected,
                     estimate_source=source if expected is not None else None,
                     triton_fits=triton_fits, directkv_fits=directkv_fits, selected=selected,
                     reason=reason, outcome="deferred" if selected is None else "candidate",
                     **load)
        return prefer
