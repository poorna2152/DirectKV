"""Oracle tool events and residency decisions owned by the eager scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import time

logger = logging.getLogger(__name__)
MODES = ("capacity", "tool_offload", "tool_aware")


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
        for counter in ("agos_reclaimed_slots", "agos_offload_errors",
                        "agos_heuristic_directkv_admissions"):
            self.tiers.stats.pop(counter, None)

    def log(self, stage, **fields):
        logger.info("AgOS %s", json.dumps({"stage": stage, **fields}, sort_keys=True))

    def pressure(self):
        free, idle, reserved, _ = self.tiers.gpu_budget(set())
        capacity = self.tiers.capacity
        occupied = capacity - free
        return min(1.0, (occupied + reserved) / capacity), {
            "occupied": occupied, "reserved": reserved, "available": free,
            "reclaimable": idle, "queued": len(self.scheduler.waiting_queue),
        }

    def arrival(self, req):
        metadata = (req.sampling_params.custom_params or {}).get("agos")
        if metadata is None:
            return
        name, number = metadata["agent_id"], metadata["round"]
        old = self.agents.get(name)
        now = self.clock()
        if old and number <= old.round:
            return
        self.waiting.discard(name)
        state = self.agents[name] = Agent(number, req.rid, now)
        if old and old.call and not old.ended and number == old.round + 1:
            if old.phase == "waiting":
                self.log("tool_end", agent=name, request=old.rid, tool_call=old.call,
                         elapsed_s=now - old.started, implicit=True)
            expected = metadata.get("expected_output_tokens", old.expected)
            source = "workload_estimate"
            if expected is None and metadata.get("use_generation_upper_bound"):
                expected = req.sampling_params.max_new_tokens
                source = "generation_upper_bound"
            req._agos_return = (name, old.call, expected, source)
            state.completed_request_id = old.completed_request_id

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

    def event(self, event):
        name, number, kind = event["agent_id"], event["round"], event["event"]
        state = self.agents.get(name)
        if not state or state.round != number or state.ended:
            return
        now = self.clock()
        if kind == "session_end":
            state.phase = "ended"
            state.ended = True
            state.key = ()
            state.duration = 0
            state.touched = now
            self.waiting.discard(name)
            return
        call = event["tool_call_id"]
        if state.rid != event["completed_request_id"] or (state.call and state.call != call):
            return
        if kind == "tool_end":
            if state.phase == "ready" and state.call == call:
                return
            if state.phase == "waiting":
                self.log("tool_end", agent=name, request=state.rid, tool_call=call,
                         elapsed_s=now - state.started, implicit=False)
            state.call, state.phase, state.touched = call, "ready", now
            self.waiting.discard(name)
        elif not state.call:
            state.call, state.phase, state.touched = call, "waiting", now
            state.tool, state.started = event["tool_type"], now
            state.duration = event["expected_tool_duration_s"]
            state.expected = event.get("expected_next_output_tokens")
            self.waiting.add(name)
            self.next_check = 0
            self.log("tool_start", agent=name, request=state.rid, tool_call=call,
                     tool_type=state.tool, predicted_s=state.duration)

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
                invalid = len(state.key) - len(slots & (self.tiers.cpu_valid | self.tiers.gpu_slots.keys()))
                eligible = gpu - self.tiers.pinned()
                pinned = len(gpu - eligible)
                reason = "eligible" if eligible else "no_eligible_slots"
                if not pinned and not eligible:
                    self.waiting.discard(name)
            decision = (reason, len(eligible), pinned, invalid)
            if getattr(state, "decision", None) != decision:
                state.decision = decision
                self.log("offload_decision", agent=name, request=state.rid, tool_call=state.call,
                         tool_type=state.tool, remaining_s=remaining, pressure=pressure,
                         reason=reason, eligible=len(eligible), pinned=pinned, invalid=invalid, **load)
            if not eligible:
                continue
            # Reclaim only enough slots to bring unbounded pressure below the
            # threshold, or all eligible slots if reservations prevent that.
            target = max(1, math.floor(load["occupied"] + load["reserved"]
                                      - self.args.agos_hbm_pressure * self.tiers.capacity) + 1)
            # Reclaim already backed slots first to avoid needless D2H.
            chosen = sorted(eligible, key=lambda slot: (slot not in self.tiers.cpu_valid, slot))[:target]
            before = self.tiers.stats["gpu_to_cpu_bytes"]
            started = self.clock()
            try:
                self.tiers.ensure_cpu(chosen, release_idle=True)
            except Exception:
                self.waiting.discard(name)
                self.tiers.stats["agos_offload_errors"] += 1
                logger.exception("AgOS offload failed agent=%s request=%s", name, state.rid)
                continue
            reclaimed = len(set(chosen) - self.tiers.gpu_slots.keys())
            self.tiers.stats["agos_reclaimed_slots"] += reclaimed
            self.log("offload_complete", agent=name, request=state.rid, tool_call=state.call,
                     reclaimed=reclaimed, d2h_bytes=self.tiers.stats["gpu_to_cpu_bytes"] - before,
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
            self.log("select", agent=agent, request=req.rid, tool_call=call, pressure=pressure,
                     prefix=len(prefix), cpu_only=len(cpu - gpu), gpu_only=len(gpu - cpu),
                     dual=len(cpu & gpu), cpu_valid_fraction=fraction, expected=expected,
                     estimate_source=source if expected is not None else None,
                     triton_fits=triton_fits, directkv_fits=directkv_fits, selected=selected,
                     reason=reason, outcome="deferred" if selected is None else "candidate",
                     **load)
        return prefer
