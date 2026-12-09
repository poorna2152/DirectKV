"""Installation hooks for the SGLang 0.4.9.post6 source layout."""

from importlib.metadata import version
from pathlib import Path
import sys


def replace_once(path, original, replacement):
    text = path.read_text()
    if replacement in text:
        return
    if text.count(original) != 1:
        raise RuntimeError(f"Unexpected SGLang source at {path}: {original!r}")
    path.write_text(text.replace(original, replacement, 1))


def main(site):
    if version("sglang") != "0.4.9.post6":
        raise RuntimeError("DirectKV installation requires SGLang 0.4.9.post6")
    root = site / "sglang" / "srt"
    model_runner = root / "model_executor" / "model_runner.py"
    marker = '        if self.server_args.attention_backend == "ascend" and not self.use_mla_backend:\n'
    replace_once(
        model_runner,
        marker,
        '''        from directkv_startup_hook import init_eager_opt_pool
        if init_eager_opt_pool(self):
            pass
''' + marker.replace('        if ', '        elif ', 1),
    )
    scheduler = root / "managers" / "scheduler.py"
    marker = "        ret[\"load\"] = self.get_load()\n"
    replace_once(
        scheduler, marker,
        '''        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if hasattr(pool, "execution_rows"):
            from directkv_startup_hook import directkv_stats

            ret["directkv"] = directkv_stats(self, pool)

''' + marker,
    )
    # KV-pool occupancy for every backend, so plain Triton servers can be
    # sampled the same way as adaptive ones. Inserted after the marker so the
    # DirectKV block above stays contiguous with it on reinstall.
    replace_once(
        scheduler, marker,
        marker + '''        ret["kv_pool"] = {
            "max_total_num_tokens": int(self.max_total_num_tokens),
            "available_tokens": int(self.token_to_kv_pool_allocator.available_size()),
            "evictable_tokens": int(self.tree_cache.evictable_size()),
            "protected_tokens": int(self.tree_cache.protected_size()),
            "running_reqs": len(self.running_batch.reqs),
            "waiting_reqs": len(self.waiting_queue),
        }
''',
    )
    # A chunked request can hold a radix lock between batches while both
    # waiting_queue and running_batch are empty.
    marker = ("            len(self.waiting_queue) == 0\n"
              "            and self.running_batch.is_empty()\n"
              "            and (self.pp_size")
    replace_once(
        scheduler, marker,
        marker.replace("            and self.running_batch", "            and self.chunked_req is None\n"
                       "            and self.running_batch"),
    )

    # The reply to GetInternalStateReq is read by the tokenizer's handle loop,
    # which 0.4.9.post6 starts only on the first generate-type call. Without
    # it, /get_server_info hangs on a server started with --skip-server-warmup.
    tokenizer_manager = root / "managers" / "tokenizer_manager.py"
    marker = "        req = GetInternalStateReq()\n"
    replace_once(tokenizer_manager, marker, "        self.auto_create_handle_loop()\n" + marker)

    adaptive_patches(root, model_runner, scheduler)
    tool_policy_patches(root, scheduler)


def adaptive_patches(root, model_runner, scheduler):
    server_args = root / "server_args.py"
    marker = '    attention_backend: Optional[str] = None\n'
    replace_once(server_args, marker, marker + """    adaptive_force: Optional[str] = None
    adaptive_gpu_kv_tokens: Optional[int] = None
    adaptive_sdpa_max_bytes: int = 2 * 1024**3
    adaptive_hbm_headroom_bytes: int = 256 * 1024**2
""")
    marker = '                "aiter",\n'
    replace_once(server_args, marker, '                "adaptive",\n' + marker)
    marker = '                "aiter",\n                "cutlass_mla",\n'
    replace_once(
        server_args,
        marker,
        '                "aiter",\n'
        '                "directkv",\n'
        '                "directkv-smpv2",\n'
        '                "cutlass_mla",\n',
    )
    marker = '        parser.add_argument(\n            "--attention-backend",\n'
    replace_once(server_args, marker, """        parser.add_argument("--adaptive-force", choices=["triton", "directkv"], help="Default path for adaptive requests.")
        parser.add_argument("--adaptive-gpu-kv-tokens", type=int, help="Physical GPU KV token capacity for adaptive mode.")
        parser.add_argument("--adaptive-sdpa-max-bytes", type=int, default=ServerArgs.adaptive_sdpa_max_bytes)
        parser.add_argument("--adaptive-hbm-headroom-bytes", type=int, default=ServerArgs.adaptive_hbm_headroom_bytes)
""" + marker)

    marker = "        self.max_total_num_tokens = self.profile_max_num_token(total_gpu_memory)\n"
    replace_once(model_runner, marker, marker + """        if self.server_args.attention_backend == "adaptive":
            self.adaptive_profiled_gpu_tokens = self.max_total_num_tokens
""")
    marker = (
        "        if max_total_tokens is not None:\n"
        "            if max_total_tokens > self.max_total_num_tokens:\n"
    )
    replace_once(model_runner, marker, """        if self.server_args.attention_backend == "adaptive" and max_total_tokens is not None:
            self.max_total_num_tokens = max_total_tokens
""" + marker.replace("        if ", "        elif ", 1))

    marker = "        self.decode_mem_cache_buf_multiplier = (\n"
    replace_once(scheduler, marker, """        tiers = getattr(self.token_to_kv_pool_allocator.get_kvcache(), "adaptive", None)
        self.adaptive_kv = None
        if tiers is not None:
            from sglang.srt.managers.directkv_adaptive_scheduler import AdaptiveScheduler

            tiers.attach_allocator(self.token_to_kv_pool_allocator)
            self.adaptive_kv = AdaptiveScheduler(tiers, self)

""" + marker)
    marker = "    def get_next_batch_to_run(self) -> Optional[ScheduleBatch]:\n"
    replace_once(scheduler, marker, marker + """        if self.adaptive_kv is not None:
            return self.adaptive_kv.next_batch(self._get_next_batch_to_run)
        return self._get_next_batch_to_run()

    def _get_next_batch_to_run(self) -> Optional[ScheduleBatch]:
""")
    marker = """            req.init_next_round_input(self.tree_cache)
            res = adder.add_one_req(req, has_chunked_req=(self.chunked_req is not None))
"""
    replace_once(scheduler, marker, """            req.init_next_round_input(self.tree_cache)
            if self.adaptive_kv is not None:
                decision = self.adaptive_kv.choose(req)
                if decision[0] != self.adaptive_kv.backend:
                    continue
""" + marker.splitlines(keepends=True)[1] + """            if self.adaptive_kv is not None and req in adder.can_run_list:
                self.adaptive_kv.admit(req, decision)
""")
    # Separate step so an environment patched before this change still updates.
    # Once every request slot is taken (both cohorts), each remaining waiting
    # request would only be deferred; stop instead of running a radix match
    # and an admission check for each of them on every scheduler step.
    marker = """            req.init_next_round_input(self.tree_cache)
            if self.adaptive_kv is not None:
                decision = self.adaptive_kv.choose(req)
"""
    replace_once(scheduler, marker, """            if self.adaptive_kv is not None and self.adaptive_kv.saturated():
                break
""" + marker)
    marker = "                result = self.run_batch(batch)\n                self.process_batch_result(batch, result)\n"
    replace_once(scheduler, marker, """                if self.adaptive_kv is not None:
                    self.adaptive_kv.begin(batch)
""" + marker + """                if self.adaptive_kv is not None:
                    self.adaptive_kv.end(batch)
""")
    marker = "            self._extend_requests_to_queue(retracted_reqs, is_retracted=True)\n"
    replace_once(scheduler, marker, """            if self.adaptive_kv is not None:
                for req in retracted_reqs:
                    self.adaptive_kv.release(req)
""" + marker)
    marker = (
        "            and self.chunked_req is None\n"
        "            and self.running_batch.is_empty()\n"
        "            and (self.pp_size == 1 or all(x.is_empty() for x in self.running_mbs))\n"
    )
    replace_once(scheduler, marker, marker + """            and (self.adaptive_kv is None or not self.adaptive_kv.reqs)
""")
    marker = "            self.token_to_kv_pool_allocator.clear()\n"
    replace_once(scheduler, marker, marker + """            if self.adaptive_kv is not None:
                self.adaptive_kv.reset()
""")
    marker = """        for req in reqs:
            if not req.finished() and (
                recv_req.abort_all or req.rid.startswith(recv_req.rid)
"""
    replace_once(scheduler, marker, """        if self.adaptive_kv is not None:
            reqs = list(self.adaptive_kv.reqs.values())

""" + marker)
    # Validate request-local overrides at the tokenizer's existing error boundary.
    tokenizer = root / "managers" / "tokenizer_manager.py"
    # The pinned tokenizer validates SamplingParams before constructing
    # TokenizedGenerateReqInput. Add the adaptive option check at that point.
    marker = "        sampling_params = SamplingParams(**sampling_kwargs)\n"
    replace_once(tokenizer, marker, marker + """        if self.server_args.attention_backend == "adaptive":
            from directkv_startup_hook import validate_adaptive_override

            validate_adaptive_override(sampling_params)
""")

def tool_policy_patches(root, scheduler):
    args = root / "server_args.py"
    marker = "    adaptive_hbm_headroom_bytes: int = 256 * 1024**2\n"
    replace_once(args, marker, marker + """    agos_policy: str = "capacity"
    agos_hbm_pressure: float = 0.80
    agos_min_idle_s: float = 2.0
    agos_cpu_fraction: float = 0.80
    agos_short_output_tokens: int = 32
    agos_session_ttl_s: float = 600.0
""")
    marker = '        parser.add_argument("--adaptive-force", choices=["triton", "directkv"], help="Default path for adaptive requests.")\n'
    replace_once(args, marker, """        parser.add_argument("--agos-policy", choices=["capacity", "tool_offload", "tool_aware"], default=ServerArgs.agos_policy)
        parser.add_argument("--agos-hbm-pressure", type=float, default=ServerArgs.agos_hbm_pressure)
        parser.add_argument("--agos-min-idle-s", type=float, default=ServerArgs.agos_min_idle_s)
        parser.add_argument("--agos-cpu-fraction", type=float, default=ServerArgs.agos_cpu_fraction)
        parser.add_argument("--agos-short-output-tokens", type=int, default=ServerArgs.agos_short_output_tokens)
        parser.add_argument("--agos-session-ttl-s", type=float, default=ServerArgs.agos_session_ttl_s)
""" + marker)

    marker = "    def process_input_requests(self, recv_reqs: List):\n        for recv_req in recv_reqs:\n"
    old_dispatch = """    def process_input_requests(self, recv_reqs: List):
        from directkv_tool_policy import ToolEvent

        for recv_req in recv_reqs:
            if isinstance(recv_req, ToolEvent):
                if self.adaptive_kv is not None and self.adaptive_kv.tool_policy is not None:
                    self.adaptive_kv.tool_policy.event(recv_req.payload)
                continue
"""
    new_dispatch = old_dispatch.replace(
        "if self.adaptive_kv is not None and self.adaptive_kv.tool_policy is not None:",
        "if self.adaptive_kv is not None:",
    ).replace("self.adaptive_kv.tool_policy.event(", "self.adaptive_kv.tool_event(")
    replace_once(scheduler, old_dispatch if old_dispatch in scheduler.read_text() else marker,
                 new_dispatch)
    tool_ingress_patches(scheduler)

    http = root / "entrypoints" / "http_server.py"
    marker = '@app.api_route("/generate", methods=["POST", "PUT"])\n'
    replace_once(http, marker, """@app.post("/agos/tool_event", status_code=202)
async def agos_tool_event(event: dict):
    from directkv_tool_policy import ToolEvent, validate_tool_event

    try:
        validate_tool_event(event)
    except ValueError as exc:
        return _create_error_response(exc)
    manager = _global_state.tokenizer_manager
    manager.send_to_scheduler.send_pyobj(ToolEvent(event))
    return {"enqueued": True}


""" + marker)


def tool_ingress_patches(scheduler):
    marker = "    def _add_request_to_queue(self, req: Req):\n"
    replace_once(scheduler, marker, marker + """        if self.adaptive_kv is not None:
            self.adaptive_kv.arrival(req, "_add_request_to_queue")
""")
    marker = "    def _extend_requests_to_queue(self, reqs: List[Req], is_retracted: bool = False):\n"
    old_hook = """        if not is_retracted and self.adaptive_kv is not None and self.adaptive_kv.tool_policy is not None:
            for req in reqs:
                self.adaptive_kv.tool_policy.arrival(req)
"""
    hook = """        if self.adaptive_kv is not None:
            for req in reqs:
                self.adaptive_kv.arrival(req, "_extend_requests_to_queue", is_retracted)
"""
    # Upgrade an installed copy as well as a pristine wheel.
    original = marker + old_hook if marker + old_hook in scheduler.read_text() else marker
    replace_once(scheduler, original, marker + hook)
    marker = "            req = self.waiting_queue.pop(i)\n"
    replace_once(scheduler, marker, marker + """            if self.adaptive_kv is not None:
                self.adaptive_kv.aborted(req)
""")
    marker = "            if self.adaptive_kv is not None and req in adder.can_run_list:\n                self.adaptive_kv.admit(req, decision)\n"
    replace_once(scheduler, marker, marker + """            elif self.adaptive_kv is not None:
                self.adaptive_kv.prefill_deferred(req, res)
""")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
