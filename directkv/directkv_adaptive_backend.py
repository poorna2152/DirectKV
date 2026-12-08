"""Run one SGLang Triton or DirectKV forward over a homogeneous batch."""

from copy import copy
from dataclasses import replace
import os
from time import monotonic
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.directkv_prefix_backend import DirectKVPrefixBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend


class AdaptiveAttentionBackend(AttentionBackend):
    def __init__(self, runner):
        super().__init__()
        self.diagnostics = os.environ.get("AGOS_DIAGNOSTICS") == "1"
        self.mode = runner.server_args.agos_policy
        self.tiers = runner.token_to_kv_pool.adaptive
        self.directkv = DirectKVPrefixBackend(runner)
        physical_runner = copy(runner)
        logical = runner.req_to_token_pool
        self.physical_table = torch.empty_like(logical.req_to_token)
        physical_runner.req_to_token_pool = SimpleNamespace(
            size=logical.size, req_to_token=self.physical_table,
        )
        physical_runner.token_to_kv_pool = self.tiers.gpu
        self.triton = TritonAttnBackend(physical_runner)

    def init_forward_metadata(self, batch):
        tiers = self.tiers
        decode = batch.forward_mode.is_decode()
        lengths = batch.seq_lens.tolist()
        prefixes = [length - 1 for length in lengths] if decode else batch.extend_prefix_lens_cpu
        indices = batch.req_pool_indices.tolist()
        mappings = batch.req_to_token_pool.req_to_token[
            batch.req_pool_indices, :max(lengths)
        ].tolist()
        mappings = [row[:length] for row, length in zip(mappings, lengths)]
        self.suffix = batch.out_cache_loc.tolist()
        mapped_suffix = [slot for row, past in zip(mappings, prefixes) for slot in row[past:]]
        if self.suffix != mapped_suffix or len(indices) != len(tiers.current_reqs):
            raise RuntimeError("Adaptive KV slots disagree with the scheduler mapping")
        for rid, row in zip(tiers.current_reqs, mappings):
            tiers.active[rid].slots = set(row)
        prefix = {slot for row, past in zip(mappings, prefixes) for slot in row[:past]}
        self.backend = tiers.current_backend
        self.last_layer = tiers.layers.stop - 1
        self.batch = batch
        if self.diagnostics:
            started = monotonic()
            before_d2h = tiers.stats["gpu_to_cpu_bytes"]
            before_h2d = tiers.stats["cpu_to_gpu_bytes"]
        if self.backend == "directkv":
            tiers.ensure_cpu(prefix, release_idle=True)
            self.impl = self.directkv
        else:
            physical = tiers.prepare_gpu(prefix, self.suffix)
        if self.diagnostics:
            elapsed = monotonic() - started
            d2h = tiers.stats["gpu_to_cpu_bytes"] - before_d2h
            h2d = tiers.stats["cpu_to_gpu_bytes"] - before_h2d
            if d2h or h2d or elapsed >= 1:
                from directkv_tool_policy import trace

                trace("migration", self.mode, monotonic(), backend=self.backend,
                      requests=tiers.current_reqs, forward_mode=str(batch.forward_mode),
                      d2h_bytes=d2h, h2d_bytes=h2d, elapsed_s=elapsed)
        if self.backend == "triton":
            for index, row in zip(indices, mappings):
                self.physical_table[index, :len(row)] = torch.tensor(
                    [physical[slot] for slot in row], dtype=torch.int32,
                    device=self.physical_table.device,
                )
            self.batch = replace(
                batch,
                token_to_kv_pool=tiers.gpu,
                out_cache_loc=torch.tensor(
                    [physical[slot] for slot in self.suffix],
                    dtype=batch.out_cache_loc.dtype, device=batch.out_cache_loc.device,
                ),
            )
            self.impl = self.triton
            if not decode:
                tiers.stats["triton_prefill_computed_tokens"] += batch.input_ids.numel()
                tiers.stats["triton_prefill_prefix_tokens"] += sum(prefixes)
        self.impl.init_forward_metadata(self.batch)

    def _forward(self, q, k, v, layer, batch, save_kv_cache=True):
        output = self.impl.forward(q, k, v, layer, self.batch, save_kv_cache=save_kv_cache)
        if self.backend == "triton":
            path = "triton_decode" if batch.forward_mode.is_decode() else "triton_extend"
            self.tiers.stats[path] += 1
        if layer.layer_id == self.last_layer:
            if self.backend == "triton":
                # Synchronize before publishing physical IDs to the scheduler.
                torch.cuda.current_stream(q.device).synchronize()
            self.tiers.complete_forward(self.backend, self.suffix)
            self.batch = None
        return output

    forward_extend = _forward
    forward_decode = _forward
