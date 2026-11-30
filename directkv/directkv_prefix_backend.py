"""Eager DirectKV attention using SGLang's allocator-owned token KV."""

from time import perf_counter

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.directkv_kernel import directkv_attend
from sglang.srt.layers.attention.directkv_request_pool import (
    load_row_prefix,
    publish_row_suffix,
)


class DirectKVPrefixBackend(AttentionBackend):
    def __init__(self, runner):
        super().__init__()
        self.retained = runner.token_to_kv_pool
        self.leases = self.retained.execution_rows
        self.rows = self.leases.rows
        self.heads = self.rows.num_kv_heads
        self.dim = self.rows.head_dim
        self.last_layer = self.retained.end_layer
        self.stats = self.retained.stats
        self.batch_rows = []

    def init_forward_metadata(self, batch):
        self.batch_rows = []
        if batch.forward_mode.is_idle():
            return
        indices = batch.req_pool_indices.tolist()
        lengths = batch.seq_lens.tolist()
        prefix = batch.extend_prefix_lens_cpu
        if batch.forward_mode.is_decode():
            prefix = [n - 1 for n in lengths]
        else:
            self.stats["prefill_batches"] += 1
            self.stats["prefill_prefix_tokens"] += sum(prefix)
            computed = batch.input_ids.numel()
            if computed != sum(lengths) - sum(prefix):
                raise RuntimeError("DirectKV prefill input and scheduler token mapping disagree")
            self.stats["prefill_computed_tokens"] += computed

        # Read the final scheduler mapping, including canonical slots installed
        # by cache_unfinished_req. One transfer covers the whole forward batch.
        slots = batch.req_to_token_pool.req_to_token[
            batch.req_pool_indices, :max(lengths)
        ].to(device="cpu", dtype=torch.long)
        for index, length, past, mapping in zip(indices, lengths, prefix, slots):
            mapping = mapping[:length]
            restore = self.leases.prefix_to_load(index, mapping, past)
            self.batch_rows.append((index, length, past, mapping, restore))

    def _forward(self, q, k, v, layer, batch, save_kv_cache=True):
        if not save_kv_cache:
            raise ValueError("DirectKV prefix backend requires causal self-attention KV writes")
        lid = layer.layer_id
        token_offset = 0
        outputs = []
        retained_kv = self.retained.get_kv_buffer(lid)
        for index, length, past, slots, restore in self.batch_rows:
            new = length - past
            if new == 0:
                continue
            end = token_offset + new
            q_new = q[token_offset:end].reshape(1, new, self.heads, self.dim)
            aligned = past % 64 == 0
            use_cuda = aligned and (new % 64 == 0 or batch.forward_mode.is_decode())
            extent = past + 64 if use_cuda and new == 1 else length
            key, value = self.rows.get_kv(index, lid, extent)
            if restore.numel():
                start = perf_counter()
                for row, retained in zip((key, value), retained_kv):
                    load_row_prefix(row, retained, restore)
                self.stats["prefix_copy_seconds"] += perf_counter() - start
                self.stats["prefix_copy_bytes"] += (
                    2 * len(restore) * self.heads * self.dim * key.element_size()
                )

            for row, projected, retained in zip((key, value), (k, v), retained_kv):
                row[0, past:length].copy_(
                    projected[token_offset:end].reshape(new, self.heads, self.dim),
                    non_blocking=False,
                )
                publish_row_suffix(row, retained, slots, past)

            if use_cuda:
                if new == 1:
                    # Causal masking excludes padded positions for the valid
                    # query. Zero KV padding avoids stale NaNs in the tile.
                    key[:, length:].zero_()
                    value[:, length:].zero_()
                    q_pad = q_new.new_zeros((1, 64, self.heads, self.dim))
                    q_pad[:, :1] = q_new
                else:
                    q_pad = q_new.contiguous()
                output = directkv_attend(q_pad, key, value, float(layer.scaling), past)
                # The kernel reads pinned rows asynchronously. Finish before
                # the host can modify or recycle a row or launch another call
                # using the extension's shared descriptors.
                torch.cuda.current_stream(q.device).synchronize()
                output = output[:, :new]
                self.stats["cuda_decode" if new == 1 else "cuda_extend"] += 1
            else:
                # Blocking transfers also protect the host row from reuse.
                if q.is_cuda:
                    self.stats["sdpa_staged_kv_bytes"] += (key.numel() + value.numel()) * key.element_size()
                key_gpu = key.to(q.device).transpose(1, 2)
                value_gpu = value.to(q.device).transpose(1, 2)
                mask = None
                if new > 1:
                    mask = torch.ones((new, length), device=q.device, dtype=torch.bool)
                    mask.tril_(diagonal=past)
                output = F.scaled_dot_product_attention(
                    q_new.transpose(1, 2), key_gpu, value_gpu, attn_mask=mask,
                    scale=layer.scaling,
                ).transpose(1, 2)
                self.stats["sdpa_decode" if batch.forward_mode.is_decode() else "sdpa_extend"] += 1

            if lid == self.last_layer:
                self.leases.commit(index, slots)
            outputs.append(output.reshape(new, self.heads * self.dim))
            token_offset = end

        if lid == self.last_layer:
            self.batch_rows = []
        if not outputs:
            return q.new_empty((0, self.heads * self.dim))
        return torch.cat(outputs, dim=0)

    forward_extend = _forward
    forward_decode = _forward
