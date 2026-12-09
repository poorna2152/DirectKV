"""Eager DirectKV attention using SGLang's allocator-owned token KV."""

import logging
import os
from time import perf_counter

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention import directkv_kernel as kernels
from sglang.srt.layers.attention.directkv_kernel import directkv_attend
from sglang.srt.layers.attention.directkv_request_pool import (
    load_row_prefix,
    publish_row_suffix,
)

logger = logging.getLogger(__name__)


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
        # Per execution row: positions [seq_len, clean_end) are known to be
        # zero, so the kernel's padded tile never needs re-zeroing there.
        self.clean_end = {}
        # Retained-KV publishes waiting for the end-of-forward synchronize.
        self.publish = []
        self.decode_plan = None
        self._batched = None

    def batched_decode(self):
        """One kernel launch per layer for all decode requests (DIRECTKV_BATCHED=0 disables)."""
        if self._batched is None:
            self._batched = os.environ.get("DIRECTKV_BATCHED", "1") != "0"
            if self._batched:
                try:
                    self._batched = kernels.has_batched_attend()
                except (AttributeError, RuntimeError) as error:
                    logger.warning("DirectKV batched decode unavailable: %s", error)
                    self._batched = False
            logger.info("DirectKV batched decode: %s", self._batched)
        return self._batched

    @staticmethod
    def tile(past, new):
        """Kernel tile for queries at [past, past + new): aligned past, offset, rows."""
        tile_past = past - past % 64
        offset = past - tile_past
        return tile_past, offset, -(-(offset + new) // 64) * 64

    def init_forward_metadata(self, batch):
        self.batch_rows = []
        self.publish = []
        self.decode_plan = None
        self.step = None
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
        self.step = ("decode" if batch.forward_mode.is_decode() else "extend", perf_counter())
        # A request moved to a new slot (each chunk of a chunked prefill)
        # takes back its parked row first; rows nobody adopted are freed
        # before any new row is allocated.
        for index, length, past, mapping in zip(indices, lengths, prefix, slots):
            if index not in self.leases.mappings and self.leases.adopt(index, mapping[:length], past):
                self.clean_end.pop(index, None)  # the row's tail state is unknown
                self.stats["rows_adopted"] += 1
        self.leases.flush()
        for index, length, past, mapping in zip(indices, lengths, prefix, slots):
            mapping = mapping[:length]
            if index not in self.leases.mappings:
                # A newly leased row holds stale data from its last request.
                self.clean_end.pop(index, None)
            restore = self.leases.prefix_to_load(index, mapping, past)
            tile_past, _, tile_rows = self.tile(past, length - past)
            extent = tile_past + tile_rows
            # Zero only the part of the tile tail not already known to be zero.
            start = max(length, self.clean_end.get(index, length))
            dirty = (start, extent) if extent > start else None
            self.clean_end[index] = max(extent, self.clean_end.get(index, 0))
            self.batch_rows.append((index, length, past, mapping, restore, dirty))

        if batch.forward_mode.is_decode() and self.batch_rows and batch.seq_lens.is_cuda \
                and self.batched_decode():
            # Per request: execution row, new token position and retained
            # slot, the 64-aligned tile past and the query's row in its tile.
            rows, positions, new_slots, tile_pasts, offsets = [], [], [], [], []
            for index, length, past, mapping, _, _ in self.batch_rows:
                tile_past, offset, _ = self.tile(past, 1)
                rows.append(self.rows.row_of(index))
                positions.append(past)
                new_slots.append(int(mapping[past]))
                tile_pasts.append(tile_past)
                offsets.append(offset)
            device = batch.seq_lens.device
            self.decode_plan = (
                rows, positions, new_slots, tile_pasts,
                torch.arange(len(rows), device=device),
                torch.tensor(offsets, device=device),
            )

    def _finish_forward(self, device):
        """Last layer: wait for the GPU once, then publish and commit the batch."""
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        if self.step is not None:
            # From metadata to the last layer's attention: nearly the whole
            # forward, since the synchronize above waits for the GPU.
            mode, started = self.step
            self.stats[f"{mode}_forward_seconds"] += perf_counter() - started
            self.stats[f"{mode}_forward_steps"] += 1
            self.step = None
        for row, retained, slots, past in self.publish:
            publish_row_suffix(row, retained, slots, past)
        for index, length, past, slots, _, _ in self.batch_rows:
            if length > past:  # rows with no new tokens were not loaded
                self.leases.commit(index, slots)
        self.publish = []
        self.batch_rows = []
        self.decode_plan = None

    def _decode_batched(self, q, k, v, layer):
        lid = layer.layer_id
        rows, positions, new_slots, tile_pasts, batch_ids, offsets = self.decode_plan
        count = len(rows)
        key_pool, value_pool = self.rows.get_row_tensor(lid)
        retained_k, retained_v = self.retained.get_kv_buffer(lid)
        for index, _, _, _, restore, dirty in self.batch_rows:
            if restore.numel():
                key, value = self.rows.get_kv(index, lid, len(restore))
                start = perf_counter()
                for row, retained in zip((key, value), (retained_k, retained_v)):
                    load_row_prefix(row, retained, restore)
                self.stats["prefix_copy_seconds"] += perf_counter() - start
                self.stats["prefix_copy_bytes"] += (
                    2 * len(restore) * self.heads * self.dim * key.element_size()
                )
            if dirty is not None:
                # Host writes past every real token; no queued GPU work reads
                # or writes these positions (see clean_end).
                row = self.rows.row_of(index)
                key_pool[row, dirty[0]:dirty[1]].zero_()
                value_pool[row, dirty[0]:dirty[1]].zero_()
        # The GPU writes each new token into its pinned execution row and its
        # retained slot, so no host publish is needed for decode.
        kernels.directkv_write_kv_rows(
            k.reshape(count, self.heads, self.dim).contiguous(),
            v.reshape(count, self.heads, self.dim).contiguous(),
            key_pool, value_pool, retained_k, retained_v, rows, positions, new_slots,
        )
        q_rows = q.reshape(count, -1, self.dim)
        q_pad = q_rows.new_zeros((count, 64, q_rows.shape[1], self.dim))
        q_pad[batch_ids, offsets] = q_rows
        output = kernels.directkv_attend_batched(
            q_pad, key_pool, value_pool, rows, tile_pasts, float(layer.scaling),
        )
        output = output[batch_ids, offsets].reshape(count, -1)
        self.stats["cuda_decode"] += count
        self.stats["cuda_batched_decode_calls"] += 1
        if lid == self.last_layer:
            self._finish_forward(q.device)
        return output

    def _extend_batched(self, q, k, v, layer):
        """Prefill: every 64-row query tile of every request in one launch.

        Tile j of a request is its own batch position with past
        tile_past + 64 j, so its row i sees KV up to tile_past + 64 j + i:
        the same causal prefix as in one call, but spread over
        heads x tiles CTAs instead of heads CTAs.
        """
        lid = layer.layer_id
        key_pool, value_pool = self.rows.get_row_tensor(lid)
        retained_kv = self.retained.get_kv_buffer(lid)
        token_offset = 0
        tiles, rows, pasts, spans = [], [], [], []
        for index, length, past, slots, restore, dirty in self.batch_rows:
            new = length - past
            if new == 0:
                continue
            end = token_offset + new
            tile_past, offset, tile_rows = self.tile(past, new)
            key, value = self.rows.get_kv(index, lid, tile_past + tile_rows)
            if restore.numel():
                start = perf_counter()
                for row, retained in zip((key, value), retained_kv):
                    load_row_prefix(row, retained, restore)
                self.stats["prefix_copy_seconds"] += perf_counter() - start
                self.stats["prefix_copy_bytes"] += (
                    2 * len(restore) * self.heads * self.dim * key.element_size()
                )
            for row, projected in zip((key, value), (k, v)):
                row[0, past:length].copy_(
                    projected[token_offset:end].reshape(new, self.heads, self.dim),
                    non_blocking=True,
                )
            if dirty is not None:
                key[:, dirty[0]:dirty[1]].zero_()
                value[:, dirty[0]:dirty[1]].zero_()
            q_new = q[token_offset:end].reshape(new, -1, self.dim)
            q_pad = q_new.new_zeros((tile_rows, q_new.shape[1], self.dim))
            q_pad[offset:offset + new] = q_new
            count = tile_rows // 64
            tiles.append(q_pad.view(count, 64, q_new.shape[1], self.dim))
            row_id = self.rows.row_of(index)
            rows.extend([row_id] * count)
            pasts.extend(tile_past + 64 * j for j in range(count))
            spans.append((count, offset, new))
            for row, retained in zip((key, value), retained_kv):
                self.publish.append((row, retained, slots, past))
            self.stats["cuda_extend"] += 1
            token_offset = end
        outputs = []
        if tiles:
            output = kernels.directkv_attend_batched(
                torch.cat(tiles), key_pool, value_pool, rows, pasts, float(layer.scaling),
            )
            self.stats["cuda_batched_extend_calls"] += 1
            first = 0
            for count, offset, new in spans:
                block = output[first:first + count].reshape(count * 64, -1, self.dim)
                outputs.append(block[offset:offset + new].reshape(new, -1))
                first += count
        if lid == self.last_layer:
            self._finish_forward(q.device)
        if not outputs:
            return q.new_empty((0, self.heads * self.dim))
        return torch.cat(outputs, dim=0)

    def _forward(self, q, k, v, layer, batch, save_kv_cache=True):
        if not save_kv_cache:
            raise ValueError("DirectKV prefix backend requires causal self-attention KV writes")
        if self.decode_plan is not None:
            return self._decode_batched(q, k, v, layer)
        if q.is_cuda and self.batched_decode():
            return self._extend_batched(q, k, v, layer)
        lid = layer.layer_id
        token_offset = 0
        outputs = []
        retained_kv = self.retained.get_kv_buffer(lid)
        for index, length, past, slots, restore, dirty in self.batch_rows:
            new = length - past
            if new == 0:
                continue
            end = token_offset + new
            q_new = q[token_offset:end].reshape(1, new, self.heads, self.dim)
            # The kernel needs a 64-aligned past and a whole number of 64-row
            # query tiles, and its causal mask lets tile row i see KV up to
            # past + i. Round past down to a tile boundary and place the real
            # queries at their offset inside the tile: each one then sees
            # exactly its own causal prefix, for any past and chunk length.
            use_cuda = q.is_cuda
            tile_past, offset, tile_rows = self.tile(past, new)
            extent = tile_past + tile_rows if use_cuda else length
            key, value = self.rows.get_kv(index, lid, extent)
            if restore.numel():
                start = perf_counter()
                for row, retained in zip((key, value), retained_kv):
                    load_row_prefix(row, retained, restore)
                self.stats["prefix_copy_seconds"] += perf_counter() - start
                self.stats["prefix_copy_bytes"] += (
                    2 * len(restore) * self.heads * self.dim * key.element_size()
                )

            # On the kernel path the copy into the pinned row is asynchronous:
            # the kernel runs after it on the same stream, and the retained
            # copy below waits for the sync that follows the kernel.
            for row, projected in zip((key, value), (k, v)):
                row[0, past:length].copy_(
                    projected[token_offset:end].reshape(new, self.heads, self.dim),
                    non_blocking=use_cuda,
                )
            if not use_cuda:
                for row, retained in zip((key, value), retained_kv):
                    publish_row_suffix(row, retained, slots, past)

            if use_cuda:
                if offset or new != tile_rows:
                    # Causal masking hides positions past each real query, but
                    # stale KV in the tile tail could still produce NaNs; the
                    # part not yet known to be zero is cleared (see clean_end).
                    # Padding query rows are zero and their output is dropped.
                    if dirty is not None:
                        key[:, dirty[0]:dirty[1]].zero_()
                        value[:, dirty[0]:dirty[1]].zero_()
                    q_pad = q_new.new_zeros((1, tile_rows, self.heads, self.dim))
                    q_pad[:, offset:offset + new] = q_new
                else:
                    q_pad = q_new.contiguous()
                # Kernels, their descriptor uploads and the row copies above
                # are ordered on this stream. Rows are published to retained
                # KV after the single synchronize at the last layer.
                output = directkv_attend(q_pad, key, value, float(layer.scaling), tile_past)
                for row, retained in zip((key, value), retained_kv):
                    self.publish.append((row, retained, slots, past))
                output = output[:, offset:offset + new]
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

            outputs.append(output.reshape(new, self.heads * self.dim))
            token_offset = end

        if lid == self.last_layer:
            self._finish_forward(q.device)
        if not outputs:
            return q.new_empty((0, self.heads * self.dim))
        return torch.cat(outputs, dim=0)

    forward_extend = _forward
    forward_decode = _forward
