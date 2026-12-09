"""Physical KV residency behind the pinned scheduler's logical token slots."""

from dataclasses import dataclass, field
import logging

import torch

logger = logging.getLogger(__name__)


@dataclass
class Reservation:
    backend: str
    span: int
    slots: set[int] = field(default_factory=set)


def sdpa_workspace_bytes(span, suffix, heads, dim, itemsize):
    # Conservative math SDPA bound: four fp32 score-sized buffers, bool
    # mask, plus staged BF16 KV and fp32 Q/K/V/output intermediates.
    query = max(1, suffix)
    return (16 * heads + 1) * span * query + (
        2 * span * itemsize + 8 * (span + query)
    ) * heads * dim


def select_backend(forced, *, gpu_needed, gpu_available, cpu_fits, sdpa_fits):
    if forced != "directkv" and gpu_needed <= gpu_available:
        return "triton"
    if forced != "triton" and cpu_fits and sdpa_fits:
        return "directkv"
    return None


class TieredKV:
    """Single-threaded residency management. The radix tree owns logical IDs."""

    def __init__(self, cpu, gpu, capacity, layers, start_layer, slot_bytes,
                 *, transfer_chunk=16):
        self.cpu, self.gpu = cpu, gpu
        self.capacity = capacity
        self.layers = range(start_layer, start_layer + layers)
        self.slot_bytes = slot_bytes
        self.transfer_chunk = transfer_chunk
        self._stage = None  # pinned staging buffer for GPU<->CPU copies
        self.stats = cpu.stats
        self.gpu_free = set(range(1, capacity + 1))
        self.gpu_slots = {}
        self.cpu_valid = set()
        self.active = {}
        self.pending = {}
        # Optional callback(count) that frees idle logical KV (for example by
        # evicting unlocked radix leaves) until count GPU slots are free.
        # When set, _make_room drops idle KV instead of copying it to CPU.
        self.evict_idle = None

    def attach_allocator(self, allocator):
        free, clear = allocator.free, allocator.clear

        def free_logical(indices):
            result = free(indices)
            if allocator.is_not_in_free_group and indices.numel():
                self.release_logical(indices.tolist())
            return result

        def clear_logical():
            result = clear()
            self.reset()
            return result

        allocator.free = free_logical
        allocator.clear = clear_logical

    def reset(self):
        self.gpu_free = set(range(1, self.capacity + 1))
        self.gpu_slots.clear()
        self.cpu_valid.clear()
        self.active.clear()
        self.pending.clear()

    def release_logical(self, slots):
        for slot in slots:
            self.cpu_valid.discard(slot)
            self.release_gpu(slot)
        # Canonicalization may free duplicate slots before the next forward.
        for reservation in self.active.values():
            reservation.slots.difference_update(slots)

    def release_gpu(self, slot):
        physical = self.gpu_slots.pop(slot, None)
        if physical is not None:
            self.gpu_free.add(physical)

    def pinned(self):
        return set().union(*(
            req.slots for req in self.active.values() if req.backend == "triton"
        ))

    def gpu_budget(self, prefix):
        resident = self.gpu_slots.keys()
        pinned = self.pinned()
        reclaimable = len(resident - pinned - prefix)
        reserved = sum(
            req.span - len(req.slots & resident)
            for req in self.active.values() if req.backend == "triton"
        )
        return len(self.gpu_free), reclaimable, reserved, len(prefix & resident)

    def _copy(self, slots, physical, to_cpu):
        """Copy all layers, then publish residency. CPU transfers block."""
        if not slots:
            return
        probe = self.gpu.get_key_buffer(self.layers.start)
        if probe.is_cuda:
            self._copy_staged(slots, physical, to_cpu, probe)
        else:
            self._copy_direct(slots, physical, to_cpu)
        self.stats["gpu_to_cpu_bytes" if to_cpu else "cpu_to_gpu_bytes"] += (
            len(slots) * self.slot_bytes
        )

    def _staging(self, rows, like):
        """Reusable pinned buffer: one [rows, heads, dim] slice per layer and K/V."""
        shape = (2 * len(self.layers), rows) + tuple(like.shape[1:])
        if self._stage is None or self._stage.shape[1] < rows or self._stage.dtype != like.dtype:
            self._stage = torch.empty(shape, dtype=like.dtype, pin_memory=True)
        return self._stage

    def _copy_staged(self, slots, physical, to_cpu, probe):
        # Gather each layer's K and V on one side, move them through a pinned
        # buffer with asynchronous copies, and synchronize once per chunk. The
        # per-layer, 16-token blocking copies through pageable memory this
        # replaces dominated the decode step whenever the radix cache demoted
        # idle KV to make room.
        stream = torch.cuda.current_stream(probe.device)
        chunk = max(self.transfer_chunk, 256)
        pairs = [(host, device) for layer in self.layers
                 for host, device in zip(self.cpu.get_kv_buffer(layer), self.gpu.get_kv_buffer(layer))]
        for start in range(0, len(slots), chunk):
            n = min(chunk, len(slots) - start)
            logical = torch.tensor(slots[start:start + n], dtype=torch.long)
            gpu_idx = torch.tensor(physical[start:start + n], dtype=torch.long, device=probe.device)
            stage = self._staging(chunk, probe)
            if to_cpu:
                for i, (_, device) in enumerate(pairs):
                    stage[i, :n].copy_(device.index_select(0, gpu_idx), non_blocking=True)
                stream.synchronize()
                for i, (host, _) in enumerate(pairs):
                    host.index_copy_(0, logical, stage[i, :n])
            else:
                for i, (host, _) in enumerate(pairs):
                    torch.index_select(host, 0, logical, out=stage[i, :n])
                for i, (_, device) in enumerate(pairs):
                    device.index_copy_(0, gpu_idx, stage[i, :n].to(device.device, non_blocking=True))
                # The next chunk reuses the staging buffer.
                stream.synchronize()

    def _copy_direct(self, slots, physical, to_cpu):
        for start in range(0, len(slots), self.transfer_chunk):
            logical = torch.tensor(slots[start:start + self.transfer_chunk], dtype=torch.long)
            for layer in self.layers:
                cpu_kv = self.cpu.get_kv_buffer(layer)
                gpu_kv = self.gpu.get_kv_buffer(layer)
                gpu_idx = torch.tensor(
                    physical[start:start + self.transfer_chunk],
                    dtype=torch.long, device=gpu_kv[0].device,
                )
                for host, device in zip(cpu_kv, gpu_kv):
                    if to_cpu:
                        host.index_copy_(0, logical, device.index_select(0, gpu_idx).cpu())
                    else:
                        device.index_copy_(
                            0, gpu_idx, host.index_select(0, logical).to(device.device)
                        )

    def ensure_cpu(self, slots, *, release_idle=False):
        missing = sorted(set(slots) - self.cpu_valid)
        if not self.gpu_slots.keys() >= set(missing):
            raise RuntimeError("Adaptive prefix has no valid KV in either tier")
        self._copy(missing, [self.gpu_slots[slot] for slot in missing], to_cpu=True)
        self.cpu_valid.update(missing)
        if release_idle:
            idle = (set(slots) & self.gpu_slots.keys()) - self.pinned()
            for slot in sorted(idle):
                self.release_gpu(slot)
                self.stats["gpu_slots_demoted"] += 1

    def _make_room(self, count, protect):
        shortage = count - len(self.gpu_free)
        if shortage <= 0:
            return
        if self.evict_idle is not None:
            before = len(self.gpu_free)
            self.evict_idle(count)
            self.stats["gpu_slots_evicted"] += len(self.gpu_free) - before
            shortage = count - len(self.gpu_free)
            if shortage <= 0:
                return
        idle = sorted(self.gpu_slots.keys() - self.pinned() - protect)
        if len(idle) < shortage:
            raise RuntimeError("Adaptive GPU reservation exceeded available slots")
        self.ensure_cpu(idle[:shortage], release_idle=True)

    def prepare_gpu(self, prefix, suffix):
        restore = sorted(set(prefix) - self.gpu_slots.keys())
        if not self.cpu_valid.issuperset(restore):
            raise RuntimeError("Adaptive prefix has no valid KV in either tier")
        if self.pending or set(suffix) & self.gpu_slots.keys():
            raise RuntimeError("Adaptive GPU writes overlap published slots")
        self._make_room(len(restore) + len(suffix), set(prefix))
        restored = {slot: self.gpu_free.pop() for slot in restore}
        try:
            self._copy(restore, list(restored.values()), to_cpu=False)
        except BaseException:
            self.gpu_free.update(restored.values())
            raise
        self.gpu_slots.update(restored)
        self.pending = {slot: self.gpu_free.pop() for slot in suffix}
        return self.gpu_slots | self.pending

    def prepare_gpu_decode(self, suffix):
        """prepare_gpu for decode steps whose prefixes are already resident.

        Returns only the new slots' physical IDs; callers keep the rest.
        """
        if self.pending or not self.gpu_slots.keys().isdisjoint(suffix):
            raise RuntimeError("Adaptive GPU writes overlap published slots")
        self._make_room(len(suffix), set())
        self.pending = {slot: self.gpu_free.pop() for slot in suffix}
        return self.pending

    def complete_forward(self, backend, suffix):
        if backend == "triton":
            if self.pending.keys() != set(suffix):
                raise RuntimeError("Adaptive GPU completion does not match reserved writes")
            self.gpu_slots.update(self.pending)
            self.pending.clear()
        else:
            self.cpu_valid.update(suffix)

    def snapshot(self):
        free, idle, reserved, _ = self.gpu_budget(set())
        return {
            "gpu_capacity_slots": self.capacity,
            "gpu_free_slots": free,
            "gpu_reclaimable_slots": idle,
            "gpu_reserved_slots": reserved,
            "gpu_resident_slots": len(self.gpu_slots),
            "cpu_valid_slots": len(self.cpu_valid),
            "adaptive_gpu_kv_bytes": (self.capacity + 1) * self.slot_bytes,
            "adaptive_active_requests": len(self.active),
        }
