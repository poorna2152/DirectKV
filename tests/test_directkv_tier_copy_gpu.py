"""The staged GPU<->CPU tier copy moves exactly the requested slots, in both directions."""
from types import SimpleNamespace

import pytest
import torch

from directkv.directkv_tiers import TieredKV

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class Pool:
    def __init__(self, layers, slots, device, pin=False):
        self.kv = [[torch.zeros((slots, 4, 8), dtype=torch.bfloat16, device=device) for _ in range(2)]
                   for _ in range(layers)]
        if pin:
            self.kv = [[t.pin_memory() for t in pair] for pair in self.kv]
        self.stats = {"gpu_to_cpu_bytes": 0, "cpu_to_gpu_bytes": 0}

    def get_kv_buffer(self, layer):
        return self.kv[layer]

    def get_key_buffer(self, layer):
        return self.kv[layer][0]


@pytest.mark.parametrize("count", [1, 16, 255, 256, 700])
def test_staged_copy_matches_direct(count):
    torch.manual_seed(count)
    layers, cap = 3, 1024
    cpu, gpu = Pool(layers, cap + 1, "cpu", pin=True), Pool(layers, cap + 1, "cuda")
    tiers = TieredKV(cpu, gpu, cap, layers, 0, 1, transfer_chunk=16)
    for pair in gpu.kv:
        for t in pair:
            t.copy_(torch.randn_like(t, dtype=torch.float32).to(torch.bfloat16))
    logical = torch.randperm(cap)[:count].add(1).tolist()
    physical = torch.randperm(cap)[:count].add(1).tolist()
    tiers._copy(logical, physical, to_cpu=True)
    for layer in range(layers):
        for host, device in zip(cpu.kv[layer], gpu.kv[layer]):
            assert torch.equal(host[logical], device[physical].cpu())
    # Back to different GPU slots.
    target = torch.randperm(cap)[:count].add(1).tolist()
    for pair in gpu.kv:
        for t in pair:
            t.zero_()
    tiers._copy(logical, target, to_cpu=False)
    for layer in range(layers):
        for host, device in zip(cpu.kv[layer], gpu.kv[layer]):
            assert torch.equal(device[target].cpu(), host[logical])
    assert cpu.stats["gpu_to_cpu_bytes"] == cpu.stats["cpu_to_gpu_bytes"] == count
