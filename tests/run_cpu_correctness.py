"""Run the pool tests with the pinned SGLang wheel and CPU PyTorch.

Only imports unrelated to CPU caching are stubbed. The request pool, token
allocator, radix tree, and DirectKV storage use their production source.
"""

from importlib.metadata import distribution
from pathlib import Path
import sys
from types import ModuleType

import torch


def module(name, **attributes):
    result = ModuleType(name)
    vars(result).update(attributes)
    sys.modules[name] = result
    return result


def main():
    wheel = distribution("sglang")
    assert wheel.version == "0.4.9.post6", wheel.version
    module("sglang", __path__=[str(wheel.locate_file("sglang"))])
    module(
        "sglang.srt.utils",
        get_bool_env_var=lambda *args, **kwargs: False,
        is_cuda=lambda: False,
        is_npu=lambda: False,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    module("sglang.srt.layers.radix_attention", RadixAttention=object)

    def gpu_only(*args, **kwargs):
        raise AssertionError("GPU KV transfer called in a CPU test")

    module(
        "sgl_kernel.kvcacheio",
        transfer_kv_per_layer=gpu_only,
        transfer_kv_per_layer_mla=gpu_only,
    )
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from directkv import directkv_pool, directkv_request_pool, directkv_tiers

    sys.modules["sglang.srt.mem_cache.directkv_tiers"] = directkv_tiers
    sys.modules["sglang.srt.mem_cache.directkv_pool"] = directkv_pool
    sys.modules["sglang.srt.layers.attention.directkv_request_pool"] = directkv_request_pool
    module("sglang.srt.layers.attention.directkv_kernel", directkv_attend=gpu_only)
    import pytest

    return pytest.main([
        str(root / "tests/test_directkv_correctness.py"),
        str(root / "tests/test_directkv_prefix_cpu.py"),
        str(root / "tests/test_directkv_adaptive_cpu.py"),
        str(root / "tests/test_directkv_tool_policy.py"),
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    if torch.version.cuda is not None:
        raise SystemExit("Run this entry point with a CPU PyTorch build")
    raise SystemExit(main())
