"""
DirectKV startup hook — registers the directkv attention backend in SGLang.

Executed at Python startup via directkv_startup.pth.

Supports two SGLang API generations:
  * ≥ 0.5.x  — uses attention_registry (register_attention_backend decorator)
  * 0.4.x    — patches ModelRunner._get_attention_backend_from_str and
                ModelRunner.init_memory_pool directly

The hook probes which API is present and applies whichever patch fits.
"""

import sys
import os
import builtins

_EDITABLE_SGLANG = "/sgl-workspace/sglang/python/sglang"
_backend_registered = [False]


def _merge_pkg_path(pkg_name, mod=None):
    if mod is None:
        mod = sys.modules.get(pkg_name)
    if mod is None:
        return
    pkg_path = getattr(mod, "__path__", None)
    if pkg_path is None:
        return
    parts = pkg_name.split(".")
    subpath = os.path.join(*parts[1:]) if len(parts) > 1 else ""
    editable = os.path.join(_EDITABLE_SGLANG, subpath) if subpath else _EDITABLE_SGLANG
    if not os.path.isdir(editable):
        return
    current = list(pkg_path)
    if editable not in current:
        current.append(editable)
        mod.__path__ = current


def _ensure_parents_fixed(dotted_name):
    parts = dotted_name.split(".")
    if parts[0] != "sglang":
        return
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            try:
                _orig_import(pkg_name, None, None, (), 0)
            except ImportError:
                return
        _merge_pkg_path(pkg_name)


_orig_import = builtins.__import__


def _directkv_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and isinstance(name, str) and name.split(".")[0] == "sglang":
        _ensure_parents_fixed(name)

    result = _orig_import(name, globals, locals, fromlist, level)

    if isinstance(name, str) and name.split(".")[0] == "sglang":
        _merge_pkg_path(name, sys.modules.get(name))
        pkg = name.rsplit(".", 1)[0] if "." in name else ""
        if pkg:
            _merge_pkg_path(pkg)
        for attr in fromlist or ():
            full = f"{name}.{attr}"
            if full in sys.modules:
                _merge_pkg_path(full)

    # Lazily register once sglang internals are loaded enough.
    if not _backend_registered[0]:
        _try_register()

    return result


builtins.__import__ = _directkv_import


def _try_register():
    """Attempt backend registration; silently skip if not ready yet."""
    # --- Path A: sglang ≥ 0.5 with attention_registry ---
    _reg_mod = sys.modules.get("sglang.srt.layers.attention.attention_registry")
    if _reg_mod is not None and hasattr(_reg_mod, "ATTENTION_BACKENDS"):
        _backend_registered[0] = True
        try:
            _register_via_registry(_reg_mod)
        except Exception:
            pass
        return

    # --- Path B: sglang 0.4.x with ModelRunner._get_attention_backend_from_str ---
    _mr_mod = sys.modules.get("sglang.srt.model_executor.model_runner")
    if _mr_mod is not None and hasattr(_mr_mod, "ModelRunner"):
        _backend_registered[0] = True
        try:
            _register_via_model_runner(_mr_mod)
        except Exception:
            pass
        return


# ---------------------------------------------------------------------------
# Path A: registry-based registration (sglang ≥ 0.5)
# ---------------------------------------------------------------------------

def _register_via_registry(reg_mod):
    ATTENTION_BACKENDS = reg_mod.ATTENTION_BACKENDS
    register_attention_backend = reg_mod.register_attention_backend

    if "directkv" not in ATTENTION_BACKENDS:
        @register_attention_backend("directkv")
        def _create_directkv_backend(runner):
            sa = runner.server_args
            if not sa.disable_radix_cache:
                raise ValueError("directkv requires --disable-radix-cache")
            if not sa.disable_cuda_graph:
                raise ValueError("directkv requires --disable-cuda-graph")
            if getattr(runner, "use_mla_backend", False):
                raise ValueError("directkv does not support MLA models")
            from sglang.srt.layers.attention.directkv_backend import DirectKVBackend
            return DirectKVBackend(runner)

    if "directkv-smpv2" not in ATTENTION_BACKENDS:
        @register_attention_backend("directkv-smpv2")
        def _create_directkv_smpv2_backend(runner):
            sa = runner.server_args
            if not sa.disable_radix_cache:
                raise ValueError("directkv-smpv2 requires --disable-radix-cache")
            if getattr(runner, "use_mla_backend", False):
                raise ValueError("directkv-smpv2 does not support MLA models")
            from sglang.srt.layers.attention.directkv_smpv2_backend import DirectKVSmpV2Backend
            return DirectKVSmpV2Backend(runner)

    # Also add to ATTENTION_BACKEND_CHOICES for argparse
    try:
        import sglang.srt.server_args as _sa
        choices = getattr(_sa, "ATTENTION_BACKEND_CHOICES", None)
        if choices is not None:
            if "directkv" not in choices:
                choices.append("directkv")
            if "directkv-smpv2" not in choices:
                choices.append("directkv-smpv2")
    except ImportError:
        pass

    # Patch _init_pools if present (sglang ≥ 0.5 name)
    try:
        import sglang.srt.model_executor.model_runner_kv_cache_mixin as _mixin
        cls = _mixin.ModelRunnerKVCacheMixin
        if not getattr(cls._init_pools, "_directkv_patched", False):
            _orig = cls._init_pools

            def _patched(self, *args, **kwargs):
                backend = getattr(self.server_args, "attention_backend", None)
                if backend in ("directkv", "directkv-smpv2"):
                    _init_directkv_pools(self)
                else:
                    _orig(self, *args, **kwargs)

            _patched._directkv_patched = True
            cls._init_pools = _patched
    except (ImportError, AttributeError):
        pass


# ---------------------------------------------------------------------------
# Path B: direct ModelRunner patching (sglang 0.4.x)
# ---------------------------------------------------------------------------

def _register_via_model_runner(mr_mod):
    ModelRunner = mr_mod.ModelRunner

    # 1. Patch _get_attention_backend_from_str
    orig_get = getattr(ModelRunner, "_get_attention_backend_from_str", None)
    if orig_get is not None and not getattr(orig_get, "_directkv_patched", False):
        def _patched_get_backend(self, backend_str):
            if backend_str == "adaptive":
                from sglang.srt.layers.attention.directkv_adaptive_backend import (
                    AdaptiveAttentionBackend,
                )

                return AdaptiveAttentionBackend(self)
            if backend_str == "directkv":
                sa = self.server_args
                if hasattr(self.token_to_kv_pool, "execution_rows"):
                    from sglang.srt.layers.attention.directkv_prefix_backend import (
                        DirectKVPrefixBackend,
                    )

                    return DirectKVPrefixBackend(self)
                if not sa.disable_radix_cache:
                    raise ValueError("DirectKV radix requires the installed SGLang 0.4.9.post6 integration")
                if not sa.disable_cuda_graph:
                    raise ValueError(
                        "directkv requires --disable-cuda-graph. "
                        "Add this flag when launching the server."
                    )
                if getattr(self, "use_mla_backend", False):
                    raise ValueError("directkv does not support MLA models.")
                from sglang.srt.layers.attention.directkv_backend import DirectKVBackend
                import logging
                logging.getLogger(__name__).info("Using DirectKV attention backend (CPU-pinned KV cache)")
                return DirectKVBackend(self)
            if backend_str == "directkv-smpv2":
                sa = self.server_args
                if not sa.disable_radix_cache:
                    raise ValueError(
                        "directkv-smpv2 requires --disable-radix-cache."
                    )
                if getattr(self, "use_mla_backend", False):
                    raise ValueError("directkv-smpv2 does not support MLA models.")
                from sglang.srt.layers.attention.directkv_smpv2_backend import DirectKVSmpV2Backend
                import logging
                logging.getLogger(__name__).info(
                    "Using DirectKV-SMPv2 backend (Track B — fused projection)"
                )
                return DirectKVSmpV2Backend(self)
            return orig_get(self, backend_str)

        _patched_get_backend._directkv_patched = True
        ModelRunner._get_attention_backend_from_str = _patched_get_backend

    # 2. Patch init_memory_pool to use DirectKVTokenToKVPool when backend == directkv
    orig_init_pool = getattr(ModelRunner, "init_memory_pool", None)
    if orig_init_pool is not None and not getattr(orig_init_pool, "_directkv_patched", False):
        def _patched_init_pool(self, total_gpu_memory, max_num_reqs=None, max_total_tokens=None):
            orig_init_pool(self, total_gpu_memory, max_num_reqs, max_total_tokens)
            backend = getattr(self.server_args, "attention_backend", None)
            if backend in ("directkv", "directkv-smpv2") and not hasattr(
                self.token_to_kv_pool, "execution_rows"
            ):
                _replace_pool_with_directkv(self)

        _patched_init_pool._directkv_patched = True
        ModelRunner.init_memory_pool = _patched_init_pool


def _replace_pool_with_directkv(runner):
    """Replace the GPU KV pool with a CPU-pinned DirectKVTokenToKVPool."""
    import logging
    import torch
    from sglang.srt.mem_cache.directkv_pool import DirectKVTokenToKVPool
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.layers.dp_attention import get_attention_tp_size

    sa = runner.server_args
    tp = get_attention_tp_size()
    num_kv_heads = runner.model_config.get_num_kv_heads(tp)
    head_dim = runner.model_config.head_dim
    v_head_dim = getattr(runner.model_config, "v_head_dim", None) or head_dim

    runner.token_to_kv_pool = DirectKVTokenToKVPool(
        size=runner.max_total_num_tokens,
        page_size=runner.page_size,
        dtype=runner.kv_cache_dtype,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=runner.num_effective_layers,
        v_head_dim=v_head_dim,
        start_layer=runner.start_layer,
        end_layer=runner.end_layer,
    )

    runner.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        runner.max_total_num_tokens,
        dtype=runner.kv_cache_dtype,
        device=runner.device,
        kvcache=runner.token_to_kv_pool,
    )

    logging.getLogger(__name__).info(
        f"DirectKV pool: {runner.max_total_num_tokens} tokens in CPU-pinned memory"
    )


# ---------------------------------------------------------------------------
# Shared pool init (used by Path A's registry route if it needs it)
# ---------------------------------------------------------------------------

def _init_directkv_pools(runner):
    """Initialise memory pools for the directkv backend (sglang ≥ 0.5 path)."""
    import torch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.directkv_pool import DirectKVTokenToKVPool
    try:
        from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    except ImportError:
        TokenToKVPoolAllocator = None
    from sglang.srt.layers.dp_attention import get_attention_tp_size

    sa = runner.server_args
    max_num_reqs = runner.max_running_requests

    if runner.req_to_token_pool is None:
        runner.req_to_token_pool = ReqToTokenPool(
            size=max_num_reqs,
            max_context_len=runner.model_config.context_len + 4,
            device=runner.device,
            enable_memory_saver=sa.enable_memory_saver,
        )

    tp = get_attention_tp_size()
    num_kv_heads = runner.model_config.get_num_kv_heads(tp)
    head_dim = runner.model_config.head_dim
    v_head_dim = getattr(runner.model_config, "v_head_dim", None) or head_dim

    runner.token_to_kv_pool = DirectKVTokenToKVPool(
        size=runner.max_total_num_tokens,
        page_size=runner.page_size,
        dtype=runner.kv_cache_dtype,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=runner.num_effective_layers,
        v_head_dim=v_head_dim,
        start_layer=runner.start_layer,
        end_layer=runner.end_layer,
    )

    if TokenToKVPoolAllocator is not None:
        runner.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=runner.max_total_num_tokens,
            dtype=runner.kv_cache_dtype,
            device=runner.device,
            kvcache=runner.token_to_kv_pool,
            need_sort=False,
        )


def init_eager_opt_pool(runner):
    """Called before the pinned runner constructs its standard GPU KV pool."""
    from collections import Counter

    import torch

    sa = runner.server_args
    if sa.attention_backend not in ("directkv", "directkv-smpv2", "adaptive"):
        if "directkv" in (sa.prefill_attention_backend, sa.decode_attention_backend):
            raise ValueError("Select DirectKV with --attention-backend directkv")
        return False
    if sa.attention_backend == "directkv-smpv2":
        if not sa.disable_radix_cache:
            raise ValueError("DirectKV radix is available with --attention-backend directkv")
        return False

    adaptive = sa.attention_backend == "adaptive"
    cfg = runner.model_config
    restrictions = {
        "an unquantized OPT model with equal Q/KV heads and head dimension 128": (
            "OPTForCausalLM" in (cfg.hf_config.architectures or [])
            and cfg.quantization is None
            and cfg.head_dim == 128
            and cfg.get_num_kv_heads(1) == cfg.num_attention_heads
        ),
        "BF16 model and KV cache": cfg.dtype == runner.kv_cache_dtype == torch.bfloat16,
        "a CUDA device with Hopper SM90": (
            torch.device(runner.device).type == "cuda"
            and torch.cuda.get_device_capability() == (9, 0)
        ),
        "--disable-cuda-graph and --disable-overlap-schedule": (
            sa.disable_cuda_graph and sa.disable_overlap_schedule
            and not sa.enable_two_batch_overlap
        ),
        "--tp-size 1, --pp-size 1 and --dp-size 1": (
            sa.tp_size == sa.pp_size == sa.dp_size == 1 and not sa.enable_dp_attention
        ),
        "--page-size 1": runner.page_size == 1,
        "explicit --max-running-requests and --max-total-tokens": (
            bool(sa.max_running_requests) and bool(sa.max_total_tokens)
        ),
        "base attention without hierarchical KV, mixed chunks, sparsity, "
        "disaggregation, speculation, LoRA or memory saver": (
            not runner.use_mla_backend and not runner.is_hybrid
            and not sa.enable_hierarchical_cache and not sa.enable_mixed_chunk
            and not sa.enable_double_sparsity and sa.disaggregation_mode == "null"
            and runner.spec_algorithm.is_none() and not sa.enable_lora
            and not sa.enable_memory_saver
            and sa.prefill_attention_backend in (None, sa.attention_backend)
            and sa.decode_attention_backend in (None, sa.attention_backend)
        ),
    }
    if adaptive:
        restrictions["generation with radix enabled and torch compile disabled"] = (
            not sa.disable_radix_cache and not sa.enable_torch_compile and not sa.is_embedding
        )
        restrictions["--adaptive-gpu-kv-tokens within the profiled HBM slot limit"] = (
            sa.adaptive_gpu_kv_tokens is not None
            and 0 < sa.adaptive_gpu_kv_tokens <= min(
                runner.adaptive_profiled_gpu_tokens, runner.max_total_num_tokens
            )
        )
        restrictions["nonnegative HBM headroom and SDPA byte limits"] = (
            sa.adaptive_hbm_headroom_bytes >= 0 and sa.adaptive_sdpa_max_bytes >= 0
        )

    missing = [requirement for requirement, present in restrictions.items() if not present]
    if missing:
        if sa.disable_radix_cache and not adaptive:
            return False
        raise ValueError(f"{sa.attention_backend} requires " + "; ".join(missing))

    from sglang.srt.layers.attention.directkv_request_pool import (
        DirectKVRequestPool,
        RequestRowLeases,
        cpu_kv_budget,
    )
    from sglang.srt.mem_cache.directkv_pool import DirectKVTokenToKVPool

    heads = cfg.get_num_kv_heads(1)
    rows = min(sa.max_running_requests, runner.req_to_token_pool.size)
    layers = runner.num_effective_layers
    context = cfg.context_len
    dtype = runner.kv_cache_dtype
    budget = cpu_kv_budget(
        runner.max_total_num_tokens, rows, context, layers, heads, cfg.head_dim,
        dtype.itemsize, int(os.environ.get("DIRECTKV_CPU_KV_MAX_BYTES", 8 * 1024**3)),
    )
    retained = DirectKVTokenToKVPool(
        runner.max_total_num_tokens, 1, dtype, heads, cfg.head_dim, layers,
        start_layer=runner.start_layer,
    )
    try:
        # The prefix backend zeroes each kernel tile's tail itself (clean_end),
        # so rows need not be cleared on every lease: that cleared every
        # layer's full row, about 1 GB per request for a 7B model.
        execution = DirectKVRequestPool(
            rows, context, heads, cfg.head_dim, layers,
            start_layer=runner.start_layer, dtype=dtype, zero_on_alloc=False,
        )
    except BaseException:
        retained.k_buffer.clear()
        retained.v_buffer.clear()
        raise
    retained.execution_rows = RequestRowLeases(execution, keep_released=True)
    retained.execution_rows.bind(runner.req_to_token_pool)
    retained.stats = Counter()
    retained.budget = budget
    if adaptive:
        from sglang.srt.mem_cache.directkv_tiers import TieredKV
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        gpu = MHATokenToKVPool(
            sa.adaptive_gpu_kv_tokens, 1, dtype, heads, cfg.head_dim,
            layers, runner.device, False, start_layer=runner.start_layer,
        )
        retained.adaptive = TieredKV(
            retained, gpu, sa.adaptive_gpu_kv_tokens, layers, runner.start_layer,
            2 * layers * heads * cfg.head_dim * dtype.itemsize,
            transfer_chunk=min(context, 16),
        )
    runner.token_to_kv_pool = retained
    import logging
    logging.getLogger(__name__).info("DirectKV CPU KV budget in bytes %s", budget)
    return True


def directkv_stats(scheduler, pool):
    import torch

    gpu_free, gpu_total = torch.cuda.mem_get_info()
    result = {
        **pool.budget,
        **pool.stats,
        **(pool.adaptive.snapshot() if hasattr(pool, "adaptive") else {}),
        "execution_rows_in_use": len(pool.execution_rows.mappings),
        "allocator_free_tokens": scheduler.token_to_kv_pool_allocator.available_size(),
        "radix_protected_tokens": scheduler.tree_cache.protected_size(),
        "radix_evictable_tokens": scheduler.tree_cache.evictable_size(),
        "gpu_device_used_bytes": gpu_total - gpu_free,
        "gpu_torch_allocated_bytes": torch.cuda.memory_allocated(),
        "gpu_torch_reserved_bytes": torch.cuda.memory_reserved(),
        "gpu_torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                result["worker_rss_bytes"] = int(line.split()[1]) * 1024
                break
    return result


def validate_adaptive_override(sampling_params):
    params = sampling_params.custom_params
    if params is None:
        return
    if not isinstance(params, dict):
        raise ValueError("sampling_params.custom_params must be an object")
    if params.get("directkv_backend") not in (None, "triton", "directkv"):
        raise ValueError("directkv_backend must be triton or directkv")
    if "agos" in params:
        from directkv_tool_policy import validate_agent

        validate_agent(params["agos"])
