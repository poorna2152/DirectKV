"""Launch the pinned server with the native HiCache transfer ops registered."""

from importlib.metadata import distribution
import logging
import os
import sys

import torch

# The DirectKV compatibility shim deliberately leaves common_ops unloaded.
# The scheduler is spawned and imports this entry point again.
if not hasattr(torch.ops.sgl_kernel, "transfer_kv_direct"):
    native = distribution("sgl-kernel").locate_file("sgl_kernel/common_ops.abi3.so")
    torch.ops.load_library(str(native))
if not hasattr(torch.ops.sgl_kernel, "transfer_kv_direct"):
    raise RuntimeError("The installed sgl-kernel wheel has no native HiCache transfer op")

logging.getLogger("sglang.srt.mem_cache.hiradix_cache").setLevel(logging.DEBUG)

if __name__ == "__main__":
    # Restore argv as needed by multiprocessing spawn, which must import
    # this launcher in the child before SGLang starts the scheduler.
    from sglang.launch_server import kill_process_tree, launch_server, prepare_server_args

    try:
        launch_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
