#!/usr/bin/env python3
"""Poll an SGLang server's KV occupancy until SIGTERM, writing compact JSONL.

Each line holds the wall time and the fields the plots need: the KV pool
(every backend, from the patched get_internal_state) and, for adaptive
servers, the DirectKV tier snapshot (GPU-resident and CPU-valid slots).
Standard library only, so it runs in the container without extra packages.
"""
import argparse
import json
import signal
import time
from urllib.request import urlopen

DIRECTKV_FIELDS = (
    "gpu_capacity_slots", "gpu_free_slots", "gpu_reclaimable_slots",
    "gpu_reserved_slots", "gpu_resident_slots", "cpu_valid_slots",
    "adaptive_active_requests", "cpu_to_gpu_bytes", "gpu_to_cpu_bytes",
    "gpu_device_used_bytes",
)

running = True


def stop(*_):
    global running
    running = False


def sample(url):
    with urlopen(url + "/get_server_info", timeout=10) as response:
        state = json.load(response)["internal_states"][0]
    row = {"kv_pool": state.get("kv_pool")}
    directkv = state.get("directkv")
    if directkv:
        row["directkv"] = {key: directkv[key] for key in DIRECTKV_FIELDS if key in directkv}
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open(args.out, "w") as stream:
        while running:
            started = time.time()
            try:
                row = sample(args.url)
                row["t"] = started
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                stream.flush()
            except Exception as error:  # a slow scheduler turn must not end sampling
                stream.write(json.dumps({"t": started, "error": str(error)}) + "\n")
            time.sleep(max(0.0, args.interval - (time.time() - started)))


if __name__ == "__main__":
    main()
