"""Prepare, replay, summarize and verify saved benchmark traces."""

import argparse
from pathlib import Path

from .trace import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--workload", choices=("synthetic", "alpaca", "sharegpt"), default="synthetic")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--tracelab-stats", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--context", type=int, default=1536)
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--suffix-tokens", type=int, default=32)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--wait", type=float, default=0.1)
    p.add_argument("--rate", type=float)
    p.add_argument("--no-reuse", action="store_true")
    r = commands.add_parser("replay")
    r.add_argument("--trace", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--suite", choices=("all", "prefix", "selection"), default="all")
    r.add_argument("--backends", nargs="+", choices=("triton", "directkv", "adaptive", "hicache"),
                   default=["triton", "directkv", "adaptive"])
    r.add_argument("--gpu-budgets", type=int, nargs="+", default=[4096, 8192])
    r.add_argument("--hicache-host-gb", type=int, default=6)
    r.add_argument("--cpu-kv-tokens", type=int, default=8192)
    r.add_argument("--cpu-kv-bytes", type=int, default=24 * 1024**3)
    r.add_argument("--sdpa-max-bytes", type=int, default=2 * 1024**3)
    r.add_argument("--hbm-headroom-bytes", type=int, default=256 * 1024**2)
    r.add_argument("--max-running", type=int, default=8)
    r.add_argument("--chunk-size", type=int, default=512)
    r.add_argument("--timeout", type=float, default=300)
    r.add_argument("--server-timeout", type=float, default=600)
    r.add_argument("--poll", type=float, default=0.25)
    r.add_argument("--mem-fraction-static", type=float, default=0.7)
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--probes", action="store_true")
    r.add_argument("--cross-tier", action="store_true")
    r.add_argument("--fixed-cache", choices=("off", "on", "both"),
                   help="Radix setting for triton/directkv; overrides the suite default")
    s = commands.add_parser("summarize")
    s.add_argument("root", type=Path)
    v = commands.add_parser("verify")
    v.add_argument("root", type=Path)
    v.add_argument("--cross-tier", type=Path)
    v.add_argument("--pressure", action="store_true")
    v.add_argument("--kernels", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            return prepare(args)
        if args.command == "replay":
            from .replay import replay
            return replay(args)
        from .report import summarize, verify
        if args.command == "summarize":
            return summarize(args.root)
        return verify(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
