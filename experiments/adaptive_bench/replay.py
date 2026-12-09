"""Native SGLang streaming, sequential server lifecycle and trial artifacts."""

import asyncio
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

import aiohttp

from .trace import digest, json_lines, load, write_json

PROBE_IDS = [2, 4, 16, 30, 75, 100, 408, 1200, 3000, 20000]
GAUGES = {"num_used_tokens", "token_usage", "num_running_reqs", "num_queue_reqs"}
ADMISSION = re.compile(r"Adaptive admission ((?:\w+=\S+ ?)+)")


def request_metadata(row):
    fields = ("request_id", "session_id", "turn", "expected_shared_prefix", "arrival_s", "wait_s")
    return {**{field: row[field] for field in fields}, "input_tokens": len(row["input_ids"]),
            "requested_output_tokens": row["output_tokens"]}


def failed_record(row, status, error):
    return {**request_metadata(row), "status": status, "error": error}


async def generate(client, row, epoch, timeout, probes=False, force=None):
    start = time.monotonic()
    params = dict(temperature=0, max_new_tokens=row["output_tokens"], ignore_eos=True)
    if force:
        params["custom_params"] = {"directkv_backend": force}
    payload = dict(input_ids=row["input_ids"], rid=row["request_id"],
                   sampling_params=params, stream=True)
    if probes:
        payload.update(return_logprob=True, logprob_start_len=-1, token_ids_logprob=PROBE_IDS)
    record = request_metadata(row)
    record.update(started_s=start - epoch, observed_output_tokens=0, events=[],
                  force=force, status="incomplete", terminal=False)
    meta = {}
    first = last = None
    count = 0
    try:
        async with client.post("/generate", json=payload,
                               timeout=aiohttp.ClientTimeout(total=timeout)) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}: {(await response.text())[:4000]}")
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    record["terminal"] = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError(str(chunk["error"]))
                meta = chunk["meta_info"]
                now = time.monotonic()
                observed = meta["completion_tokens"]
                if meta["prompt_tokens"] != record["input_tokens"] or observed < count:
                    raise ValueError("Unexpected prompt count or decreasing completion count")
                if observed > count:
                    first = now if first is None else first
                    last = now
                    count = observed
                    record["events"].append([now - epoch, count])
                if meta.get("finish_reason"):
                    record["final_chunk"] = chunk
        final = meta.get("finish_reason") or {}
        if not record["terminal"] or not final:
            record["error"] = "Missing [DONE] or terminal finish reason"
        elif final.get("type") != "length" or count != row["output_tokens"]:
            record["status"] = "failed"
            record["error"] = f"Unexpected finish reason/count: {final}, {count}"
        else:
            record["status"] = "ok"
    except asyncio.TimeoutError:
        record.update(status="timeout", error="Request deadline exceeded")
    except aiohttp.ClientPayloadError as exc:
        record.update(error=str(exc))
    except (aiohttp.ClientError, ValueError, KeyError, TypeError) as exc:
        record.update(status="failed", error=str(exc))
    end = time.monotonic()
    record.update(finished_s=end - epoch, latency_s=end - start,
                  ttft_s=first - start if first is not None else None,
                  tpot_s=(last - first) / (count - 1) if count > 1 else None,
                  observed_prompt_tokens=meta.get("prompt_tokens"),
                  observed_output_tokens=count, cached_tokens=meta.get("cached_tokens"))
    return record


async def dispatch(rows, send, epoch):
    sessions = defaultdict(list)
    for row in rows:
        sessions[row["session_id"]].append(row)

    async def session(turns):
        await asyncio.sleep(max(0, epoch + turns[0]["arrival_s"] - time.monotonic()))
        previous = None
        results = []
        for row in turns:
            if previous and previous["status"] != "ok":
                previous = failed_record(row, "dependency_failed",
                                         "Previous turn did not complete successfully")
            else:
                if previous:
                    deadline = epoch + previous["finished_s"] + row["wait_s"]
                    await asyncio.sleep(max(0, deadline - time.monotonic()))
                previous = await send(row)
            results.append(previous)
        return results

    results = await asyncio.gather(*(session(turns) for turns in sessions.values()))
    return sorted((row for group in results for row in group), key=lambda row: row["request_id"])


def parse_metrics(text):
    gauges = defaultdict(list)
    for line in text.splitlines():
        match = re.match(r"^sglang:(\w+)(?:\{[^}]*\})?\s+(\S+)", line)
        if match and match[1] in GAUGES:
            gauges[match[1]].append(float(match[2]))
    return {key: max(values) if key == "token_usage" else sum(values)
            for key, values in gauges.items()}


async def snapshot(client):
    async with client.get("/get_server_info", timeout=aiohttp.ClientTimeout(total=15)) as response:
        response.raise_for_status()
        return await response.json()


async def sample(client, epoch, interval, stop, samples):
    while not stop.is_set():
        row = {"time_s": time.monotonic() - epoch}
        try:
            async with client.get("/metrics", timeout=aiohttp.ClientTimeout(total=3)) as response:
                response.raise_for_status()
                row.update(parse_metrics(await response.text()))
            info = await snapshot(client)
            row["directkv"] = directkv_stats(info)
            states = info.get("internal_states") or [{}]
            row["kv_pool"] = states[0].get("kv_pool") if isinstance(states[0], dict) else None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            row["error"] = str(exc)
        samples.append(row)
        try:
            await asyncio.wait_for(stop.wait(), interval)
        except asyncio.TimeoutError:
            pass


def directkv_stats(info):
    states = info.get("internal_states", [])
    return (states[0].get("directkv") or {}) if states and isinstance(states[0], dict) else {}


def launch_args(args, manifest, backend, cache, gpu, port):
    cap = gpu if backend in ("triton", "hicache") else args.cpu_kv_tokens
    command = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", manifest["model"],
        "--attention-backend", backend, "--dtype", "bfloat16", "--page-size", "1",
        "--context-length", str(manifest["context_limit"]), "--stream-interval", "1",
        "--chunked-prefill-size", str(args.chunk_size), "--max-total-tokens", str(cap),
        "--max-running-requests", str(args.max_running), "--mem-fraction-static",
        str(args.mem_fraction_static), "--schedule-policy", "fcfs",
        "--disable-overlap-schedule", "--disable-cuda-graph", "--enable-metrics",
        "--skip-server-warmup", "--random-seed", str(manifest["seed"]), "--host", "127.0.0.1", "--port", str(port),
    ]
    if not Path(manifest["model"]).is_dir():
        command += ["--revision", manifest["model_revision"]]
    if backend == "hicache":
        command[1:3] = [str(Path(__file__).with_name("hicache_server.py").resolve())]
        command[command.index("--attention-backend") + 1] = "triton"
        command += ["--enable-hierarchical-cache", "--hicache-size", str(args.hicache_host_gb),
                    "--hicache-io-backend", "direct", "--hicache-write-policy", "write_through"]
    if not cache:
        command += ["--disable-radix-cache"]
    if backend == "adaptive":
        command += ["--adaptive-gpu-kv-tokens", str(gpu), "--adaptive-sdpa-max-bytes",
                    str(args.sdpa_max_bytes), "--adaptive-hbm-headroom-bytes",
                    str(args.hbm_headroom_bytes)]
    return command


@contextmanager
def server(command, log, env):
    with log.open("wb") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            yield proc
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()
            # Children may outlive a launcher that exited first.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


async def flush(client):
    async with client.get("/flush_cache", timeout=aiohttp.ClientTimeout(total=30)) as response:
        response.raise_for_status()


async def run_trial(url, manifest, rows, args, backend, proc, out):
    async with aiohttp.ClientSession(base_url=url, connector=aiohttp.TCPConnector(limit=0),
                                     read_bufsize=2**20) as client:
        deadline = time.monotonic() + args.server_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited with status {proc.returncode}")
            try:
                async with client.get("/health", timeout=aiohttp.ClientTimeout(total=3)) as response:
                    if response.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError("Server readiness timed out")

        warmups = []
        for force in (("triton", "directkv") if backend == "adaptive" else (None,)):
            row = dict(request_id=f"warmup-{force}", session_id="warmup", turn=1,
                       input_ids=[manifest["warmup_token_id"]] * min(64, manifest["context_limit"] - 10),
                       output_tokens=4, arrival_s=0,
                       expected_shared_prefix=0, wait_s=0)
            result = await generate(client, row, time.monotonic(), args.server_timeout, force=force)
            warmups.append(result)
            json_lines(out / "warmups.jsonl", warmups)
            if result["status"] != "ok":
                raise RuntimeError(f"Warmup failed: {result.get('error')}")
            await flush(client)

        before = await snapshot(client)
        epoch = time.monotonic()
        samples = []
        stop = asyncio.Event()
        monitor = asyncio.create_task(sample(client, epoch, args.poll, stop, samples))

        async def send(row):
            force = {1: "triton", 2: "directkv"}.get(row["turn"]) if args.cross_tier else None
            return await generate(client, row, epoch, args.timeout, args.probes, force)

        try:
            requests = await dispatch(rows, send, epoch)
        finally:
            stop.set()
            await monitor
        try:
            after = await snapshot(client)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            after = {"error": str(exc)}
        return requests, samples, {"before": before, "after": after, "warmups": warmups}


def admission_records(log, request_ids):
    records = []
    for line in log.read_text(errors="replace").splitlines():
        match = ADMISSION.search(line)
        if not match:
            continue
        row = dict(field.split("=", 1) for field in match[1].split())
        if row["rid"] in request_ids:
            records.append({key: value if key in ("rid", "selection") else int(value)
                            for key, value in row.items()})
    return records


def replay(args):
    manifest, rows = load(args.trace)
    if version("sglang") != "0.4.9.post6":
        raise ValueError("Replay requires SGLang 0.4.9.post6")
    if args.suite == "prefix" and not set(args.backends) & {"triton", "directkv"}:
        raise ValueError("The prefix suite requires at least one fixed backend")
    if args.hicache_host_gb < 1:
        raise ValueError("HiCache host size must be positive")
    if args.cross_tier and (args.suite != "selection" or args.backends != ["adaptive"]):
        raise ValueError("--cross-tier requires --suite selection --backends adaptive")
    if not 0 < args.mem_fraction_static < 1 or min(args.timeout, args.server_timeout) <= 0:
        raise ValueError("Memory fraction must be in (0, 1) and timeouts must be positive")
    if manifest["context_limit"] < 12:
        raise ValueError("Replay requires a context of at least 12 for warmup")
    if min(args.chunk_size, args.poll, args.trials, args.max_running, args.cpu_kv_bytes) <= 0:
        raise ValueError("Chunk size, poll interval, trials, request and CPU limits must be positive")
    if len(set(args.gpu_budgets)) != len(args.gpu_budgets) or len(set(args.backends)) != len(args.backends):
        raise ValueError("Specify each GPU budget and backend once")
    if min(args.sdpa_max_bytes, args.hbm_headroom_bytes) < 0:
        raise ValueError("SDPA and HBM byte limits must be nonnegative")
    # SGLang reserves a margin beyond the nominal context in its request pool.
    if any(gpu <= manifest["context_limit"] + 5 or gpu > args.cpu_kv_tokens
           for gpu in args.gpu_budgets):
        raise ValueError("Require context + 5 < GPU budgets <= CPU logical slot cap")
    if manifest["warmup_token_id"] in {r["input_ids"][0] for r in rows}:
        raise ValueError("Warmup would prime a measured prefix")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "trace-manifest.json", manifest)
    wheel = distribution("sglang")
    runtime_files = {}
    for rel in ("directkv_startup_hook.py", "sglang/srt/server_args.py",
                "sglang/srt/managers/scheduler.py",
                "sglang/srt/layers/attention/directkv_prefix_backend.py",
                "sglang/srt/layers/attention/directkv_adaptive_backend.py"):
        path = Path(wheel.locate_file(rel))
        if not path.is_file():
            raise ValueError(f"Patched runtime file is absent: {path}")
        runtime_files[rel] = digest(path)
    kernel_src = os.environ.get("DIRECTKV_KERNEL_SRC")
    runtime_revision = None
    if kernel_src and (Path(kernel_src).parent / ".git").exists():
        runtime_revision = subprocess.check_output(
            ["git", "-C", str(Path(kernel_src).parent), "rev-parse", "HEAD"], text=True
        ).strip()
    benchmark_revision = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or None
    write_json(args.out / "provenance.json", dict(
        benchmark_revision=benchmark_revision, runtime_revision=runtime_revision,
        installed_sha256=runtime_files, trace_path=str(args.trace.resolve()),
        runner_sha256={name: digest(Path(__file__).with_name(name)) for name in
                       ("__main__.py", "trace.py", "replay.py", "report.py", "hicache_server.py")},
    ))
    env = dict(os.environ, DIRECTKV_CPU_KV_MAX_BYTES=str(args.cpu_kv_bytes),
               SGLANG_ENABLE_COLOCATED_BATCH_GEN="1", PYTHONUNBUFFERED="1")
    keys = ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUTLASS_INCLUDE_DIR",
            "DIRECTKV_CPU_KV_MAX_BYTES", "SGLANG_ENABLE_COLOCATED_BATCH_GEN", "PYTHONUNBUFFERED",
            "TORCH_CUDA_ARCH_LIST", "CPATH", "LD_LIBRARY_PATH", "DIRECTKV_KERNEL_SRC")
    cases = []
    for gpu in args.gpu_budgets:
        for backend in args.backends:
            fixed = backend in ("triton", "directkv")
            if fixed and getattr(args, "fixed_cache", None):
                # Explicit radix setting for the fixed backends.
                for cache in {"off": (False,), "on": (True,), "both": (False, True)}[args.fixed_cache]:
                    cases.append((backend, cache, gpu))
                continue
            if args.suite in ("prefix", "all") and fixed:
                cases.append((backend, False, gpu))
            if args.suite != "prefix" or fixed:
                cases.append((backend, True, gpu))
    failed = False
    for backend, cache, gpu in cases:
        for trial in range(1, args.trials + 1):
            out = args.out / f"{backend}-cache-{int(cache)}-gpu-{gpu}-trial-{trial}"
            out.mkdir()
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            command = launch_args(args, manifest, backend, cache, gpu, port)
            log = out / "server.log"
            metadata = dict(argv=command, environment={k: env.get(k) for k in keys},
                            backend=backend, cache=cache, gpu_budget_tokens=gpu,
                            cpu_kv_limit_bytes=args.cpu_kv_bytes if backend in ("directkv", "adaptive")
                            else args.hicache_host_gb * 10**9 if backend == "hicache" else None,
                            cpu_logical_slots=args.cpu_kv_tokens
                            if backend in ("directkv", "adaptive") else None,
                            adaptive_sdpa_limit_bytes=args.sdpa_max_bytes if backend == "adaptive" else None,
                            trial=trial, trace_sha256=manifest["trace_sha256"],
                            workload=manifest["workload"], cross_tier=args.cross_tier,
                            sglang_version=version("sglang"))
            write_json(out / "launch.json", metadata)
            print(out, flush=True)
            try:
                with server(command, log, env) as proc:
                    url = f"http://127.0.0.1:{port}"
                    requests, samples, stats = asyncio.run(
                        run_trial(url, manifest, rows, args, backend, proc, out)
                    )
            except (RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                requests = [failed_record(r, "trial_failed", str(exc)) for r in rows]
                samples, stats = [], {"error": str(exc)}
                print(f"Trial failed: {exc}", file=sys.stderr)
            ids = {r["request_id"] for r in requests}
            json_lines(out / "requests.jsonl", requests)
            json_lines(out / "samples.jsonl", samples)
            json_lines(out / "admissions.jsonl", admission_records(log, ids) if log.exists() else [])
            write_json(out / "server-info.json", stats)
            failed |= any(r["status"] != "ok" for r in requests)
    return int(failed)
