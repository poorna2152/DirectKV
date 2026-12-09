"""OPT-6.7B serving regression and cold/warm benchmark for GH200."""

import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from time import monotonic, sleep
from urllib.request import Request, urlopen

import pytest
import torch


pytestmark = pytest.mark.skipif(
    os.environ.get("DIRECTKV_RUN_GH200_TESTS") != "1",
    reason="set DIRECTKV_RUN_GH200_TESTS=1 on a prepared GH200",
)
PATHS = ("cuda_extend", "cuda_decode", "sdpa_extend", "sdpa_decode")
COUNTERS = (*PATHS, "prefill_batches", "prefill_prefix_tokens",
            "prefill_computed_tokens", "prefix_copy_bytes", "prefix_copy_seconds",
            "rows_adopted")
PROBE_IDS = [2, 4, 16, 30, 75, 100, 408, 1200, 3000, 20000]


class Server:
    def __init__(self, url):
        self.url = url

    def open(self, path, body=None):
        if body is None:
            return urlopen(self.url + path, timeout=240)
        request = Request(self.url + path, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        return urlopen(request, timeout=240)

    def stats(self):
        with self.open("/get_server_info") as response:
            return json.load(response)["internal_states"][0]["directkv"]

    def flush(self):
        with self.open("/flush_cache"):
            pass

    def generate(self, ids, *, stream=False, output=4, force=None, rid=None, agos=None):
        body = {
            "input_ids": ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": output, "ignore_eos": True},
            "return_logprob": True,
            "logprob_start_len": -1,
            "token_ids_logprob": PROBE_IDS,
            "stream": stream,
        }
        custom = {}
        if force is not None:
            custom["directkv_backend"] = force
        if agos is not None:
            custom["agos"] = agos
        if custom:
            body["sampling_params"]["custom_params"] = custom
        if rid is not None:
            body["rid"] = rid
        start = monotonic()
        with self.open("/generate", body) as response:
            if not stream:
                return json.load(response)
            first = None
            result = None
            for line in response:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    result = json.loads(line[6:])
                    if first is None and result["meta_info"]["completion_tokens"] > 0:
                        first = monotonic() - start
            assert first is not None
            return result, first


@contextmanager
def run_server(disable=False, backend="directkv", extra_args=()):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = Server(f"http://127.0.0.1:{port}")
    model = os.environ.get("DIRECTKV_OPT_MODEL", "facebook/opt-6.7b")
    command = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model, "--port", str(port), "--host", "127.0.0.1",
        "--attention-backend", backend, "--dtype", "bfloat16",
        "--disable-cuda-graph", "--disable-overlap-schedule", "--page-size", "1",
        "--max-running-requests", "4", "--max-total-tokens", "768",
        "--context-length", "640", "--chunked-prefill-size", "256",
        "--mem-fraction-static", "0.50", "--schedule-policy", "fcfs",
        "--skip-server-warmup", *extra_args,
    ]
    if disable:
        command.append("--disable-radix-cache")
    log_dir = os.environ.get("AGOS_ACTIVATION_LOG_DIR")
    log_file = (tempfile.NamedTemporaryFile(dir=log_dir, prefix=f"{backend}-", suffix=".log",
                                            delete=False) if log_dir else tempfile.TemporaryFile())
    with log_file as log:
        env = dict(os.environ, SGLANG_ENABLE_COLOCATED_BATCH_GEN="1")
        proc = subprocess.Popen(command, stdout=log, stderr=log, env=env, start_new_session=True)
        try:
            deadline = monotonic() + 900
            while monotonic() < deadline and proc.poll() is None:
                try:
                    with server.open("/get_server_info"):
                        break
                except OSError:
                    sleep(1)
            else:
                log.seek(0)
                pytest.fail(log.read().decode(errors="replace")[-16000:])
            yield server
        finally:
            # Terminate the scheduler and tokenizer children as well.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()
            # The scheduler child holds the GPU memory and can outlive the
            # launcher. Wait for the whole group so the next server, which
            # needs half the GPU, does not start against a dying one.
            deadline = monotonic() + 30
            while True:
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                if monotonic() >= deadline:
                    os.killpg(proc.pid, signal.SIGKILL)
                    deadline = float("inf")
                sleep(0.2)


@pytest.fixture(scope="module")
def warm_server():
    assert torch.cuda.is_available()
    assert "GH200" in torch.cuda.get_device_name(), torch.cuda.get_device_name()
    with run_server() as server:
        yield server


@pytest.fixture(scope="module")
def servers(warm_server):
    with run_server(disable=True) as disabled:
        yield warm_server, disabled


def delta(before, after):
    return {name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}


def prompt(n, tag):
    return [tag] + [10 + (97 * i + 11 * tag) % 1013 for i in range(n - 1)]


def compare_logits(actual, expected):
    # log_softmax gives logits up to one additive constant per decoding step.
    # Compare fixed vocabulary probes so top-k membership changes cannot hide
    # errors. Different BF16 GEMM/attention shapes can round differently across
    # 32 layers. Bound both the largest discrepancy and RMS discrepancy.
    a, b = actual["meta_info"], expected["meta_info"]
    assert [x[1] for x in a["output_token_logprobs"]] == [
        x[1] for x in b["output_token_logprobs"]
    ]
    errors = []
    av, bv = a["output_token_ids_logprobs"], b["output_token_ids_logprobs"]
    assert len(av) == len(bv) == a["completion_tokens"]
    for observed, reference in zip(av, bv):
        obs, ref = ({x[1]: x[0] for x in step} for step in (observed, reference))
        assert obs.keys() == ref.keys() == set(PROBE_IDS)
        errors.extend(abs(obs[token] - ref[token]) for token in PROBE_IDS)
    assert max(errors) <= 0.20, errors
    assert math.sqrt(sum(e * e for e in errors) / len(errors)) <= 0.08, errors


def measured_request(server, ids, expected_hit, *, output=4):
    before = server.stats()
    result = server.generate(ids, output=output)
    after = server.stats()
    stats = delta(before, after)
    assert result["meta_info"]["cached_tokens"] == expected_hit
    assert stats["prefill_computed_tokens"] == len(ids) - expected_hit
    assert after["execution_rows_in_use"] == 0
    return result, stats


@pytest.mark.parametrize("prefix_len", [63, 64, 65, 127, 128, 129])
def test_boundary(servers, prefix_len):
    warm, disabled = servers
    warm.flush()
    prefix = prompt(prefix_len, 2500)
    a, _ = measured_request(warm, prefix + [1600], 0)
    assert a["meta_info"]["completion_tokens"] == 4
    # Right after A finishes, B takes over A's parked execution row, which
    # already holds the shared prefix: nothing is copied from retained KV.
    b = prefix + prompt(64, 1700)
    actual, stats = measured_request(warm, b, prefix_len)
    expected, cold = measured_request(disabled, b, 0)
    compare_logits(actual, expected)
    assert stats["prefill_computed_tokens"] < cold["prefill_computed_tokens"]
    assert stats["rows_adopted"] == 1 and stats["prefix_copy_bytes"] == 0
    # An unrelated request frees the parked row; C then restores the prefix
    # from retained KV into a fresh row.
    measured_request(warm, prompt(8, 2900 + prefix_len), 0)
    c = prefix + prompt(64, 1800)
    actual, stats = measured_request(warm, c, prefix_len)
    expected, cold = measured_request(disabled, c, 0)
    compare_logits(actual, expected)
    assert stats["prefill_computed_tokens"] < cold["prefill_computed_tokens"]
    assert stats["rows_adopted"] == 0
    assert stats["prefix_copy_bytes"] > 0 and stats["prefix_copy_seconds"] > 0
    # Aligned or not, the suffix and every decode step use the zero-copy kernel.
    assert stats["cuda_extend"] == 32
    assert stats["sdpa_extend"] == stats["sdpa_decode"] == 0
    assert stats["cuda_decode"] > 0


def test_full_match_chunking_and_conversation_growth(servers):
    warm, disabled = servers
    warm.flush()
    ids = prompt(64, 3100)
    first, _ = measured_request(warm, ids, 0)
    same, _ = measured_request(warm, ids, len(ids) - 1)
    expected, _ = measured_request(disabled, ids, 0)
    compare_logits(same, expected)
    reply = [x[1] for x in first["meta_info"]["output_token_logprobs"]]
    turn = ids + reply + prompt(300, 3101)
    grown, stats = measured_request(warm, turn, len(ids) + len(reply) - 1)
    assert stats["prefill_batches"] >= 2
    reference, _ = measured_request(disabled, turn, 0)
    compare_logits(grown, reference)
    next_turn = turn + [x[1] for x in grown["meta_info"]["output_token_logprobs"]] + [3102, 3103]
    grown, _ = measured_request(warm, next_turn, len(turn) + len(reply) - 1)
    reference, _ = measured_request(disabled, next_turn, 0)
    compare_logits(grown, reference)


def test_concurrent_mixed_reordered_batches_and_slot_reuse(servers):
    warm, disabled = servers
    prefix = prompt(64, 3400)
    requests = [prefix + prompt(size, tag) for size, tag in [(64, 3401), (23, 3402), (65, 3403)]]
    expected = [disabled.generate(ids) for ids in requests]
    for order in ([0, 1, 2], [2, 0, 1]):
        warm.flush()
        measured_request(warm, prefix + [3499], 0)
        before = warm.stats()
        responses = warm.generate([requests[i] for i in order])
        after = warm.stats()
        stats = delta(before, after)
        assert stats["prefill_computed_tokens"] == sum(len(ids) - 64 for ids in requests)
        assert stats["prefill_batches"] < len(requests), "requests did not share a prefill batch"
        assert stats["cuda_extend"] > 0 and stats["sdpa_extend"] == 0
        assert after["execution_rows_in_use"] == 0
        for result, i in zip(responses, order):
            assert result["meta_info"]["cached_tokens"] == 64
            compare_logits(result, expected[i])


def test_eviction_and_memory_plateau(servers):
    warm, disabled = servers
    warm.flush()
    empty = warm.stats()
    key = prompt(128, 3700)
    measured_request(warm, key, 0)
    measured_request(warm, key, 127)
    samples = []
    for i in range(16):
        _, _ = measured_request(warm, prompt(192, 3800 + i), 0)
        samples.append(warm.stats())
    recomputed, _ = measured_request(warm, key, 0)
    expected, _ = measured_request(disabled, key, 0)
    compare_logits(recomputed, expected)
    for stats in samples:
        assert stats["total_cpu_kv_bytes"] == empty["total_cpu_kv_bytes"]
        assert stats["radix_protected_tokens"] == stats["execution_rows_in_use"] == 0
        assert stats["radix_evictable_tokens"] + stats["allocator_free_tokens"] == empty[
            "allocator_free_tokens"
        ]
    # Native allocators can retain arenas. Allow 256 MiB RSS drift after the
    # first eight identical-shape requests while separately checking exact KV accounting.
    rss = [s["worker_rss_bytes"] for s in samples[8:]]
    assert max(rss) - min(rss) < 256 * 1024**2
    warm.flush()
    reset = warm.stats()
    assert reset["allocator_free_tokens"] == empty["allocator_free_tokens"]
    assert reset["radix_evictable_tokens"] == reset["radix_protected_tokens"] == 0


def test_cold_warm_benchmark(warm_server):
    warm = warm_server
    prompts = prompt(128, 4100)
    warm.generate(prompt(64, 4099), output=2)  # Warm the CUDA and SDPA paths.
    records = []
    for _ in range(5):
        warm.flush()
        for label, hit in [("cold", 0), ("warm", 127)]:
            before = warm.stats()
            result, ttft = warm.generate(prompts, stream=True, output=4)
            after = warm.stats()
            stats = delta(before, after)
            assert result["meta_info"]["cached_tokens"] == hit
            assert result["meta_info"]["completion_tokens"] == 4
            assert stats["prefill_computed_tokens"] == len(prompts) - hit
            records.append({
                "cache": label, "ttft_seconds": ttft, "reused_tokens": hit,
                **stats, **{k: v for k, v in after.items() if k.endswith("_bytes")
                           and k != "prefix_copy_bytes"},
            })
    report = json.dumps(records, indent=2)
    print(report)
    if path := os.environ.get("DIRECTKV_BENCHMARK_JSON"):
        Path(path).write_text(report + "\n")
