import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
import time
from types import SimpleNamespace

import aiohttp
from aiohttp import web
import pytest

from .replay import dispatch, generate, parse_metrics
from .report import aggregate
from .trace import build, prefix_length


class Tokenizer:
    all_special_ids = [0]

    def get_vocab(self):
        return {str(i): i for i in range(1024)}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


def config(**changes):
    args = dict(workload="synthetic", seed=47, count=3, rate=4, prompt_tokens=64,
                output_tokens=4, wait=0.02, suffix_tokens=3, context=128, no_reuse=False)
    return SimpleNamespace(**(args | changes))


def test_seeded_trace_and_matched_control():
    tok = Tokenizer()
    reuse = build(config(), tok)
    control = build(config(no_reuse=True), tok)
    assert reuse == build(config(), tok)
    assert reuse != build(config(seed=48), tok)
    assert len({r["input_ids"][0] for r in reuse[::2]}) == 3
    for good, other in zip(reuse, control):
        assert good["arrival_s"] == other["arrival_s"]
        assert good["wait_s"] == other["wait_s"]
        assert good["output_tokens"] == other["output_tokens"]
        assert good["input_ids"][1:] == other["input_ids"][1:]
        if good["turn"] == 2:
            assert good["expected_shared_prefix"] == 64
            assert other["expected_shared_prefix"] == 0
    assert all(len(r["input_ids"]) + r["output_tokens"] <= 75
               for r in build(config(context=75, prompt_tokens=1024), tok))


def test_dataset_traces():
    tok = Tokenizer()
    entries = [{"instruction": f"Question {i}", "output": "answer"} for i in range(4)]
    alpaca = build(config(workload="alpaca"), tok, entries)
    assert alpaca == build(config(workload="alpaca"), tok, entries)
    assert [row["arrival_s"] for row in alpaca] == sorted(row["arrival_s"] for row in alpaca)
    conversation = [{"from": role, "value": text} for role, text in (
        ("human", "hello"), ("gpt", "recorded answer"), ("human", "again"), ("gpt", "yes"),
    )]
    first, second = build(config(workload="sharegpt", count=1), tok,
                          [{"conversations": conversation}])
    assert prefix_length(first["input_ids"], second["input_ids"]) == len(first["input_ids"])
    assert b"recorded answer" in bytes(second["input_ids"])


@asynccontextmanager
async def mock_server(handler):
    app = web.Application()
    app.router.add_post("/generate", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = runner.addresses[0][1]
        async with aiohttp.ClientSession(base_url=f"http://127.0.0.1:{port}") as client:
            yield client
    finally:
        await runner.cleanup()


def exercise_replay():
    async def exercise():
        rows = build(config(rate=None), Tokenizer())
        seen = defaultdict(list)
        by_id = {r["request_id"]: r for r in rows}

        async def handler(request):
            body = await request.json()
            row = by_id[body["rid"]]
            assert body["input_ids"] == row["input_ids"]
            assert body["sampling_params"]["ignore_eos"]
            seen[row["session_id"]].append(row["turn"])
            reply = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await reply.prepare(request)
            for n in (1, 4):
                final = 'null' if n == 1 else '{"type":"length"}'
                await reply.write((
                    f'data: {{"text":"","meta_info":{{"prompt_tokens":{len(row["input_ids"])},'
                    f'"completion_tokens":{n},"cached_tokens":0,"finish_reason":{final}}}}}\n\n'
                ).encode())
                await asyncio.sleep(0.004)
            if row["session_id"] != "s000001":
                await reply.write(b"data: [DONE]\n\n")
            return reply

        async with mock_server(handler) as client:
            epoch = time.monotonic()

            async def send(row):
                return await generate(client, row, epoch, timeout=2)

            results = await dispatch(rows, send, epoch)
        assert [r["status"] for r in results] == [
            "ok", "ok", "incomplete", "dependency_failed", "ok", "ok",
        ]
        assert results[2]["observed_output_tokens"] == 4 and not results[2]["terminal"]
        assert seen["s000001"] == [1]
        assert results[1]["started_s"] >= results[0]["finished_s"] + rows[1]["wait_s"]
        assert results[4]["started_s"] < results[0]["finished_s"]
        assert results[0]["ttft_s"] > 0 and results[0]["tpot_s"] > 0
        return results

    return asyncio.run(exercise())


def test_replay_dependency_and_streams():
    exercise_replay()


def test_aggregate_only_success_for_latency_and_throughput():
    requests = exercise_replay()
    launch = dict(backend="adaptive", cache=True, workload="synthetic", trial=1,
                  trace_sha256="abc", gpu_budget_tokens=4096, cpu_kv_limit_bytes=1000,
                  adaptive_sdpa_limit_bytes=500)
    sample = parse_metrics('sglang:num_queue_reqs{model="opt"} 2.0\nsglang:token_usage{} 0.5')
    end = dict(internal_states=[{"directkv": {"gpu_capacity_slots": 4096, "cuda_decode": 4}}])
    initial = dict(internal_states=[{"directkv": {"cuda_decode": 1}}])
    result = aggregate(launch, requests, [sample], dict(before=initial, after=end), [], "")
    assert result["success"] == 4 and result["failed"] == 2
    assert result["output_tokens_per_s"] == pytest.approx(16 / result["wall_s"])
    assert result["peak_queued"] == 2 and result["peak_inflight"] >= 2
    assert result["cuda_decode"] == 3 and result["sdpa_decode"] is None
    assert result["prefix_tokens_reused"] == 0
