"""Same-server transitions and admission checks on OPT-6.7B BF16."""

import json
from time import monotonic, sleep

import pytest
import torch

from test_directkv_prefix_gpu import compare_logits, prompt, pytestmark, run_server


@pytest.fixture(scope="module")
def servers():
    assert torch.cuda.is_available()
    assert "GH200" in torch.cuda.get_device_name(), torch.cuda.get_device_name()
    with run_server(backend="triton") as fixed:
        with run_server(backend="adaptive", extra_args=("--adaptive-gpu-kv-tokens", "256")) as adaptive:
            yield adaptive, fixed


def diff(before, after, key):
    return after.get(key, 0) - before.get(key, 0)


@pytest.mark.parametrize("first,second,transfer", [
    ("triton", "directkv", "gpu_to_cpu_bytes"),
    ("directkv", "triton", "cpu_to_gpu_bytes"),
])
def test_cross_tier_rounds(servers, first, second, transfer):
    adaptive, fixed = servers
    adaptive.flush()
    source = prompt(128, 2500)
    a = adaptive.generate(source, force=first)
    assert a["meta_info"]["cached_tokens"] == 0
    before = adaptive.stats()
    assert diff({}, before, f"selected_{first}") > 0
    tokens = [x[1] for x in a["meta_info"]["output_token_logprobs"]]
    target = source + tokens + prompt(32, 2501)
    actual = adaptive.generate(target, force=second)
    after = adaptive.stats()
    matched = len(source) + len(tokens) - 1
    assert actual["meta_info"]["cached_tokens"] == matched
    key = "triton_prefill_computed_tokens" if second == "triton" else "prefill_computed_tokens"
    assert diff(before, after, key) == len(target) - matched
    assert diff(before, after, f"selected_{second}") == 1
    assert diff(before, after, transfer) == matched * 32 * 2 * 32 * 128 * 2
    if second == "directkv":
        assert after["gpu_free_slots"] - before["gpu_free_slots"] == matched
        assert diff(before, after, "gpu_slots_demoted") == matched
        assert diff(before, after, "sdpa_extend") == 32
    else:
        assert diff(before, after, "triton_extend") == 32
        assert diff(before, after, "triton_decode") == 3 * 32
    compare_logits(actual, fixed.generate(target))
    again = adaptive.generate(target, force=second)
    assert again["meta_info"]["cached_tokens"] == len(target) - 1
    end = adaptive.stats()
    assert diff(after, end, transfer) == 0
    adaptive.flush()
    reset = adaptive.stats()
    assert reset["gpu_free_slots"] == reset["gpu_capacity_slots"]
    assert reset["cpu_valid_slots"] == reset["adaptive_active_requests"] == 0


def test_policy_and_decode_staging(servers):
    adaptive, fixed = servers
    adaptive.flush()
    before = adaptive.stats()
    short = prompt(63, 2700)
    ample = adaptive.generate(short)
    selected = adaptive.stats()
    assert diff(before, selected, "selected_triton") == 1
    assert diff(before, selected, "triton_decode") == 3 * 32
    compare_logits(ample, fixed.generate(short))

    long = prompt(300, 2701)
    result = adaptive.generate(long)
    constrained = adaptive.stats()
    assert diff(selected, constrained, "selected_directkv") == 1
    assert diff(selected, constrained, "prefill_computed_tokens") == len(long)
    compare_logits(result, fixed.generate(long))

    adaptive.flush()
    start = adaptive.stats()
    result = adaptive.generate(short, force="directkv")
    end = adaptive.stats()
    assert diff(start, end, "sdpa_extend") == 32
    assert diff(start, end, "cuda_decode") == 32
    assert diff(start, end, "sdpa_decode") == 2 * 32
    # Prefill stages length 63, then decode stages lengths 64 and 66.
    # The direct kernel consumes the pinned row at past length 64.
    assert diff(start, end, "sdpa_staged_kv_bytes") == (63 + 64 + 66) * 32 * 2 * 32 * 128 * 2
    compare_logits(result, ample)


def test_active_gpu_reservations_and_eviction(servers):
    adaptive, fixed = servers
    adaptive.flush()
    before = adaptive.stats()
    ids = [prompt(140, 2900), prompt(140, 2901)]
    replies = adaptive.generate(ids, output=8)
    after = adaptive.stats()
    assert diff(before, after, "selected_triton") == 1
    assert diff(before, after, "selected_directkv") == 1
    for inp, reply in zip(ids, replies):
        compare_logits(reply, fixed.generate(inp, output=8))

    for tag in range(3000, 3007):
        adaptive.generate(prompt(140, tag))
    recomputed = adaptive.generate(ids[0])
    assert recomputed["meta_info"]["cached_tokens"] == 0
    compare_logits(recomputed, fixed.generate(ids[0]))
    final = adaptive.stats()
    assert final["gpu_free_slots"] + final["gpu_resident_slots"] == final["gpu_capacity_slots"]
    assert final["adaptive_active_requests"] == 0

def test_tool_policy_reuse_after_proactive_demotion():
    with run_server(backend="triton", disable=True) as cold:
        with run_server(backend="adaptive", extra_args=(
            "--adaptive-gpu-kv-tokens", "256", "--agos-policy", "tool_aware",
            "--agos-hbm-pressure", "0.5", "--agos-cpu-fraction", "0.25",
        )) as adaptive:
            agent = "oracle-test"
            source = prompt(180, 3050)
            first = adaptive.generate(source, rid="oracle-round-0",
                                      agos={"agent_id": agent, "round": 0})
            before = adaptive.stats()
            assert before["selected_triton"] == 1
            event = {"agent_id": agent, "round": 0, "completed_request_id": "oracle-round-0",
                     "tool_call_id": "oracle-tool"}
            with adaptive.open("/agos/tool_event", dict(
                event, event="tool_start", tool_type="simulated_wait",
                expected_tool_duration_s=30, expected_next_output_tokens=4,
            )) as response:
                assert response.status == 202 and json.load(response)["enqueued"]
            deadline = monotonic() + 10
            while monotonic() < deadline:
                demoted = adaptive.stats()
                if diff(before, demoted, "agos_reclaimed_slots") > 0:
                    break
                sleep(0.05)
            else:
                pytest.fail("Tool-start notification did not demote cached KV")
            reclaimed = diff(before, demoted, "agos_reclaimed_slots")
            assert diff(before, demoted, "gpu_to_cpu_bytes") == reclaimed * 32 * 2 * 32 * 128 * 2
            assert demoted["execution_rows_in_use"] == 0
            assert 0 < reclaimed < len(source)
            with adaptive.open("/agos/tool_event", dict(event, event="tool_end")):
                pass
            # Competing cached work raises pressure before the agent returns.
            adaptive.generate(prompt(32, 3051), force="triton")
            previous = adaptive.stats()
            target = source + [x[1] for x in first["meta_info"]["output_token_logprobs"]]
            target += prompt(10, 3052)
            actual = adaptive.generate(target, rid="oracle-round-1",
                                       agos={"agent_id": agent, "round": 1})
            after = adaptive.stats()
            assert actual["meta_info"]["cached_tokens"] == len(source) + 3
            assert diff(previous, after, "selected_directkv") == 1
            assert diff(previous, after, "agos_heuristic_directkv_admissions") == 1
            assert diff(previous, after, "prefill_computed_tokens") == len(target) - len(source) - 3
            assert after["cpu_valid_slots"] > demoted["cpu_valid_slots"]
            compare_logits(actual, cold.generate(target))
