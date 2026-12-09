"""Batched decode on the zero-copy kernel: one launch for several requests.

directkv_attend_batched gives each batch position its own pool row and its
own 64-aligned past; directkv_write_kv_rows writes each new token's K/V into
its pinned execution row and retained slot from the GPU. Compare both with
SDPA and with plain tensor writes, and check that calls queued without a
host synchronize in between (stream-ordered TMA descriptors) stay correct.
"""
import pytest
import torch
import torch.nn.functional as F
import torch.utils.cpp_extension  # noqa: F401  (the kernel loader uses it unimported)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HEADS, DIM, ROWS, CAPACITY = 32, 128, 6, 1152


def kernels():
    from sglang.srt.utils import set_cuda_arch
    from sglang.srt.layers.attention import directkv_kernel

    set_cuda_arch()  # same arch list as the server, so the prebuilt extension is reused
    assert directkv_kernel.has_batched_attend()
    return directkv_kernel


def reference(q, key, value, length, scale):
    """q [1, HEADS, DIM] at position length - 1 attending to key/value [0, length)."""
    k = key[:length].cuda().transpose(0, 1).unsqueeze(0)
    v = value[:length].cuda().transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q.unsqueeze(1).unsqueeze(0), k, v, scale=scale)
    return out[0, :, 0]  # [HEADS, DIM]


def pools():
    shape = (ROWS, CAPACITY, HEADS, DIM)
    # Stale garbage everywhere; each test zeroes only each row's tile tail,
    # as the backend does.
    k = (torch.randn(shape, dtype=torch.bfloat16) * 4).pin_memory()
    v = torch.randn(shape, dtype=torch.bfloat16).pin_memory()
    return k, v


def decode_batched(ext, q, k_pool, v_pool, rows, lengths, scale):
    pasts = [length - 1 for length in lengths]
    tile_pasts = [past - past % 64 for past in pasts]
    offsets = [past - tile for past, tile in zip(pasts, tile_pasts)]
    for row, length, tile in zip(rows, lengths, tile_pasts):
        k_pool[row, length:tile + 64].zero_()
        v_pool[row, length:tile + 64].zero_()
    count = len(rows)
    ids = torch.arange(count, device="cuda")
    offs = torch.tensor(offsets, device="cuda")
    q_pad = q.new_zeros((count, 64, HEADS, DIM))
    q_pad[ids, offs] = q
    out = ext.directkv_attend_batched(q_pad, k_pool, v_pool, rows, tile_pasts, scale)
    return out[ids, offs]


@pytest.mark.parametrize("lengths", [
    [1], [64, 65], [1, 700, 63, 1024], [129, 129, 129], [1088, 2, 640, 333, 64, 900],
])
def test_batched_decode_matches_sdpa(lengths):
    ext = kernels()
    torch.manual_seed(sum(lengths))
    scale = DIM ** -0.5
    k_pool, v_pool = pools()
    rows = list(range(ROWS - 1, ROWS - 1 - len(lengths), -1))  # not 0..n-1
    q = torch.randn((len(lengths), HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    got = decode_batched(ext, q, k_pool, v_pool, rows, lengths, scale)
    torch.cuda.synchronize()
    for i, (row, length) in enumerate(zip(rows, lengths)):
        want = reference(q[i], k_pool[row], v_pool[row], length, scale)
        torch.testing.assert_close(got[i].float(), want.float(), atol=2e-2, rtol=2e-2)


def test_queued_calls_without_sync_match_sdpa():
    """Many launches back to back, each with different descriptors, one sync."""
    ext = kernels()
    torch.manual_seed(7)
    scale = DIM ** -0.5
    k_pool, v_pool = pools()
    cases = [([0, 3], [70, 500]), ([5], [1]), ([1, 2, 4], [64, 1000, 129]), ([3], [800])]
    qs, outs = [], []
    for rows, lengths in cases:
        q = torch.randn((len(rows), HEADS, DIM), dtype=torch.bfloat16, device="cuda")
        qs.append(q)
        outs.append(decode_batched(ext, q, k_pool, v_pool, rows, lengths, scale))
        # Unbatched calls share the same descriptors; interleave them too.
        row, length = rows[0], lengths[0]
        tile = (length - 1) - (length - 1) % 64
        key = k_pool[row:row + 1, :tile + 64]
        value = v_pool[row:row + 1, :tile + 64]
        q_pad = q.new_zeros((1, 64, HEADS, DIM))
        q_pad[0, length - 1 - tile] = q[0]
        single = ext.directkv_attend(q_pad, key, value, scale, tile)
        outs.append(single[:, length - 1 - tile])
    torch.cuda.synchronize()
    for (rows, lengths), q, batched, single in zip(cases, qs, outs[0::2], outs[1::2]):
        for i, (row, length) in enumerate(zip(rows, lengths)):
            want = reference(q[i], k_pool[row], v_pool[row], length, scale).float()
            torch.testing.assert_close(batched[i].float(), want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(single[0].float(), batched[0].float(), atol=2e-2, rtol=2e-2)


def test_write_kv_rows_fills_rows_and_retained_slots():
    ext = kernels()
    torch.manual_seed(3)
    k_pool, v_pool = pools()
    k_ret = torch.zeros((50, HEADS, DIM), dtype=torch.bfloat16).pin_memory()
    v_ret = torch.zeros_like(k_ret).pin_memory()
    before_k, before_v = k_pool.clone(), v_pool.clone()
    rows, positions, slots = [4, 0, 2], [0, 777, 1151], [49, 1, 17]
    k_new = torch.randn((3, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    v_new = torch.randn((3, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    ext.directkv_write_kv_rows(k_new, v_new, k_pool, v_pool, k_ret, v_ret, rows, positions, slots)
    torch.cuda.synchronize()
    for kind, (new, pool, before, ret) in enumerate(
        ((k_new, k_pool, before_k, k_ret), (v_new, v_pool, before_v, v_ret))
    ):
        expected = before.clone()
        for i, (row, pos) in enumerate(zip(rows, positions)):
            expected[row, pos] = new[i].cpu()
        assert torch.equal(pool, expected), kind
        assert torch.equal(ret[slots], new.cpu()), kind
        untouched = [s for s in range(50) if s not in slots]
        assert not ret[untouched].any(), kind


def test_batched_rejects_unaligned_or_overflowing_rows():
    ext = kernels()
    k_pool, v_pool = pools()
    q = torch.zeros((1, 64, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        ext.directkv_attend_batched(q, k_pool, v_pool, [0], [65], 1.0)
    with pytest.raises(RuntimeError):
        ext.directkv_attend_batched(q, k_pool, v_pool, [0], [CAPACITY], 1.0)
    with pytest.raises(RuntimeError):
        ext.directkv_attend_batched(q, k_pool, v_pool, [ROWS], [0], 1.0)


@pytest.mark.parametrize("chunks", [[(0, 512)], [(512, 512), (100, 37)], [(1000, 88), (0, 64), (63, 130)]])
def test_prefill_tiles_as_batch_entries_match_sdpa(chunks):
    """Each 64-row query tile of a chunk is its own batch entry (past + 64 j)."""
    ext = kernels()
    torch.manual_seed(len(chunks) * 31 + chunks[0][0])
    scale = DIM ** -0.5
    k_pool, v_pool = pools()
    tiles, rows, pasts, spans = [], [], [], []
    queries = []
    for row, (past, new) in enumerate(chunks):
        tile_past = past - past % 64
        offset = past - tile_past
        tile_rows = -(-(offset + new) // 64) * 64
        k_pool[row, past + new:tile_past + tile_rows].zero_()
        v_pool[row, past + new:tile_past + tile_rows].zero_()
        q = torch.randn((new, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
        queries.append(q)
        q_pad = q.new_zeros((tile_rows, HEADS, DIM))
        q_pad[offset:offset + new] = q
        count = tile_rows // 64
        tiles.append(q_pad.view(count, 64, HEADS, DIM))
        rows += [row] * count
        pasts += [tile_past + 64 * j for j in range(count)]
        spans.append((count, offset, new))
    out = ext.directkv_attend_batched(torch.cat(tiles), k_pool, v_pool, rows, pasts, scale)
    torch.cuda.synchronize()
    first = 0
    for row, ((past, new), q, (count, offset, _)) in enumerate(zip(chunks, queries, spans)):
        got = out[first:first + count].reshape(count * 64, HEADS, DIM)[offset:offset + new]
        first += count
        k = k_pool[row, :past + new].cuda().transpose(0, 1).unsqueeze(0)
        v = v_pool[row, :past + new].cuda().transpose(0, 1).unsqueeze(0)
        mask = torch.ones((new, past + new), device="cuda", dtype=torch.bool).tril_(diagonal=past)
        want = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k, v, attn_mask=mask, scale=scale)[0].transpose(0, 1)
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)
