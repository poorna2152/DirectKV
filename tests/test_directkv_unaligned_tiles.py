"""The prefix backend's tile shift: unaligned past/chunk lengths on the zero-copy kernel.

directkv_attend needs a 64-aligned past and 64-row query tiles. The backend
rounds past down to a tile boundary and places the real queries at their
offset inside the tile; the kernel's causal mask (row i sees KV up to
past + i) then gives each query exactly its own prefix. Compare with SDPA.
"""
import pytest
import torch
import torch.nn.functional as F
import torch.utils.cpp_extension  # noqa: F401  (the kernel loader uses it unimported)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HEADS, DIM = 32, 128


def shifted(q, key, value, past, scale):
    from sglang.srt.utils import set_cuda_arch
    from sglang.srt.layers.attention.directkv_kernel import directkv_attend

    set_cuda_arch()  # same arch list as the server, so the prebuilt extension is reused

    new = q.shape[1]
    tile_past = past - past % 64
    offset = past - tile_past
    tile_rows = -(-(offset + new) // 64) * 64
    k = key[:, :tile_past + tile_rows].clone().pin_memory()
    v = value[:, :tile_past + tile_rows].clone().pin_memory()
    k[:, past + new:].zero_()
    v[:, past + new:].zero_()
    q_pad = q.new_zeros((1, tile_rows, HEADS, DIM))
    q_pad[:, offset:offset + new] = q
    out = directkv_attend(q_pad, k, v, scale, tile_past)
    torch.cuda.synchronize()
    return out[:, offset:offset + new]


def reference(q, key, value, past, scale):
    new = q.shape[1]
    k = key[:, :past + new].cuda().transpose(1, 2)
    v = value[:, :past + new].cuda().transpose(1, 2)
    mask = torch.ones((new, past + new), device="cuda", dtype=torch.bool).tril_(diagonal=past)
    return F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask, scale=scale).transpose(1, 2)


@pytest.mark.parametrize("past,new", [
    (0, 1), (1, 1), (63, 1), (64, 1), (65, 1), (700, 1), (1023, 1),  # decode
    (0, 37), (5, 64), (100, 256), (130, 3), (960, 63), (1000, 24),  # prefill chunks
])
def test_shifted_tile_matches_sdpa(past, new):
    torch.manual_seed(past * 1000 + new)
    capacity = 1088
    scale = DIM ** -0.5
    # Stale garbage beyond the valid length must not leak into the result.
    key = torch.randn((1, capacity, HEADS, DIM), dtype=torch.bfloat16) * 4
    value = torch.randn((1, capacity, HEADS, DIM), dtype=torch.bfloat16)
    q = torch.randn((1, new, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    got = shifted(q, key, value, past, scale).float()
    want = reference(q, key, value, past, scale).float()
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
