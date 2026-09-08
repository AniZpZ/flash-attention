# Copyright (c) 2026, the FlashAttention authors.
"""FA4 per-token-head FP8 paged-KV tests (Blackwell compute capability 10.x).

The scale cache ABI is ``[num_pages, num_kv_heads, 2, 128]`` in FP32, with
K scales at index 0 and V scales at index 1. These tests deliberately exercise
GQA head mapping, physical page indirection, q_stage=1/2, SplitKV, and CUDA
Graph replay.
"""

import math
import os

import pytest
import torch

from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.testing import maybe_fake_tensor_mode


USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", 0)) == 1
HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
requires_sm100 = pytest.mark.skipif(
    not (USE_FAKE_TENSOR or HAS_SM100),
    reason="FA4 per-token-head FP8 KV compile requires fake mode or SM100/SM103",
)
requires_sm100_runtime = pytest.mark.skipif(
    not HAS_SM100, reason="FA4 per-token-head FP8 KV runtime requires SM100/SM103"
)

PAGE_SIZE = 128
HEAD_DIM = 128
FP8_MAX = 448.0
SCALE_EPS = 1e-6
HEAD_SEGMENT_BYTES = PAGE_SIZE * (2 * HEAD_DIM + 2 * 4)
SCALE_OFFSET_BYTES = PAGE_SIZE * 2 * HEAD_DIM


def _fp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def _per_token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.float().abs().amax(dim=-1).div(FP8_MAX).clamp_min(SCALE_EPS)
    return _fp8(x, scale[..., None]), scale


def _make_paged_cache(
    k8: torch.Tensor,
    v8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seqlen_k, num_kv_heads, head_dim = k8.shape
    pages_per_seq = math.ceil(seqlen_k / PAGE_SIZE)
    padded_tokens = pages_per_seq * PAGE_SIZE
    total_pages = batch * pages_per_seq

    k_dense = torch.zeros(
        batch,
        padded_tokens,
        num_kv_heads,
        head_dim,
        dtype=k8.dtype,
        device=k8.device,
    )
    v_dense = torch.zeros_like(k_dense)
    scales_dense = torch.full(
        (batch, padded_tokens, num_kv_heads, 2),
        SCALE_EPS,
        dtype=torch.float32,
        device=k8.device,
    )
    k_dense[:, :seqlen_k] = k8
    v_dense[:, :seqlen_k] = v8
    scales_dense[:, :seqlen_k, :, 0] = k_scale
    scales_dense[:, :seqlen_k, :, 1] = v_scale

    logical_k = k_dense.view(batch * pages_per_seq, PAGE_SIZE, num_kv_heads, head_dim)
    logical_v = v_dense.view_as(logical_k)
    logical_scales = (
        scales_dense.view(batch * pages_per_seq, PAGE_SIZE, num_kv_heads, 2)
        .permute(0, 2, 3, 1)
        .contiguous()
    )

    page_table = torch.randperm(total_pages, dtype=torch.int32, device=k8.device).view(
        batch, pages_per_seq
    )
    # Match the vLLM LBHNC page ABI exactly: K, V and scales are three
    # zero-copy views into one raw allocation. Their public shapes remain the
    # shapes accepted by FlashAttention, while head segments stay compact.
    raw = torch.empty(
        total_pages * num_kv_heads * HEAD_SEGMENT_BYTES,
        dtype=torch.uint8,
        device=k8.device,
    )
    raw_fp8 = raw.view(k8.dtype)
    head_stride_fp8 = HEAD_SEGMENT_BYTES
    page_stride_fp8 = num_kv_heads * head_stride_fp8
    k_cache = raw_fp8.as_strided(
        logical_k.shape,
        stride=(page_stride_fp8, 2 * head_dim, head_stride_fp8, 1),
        storage_offset=0,
    )
    v_cache = raw_fp8.as_strided(
        logical_v.shape,
        stride=(page_stride_fp8, 2 * head_dim, head_stride_fp8, 1),
        storage_offset=head_dim,
    )
    raw_fp32 = raw.view(torch.float32)
    head_stride_fp32 = HEAD_SEGMENT_BYTES // raw_fp32.element_size()
    scale_cache = raw_fp32.as_strided(
        logical_scales.shape,
        stride=(
            num_kv_heads * head_stride_fp32,
            head_stride_fp32,
            PAGE_SIZE,
            1,
        ),
        storage_offset=SCALE_OFFSET_BYTES // raw_fp32.element_size(),
    )
    k_cache[page_table.flatten().long()] = logical_k
    v_cache[page_table.flatten().long()] = logical_v
    scale_cache[page_table.flatten().long()] = logical_scales
    assert k_cache.untyped_storage().data_ptr() == v_cache.untyped_storage().data_ptr()
    assert (
        k_cache.untyped_storage().data_ptr() == scale_cache.untyped_storage().data_ptr()
    )
    assert k_cache.stride() == (
        num_kv_heads * HEAD_SEGMENT_BYTES,
        2 * head_dim,
        HEAD_SEGMENT_BYTES,
        1,
    )
    assert v_cache.stride() == k_cache.stride()
    assert scale_cache.stride() == (
        num_kv_heads * HEAD_SEGMENT_BYTES // 4,
        HEAD_SEGMENT_BYTES // 4,
        PAGE_SIZE,
        1,
    )
    assert v_cache.storage_offset() == head_dim
    assert scale_cache.storage_offset() == SCALE_OFFSET_BYTES // 4
    return k_cache, v_cache, scale_cache, page_table


def _attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    q_per_kv = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(q_per_kv, dim=2)
    v = v.repeat_interleave(q_per_kv, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / math.sqrt(
        q.shape[-1]
    )
    if causal:
        diagonal = k.shape[1] - q.shape[1] + 1
        mask = torch.triu(
            torch.ones(q.shape[1], k.shape[1], dtype=torch.bool, device=q.device),
            diagonal=diagonal,
        )
        scores.masked_fill_(mask, -torch.inf)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bkhd->bqhd", probs, v.float())
    return (out, torch.logsumexp(scores, dim=-1)) if return_lse else out


@requires_sm100
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,num_heads,num_kv_heads,pack_gqa,num_splits",
    [
        (1, 512, 8, 2, True, 1),
        (128, 512, 2, 2, False, 1),
        (256, 1024, 8, 1, True, 2),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_per_token_head_fp8_kv_compiles(
    seqlen_q: int,
    seqlen_k: int,
    num_heads: int,
    num_kv_heads: int,
    pack_gqa: bool,
    num_splits: int,
) -> None:
    """Compile/run the q_stage=1/2 and SplitKV kernel matrix."""
    batch = 1
    q = torch.empty(
        batch,
        seqlen_q,
        num_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    pages = seqlen_k // PAGE_SIZE
    k = torch.empty(
        pages,
        PAGE_SIZE,
        num_kv_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    v = torch.empty_like(k)
    scale_cache = torch.ones(
        pages, num_kv_heads, 2, PAGE_SIZE, dtype=torch.float32, device="cuda"
    )
    page_table = torch.arange(pages, dtype=torch.int32, device="cuda").view(1, pages)
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")

    _flash_attn_fwd(
        q,
        k,
        v,
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=True,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        q_descale=q_descale,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        _arch=100,
    )


@requires_sm100
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_per_token_head_fp8_kv_varlen_q_compiles() -> None:
    batch, total_q, max_seqlen_q, max_seqlen_k = 2, 130, 129, 384
    num_heads, num_kv_heads = 8, 2
    pages_per_seq = math.ceil(max_seqlen_k / PAGE_SIZE)
    num_pages = batch * pages_per_seq
    q = torch.empty(
        total_q,
        num_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    k = torch.empty(
        num_pages,
        PAGE_SIZE,
        num_kv_heads,
        HEAD_DIM,
        dtype=q.dtype,
        device="cuda",
    )
    v = torch.empty_like(k)
    scale_cache = torch.ones(
        num_pages, num_kv_heads, 2, PAGE_SIZE, dtype=torch.float32, device="cuda"
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(
        batch, pages_per_seq
    )
    cu_seqlens_q = torch.tensor([0, 1, total_q], dtype=torch.int32, device="cuda")
    seqused_k = torch.tensor([129, 384], dtype=torch.int32, device="cuda")
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")

    _flash_attn_fwd(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        page_table=page_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=True,
        pack_gqa=True,
        q_descale=q_descale,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        _arch=100,
    )


@requires_sm100
@pytest.mark.parametrize("seqlen_q,num_splits", [(1, 1), (256, 2)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_static_fp8_kv_baseline_still_compiles(seqlen_q: int, num_splits: int) -> None:
    """Guard the feature-off SM100 ABI and const-folded math path."""
    batch, seqlen_k = 1, 512
    num_heads, num_kv_heads = 8, 2
    q = torch.empty(
        batch,
        seqlen_q,
        num_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    k = torch.empty(
        seqlen_k // PAGE_SIZE,
        PAGE_SIZE,
        num_kv_heads,
        HEAD_DIM,
        dtype=q.dtype,
        device="cuda",
    )
    v = torch.empty_like(k)
    page_table = torch.arange(
        seqlen_k // PAGE_SIZE, dtype=torch.int32, device="cuda"
    ).view(1, -1)
    descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")

    _flash_attn_fwd(
        q,
        k,
        v,
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=True,
        num_splits=num_splits,
        pack_gqa=True,
        q_descale=descale,
        k_descale=descale,
        v_descale=descale,
        _arch=100,
    )


@requires_sm100_runtime
@pytest.mark.parametrize("pack_gqa", [False, True])
@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize(
    "causal,softcap,window_left,window_right,use_sink",
    [
        (True, None, None, None, False),
        (False, 10.0, None, None, False),
        (False, None, 128, 0, True),
    ],
)
def test_constant_scales_match_existing_static_descale(
    pack_gqa: bool,
    num_splits: int,
    causal: bool,
    softcap: float | None,
    window_left: int | None,
    window_right: int | None,
    use_sink: bool,
) -> None:
    """Constant planes reduce to static descale across special attention modes."""
    torch.manual_seed(0)
    batch, seqlen_q, seqlen_k = 1, 5, 1024
    num_heads, num_kv_heads = 8, 2
    q = (torch.randn(batch, seqlen_q, num_heads, HEAD_DIM, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    k = (torch.randn(batch, seqlen_k, num_kv_heads, HEAD_DIM, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    v = (torch.randn_like(k.float()) * 0.5).to(torch.float8_e4m3fn)
    k_scale_value, v_scale_value = 0.03125, 0.0625
    k_scale = torch.full((batch, seqlen_k, num_kv_heads), k_scale_value, device="cuda")
    v_scale = torch.full_like(k_scale, v_scale_value)
    k_cache, v_cache, scale_cache, page_table = _make_paged_cache(
        k, v, k_scale, v_scale
    )
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")
    static_k = torch.full_like(q_descale, k_scale_value)
    static_v = torch.full_like(q_descale, v_scale_value)
    learnable_sink = (
        torch.randn(num_heads, dtype=torch.bfloat16, device="cuda")
        if use_sink
        else None
    )
    common = dict(
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=causal,
        softcap=softcap,
        window_size_left=window_left,
        window_size_right=window_right,
        learnable_sink=learnable_sink,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        q_descale=q_descale,
    )

    out_pth, lse_pth, *_ = _flash_attn_fwd(
        q,
        k_cache,
        v_cache,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        return_lse=True,
        **common,
    )
    out_static, lse_static, *_ = _flash_attn_fwd(
        q,
        k_cache,
        v_cache,
        k_descale=static_k,
        v_descale=static_v,
        return_lse=True,
        **common,
    )
    torch.testing.assert_close(out_pth, out_static, rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(lse_pth, lse_static, rtol=1e-4, atol=1e-4)


@requires_sm100_runtime
@pytest.mark.parametrize(
    "seqlen_q,num_splits,causal",
    [
        (1, 1, True),
        (256, 2, True),
        # Persistent non-causal scheduling can move a CTA between heads. The
        # head-dependent V scales stress mailbox ownership across work tiles.
        (384, 1, False),
    ],
)
def test_variable_scales_match_dequantized_gqa_reference(
    seqlen_q: int, num_splits: int, causal: bool
) -> None:
    torch.manual_seed(1)
    batch, seqlen_k = 2, 384
    num_heads, num_kv_heads = 8, 2
    q_src = torch.randn(batch, seqlen_q, num_heads, HEAD_DIM, device="cuda") * 0.35
    k_src = torch.randn(batch, seqlen_k, num_kv_heads, HEAD_DIM, device="cuda")
    v_src = torch.randn_like(k_src)

    # Deliberately vary scale over token and head to catch accidental per-page
    # or per-tensor broadcasting.
    token_gain = torch.linspace(0.15, 3.0, seqlen_k, device="cuda").view(1, -1, 1, 1)
    head_gain = torch.tensor([0.5, 2.0], device="cuda").view(1, 1, -1, 1)
    k_src = k_src * token_gain * head_gain
    v_src = v_src * token_gain.flip(1) * head_gain.flip(2)

    q8 = q_src.to(torch.float8_e4m3fn)
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")
    k8, k_scale = _per_token_quant(k_src)
    v8, v_scale = _per_token_quant(v_src)
    k_cache, v_cache, scale_cache, page_table = _make_paged_cache(
        k8, v8, k_scale, v_scale
    )
    out, lse, *_ = _flash_attn_fwd(
        q8,
        k_cache,
        v_cache,
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=causal,
        pack_gqa=True,
        num_splits=num_splits,
        q_descale=q_descale,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        return_lse=True,
    )
    q_ref = q8.float()
    k_ref = k8.float() * k_scale[..., None]
    v_ref = v8.float() * v_scale[..., None]
    ref, lse_ref = _attention_ref(q_ref, k_ref, v_ref, causal=causal, return_lse=True)

    err = (out.float() - ref).abs()
    assert err.mean().item() < 0.05
    assert err.max().item() < 0.35
    torch.testing.assert_close(lse, lse_ref, rtol=2e-2, atol=2e-1)


@requires_sm100_runtime
def test_v_base_growth_ignores_poisoned_tail_scales() -> None:
    """Exercise late base growth and ensure invalid scale slots cannot affect it."""
    torch.manual_seed(3)
    batch, seqlen_q, seqlen_k = 1, 1, 129
    num_heads, num_kv_heads = 8, 2
    q8 = (torch.randn(batch, seqlen_q, num_heads, HEAD_DIM, device="cuda") * 0.25).to(
        torch.float8_e4m3fn
    )
    k8 = (
        torch.randn(batch, seqlen_k, num_kv_heads, HEAD_DIM, device="cuda") * 0.25
    ).to(torch.float8_e4m3fn)
    v8 = (torch.randn_like(k8.float()) * 0.25).to(torch.float8_e4m3fn)
    k_scale = torch.full(
        (batch, seqlen_k, num_kv_heads), 0.01, dtype=torch.float32, device="cuda"
    )
    # N blocks are visited in reverse order. The one-token tail starts with a
    # small base, then block 0 forces old_base/new_base correction by 256x.
    v_scale = torch.full_like(k_scale, 0.256)
    v_scale[:, 128] = 0.001
    k_cache, v_cache, clean_scales, page_table = _make_paged_cache(
        k8, v8, k_scale, v_scale
    )
    tail_page = page_table[0, 1].long()
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")
    common = dict(
        page_table=page_table,
        seqused_k=torch.tensor([seqlen_k], dtype=torch.int32, device="cuda"),
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=True,
        pack_gqa=True,
        q_descale=q_descale,
        kv_scale_mode="per_token_head",
    )

    out_clean, *_ = _flash_attn_fwd(
        q8, k_cache, v_cache, kv_scale_cache=clean_scales, **common
    )
    # Poison in place so K, V, and scale keep sharing the same raw page.
    clean_scales[tail_page, :, 1, 1:] = torch.nan
    out_poisoned, *_ = _flash_attn_fwd(
        q8, k_cache, v_cache, kv_scale_cache=clean_scales, **common
    )
    k_ref = k8.float() * k_scale[..., None]
    v_ref = v8.float() * v_scale[..., None]
    ref = _attention_ref(q8.float(), k_ref, v_ref, causal=True)

    torch.testing.assert_close(out_poisoned, out_clean, rtol=0.0, atol=0.0)
    err = (out_poisoned.float() - ref).abs()
    assert err.mean().item() < 0.05
    assert err.max().item() < 0.35


@requires_sm100_runtime
def test_full_cuda_graph_replay() -> None:
    """The reader allocates nothing and performs no host sync during replay."""
    torch.manual_seed(2)
    batch, seqlen_q, seqlen_k = 1, 1, 512
    num_heads, num_kv_heads = 8, 2
    q = torch.randn(
        batch, seqlen_q, num_heads, HEAD_DIM, dtype=torch.float32, device="cuda"
    ).to(torch.float8_e4m3fn)
    k = torch.randn(
        batch, seqlen_k, num_kv_heads, HEAD_DIM, dtype=torch.float32, device="cuda"
    )
    v = torch.randn_like(k)
    k8, k_scale = _per_token_quant(k)
    v8, v_scale = _per_token_quant(v)
    k_cache, v_cache, scale_cache, page_table = _make_paged_cache(
        k8, v8, k_scale, v_scale
    )
    q_descale = torch.ones(batch, num_kv_heads, dtype=torch.float32, device="cuda")
    out = torch.empty(
        batch, seqlen_q, num_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    kwargs = dict(
        page_table=page_table,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        causal=True,
        pack_gqa=True,
        q_descale=q_descale,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        out=out,
    )
    for _ in range(3):
        _flash_attn_fwd(q, k_cache, v_cache, **kwargs)
    torch.cuda.synchronize()
    eager_out = out.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _flash_attn_fwd(q, k_cache, v_cache, **kwargs)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, eager_out, rtol=0.0, atol=0.0)


@requires_sm100
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_scale_cache_contract_rejects_static_kv_descales() -> None:
    q = torch.empty(1, 1, 8, HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda")
    k = torch.empty(1, PAGE_SIZE, 2, HEAD_DIM, dtype=q.dtype, device="cuda")
    v = torch.empty_like(k)
    page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    scales = torch.ones(1, 2, 2, PAGE_SIZE, dtype=torch.float32, device="cuda")
    static_scale = torch.ones(1, 2, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="replace static k_descale/v_descale"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            k_descale=static_scale,
            kv_scale_cache=scales,
            kv_scale_mode="per_token_head",
            _arch=100,
        )


@requires_sm100
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_scale_cache_contract_requires_q_descale_and_contiguous_layout() -> None:
    q = torch.empty(1, 1, 8, HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda")
    k = torch.empty(1, PAGE_SIZE, 2, HEAD_DIM, dtype=q.dtype, device="cuda")
    v = torch.empty_like(k)
    page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    scales = torch.ones(1, 2, 2, PAGE_SIZE, dtype=torch.float32, device="cuda")
    common = dict(
        page_table=page_table,
        kv_scale_cache=scales,
        kv_scale_mode="per_token_head",
        _arch=100,
    )
    with pytest.raises(AssertionError, match="unsupported kv_scale_mode"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            kv_scale_cache=scales,
            kv_scale_mode="per_page",
            _arch=100,
        )
    with pytest.raises(AssertionError, match="requires kv_scale_cache"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            kv_scale_mode="per_token_head",
            _arch=100,
        )
    q_descale = torch.ones(1, 2, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="compute capability 10.x"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            q_descale=q_descale,
            kv_scale_cache=scales,
            kv_scale_mode="per_token_head",
            _arch=110,
        )
    with pytest.raises(AssertionError, match="require a static FP32 q_descale"):
        _flash_attn_fwd(q, k, v, **common)

    with pytest.raises(AssertionError, match="require tile_n=128"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            q_descale=q_descale,
            kv_scale_cache=scales,
            kv_scale_mode="per_token_head",
            tile_mn=(128, 64),
            _arch=100,
        )

    noncontiguous = torch.ones(
        1, 2, 2, PAGE_SIZE * 2, dtype=torch.float32, device="cuda"
    )[..., ::2]
    with pytest.raises(AssertionError, match="must be contiguous"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            q_descale=q_descale,
            kv_scale_cache=noncontiguous,
            kv_scale_mode="per_token_head",
            _arch=100,
        )

    misaligned_storage = torch.ones(
        1 * 2 * 2 * PAGE_SIZE + 1, dtype=torch.float32, device="cuda"
    )
    misaligned = misaligned_storage.as_strided(
        scales.shape, scales.stride(), storage_offset=1
    )
    with pytest.raises(AssertionError, match="preserve 16-byte alignment"):
        _flash_attn_fwd(
            q,
            k,
            v,
            page_table=page_table,
            q_descale=q_descale,
            kv_scale_cache=misaligned,
            kv_scale_mode="per_token_head",
            _arch=100,
        )
