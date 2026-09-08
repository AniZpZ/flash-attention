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

import flash_attn.cute.interface as fa_interface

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
    softcap: float | None = None,
    window_left: int | None = None,
    window_right: int | None = None,
    sink: torch.Tensor | None = None,
    score_multiplier: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    q_per_kv = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(q_per_kv, dim=2)
    v = v.repeat_interleave(q_per_kv, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / math.sqrt(
        q.shape[-1]
    )
    scores *= score_multiplier
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    q_pos = torch.arange(q.shape[1], device=q.device)[:, None] + k.shape[1] - q.shape[1]
    k_pos = torch.arange(k.shape[1], device=q.device)[None, :]
    if causal:
        scores.masked_fill_(k_pos > q_pos, -torch.inf)
    if window_left is not None:
        scores.masked_fill_(k_pos < q_pos - window_left, -torch.inf)
    if window_right is not None:
        scores.masked_fill_(k_pos > q_pos + window_right, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    if sink is not None:
        lse = torch.logaddexp(lse, sink.float()[None, :, None])
    probs = torch.exp(scores - lse[..., None]).nan_to_num()
    out = torch.einsum("bhqk,bkhd->bqhd", probs, v.float())
    return (out, lse) if return_lse else out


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
    "seqlen_q,num_splits,causal,mode,seqlen_k",
    [
        (1, 1, True, "plain", 384),
        (256, 2, True, "plain", 384),
        # Persistent non-causal scheduling can move a CTA between heads. The
        # head-dependent V scales stress mailbox ownership across work tiles.
        (384, 1, False, "plain", 384),
        (129, 2, False, "softcap", 384),
        (129, 2, False, "local_sink", 384),
        (16, 1, False, "score_mod", 384),
        (1, 0, True, "plain", 16384),
    ],
)
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_variable_scales_match_dequantized_gqa_reference(
    seqlen_q: int,
    num_splits: int,
    causal: bool,
    mode: str,
    seqlen_k: int,
    pack_gqa: bool,
) -> None:
    torch.manual_seed(1)
    batch = 2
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
    q_descale = torch.tensor(
        [[0.5, 1.5], [1.25, 0.75]], dtype=torch.float32, device="cuda"
    )
    softcap = 2.0 if mode == "softcap" else None
    window_left, window_right = (127, 0) if mode == "local_sink" else (None, None)
    sink = (
        torch.linspace(-1.0, 1.0, num_heads, dtype=torch.bfloat16, device="cuda")
        if mode == "local_sink"
        else None
    )
    score_mod = None
    if mode == "score_mod":
        from score_mod_definitions import score_mod_times_two

        score_mod = score_mod_times_two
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
        pack_gqa=pack_gqa,
        softcap=softcap,
        window_size_left=window_left,
        window_size_right=window_right,
        learnable_sink=sink,
        score_mod=score_mod,
        num_splits=num_splits,
        q_descale=q_descale,
        kv_scale_cache=scale_cache,
        kv_scale_mode="per_token_head",
        return_lse=True,
    )
    q_ref = (
        q8.float()
        * q_descale.repeat_interleave(num_heads // num_kv_heads, dim=1)[
            :, None, :, None
        ]
    )
    k_ref = k8.float() * k_scale[..., None]
    v_ref = v8.float() * v_scale[..., None]
    ref, lse_ref = _attention_ref(
        q_ref,
        k_ref,
        v_ref,
        causal=causal,
        return_lse=True,
        softcap=softcap,
        window_left=window_left,
        window_right=window_right,
        sink=sink,
        score_multiplier=2.0 if mode == "score_mod" else 1.0,
    )

    err = (out.float() - ref).abs()
    assert err.mean().item() < 0.05
    assert err.max().item() < 0.35
    torch.testing.assert_close(lse, lse_ref, rtol=2e-2, atol=2e-1)


@requires_sm100_runtime
@pytest.mark.parametrize(
    "pack_gqa,num_heads,num_kv_heads", [(False, 4, 4), (True, 4, 2), (False, 4, 1)]
)
@pytest.mark.parametrize("case", ["outlier", "growth", "masked"])
def test_weighted_v_base_regressions(
    pack_gqa, num_heads, num_kv_heads, case, monkeypatch
) -> None:
    """Same inputs across 1/2/auto splits, including the review's counterexample."""
    torch.manual_seed(13)
    seqlen_k = 1024  # Auto splitting must actually select multiple splits.
    seqlen_q = 128 if case == "masked" else 1
    logits = torch.full((1, seqlen_k, num_kv_heads), -80.0, device="cuda")
    logits[:, :128] = -7.0
    logits[:, 0] = 0.0
    logits[:, 128:256] = -20.0
    scales_v = torch.full_like(logits, 0.01)
    scales_v[:, 128:256] = 2.56
    values = torch.zeros(1, seqlen_k, num_kv_heads, HEAD_DIM, device="cuda")
    values[..., -1] = (
        FP8_MAX  # Legal absmax writer scales, including zero target values.
    )
    values[:, 1:128, :, :-1] = FP8_MAX
    causal = case == "masked"
    if case == "growth":
        logits[:, :256] = 0.0
        scales_v[:, :128] = 2.56
        scales_v[:, 128:256] = 0.01
        values[:, :128, :, :-1] = 0.0
        values[:, 128:256, :, :-1] = FP8_MAX
    elif case == "masked":
        # Tail rows have no valid contribution for the early query rows. Each
        # query must keep its own base, including across the mailbox to correction.
        seqlen_k = 128
        logits = torch.zeros_like(logits[:, :seqlen_k])
        scales_v = scales_v[:, :seqlen_k].clone()
        scales_v[:, -1] = 2.56
        values = torch.full_like(values[:, :seqlen_k], FP8_MAX)

    q_src = torch.zeros(1, seqlen_q, num_heads, HEAD_DIM, device="cuda")
    q_src[..., 0] = 1.0
    q = q_src.to(torch.float8_e4m3fn)
    q_descale = torch.full((1, num_kv_heads), 2.0, device="cuda")
    # softmax_scale=1 and nonunit Q descale produce exactly the requested logits.
    scales_k = (logits.abs() / (2 * FP8_MAX)).clamp_min(SCALE_EPS)
    keys = torch.zeros_like(values)
    keys[..., 0] = logits.sign() * FP8_MAX
    keys[..., -1] = FP8_MAX
    k8, v8 = keys.to(q.dtype), values.to(q.dtype)
    k, v, scales, table = _make_paged_cache(k8, v8, scales_k, scales_v)
    common = dict(
        page_table=table,
        seqused_k=torch.tensor([seqlen_k], dtype=torch.int32, device="cuda"),
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        softmax_scale=1.0,
        q_descale=q_descale,
        pack_gqa=pack_gqa,
        causal=causal,
        return_lse=True,
    )
    # _attention_ref includes 1/sqrt(D), so compensate only in its Q argument.
    ref, lse_ref = _attention_ref(
        q.float() * 2 * math.sqrt(HEAD_DIM),
        k8.float() * scales_k[..., None],
        v8.float() * scales_v[..., None],
        causal=causal,
        return_lse=True,
    )
    split_counts = []
    combine = fa_interface._flash_attn_fwd_combine

    def record_combine(out_partial, *args, **kwargs):
        split_counts.append(out_partial.shape[0])
        return combine(out_partial, *args, **kwargs)

    monkeypatch.setattr(fa_interface, "_flash_attn_fwd_combine", record_combine)
    outputs = []
    # Alternating scale strides in one process also exercises the compiled cache key.
    separate_scales = scales.contiguous()
    for splits, scale_view in (
        (1, scales),
        (2, separate_scales),
        (0, scales),
        (1, separate_scales),
    ):
        split_counts.clear()
        out, lse, *_ = _flash_attn_fwd(
            q, k, v, kv_scale_cache=scale_view, num_splits=splits, **common
        )
        if splits == 0 and case != "masked":
            assert len(split_counts) == 1 and split_counts[0] > 1
        torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.01)
        torch.testing.assert_close(lse, lse_ref, atol=0.003, rtol=0.001)
        outputs.append(out.clone())
    for out in outputs[1:]:
        torch.testing.assert_close(out, outputs[0], atol=0.01, rtol=0.01)
    if not causal:
        # Noncausal page permutation must preserve the answer within FP8 rounding.
        table.copy_(table.flip(1))
        out, *_ = _flash_attn_fwd(
            q, k, v, kv_scale_cache=scales, num_splits=1, **common
        )
        torch.testing.assert_close(out, outputs[0], atol=0.01, rtol=0.01)


@requires_sm100_runtime
@pytest.mark.parametrize("seqlen_k", [1, 127, 129])
@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize("poison_kind", ["scale", "payload", "both"])
def test_poisoned_tail(seqlen_k, num_splits, poison_kind) -> None:
    """Invalid physical V rows must not enter PV, even when they contain FP8 NaN."""
    torch.manual_seed(3)
    q = torch.ones(1, 1, 4, HEAD_DIM, device="cuda").to(torch.float8_e4m3fn)
    src = torch.randn(1, seqlen_k, 2, HEAD_DIM, device="cuda")
    k8, ks = _per_token_quant(src)
    v8, vs = _per_token_quant(src * 0.5)
    k, v, scales, table = _make_paged_cache(k8, v8, ks, vs)
    common = dict(
        page_table=table,
        seqused_k=torch.tensor([seqlen_k], dtype=torch.int32, device="cuda"),
        max_seqlen_q=1,
        max_seqlen_k=seqlen_k,
        causal=True,
        pack_gqa=True,
        num_splits=num_splits,
        q_descale=torch.ones(1, 2, device="cuda"),
        kv_scale_cache=scales,
    )
    clean, *_ = _flash_attn_fwd(q, k, v, **common)
    tail_page = table[0, -1].item()
    tail_start = seqlen_k % PAGE_SIZE
    if poison_kind in ("scale", "both"):
        scales[tail_page, :, :, tail_start:] = torch.nan
    if poison_kind in ("payload", "both"):
        # copy_ works on an FP8 view without relying on FP8 fill/index kernels.
        v[tail_page, tail_start:].copy_(
            torch.full_like(v[tail_page, tail_start:].float(), torch.nan).to(v.dtype)
        )
    poisoned, *_ = _flash_attn_fwd(q, k, v, **common)
    assert torch.isfinite(poisoned).all()
    torch.testing.assert_close(poisoned, clean, rtol=0, atol=0)


@requires_sm100_runtime
@pytest.mark.parametrize("num_splits", [1, 2])
def test_varlen_q_empty_rows_and_splits(num_splits) -> None:
    torch.manual_seed(21)
    q_lengths, k_lengths = [1, 129], [1, 127]
    q = (torch.randn(sum(q_lengths), 4, HEAD_DIM, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    k8, ks = _per_token_quant(torch.randn(2, 127, 2, HEAD_DIM, device="cuda"))
    v8, vs = _per_token_quant(torch.randn_like(k8.float()))
    k, v, scales, table = _make_paged_cache(k8, v8, ks, vs)
    descale = torch.tensor([[0.5, 1.25], [0.75, 1.5]], device="cuda")
    out, lse, *_ = _flash_attn_fwd(
        q,
        k,
        v,
        page_table=table,
        cu_seqlens_q=torch.tensor([0, 1, 130], dtype=torch.int32, device="cuda"),
        seqused_k=torch.tensor(k_lengths, dtype=torch.int32, device="cuda"),
        max_seqlen_q=129,
        max_seqlen_k=127,
        causal=True,
        pack_gqa=True,
        num_splits=num_splits,
        q_descale=descale,
        kv_scale_cache=scales,
        return_lse=True,
    )
    offset = 0
    for b, (sq, sk) in enumerate(zip(q_lengths, k_lengths)):
        qr = (
            q[None, offset : offset + sq].float()
            * descale[b].repeat_interleave(2)[None, None, :, None]
        )
        ref, ref_lse = _attention_ref(
            qr,
            k8[b : b + 1, :sk].float() * ks[b : b + 1, :sk, :, None],
            v8[b : b + 1, :sk].float() * vs[b : b + 1, :sk, :, None],
            causal=True,
            return_lse=True,
        )
        torch.testing.assert_close(
            out[None, offset : offset + sq].float(), ref, atol=0.025, rtol=0.05
        )
        torch.testing.assert_close(
            lse[None, :, offset : offset + sq], ref_lse, atol=0.003, rtol=0.001
        )
        if sq > sk:
            assert torch.count_nonzero(out[offset : offset + sq - sk]).item() == 0
        offset += sq


@requires_sm100_runtime
@pytest.mark.parametrize("batch,num_splits", [(1, 1), (2, 2), (2, 0)])
def test_full_cuda_graph_replay(batch, num_splits) -> None:
    """Replay must consume changed buffers and overwrite output on every invocation."""
    torch.manual_seed(2)
    seqlen_k, num_heads, num_kv_heads = 1024, 8, 2
    # Real serving decode uses varlen Q with one query per request.
    q = torch.randn(batch, num_heads, HEAD_DIM, device="cuda").to(torch.float8_e4m3fn)
    k8, ks = _per_token_quant(
        torch.randn(batch, seqlen_k, num_kv_heads, HEAD_DIM, device="cuda")
    )
    v8, vs = _per_token_quant(torch.randn_like(k8.float()))
    k, v, scales, table = _make_paged_cache(k8, v8, ks, vs)
    if batch > 1:
        table[1, 0] = table[0, 0]  # Two requests initially share a prefix page.
    lengths = torch.full((batch,), seqlen_k, dtype=torch.int32, device="cuda")
    q_descale = torch.full((batch, num_kv_heads), 0.75, device="cuda")
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    eager_out = torch.empty_like(out)
    common = dict(
        page_table=table,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda"),
        seqused_k=lengths,
        max_seqlen_q=1,
        max_seqlen_k=seqlen_k,
        causal=True,
        pack_gqa=True,
        num_splits=num_splits,
        q_descale=q_descale,
        kv_scale_cache=scales,
    )
    for _ in range(3):
        _flash_attn_fwd(q, k, v, out=eager_out, **common)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _flash_attn_fwd(q, k, v, out=out, **common)
    for step in range(100):
        # Mutations preserve storage and descriptor addresses. The fresh eager
        # buffer checks replay rather than comparing to capture-time output.
        q.copy_(torch.randn_like(q.float()).to(q.dtype))
        k.copy_(torch.randn_like(k.float()).to(k.dtype))
        v.copy_((torch.randn_like(v.float()) + (step % 3 - 1)).to(v.dtype))
        scales.copy_(torch.rand_like(scales) * 0.5 + 0.01)
        table.copy_(table.roll(1, dims=1))
        lengths.copy_(
            torch.tensor(
                [129 + (step * 73 + b * 31) % 896 for b in range(batch)],
                dtype=torch.int32,
                device="cuda",
            )
        )
        _flash_attn_fwd(q, k, v, out=eager_out, **common)
        out.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, eager_out, rtol=0, atol=0)
        # Independent math check catches eager/replay sharing the same stale
        # metadata bug, including short lengths that leave empty splits.
        for b in range(batch):
            length = lengths[b].item()
            pages = table[b].long()
            kd = k[pages].float() * scales[pages, :, 0].permute(0, 2, 1)[..., None]
            vd = v[pages].float() * scales[pages, :, 1].permute(0, 2, 1)[..., None]
            ref = _attention_ref(
                q[b : b + 1, None].float() * 0.75,
                kd.reshape(1, -1, num_kv_heads, HEAD_DIM)[:, :length],
                vd.reshape(1, -1, num_kv_heads, HEAD_DIM)[:, :length],
                causal=True,
            )
            torch.testing.assert_close(
                out[b : b + 1, None].float(), ref, atol=0.02, rtol=0.05
            )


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
