#!/usr/bin/env python3
"""Benchmark the PR-A FA4 per-token-head FP8 KV reader on B200/B300.

This benchmark measures attention only. The vLLM cache-writer launch belongs to
PR B and must be included in the end-to-end serving gate described in
``AI/FA4_PER_TOKEN_HEAD_FP8_KV_PR_A.md``.
"""

import argparse
import statistics
import time
import json
import platform
import importlib.metadata
from unittest.mock import patch

import torch

import flash_attn.cute.interface as fa_interface

from flash_attn.cute.interface import _flash_attn_fwd


PAGE_SIZE = 128
HEAD_DIM = 128
FP8_MAX = 448.0
SCALE_EPS = 1e-6
HEAD_SEGMENT_BYTES = PAGE_SIZE * (2 * HEAD_DIM + 2 * 4)
SCALE_OFFSET_BYTES = PAGE_SIZE * 2 * HEAD_DIM


def _quant_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.float().abs().amax(-1).div(FP8_MAX).clamp_min(SCALE_EPS)
    payload = (x.float() / scale[..., None]).clamp(-FP8_MAX, FP8_MAX)
    return payload.to(torch.float8_e4m3fn), scale


def _quant_static(
    x: torch.Tensor, num_kv_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, num_heads, head_dim = x.shape
    heads_per_kv = num_heads // num_kv_heads
    grouped = x.float().view(batch, -1, num_kv_heads, heads_per_kv, head_dim)
    scale = grouped.abs().amax(dim=(1, 3, 4)).div(FP8_MAX).clamp_min(SCALE_EPS)
    expanded = scale.repeat_interleave(heads_per_kv, dim=1)[:, None, :, None]
    return (
        (x.float() / expanded).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
        scale,
    )


def _paged(
    x: torch.Tensor, page_table: torch.Tensor, fill: float = 0.0
) -> torch.Tensor:
    batch, seqlen, num_heads, head_dim = x.shape
    pages_per_seq = page_table.shape[1]
    padded = torch.full(
        (batch, pages_per_seq * PAGE_SIZE, num_heads, head_dim),
        fill,
        dtype=x.dtype,
        device=x.device,
    )
    padded[:, :seqlen] = x
    logical = padded.view(-1, PAGE_SIZE, num_heads, head_dim)
    physical = torch.empty_like(logical)
    physical[page_table.flatten().long()] = logical
    return physical


def _paged_per_token_head(
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    page_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the three zero-copy views of the vLLM LBHNC raw-page ABI."""
    batch, seqlen, num_kv_heads = k_scale.shape
    pages_per_seq = page_table.shape[1]
    num_pages = page_table.numel()
    padded_tokens = pages_per_seq * PAGE_SIZE
    k_padded = torch.zeros(
        batch,
        padded_tokens,
        num_kv_heads,
        HEAD_DIM,
        dtype=k.dtype,
        device=k.device,
    )
    v_padded = torch.zeros_like(k_padded)
    k_padded[:, :seqlen] = k
    v_padded[:, :seqlen] = v
    padded = torch.full(
        (batch, padded_tokens, num_kv_heads, 2),
        SCALE_EPS,
        dtype=torch.float32,
        device=k_scale.device,
    )
    padded[:, :seqlen, :, 0] = k_scale
    padded[:, :seqlen, :, 1] = v_scale
    logical = (
        padded.view(-1, PAGE_SIZE, num_kv_heads, 2).permute(0, 2, 3, 1).contiguous()
    )
    raw = torch.empty(
        num_pages * num_kv_heads * HEAD_SEGMENT_BYTES,
        dtype=torch.uint8,
        device=k.device,
    )
    raw_fp8 = raw.view(k.dtype)
    head_stride_fp8 = HEAD_SEGMENT_BYTES
    page_stride_fp8 = num_kv_heads * head_stride_fp8
    kv_shape = (num_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM)
    kv_stride = (page_stride_fp8, 2 * HEAD_DIM, head_stride_fp8, 1)
    k_pages = raw_fp8.as_strided(kv_shape, kv_stride, storage_offset=0)
    v_pages = raw_fp8.as_strided(kv_shape, kv_stride, storage_offset=HEAD_DIM)

    raw_fp32 = raw.view(torch.float32)
    head_stride_fp32 = HEAD_SEGMENT_BYTES // raw_fp32.element_size()
    scale_pages = raw_fp32.as_strided(
        logical.shape,
        stride=(
            num_kv_heads * head_stride_fp32,
            head_stride_fp32,
            PAGE_SIZE,
            1,
        ),
        storage_offset=SCALE_OFFSET_BYTES // raw_fp32.element_size(),
    )
    physical_pages = page_table.flatten().long()
    k_pages[physical_pages] = k_padded.view(kv_shape)
    v_pages[physical_pages] = v_padded.view(kv_shape)
    scale_pages[physical_pages] = logical
    return k_pages, v_pages, scale_pages


def _percentile(samples: list[float], quantile: float) -> float:
    ordered = sorted(samples)
    rank = (len(ordered) - 1) * quantile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _time_ms(fn, warmup: int, repeat: int, calls_per_sample: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # Capture the timing boundaries themselves: events recorded from Python
    # outside replay would include idle-GPU host submission gaps. Each sample
    # measures a batch of calls, so its p99 is a batch-average p99, not a
    # single-request tail latency. Buffers are reused (warm-cache measurement).
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        start.record()
        for _ in range(calls_per_sample):
            fn()
        end.record()
    graph.replay()
    torch.cuda.synchronize()
    device_samples = []
    for _ in range(repeat):
        graph.replay()
        torch.cuda.synchronize()
        device_samples.append(start.elapsed_time(end) / calls_per_sample)

    # Separately label serialized eager wall time, including dispatch and the
    # completion wait. It must not be used for the attention-kernel 1.10x gate.
    eager_samples = []
    for _ in range(repeat):
        begin = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        eager_samples.append((time.perf_counter() - begin) * 1000)
    return {
        "graph_batch_mean_p50_ms": statistics.median(device_samples),
        "graph_batch_mean_p99_ms": _percentile(device_samples, 0.99),
        "eager_wall_p50_ms": statistics.median(eager_samples),
        "eager_wall_p99_ms": _percentile(eager_samples, 0.99),
    }


def _actual_splits(fn) -> int:
    # Observe the workspace passed to combine in an untimed warmup. This also
    # handles future heuristic changes without duplicating interface logic.
    with patch.object(
        fa_interface,
        "_flash_attn_fwd_combine",
        wraps=fa_interface._flash_attn_fwd_combine,
    ) as combine:
        fn()
        return combine.call_args.args[0].shape[0] if combine.called else 1


def run_case(args: argparse.Namespace, seqlen_q: int, batch: int) -> None:
    torch.manual_seed(0)
    device = "cuda"
    pages_per_seq = (args.seqlen_k + PAGE_SIZE - 1) // PAGE_SIZE
    num_pages = batch * pages_per_seq
    page_table = torch.randperm(num_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_seq
    )
    q = torch.randn(
        batch, seqlen_q, args.num_heads, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    k = torch.randn(
        batch,
        args.seqlen_k,
        args.num_kv_heads,
        HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn_like(k)
    seqused_k = torch.full((batch,), args.seqlen_k, dtype=torch.int32, device=device)

    q8, q_scale = _quant_static(q, args.num_kv_heads)
    k8, k_scale = _quant_token(k)
    v8, v_scale = _quant_token(v)
    k8_static, k_scale_static = _quant_static(k, args.num_kv_heads)
    v8_static, v_scale_static = _quant_static(v, args.num_kv_heads)
    k8_pages, v8_pages, scale_pages = _paged_per_token_head(
        k8, v8, k_scale, v_scale, page_table
    )
    k8_static_pages = _paged(k8_static, page_table)
    v8_static_pages = _paged(v8_static, page_table)
    k_bf16_pages = _paged(k, page_table)
    v_bf16_pages = _paged(v, page_table)

    common = dict(
        page_table=page_table,
        seqused_k=seqused_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=args.seqlen_k,
        causal=True,
        pack_gqa=True,
        num_splits=args.num_splits,
    )
    out_bf16 = torch.empty_like(q)
    out_static = torch.empty_like(q)
    out_pth = torch.empty_like(q)

    def bf16_fn() -> None:
        _flash_attn_fwd(q, k_bf16_pages, v_bf16_pages, out=out_bf16, **common)

    def static_fp8_fn() -> None:
        _flash_attn_fwd(
            q8,
            k8_static_pages,
            v8_static_pages,
            q_descale=q_scale,
            k_descale=k_scale_static,
            v_descale=v_scale_static,
            out=out_static,
            **common,
        )

    def pth_fn() -> None:
        _flash_attn_fwd(
            q8,
            k8_pages,
            v8_pages,
            q_descale=q_scale,
            kv_scale_cache=scale_pages,
            kv_scale_mode="per_token_head",
            out=out_pth,
            **common,
        )

    results = {}
    for name, fn in (
        ("bf16", bf16_fn),
        ("static_fp8", static_fp8_fn),
        ("pth_fp8", pth_fn),
    ):
        actual_splits = _actual_splits(fn)
        results[name] = _time_ms(fn, args.warmup, args.repeat, args.calls_per_sample)
        results[name]["actual_splits"] = actual_splits
    p50 = "graph_batch_mean_p50_ms"
    print(
        json.dumps(
            {
                "workload": "decode" if seqlen_q == 1 else "prefill",
                "batch": batch,
                "sq": seqlen_q,
                "sk": args.seqlen_k,
                "hq": args.num_heads,
                "hkv": args.num_kv_heads,
                "requested_splits": args.num_splits,
                "calls_per_sample": args.calls_per_sample,
                "cache_policy": "reused buffers; warm cache; no claim of DRAM saturation",
                "kv_bytes": {
                    "bf16": 2
                    * num_pages
                    * PAGE_SIZE
                    * args.num_kv_heads
                    * HEAD_DIM
                    * 2,
                    "static_fp8": 2
                    * num_pages
                    * PAGE_SIZE
                    * args.num_kv_heads
                    * HEAD_DIM,
                    "pth_fp8": num_pages * args.num_kv_heads * HEAD_SEGMENT_BYTES,
                },
                "timing": results,
                "pth_over_bf16_graph_p50": results["pth_fp8"][p50]
                / results["bf16"][p50],
                "pth_over_static_fp8_graph_p50": results["pth_fp8"][p50]
                / results["static_fp8"][p50],
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqlen-k", type=int, default=8192)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--num-splits", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Compatibility flag; graph and eager timings are always reported",
    )
    parser.add_argument("--calls-per-sample", type=int, default=32)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("This benchmark requires Blackwell compute capability 10.x")
    if min(args.seqlen_k, args.num_heads, args.num_kv_heads) < 1:
        raise ValueError("Sequence length and head counts must be positive")
    if args.seqlen_k % PAGE_SIZE:
        raise ValueError("--seqlen-k must be divisible by 128")
    if args.num_heads % args.num_kv_heads:
        raise ValueError("--num-heads must be divisible by --num-kv-heads")
    if args.calls_per_sample < 1:
        raise ValueError("--calls-per-sample must be positive")
    if args.repeat < 1 or args.warmup < 0:
        raise ValueError("--repeat must be positive and --warmup must be non-negative")

    packages = {}
    for name in ("nvidia-cutlass-dsl", "quack-kernels", "flash-attn-4"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(
        json.dumps(
            {
                "environment": {
                    "gpu": props.name,
                    "sm_count": props.multi_processor_count,
                    "compute_capability": torch.cuda.get_device_capability(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "python": platform.python_version(),
                    "packages": packages,
                }
            }
        )
    )
    for batch in (1, 4, 16):
        run_case(args, seqlen_q=1, batch=batch)
    run_case(args, seqlen_q=512, batch=1)


if __name__ == "__main__":
    main()
