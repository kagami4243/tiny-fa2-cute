from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def find_cutlass_include(project_dir: Path) -> Path:
    candidates = []
    if os.environ.get("CUTLASS_INCLUDE"):
        candidates.append(Path(os.environ["CUTLASS_INCLUDE"]))
    candidates.extend(
        [
            project_dir / "third_party" / "cutlass" / "include",
            project_dir / "third-party" / "cutlass" / "include",
            project_dir.parent / "third_party" / "cutlass" / "include",
            project_dir.parent / "third-party" / "cutlass" / "include",
        ]
    )

    for path in candidates:
        if (path / "cute" / "tensor.hpp").exists() and (path / "cutlass" / "cutlass.h").exists():
            return path

    searched = "\n".join(f"  - {path}" for path in candidates)
    raise RuntimeError(
        "Could not find CUTLASS/CuTe headers.\n"
        "Set CUTLASS_INCLUDE=/path/to/cutlass/include or clone CUTLASS into "
        "third_party/cutlass.\n"
        f"Searched:\n{searched}"
    )


def build_extension(project_dir: Path, cuda_arch: str | None, verbose: bool):
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(project_dir / ".cache" / "torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "4")
    if cuda_arch:
        os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch

    src = project_dir / "flash_attn_fwd.cu"
    cutlass_include = find_cutlass_include(project_dir)

    return load(
        name="leetcuda_flash_attn_fwd_study",
        sources=[str(src)],
        extra_include_paths=[str(cutlass_include)],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        verbose=verbose,
    )


def bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the study FlashAttention forward kernel.")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=48)
    parser.add_argument("--seqlen", type=int, default=8192)
    parser.add_argument("--headdim", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--cuda-arch", default=None, help="Optional TORCH_CUDA_ARCH_LIST value, e.g. 8.0 or 8.9.")
    parser.add_argument("--verbose-build", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent

    if not torch.cuda.is_available():
        print("CUDA is required for this benchmark.", file=sys.stderr)
        return 1

    try:
        from flash_attn import flash_attn_func
    except ImportError as exc:
        raise RuntimeError("flash-attn is required for the reference benchmark: pip install flash-attn") from exc

    mod = build_extension(project_dir, args.cuda_arch, args.verbose_build)

    B, H, N, D = args.batch, args.heads, args.seqlen, args.headdim
    torch.manual_seed(0)
    q = torch.randn(B, N, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, N, H, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, N, H, D, device="cuda", dtype=torch.float16)
    out = torch.empty_like(q)
    lse = torch.empty((B, H, N), device="cuda", dtype=torch.float32)

    def run_local():
        mod.flash_attn_fwd(q, k, v, out, lse)

    def run_fa2():
        return flash_attn_func(q, k, v, dropout_p=0.0, causal=False)

    local_ms = bench(run_local, args.warmup, args.iters)
    fa2_ms = bench(run_fa2, args.warmup, args.iters)

    ref = run_fa2()
    torch.cuda.synchronize()
    max_diff = (out - ref).abs().max().item()
    mean_diff = (out - ref).abs().float().mean().item()

    print(f"shape        : B={B}, H={H}, N={N}, D={D}")
    print(f"local kernel : {local_ms:.4f} ms")
    print(f"flash-attn2  : {fa2_ms:.4f} ms")
    print(f"local / fa2  : {local_ms / fa2_ms:.4f}")
    print(f"max diff     : {max_diff}")
    print(f"mean diff    : {mean_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
