# FlashAttention Forward Study Kernel

[中文版本](README.zh-CN.md)

This project is a compact, learning-oriented implementation of the FlashAttention-2 forward kernel. Its purpose is to make the main ideas easy to study without being buried under the production codebase's many dispatch paths and engineering branches.

It focuses on the core forward path:

- Moving Q/K/V from global memory to shared memory.
- CuTe tiled MMA partitioning across registers and shared memory.
- Online softmax updates with `row_max`, `row_sum`, and `acc_o`.
- Computing `P @ V` and writing O/LSE back to global memory.

The upstream FlashAttention-2 codebase supports many production features, including multiple head dimensions, causal/local/alibi/dropout paths, varlen inputs, split-kv, architecture-specific dispatch, and Python/C++ integration layers. This study project intentionally starts with one small path so the compute kernel is easier to read.

## Files

- `flash_attn_fwd.cu`: the single-file CUDA/PyTorch extension implementation.
- `benchmark.py`: a runnable benchmark that compares this kernel with FlashAttention-2.
- `README.zh-CN.md`: Chinese documentation.

## Current Scope

- Python extension function: `flash_attn_fwd(q, k, v, out, softmax_lse)`.
- Tensor layout: `q/out [B, N, H, D]`, `k/v [B, N, Hk, D]`, `softmax_lse [B, H, N]`.
- Kernel path: FP16, `D=64`, non-causal, no dropout, SM80+.
- The current even-tile path requires `seqlen_q` and `seqlen_k` to be multiples of 128.
- Main benchmark shape: `B=1, H=48, N=8192, D=64`.

## Requirements

- NVIDIA GPU with SM80 or newer.
- CUDA-capable PyTorch.
- FlashAttention-2 Python package for the reference benchmark.
- CUTLASS/CuTe headers.

Install Python dependencies according to your CUDA/PyTorch environment. For example:

```bash
pip install flash-attn
```

Prepare CUTLASS in either of these ways:

```bash
git clone https://github.com/NVIDIA/cutlass.git third_party/cutlass
```

or:

```bash
export CUTLASS_INCLUDE=/path/to/cutlass/include
```

## Quick Start

From the project directory:

```bash
python benchmark.py
```

Optional examples:

```bash
TORCH_CUDA_ARCH_LIST=8.9 python benchmark.py
python benchmark.py --iters 200 --warmup 50
python benchmark.py --batch 1 --heads 48 --seqlen 8192 --headdim 64
```

The benchmark compiles `flash_attn_fwd.cu` with `torch.utils.cpp_extension`, runs the local kernel, runs FlashAttention-2's `flash_attn_func`, and prints latency plus output difference.

Example output format:

```text
shape        : B=1, H=48, N=8192, D=64
local kernel : 5.2300 ms
flash-attn2  : 6.1200 ms
local / fa2  : 0.8546
max diff     : 0.0
mean diff    : 0.0
```

Exact numbers depend on GPU, CUDA, PyTorch, FlashAttention-2 version, and build flags.

## Design Notes

This project is not trying to mirror every production dispatch/config branch yet. It is a readable starting point that can grow toward a fuller FlashAttention implementation as more paths are added.

When adding new features, prefer generic, behavior-driven names such as `FlashFwdParams`, `FlashFwdKernelTraits`, `compute_attn`, and `run_flash_fwd`, instead of names tied to one benchmark shape.
