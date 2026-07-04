# FlashAttention Forward Study Kernel

[English version](README.md)

这个项目用于学习 FlashAttention-2 forward kernel 的主要计算流程。它的目标不是复刻完整生产级工程，而是把主干路径整理成尽量小、尽量直接的代码，避免被大量 dispatch 和工程分支遮住核心计算逻辑。

它重点保留这些内容：

- Q/K/V 从 global memory 到 shared memory 的搬运。
- CuTe tiled MMA 在寄存器和 shared memory 上的分块方式。
- 在线 softmax 中 `row_max`、`row_sum` 和 `acc_o` 的更新。
- `P @ V` 计算，以及最终 O/LSE 写回 global memory。

FlashAttention-2 上游源码支持很多生产功能，例如不同 head dimension、causal/local/alibi/dropout、varlen、split-kv、架构相关 dispatch，以及 Python/C++ 集成层。这个学习项目刻意先保留一条小路径，让 compute kernel 更容易阅读。

## 文件

- `flash_attn_fwd.cu`：单文件 CUDA/PyTorch extension 实现。
- `benchmark.py`：可直接运行的 benchmark，用于对比本地 kernel 和 FlashAttention-2。
- `README.md`：英文文档，也是 GitHub 默认入口。

## 当前范围

- Python extension 函数：`flash_attn_fwd(q, k, v, out, softmax_lse)`。
- Tensor layout：`q/out [B, N, H, D]`，`k/v [B, N, Hk, D]`，`softmax_lse [B, H, N]`。
- Kernel 路径：FP16，`D=64`，non-causal，no dropout，SM80+。
- 当前 even-tile 路径要求 `seqlen_q` 和 `seqlen_k` 都是 128 的倍数。
- 主要 benchmark shape：`B=1, H=48, N=8192, D=64`。

## 依赖

- SM80 或更新的 NVIDIA GPU。
- 支持 CUDA 的 PyTorch。
- FlashAttention-2 Python package，用于 reference benchmark。
- CUTLASS/CuTe 头文件。

请根据你的 CUDA/PyTorch 环境安装 Python 依赖。例如：

```bash
pip install flash-attn
```

用下面任意一种方式准备 CUTLASS：

```bash
git clone https://github.com/NVIDIA/cutlass.git third_party/cutlass
```

或者：

```bash
export CUTLASS_INCLUDE=/path/to/cutlass/include
```

## 快速开始

在项目目录下运行：

```bash
python benchmark.py
```

可选示例：

```bash
TORCH_CUDA_ARCH_LIST=8.9 python benchmark.py
python benchmark.py --iters 200 --warmup 50
python benchmark.py --batch 1 --heads 48 --seqlen 8192 --headdim 64
```

benchmark 会用 `torch.utils.cpp_extension` 编译 `flash_attn_fwd.cu`，运行本地 kernel，再运行 FlashAttention-2 的 `flash_attn_func`，最后打印耗时和输出误差。

输出格式示例：

```text
shape        : B=1, H=48, N=8192, D=64
local kernel : 5.2300 ms
flash-attn2  : 6.1200 ms
local / fa2  : 0.8546
max diff     : 0.0
mean diff    : 0.0
```

具体数值会受到 GPU、CUDA、PyTorch、FlashAttention-2 版本和编译参数影响。

## 设计说明

这个项目暂时不追求覆盖所有生产级 dispatch/config 分支。它是一个可读的起点，后续可以随着新路径加入，逐步扩展成更完整的 FlashAttention 实现。

添加新功能时，优先使用更通用、描述行为的命名，例如 `FlashFwdParams`、`FlashFwdKernelTraits`、`compute_attn` 和 `run_flash_fwd`，避免继续使用绑定某个 benchmark shape 的名字。
