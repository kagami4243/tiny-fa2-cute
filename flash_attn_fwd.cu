#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

#include <c10/cuda/CUDAException.h>

#include <cute/tensor.hpp>

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

namespace flash_attn {

using namespace cute;

struct QkvParams {
    using index_t = int64_t;

    void* q_ptr;
    void* k_ptr;
    void* v_ptr;

    index_t q_batch_stride;
    index_t k_batch_stride;
    index_t v_batch_stride;
    index_t q_row_stride;
    index_t k_row_stride;
    index_t v_row_stride;
    index_t q_head_stride;
    index_t k_head_stride;
    index_t v_head_stride;

    int h;
    int h_k;
    int h_h_k_ratio;
};

struct FlashFwdParams : public QkvParams {
    void* o_ptr;
    void* softmax_lse_ptr;

    index_t o_batch_stride;
    index_t o_row_stride;
    index_t o_head_stride;

    int b;
    int seqlen_q;
    int seqlen_k;
    int d;
    int seqlen_q_rounded;
    int seqlen_k_rounded;

    float scale_softmax;
    float scale_softmax_log2;
    float rp_dropout;
};

struct BlockInfo {
    template <typename Params>
    __device__ explicit BlockInfo(const Params& params)
        : actual_seqlen_q(params.seqlen_q)
        , actual_seqlen_k(params.seqlen_k) {}

    template <typename index_t>
    __forceinline__ __device__ index_t q_offset(const index_t batch_stride, const int bidb) const {
        return bidb * batch_stride;
    }

    template <typename index_t>
    __forceinline__ __device__ index_t k_offset(const index_t batch_stride, const int bidb) const {
        return bidb * batch_stride;
    }

    const int actual_seqlen_q;
    const int actual_seqlen_k;
};

template <typename T>
struct MaxOp {
    __device__ __forceinline__ T operator()(const T& x, const T& y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
    __device__ __forceinline__ float operator()(const float& x, const float& y) { return max(x, y); }
};

template <typename T>
struct SumOp {
    __device__ __forceinline__ T operator()(const T& x, const T& y) { return x + y; }
};

template <int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);

    template <typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator& op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

template <>
struct Allreduce<2> {
    template <typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator& op) {
        x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
        return x;
    }
};

template <typename Layout>
__forceinline__ __device__ auto convert_layout_acc_rowcol(Layout acc_layout) {
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<_2>{});
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
}

template <typename MMA_traits, typename Layout>
__forceinline__ __device__ auto convert_layout_acc_Aregs(Layout acc_layout) {
    using X = Underscore;
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    constexpr int mma_shape_K = get<2>(typename MMA_traits::Shape_MNK{});
    static_assert(mma_shape_K == 8 || mma_shape_K == 16);
    if constexpr (mma_shape_K == 8) {
        return acc_layout;
    } else {
        auto l = logical_divide(acc_layout, Shape<X, X, _2>{});
        return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
    }
}

template <typename ToType, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type(Tensor<Engine, Layout> const& tensor) {
    using FromType = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    cutlass::NumericArrayConverter<ToType, FromType, numel> convert_op;
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<FromType, numel>*>(tensor.data()));
    return make_tensor(make_rmem_ptr<ToType>(&frag), tensor.layout());
}

template <bool A_in_regs = false, bool B_in_regs = false,
          typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
          typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_smem(
    Tensor0& acc,
    Tensor1& tCrA,
    Tensor2& tCrB,
    Tensor3 const& tCsA,
    Tensor4 const& tCsB,
    TiledMma tiled_mma,
    TiledCopyA smem_tiled_copy_A,
    TiledCopyB smem_tiled_copy_B,
    ThrCopyA smem_thr_copy_A,
    ThrCopyB smem_thr_copy_B
) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);

    if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
    if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }

    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
            if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
          typename TiledMma, typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs_smem(
    Tensor0& acc,
    Tensor1& tCrA,
    Tensor2& tCrB,
    Tensor3 const& tCsB,
    TiledMma tiled_mma,
    TiledCopy smem_tiled_copy_B,
    ThrCopy smem_thr_copy_B
) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));

    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

template <typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void copy_tile_even(
    TiledCopy tiled_copy,
    Tensor<Engine0, Layout0> const& S,
    Tensor<Engine1, Layout1>& D
) {
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));

    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(S); ++k) {
            cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
        }
    }
}

template <int N>
CUTE_HOST_DEVICE void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
    if constexpr (N == 0) {
        asm volatile("cp.async.wait_group 0;\n" ::);
    } else {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
    }
#endif
}

template <bool zero_init = true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(
    Tensor<Engine0, Layout0> const& tensor,
    Tensor<Engine1, Layout1>& summary,
    Operator& op
) {
    static_assert(Layout0::rank == 2);
    static_assert(Layout1::rank == 1);
    CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        summary(mi) = zero_init ? tensor(mi, 0) : op(summary(mi), tensor(mi, 0));
        #pragma unroll
        for (int ni = 1; ni < size<1>(tensor); ++ni) {
            summary(mi) = op(summary(mi), tensor(mi, ni));
        }
    }
}

template <typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(
    Tensor<Engine0, Layout0>& dst,
    Tensor<Engine1, Layout1>& src,
    Operator& op
) {
    CUTE_STATIC_ASSERT_V(size(dst) == size(src));
    #pragma unroll
    for (int i = 0; i < size(dst); ++i) {
        dst(i) = Allreduce<4>::run(src(i), op);
    }
}

template <bool zero_init = true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(
    Tensor<Engine0, Layout0> const& tensor,
    Tensor<Engine1, Layout1>& summary,
    Operator& op
) {
    thread_reduce_<zero_init>(tensor, summary, op);
    quad_allreduce_(summary, summary, op);
}

template <bool zero_init = true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(
    Tensor<Engine0, Layout0> const& tensor,
    Tensor<Engine1, Layout1>& max
) {
    MaxOp<float> max_op;
    reduce_<zero_init>(tensor, max, max_op);
}

template <bool zero_init = true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(
    Tensor<Engine0, Layout0> const& tensor,
    Tensor<Engine1, Layout1>& sum
) {
    SumOp<float> sum_op;
    thread_reduce_<zero_init>(tensor, sum, sum_op);
}

template <bool Scale_max = true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(
    Tensor<Engine0, Layout0>& tensor,
    Tensor<Engine1, Layout1> const& max,
    const float scale
) {
    static_assert(Layout0::rank == 2);
    static_assert(Layout1::rank == 1);
    CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        const float max_scaled = max(mi) == -INFINITY ? 0.f : max(mi) * (Scale_max ? scale : float(M_LOG2E));
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni) {
            tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
        }
    }
}

template <int kNRows>
struct Softmax {
    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max;
    TensorT row_sum;

    __forceinline__ __device__ Softmax() {}

    template <bool Is_first, typename Tensor0, typename Tensor1>
    __forceinline__ __device__ void softmax_rescale_o(Tensor0& acc_s, Tensor1& acc_o, float softmax_scale_log2) {
        Tensor scores = make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(decltype(size<0>(scores))::value == kNRows);
        if (Is_first) {
            reduce_max<true>(scores, row_max);
            scale_apply_exp2(scores, row_max, softmax_scale_log2);
            reduce_sum<true>(scores, row_sum);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            reduce_max<false>(scores, row_max);
            Tensor acc_o_rowcol = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
            static_assert(decltype(size<0>(acc_o_rowcol))::value == kNRows);
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                float scores_scale = exp2f((scores_max_prev(mi) - row_max(mi)) * softmax_scale_log2);
                row_sum(mi) *= scores_scale;
                #pragma unroll
                for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                    acc_o_rowcol(mi, ni) *= scores_scale;
                }
            }
            scale_apply_exp2(scores, row_max, softmax_scale_log2);
            reduce_sum<false>(scores, row_sum);
        }
    }

    template <typename Tensor0>
    __forceinline__ __device__ TensorT normalize_softmax_lse(Tensor0& acc_o, float softmax_scale, float rp_dropout = 1.0f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT lse = make_fragment_like(row_sum);
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(decltype(size<0>(acc_o_rowcol))::value == kNRows);
        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse(mi) = (sum == 0.f || sum != sum) ? INFINITY : row_max(mi) * softmax_scale + __logf(sum);
            float scale = inv_sum * rp_dropout;
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                acc_o_rowcol(mi, ni) *= scale;
            }
        }
        return lse;
    }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using MmaAtomArch = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
using SmemCopyAtomBase = Copy_Atom<SM75_U32x4_LDSM_N, cutlass::half_t>;
using SmemCopyAtomTransposedBase = Copy_Atom<SM75_U16x8_LDSM_T, cutlass::half_t>;
using GmemCopyStruct = SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>;
#else
using MmaAtomArch = MMA_Atom<SM75_16x8x8_F32F16F16F32_TN>;
using SmemCopyAtomBase = Copy_Atom<DefaultCopy, cutlass::half_t>;
using SmemCopyAtomTransposedBase = Copy_Atom<DefaultCopy, cutlass::half_t>;
using GmemCopyStruct = AutoVectorizingCopyWithAssumedAlignment<128>;
#endif

struct FlashFwdKernelTraits {
    using Element = cutlass::half_t;
    using ElementAccum = float;
    using index_t = int64_t;

    static constexpr bool Share_Q_K_smem = false;
    static constexpr bool Is_Q_in_regs = false;

    static constexpr int kNWarps = 4;
    static constexpr int kNThreads = kNWarps * 32;
    static constexpr int kBlockM = 128;
    static constexpr int kBlockN = 128;
    static constexpr int kHeadDim = 64;
    static constexpr int kBlockKSmem = 64;
    static constexpr int kSwizzle = 3;

    using SmemCopyAtom = SmemCopyAtomBase;
    using SmemCopyAtomTransposed = SmemCopyAtomTransposedBase;

    using TiledMma = TiledMMA<
        MmaAtomArch,
        Layout<Shape<Int<kNWarps>, _1, _1>>,
        Tile<Int<16 * kNWarps>, _16, _16>>;

    using SmemLayoutAtomQ = decltype(
        composition(
            Swizzle<kSwizzle, 3, 3>{},
            Layout<Shape<_8, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>{}
        )
    );
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockM>, Int<kHeadDim>>{}));
    using SmemLayoutKV = decltype(tile_to_shape(SmemLayoutAtomQ{}, Shape<Int<kBlockN>, Int<kHeadDim>>{}));
    using SmemLayoutVtransposed = decltype(
        composition(SmemLayoutKV{}, make_layout(Shape<Int<kHeadDim>, Int<kBlockN>>{}, GenRowMajor{}))
    );
    using SmemLayoutVtransposedNoSwizzle = decltype(get_nonswizzle_portion(SmemLayoutVtransposed{}));

    using SmemLayoutAtomO = decltype(
        composition(
            Swizzle<kSwizzle, 3, 3>{},
            Layout<Shape<Int<8>, Int<kBlockKSmem>>, Stride<Int<kBlockKSmem>, _1>>{}
        )
    );
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{}, Shape<Int<kBlockM>, Int<kHeadDim>>{}));
    using SmemCopyAtomO = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>;

    static constexpr int kSmemQSize = size(SmemLayoutQ{}) * sizeof(Element);
    static constexpr int kSmemKVSize = size(SmemLayoutKV{}) * 2 * sizeof(Element);
    static constexpr int kSmemSize = kSmemQSize + kSmemKVSize;

    static constexpr int kGmemElemsPerLoad = sizeof(uint128_t) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKSmem / kGmemElemsPerLoad;

    using GmemLayoutAtom = Layout<
        Shape<Int<kNThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
        Stride<Int<kGmemThreadsPerRow>, _1>>;

    using GmemTiledCopyQKV = decltype(
        make_tiled_copy(
            Copy_Atom<GmemCopyStruct, Element>{},
            GmemLayoutAtom{},
            Layout<Shape<_1, _8>>{}
        )
    );
    using GmemTiledCopyO = decltype(
        make_tiled_copy(
            Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
            GmemLayoutAtom{},
            Layout<Shape<_1, _8>>{}
        )
    );
};

template <typename ElementAccum, int kBlockM>
__forceinline__ __device__ auto get_lse_tile(
    const FlashFwdParams& params,
    const int bidb,
    const int bidh,
    const int m_block
) {
    auto gmem_ptr_lse = make_gmem_ptr(reinterpret_cast<ElementAccum*>(params.softmax_lse_ptr));
    auto lse_shape = make_shape(params.b, params.h, params.seqlen_q);
    auto lse_stride = make_stride(params.h * params.seqlen_q, params.seqlen_q, 1);
    auto lse_layout = make_layout(lse_shape, lse_stride);
    Tensor mLSE = make_tensor(gmem_ptr_lse, lse_layout);
    auto mLSE_slice = mLSE(bidb, bidh, _);
    return local_tile(mLSE_slice, Shape<Int<kBlockM>>{}, make_coord(m_block));
}

template <typename Params>
inline __device__ void compute_attn_1rowblock(
    const Params& params,
    const int bidb,
    const int bidh,
    const int m_block
) {
    using KernelTraits = FlashFwdKernelTraits;
    using Element = typename KernelTraits::Element;
    using ElementAccum = typename KernelTraits::ElementAccum;

    extern __shared__ char smem_[];
    const int tidx = threadIdx.x;

    constexpr int kBlockM = KernelTraits::kBlockM;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;

    const BlockInfo binfo(params);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) {
        return;
    }

    const int n_block_min = 0;
    const int n_block_max = cute::ceil_div(binfo.actual_seqlen_k, kBlockN);

    Tensor mQ = make_tensor(
        make_gmem_ptr(reinterpret_cast<Element*>(params.q_ptr) + binfo.q_offset(params.q_batch_stride, bidb)),
        make_shape(binfo.actual_seqlen_q, params.h, params.d),
        make_stride(params.q_row_stride, params.q_head_stride, _1{})
    );
    Tensor gQ = local_tile(mQ(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));

    Tensor mK = make_tensor(
        make_gmem_ptr(reinterpret_cast<Element*>(params.k_ptr) + binfo.k_offset(params.k_batch_stride, bidb)),
        make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
        make_stride(params.k_row_stride, params.k_head_stride, _1{})
    );
    Tensor gK = local_tile(
        mK(_, bidh / params.h_h_k_ratio, _),
        Shape<Int<kBlockN>, Int<kHeadDim>>{},
        make_coord(_, 0)
    );

    Tensor mV = make_tensor(
        make_gmem_ptr(reinterpret_cast<Element*>(params.v_ptr) + binfo.k_offset(params.v_batch_stride, bidb)),
        make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
        make_stride(params.v_row_stride, params.v_head_stride, _1{})
    );
    Tensor gV = local_tile(
        mV(_, bidh / params.h_h_k_ratio, _),
        Shape<Int<kBlockN>, Int<kHeadDim>>{},
        make_coord(_, 0)
    );

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(smem_)), typename KernelTraits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + size(sQ), typename KernelTraits::SmemLayoutKV{});
    Tensor sV = make_tensor(sK.data() + size(sK), typename KernelTraits::SmemLayoutKV{});
    Tensor sVt = make_tensor(sV.data(), typename KernelTraits::SmemLayoutVtransposed{});
    Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename KernelTraits::SmemLayoutVtransposedNoSwizzle{});

    typename KernelTraits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
    Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
    Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
    Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
    Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

    typename KernelTraits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma.partition_fragment_B(sK);
    Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);

    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename KernelTraits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);

    auto smem_tiled_copy_K = make_tiled_copy_B(typename KernelTraits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename KernelTraits::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    copy_tile_even(gmem_tiled_copy_QKV, tQgQ, tQsQ);

    int n_block = n_block_max - 1;
    copy_tile_even(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block), tKsK);
    cute::cp_async_fence();

    clear(acc_o);
    Softmax<2 * size<1>(acc_o)> softmax;

    {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);

        cp_async_wait<0>();
        __syncthreads();

        copy_tile_even(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV);
        cute::cp_async_fence();

        gemm_smem<false>(
            acc_s, tSrQ, tSrK, tSsQ, tSsK,
            tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );

        cp_async_wait<0>();
        __syncthreads();

        if (n_block > n_block_min) {
            copy_tile_even(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsK);
            cute::cp_async_fence();
        }

        softmax.template softmax_rescale_o<true>(acc_s, acc_o, params.scale_softmax_log2);

        Tensor rP = convert_type<Element>(acc_s);
        Tensor tOrP = make_tensor(
            rP.data(),
            convert_layout_acc_Aregs<typename KernelTraits::TiledMma>(rP.layout())
        );
        gemm_rs_smem(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
    }

    --n_block;

    for (; n_block >= n_block_min; --n_block) {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);

        cp_async_wait<0>();
        __syncthreads();

        copy_tile_even(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV);
        cute::cp_async_fence();

        gemm_smem<false>(
            acc_s, tSrQ, tSrK, tSsQ, tSsK,
            tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );

        cp_async_wait<0>();
        __syncthreads();

        if (n_block > n_block_min) {
            copy_tile_even(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsK);
            cute::cp_async_fence();
        }

        softmax.template softmax_rescale_o<false>(acc_s, acc_o, params.scale_softmax_log2);

        Tensor rP = convert_type<Element>(acc_s);
        Tensor tOrP = make_tensor(
            rP.data(),
            convert_layout_acc_Aregs<typename KernelTraits::TiledMma>(rP.layout())
        );
        gemm_rs_smem(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
    }

    Tensor lse = softmax.normalize_softmax_lse(acc_o, params.scale_softmax, params.rp_dropout);
    Tensor rO = convert_type<Element>(acc_o);
    Tensor sO = make_tensor(sQ.data(), typename KernelTraits::SmemLayoutO{});

    auto smem_tiled_copy_O = make_tiled_copy_C(typename KernelTraits::SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor taccOrO = smem_thr_copy_O.retile_S(rO);
    Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);

    Tensor mO = make_tensor(
        make_gmem_ptr(reinterpret_cast<Element*>(params.o_ptr) + binfo.q_offset(params.o_batch_stride, bidb)),
        make_shape(binfo.actual_seqlen_q, params.h, params.d),
        make_stride(params.o_row_stride, params.o_head_stride, _1{})
    );
    Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));
    Tensor gLSE = get_lse_tile<ElementAccum, kBlockM>(params, bidb, bidh, m_block);

    typename KernelTraits::GmemTiledCopyO gmem_tiled_copy_O;
    auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
    Tensor tOsO = gmem_thr_copy_O.partition_S(sO);
    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);

    __syncthreads();

    Tensor tOrO = make_tensor<Element>(shape(tOgO));
    cute::copy(gmem_tiled_copy_O, tOsO, tOrO);

    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
    Tensor taccOcO = thr_mma.partition_C(caccO);
    Tensor taccOcO_row = logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
    if (get<1>(taccOcO_row(0)) == 0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccOcO_row(mi));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM) {
                gLSE(row) = lse(mi);
            }
        }
    }

    copy_tile_even(gmem_tiled_copy_O, tOrO, tOgO);
}

template <typename Params>
inline __device__ void compute_attn(const Params& params) {
    const int m_block = blockIdx.x;
    const int bidb = blockIdx.y;
    const int bidh = blockIdx.z;
    compute_attn_1rowblock(params, bidb, bidh, m_block);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define KERNEL_PARAM_MODIFIER __grid_constant__
#else
#define KERNEL_PARAM_MODIFIER
#endif

__global__ void flash_fwd_kernel(KERNEL_PARAM_MODIFIER const FlashFwdParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    compute_attn(params);
#else
    printf("FATAL: this FlashAttention kernel requires sm80+\n");
#endif
}

inline void run_flash_fwd(FlashFwdParams& params, cudaStream_t stream) {
    using KernelTraits = FlashFwdKernelTraits;
    const int num_m_block = (params.seqlen_q + KernelTraits::kBlockM - 1) / KernelTraits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    if (KernelTraits::kSmemSize >= 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            flash_fwd_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KernelTraits::kSmemSize
        ));
    }
    flash_fwd_kernel<<<grid, KernelTraits::kNThreads, KernelTraits::kSmemSize, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace flash_attn


#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_CONTIGUOUS_LAST_DIM(x) TORCH_CHECK(x.stride(-1) == 1, #x " must have contiguous last dimension")
#define CHECK_DTYPE(x, dt) TORCH_CHECK(x.dtype() == dt, #x " has unexpected dtype")

namespace {

inline int round_multiple(int x, int m) {
    return (x + m - 1) / m * m;
}

}  // namespace

void flash_attn_fwd(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &v,
    at::Tensor &out,
    at::Tensor &softmax_lse
) {
    at::cuda::CUDAGuard device_guard{q.device()};

    CHECK_DEVICE(q);
    CHECK_DEVICE(k);
    CHECK_DEVICE(v);
    CHECK_DEVICE(out);
    CHECK_DEVICE(softmax_lse);

    CHECK_DTYPE(q, torch::kFloat16);
    CHECK_DTYPE(k, torch::kFloat16);
    CHECK_DTYPE(v, torch::kFloat16);
    CHECK_DTYPE(out, torch::kFloat16);
    CHECK_DTYPE(softmax_lse, torch::kFloat32);

    TORCH_CHECK(q.dim() == 4, "q must have shape [B, N, H, D]");
    TORCH_CHECK(k.dim() == 4, "k must have shape [B, N, Hk, D]");
    TORCH_CHECK(v.dim() == 4, "v must have shape [B, N, Hk, D]");
    TORCH_CHECK(out.dim() == 4, "out must have shape [B, N, H, D]");
    TORCH_CHECK(softmax_lse.dim() == 3, "softmax_lse must have shape [B, H, N]");

    CHECK_CONTIGUOUS_LAST_DIM(q);
    CHECK_CONTIGUOUS_LAST_DIM(k);
    CHECK_CONTIGUOUS_LAST_DIM(v);
    CHECK_CONTIGUOUS_LAST_DIM(out);
    CHECK_CONTIGUOUS_LAST_DIM(softmax_lse);

    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int num_heads = q.size(2);
    const int head_size = q.size(3);
    const int seqlen_k = k.size(1);
    const int num_heads_k = k.size(2);

    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(head_size == 64, "this kernel currently supports D=64");
    TORCH_CHECK(
        seqlen_q % flash_attn::FlashFwdKernelTraits::kBlockM == 0,
        "seqlen_q must be a multiple of the query block size"
    );
    TORCH_CHECK(
        seqlen_k % flash_attn::FlashFwdKernelTraits::kBlockN == 0,
        "seqlen_k must be a multiple of the key block size"
    );
    TORCH_CHECK(k.size(0) == batch_size && v.size(0) == batch_size, "q/k/v batch mismatch");
    TORCH_CHECK(v.size(1) == seqlen_k, "k/v sequence length mismatch");
    TORCH_CHECK(k.size(3) == head_size && v.size(3) == head_size, "q/k/v head dimension mismatch");
    TORCH_CHECK(v.size(2) == num_heads_k, "k/v num heads mismatch");
    TORCH_CHECK(num_heads % num_heads_k == 0, "num_heads_k must divide num_heads");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must match q shape");
    TORCH_CHECK(
        softmax_lse.sizes() == torch::IntArrayRef({batch_size, num_heads, seqlen_q}),
        "softmax_lse must have shape [B, H, N]"
    );

    flash_attn::FlashFwdParams params = {};

    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.o_ptr = out.data_ptr();
    params.softmax_lse_ptr = softmax_lse.data_ptr();

    params.q_batch_stride = q.stride(0);
    params.k_batch_stride = k.stride(0);
    params.v_batch_stride = v.stride(0);
    params.o_batch_stride = out.stride(0);

    params.q_row_stride = q.stride(-3);
    params.k_row_stride = k.stride(-3);
    params.v_row_stride = v.stride(-3);
    params.o_row_stride = out.stride(-3);

    params.q_head_stride = q.stride(-2);
    params.k_head_stride = k.stride(-2);
    params.v_head_stride = v.stride(-2);
    params.o_head_stride = out.stride(-2);

    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.h_h_k_ratio = num_heads / num_heads_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = round_multiple(seqlen_q, 128);
    params.seqlen_k_rounded = round_multiple(seqlen_k, 128);
    params.d = head_size;
    params.scale_softmax = 1.0f / std::sqrt(64.0f);
    params.scale_softmax_log2 = params.scale_softmax * M_LOG2E;
    params.rp_dropout = 1.0f;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    flash_attn::run_flash_fwd(params, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "flash_attn_fwd",
        &flash_attn_fwd,
        "FlashAttention-2 forward, non-causal forward path (currently optimized for head_dim=64)"
    );
}
