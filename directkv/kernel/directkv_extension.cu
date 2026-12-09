/*
 * DirectKV CPU-KV CUDA Extension (SM90, bf16, GH200 NVLink-C2C)
 * ===========================================================
 * Pybind11 wrapper for sm_parallel_v2_cpu_kv_fwd_kernel.
 * Handles TMA descriptor creation, persistent buffer management, and
 * RoPE parameter wiring to SmParallelV2CpuKVParams.
 *
 * Python signature:
 *   directkv_fwd(X, Wk, Wv, Q, K_cpu, V_cpu, cos_sin,
 *             softmax_scale, is_causal, seqlen_past, q_pos_start) -> O
 *
 * Tensor layout (all bf16 unless noted):
 *   X       : [B, S_new, hidden_dim]     GPU
 *   Wk, Wv  : [NH, head_dim, hidden_dim] GPU
 *   Q       : [B, S_new, NH, head_dim]   GPU
 *   K_cpu   : [B, S_total, NH, head_dim] CPU-pinned   (S_total = S_past + S_new)
 *   V_cpu   : [B, S_total, NH, head_dim] CPU-pinned
 *   cos_sin : [max_pos, head_dim]         GPU fp32, or None (disables RoPE)
 *   O       : [B, S_new, NH, head_dim]   GPU bf16  (returned)
 *
 * Constraints:
 *   head_dim  == 128  (DefaultTraits_hdim128_bf16)
 *   seqlen_past % 64 == 0,  S_new % 64 == 0
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cfloat>
#include <limits>
#include <vector>
#include <algorithm>

// Main kernel (includes proj_fused_kernel_traits_sm90.h, softmax.h, utils.h)
#include "directKV_kernel.cuh"

#define SMPV2_CHECK_CUDA(x)   TORCH_CHECK((x).device().is_cuda(),  #x " must be a CUDA tensor")
#define SMPV2_CHECK_CPU(x)    TORCH_CHECK((x).device().is_cpu(),   #x " must be a CPU tensor")
#define SMPV2_CHECK_CONTIG(x) TORCH_CHECK((x).is_contiguous(),    #x " must be contiguous")
#define SMPV2_CHECK_BF16(x)   TORCH_CHECK((x).scalar_type() == at::kBFloat16, #x " must be bf16")
#define SMPV2_CHECK_F32(x)    TORCH_CHECK((x).scalar_type() == at::kFloat,    #x " must be fp32")

using Traits = proj_fused::DefaultTraits_hdim128_bf16;

static constexpr int kBN = Traits::kBlockN;     // 64
static constexpr int kBM = Traits::kBlockM;     // 64
static constexpr int kD  = Traits::kHeadDim;    // 128
static constexpr int kHC = Traits::kHiddenChunk; // 64

// --------------------------------------------------------------------------
// Persistent device storage (allocated once per process)
// --------------------------------------------------------------------------
static CUtensorMap* g_tma_X     = nullptr;
static CUtensorMap* g_tma_Wk    = nullptr;
static CUtensorMap* g_tma_Wv    = nullptr;
static CUtensorMap* g_tma_Q     = nullptr;
static CUtensorMap* g_tma_K_cpu = nullptr;
static CUtensorMap* g_tma_V_cpu = nullptr;

static float* g_O_run   = nullptr;  static size_t g_O_run_cap   = 0;
static float* g_LSE_run = nullptr;  static size_t g_LSE_run_cap = 0;

static cudaError_t ensure_f32(float** buf, size_t* cap, size_t need) {
    if (need > *cap) {
        if (*buf) cudaFree(*buf);
        cudaError_t e = cudaMalloc(buf, need * sizeof(float));
        if (e != cudaSuccess) { *cap = 0; return e; }
        *cap = need;
    }
    return cudaSuccess;
}

// --------------------------------------------------------------------------
// Small kernel to fill a float buffer with a scalar value
// --------------------------------------------------------------------------
__global__ void fill_float_kernel(float* ptr, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = val;
}

// --------------------------------------------------------------------------
// TMA descriptor helpers (BF16, matching test_directkv_cpu_kv.cu)
// --------------------------------------------------------------------------

// K_cpu: [B, S_total, NH, D] row-major → 4D (D, NH, S, B), box={64,1,kBN,1}
static CUresult make_tma_K_cpu(CUtensorMap* desc, void const* ptr,
    int B, int S_total, int NH, int D, int blockN)
{
    uint64_t gd[4] = {(uint64_t)D, (uint64_t)NH, (uint64_t)S_total, (uint64_t)B};
    uint64_t gs[3] = {(uint64_t)D*2, (uint64_t)NH*D*2, (uint64_t)S_total*NH*D*2};
    uint32_t bx[4] = {64, 1, (uint32_t)blockN, 1};
    uint32_t es[4] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4,
        const_cast<void*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// V_cpu: same global layout as K, but box={64,1,8,1} (MN-major V atom)
static CUresult make_tma_V_cpu(CUtensorMap* desc, void const* ptr,
    int B, int S_total, int NH, int D)
{
    uint64_t gd[4] = {(uint64_t)D, (uint64_t)NH, (uint64_t)S_total, (uint64_t)B};
    uint64_t gs[3] = {(uint64_t)D*2, (uint64_t)NH*D*2, (uint64_t)S_total*NH*D*2};
    uint32_t bx[4] = {64, 1, 8, 1};
    uint32_t es[4] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4,
        const_cast<void*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// Q: [B, S_q, NH, D] → 4D (D, NH, S, B), box={64,1,64,1}
static CUresult make_tma_Q(CUtensorMap* desc, void const* ptr,
    int B, int S, int NH, int D)
{
    uint64_t gd[4] = {(uint64_t)D, (uint64_t)NH, (uint64_t)S, (uint64_t)B};
    uint64_t gs[3] = {(uint64_t)D*2, (uint64_t)NH*D*2, (uint64_t)S*NH*D*2};
    uint32_t bx[4] = {64, 1, 64, 1};
    uint32_t es[4] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4,
        const_cast<void*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// X: [B, S_new, H] → 3D (H, S, B), box={kHC, kBN, 1}
static CUresult make_tma_X(CUtensorMap* desc, void const* ptr,
    int B, int S, int H, int hc, int blockN)
{
    uint64_t gd[3] = {(uint64_t)H, (uint64_t)S, (uint64_t)B};
    uint64_t gs[2] = {(uint64_t)H*2, (uint64_t)S*H*2};
    uint32_t bx[3] = {(uint32_t)hc, (uint32_t)blockN, 1};
    uint32_t es[3] = {1, 1, 1};
    return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        const_cast<void*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// W (Wk/Wv): [NH, D, H] → 3D (H, D, NH), box={kHC, D, 1}
static CUresult make_tma_W(CUtensorMap* desc, void const* ptr,
    int NH, int D, int H, int hc)
{
    uint64_t gd[3] = {(uint64_t)H, (uint64_t)D, (uint64_t)NH};
    uint64_t gs[2] = {(uint64_t)H*2, (uint64_t)D*H*2};
    uint32_t bx[3] = {(uint32_t)hc, (uint32_t)D, 1};
    uint32_t es[3] = {1, 1, 1};
    return cuTensorMapEncodeTiled(desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        const_cast<void*>(ptr), gd, gs, bx, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// --------------------------------------------------------------------------
// Core forward implementation
// --------------------------------------------------------------------------
static torch::Tensor directkv_fwd_impl(
    torch::Tensor X,
    torch::Tensor Wk,
    torch::Tensor Wv,
    torch::Tensor Q,
    torch::Tensor K_cpu,
    torch::Tensor V_cpu,
    c10::optional<torch::Tensor> cos_sin,
    float softmax_scale,
    bool  is_causal,
    int   seqlen_past,
    int   q_pos_start,
    bool preprojected_kv = false,
    int const* d_pool_rows = nullptr,   // batched: device int32[B] pool rows
    int const* d_seqlen_past = nullptr) // batched: device int32[B] past lengths
{
    const int B        = (int)Q.size(0);
    const int S_new    = (int)Q.size(1);
    const int H        = preprojected_kv ? 0 : (int)X.size(2);
    const int NH       = (int)K_cpu.size(2);    // KV heads (NH_kv)
    const int NH_q     = (int)Q.size(2);     // Q heads (NH_q; == NH for MHA)
    const int gqa_r    = NH_q / NH;          // GQA ratio (1 for MHA)
    const int S_total  = (int)K_cpu.size(1);
    const int B_kv     = (int)K_cpu.size(0);    // pool rows (== B unless batched)
    const bool batched = d_seqlen_past != nullptr;

    TORCH_CHECK(batched || S_total == seqlen_past + S_new,
        "K_cpu S_total (", S_total, ") != seqlen_past (", seqlen_past,
        ") + S_new (", S_new, ")");

    const int num_n_past   = seqlen_past / kBN;
    const int num_n_new    = S_new       / kBN;
    const int num_n_blocks = num_n_past + num_n_new;
    const int num_m_blocks = S_new / kBM;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // --- Persistent intermediate buffers (sized for NH_q, not NH) ---
    const size_t n_O   = (size_t)B * S_new * NH_q * kD;
    const size_t n_row = (size_t)B * S_new * NH_q;
    {
        cudaError_t e;
        if ((e = ensure_f32(&g_O_run,   &g_O_run_cap,   n_O))   != cudaSuccess)
            TORCH_CHECK(false, "cudaMalloc O_run: ", cudaGetErrorString(e));
        if ((e = ensure_f32(&g_LSE_run, &g_LSE_run_cap, n_row)) != cudaSuccess)
            TORCH_CHECK(false, "cudaMalloc LSE_run: ", cudaGetErrorString(e));
    }

    // Init O_run = 0.0
    TORCH_CHECK(cudaMemsetAsync(g_O_run, 0, n_O * sizeof(float), stream) == cudaSuccess,
        "cudaMemsetAsync O_run failed");

    // Init LSE_run = -FLT_MAX via a small fill kernel
    {
        int threads = 256;
        int blocks  = ((int)n_row + threads - 1) / threads;
        fill_float_kernel<<<blocks, threads, 0, stream>>>(
            g_LSE_run, -std::numeric_limits<float>::max(), (int)n_row);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fill_float_kernel failed");
    }

    // --- TMA descriptor device allocations (once) ---
    auto alloc_tma_desc = [](CUtensorMap** p) {
        if (!*p) {
            cudaError_t e = cudaMalloc(p, sizeof(CUtensorMap));
            TORCH_CHECK(e == cudaSuccess, "cudaMalloc TMA desc: ", cudaGetErrorString(e));
        }
    };
    alloc_tma_desc(&g_tma_X);
    alloc_tma_desc(&g_tma_Wk);
    alloc_tma_desc(&g_tma_Wv);
    alloc_tma_desc(&g_tma_Q);
    alloc_tma_desc(&g_tma_K_cpu);
    alloc_tma_desc(&g_tma_V_cpu);

    // --- Build host-side TMA descriptors ---
    auto cu_ok = [](CUresult r, const char* name) {
        TORCH_CHECK(r == CUDA_SUCCESS,
            "cuTensorMapEncodeTiled failed for ", name, ": err=", (int)r);
    };
    CUtensorMap h_X, h_Wk, h_Wv, h_Q, h_K, h_V;
    if (!preprojected_kv) {
        cu_ok(make_tma_X  (&h_X,  X.data_ptr(),      B, S_new,   H,   kHC, kBN), "X");
        cu_ok(make_tma_W  (&h_Wk, Wk.data_ptr(),     NH, kD,     H,   kHC),      "Wk");
        cu_ok(make_tma_W  (&h_Wv, Wv.data_ptr(),     NH, kD,     H,   kHC),      "Wv");
    }
    cu_ok(make_tma_Q  (&h_Q,  Q.data_ptr(),      B, S_new,   NH_q, kD),      "Q"); // NH_q for GQA
    cu_ok(make_tma_K_cpu(&h_K, K_cpu.data_ptr(), B_kv, S_total, NH,  kD, kBN), "K_cpu");
    cu_ok(make_tma_V_cpu(&h_V, V_cpu.data_ptr(), B_kv, S_total, NH,  kD),      "V_cpu");

    // Copy to device in stream order. Asynchronous copies from pageable host
    // memory are staged before the call returns, so the stack descriptors may
    // go out of scope, and the copy runs after earlier kernels on this stream
    // that read the shared descriptors. Synchronous cudaMemcpy would instead
    // wait for the whole device on every call.
    auto put_desc = [&](CUtensorMap* dst, CUtensorMap const* src) {
        TORCH_CHECK(cudaMemcpyAsync(dst, src, sizeof(CUtensorMap),
            cudaMemcpyHostToDevice, stream) == cudaSuccess, "TMA descriptor copy failed");
    };
    if (!preprojected_kv) {
        put_desc(g_tma_X,  &h_X);
        put_desc(g_tma_Wk, &h_Wk);
        put_desc(g_tma_Wv, &h_Wv);
    }
    put_desc(g_tma_Q,     &h_Q);
    put_desc(g_tma_K_cpu, &h_K);
    put_desc(g_tma_V_cpu, &h_V);

    // --- Output tensor: [B, S_new, NH_q, kD] ---
    auto O = torch::empty({B, S_new, NH_q, kD}, Q.options());

    // --- Build kernel params ---
    sm_parallel_v2_cpu_kv::SmParallelV2CpuKVParams p{};
    p.ptr_X       = preprojected_kv ? nullptr : X.data_ptr();
    p.ptr_Wk      = preprojected_kv ? nullptr : Wk.data_ptr();
    p.ptr_Wv      = preprojected_kv ? nullptr : Wv.data_ptr();
    p.ptr_Q       = Q.data_ptr();
    p.ptr_O       = O.data_ptr();
    p.ptr_O_run   = g_O_run;
    p.ptr_LSE_run = g_LSE_run;
    p.ptr_K_cpu   = K_cpu.data_ptr();
    p.ptr_V_cpu   = V_cpu.data_ptr();

    p.batch             = B;
    p.seqlen_new        = S_new;
    p.seqlen_q          = S_new;
    p.num_heads         = NH;    // KV heads (grid dim X)
    p.num_q_heads       = NH_q;  // Q heads (for O/LSE layout)
    p.gqa_ratio         = gqa_r; // Q-heads per KV-head (1 for MHA)
    p.head_dim          = kD;
    p.hidden_dim        = H;
    p.seqlen_past       = seqlen_past;
    p.num_n_blocks_past = num_n_past;
    p.num_n_blocks      = num_n_blocks;
    p.num_m_blocks      = num_m_blocks;
    p.softmax_scale     = softmax_scale;
    p.is_causal         = is_causal ? 1 : 0;
    p.preprojected_kv   = preprojected_kv;

    // RoPE
    if (cos_sin.has_value() && cos_sin.value().defined()) {
        p.ptr_cos_sin = cos_sin.value().data_ptr<float>();
        p.rope_mode   = 1;   // neox_style
        p.rope_dim    = kD;
        p.q_pos_start = q_pos_start;
    } else {
        p.ptr_cos_sin = nullptr;
        p.rope_mode   = 0;
        p.rope_dim    = 0;
        p.q_pos_start = -1;
    }

    p.tma_X     = g_tma_X;
    p.tma_Wk    = g_tma_Wk;
    p.tma_Wv    = g_tma_Wv;
    p.tma_Q     = g_tma_Q;
    p.tma_K_cpu = g_tma_K_cpu;
    p.tma_V_cpu = g_tma_V_cpu;
    p.ptr_req_pool_indices = d_pool_rows;   // null: K/V indexed by batch directly
    p.ptr_seqlen_past      = d_seqlen_past; // null: one past length for the batch

    // --- Launch ---
    cudaError_t err =
        sm_parallel_v2_cpu_kv::launch_sm_parallel_v2_cpu_kv<Traits>(p, stream);
    TORCH_CHECK(err == cudaSuccess,
        "launch_sm_parallel_v2_cpu_kv failed: ", cudaGetErrorString(err));

    return O;
}

// --------------------------------------------------------------------------
// Per-layer TMA descriptor storage for CUDA graph (pre-built, stable addresses)
// --------------------------------------------------------------------------
#include <unordered_map>

struct LayerTmaSet {
    CUtensorMap* tma_X     = nullptr;
    CUtensorMap* tma_Wk    = nullptr;
    CUtensorMap* tma_Wv    = nullptr;
    CUtensorMap* tma_Q     = nullptr;
    CUtensorMap* tma_K_cpu = nullptr;
    CUtensorMap* tma_V_cpu = nullptr;
    // GPU int32 tensors holding num_n_blocks_past and num_n_blocks for replay
    int* ptr_num_n_blocks_past = nullptr;   // device memory
    int* ptr_num_n_blocks      = nullptr;   // device memory
    // GQA bookkeeping (set in directkv_init_tma, read in directkv_fwd_graph)
    int nh_kv        = 0;   // NH_kv (= Wk.size(0))
    int nh_q         = 0;   // NH_q  (= Q_max.size(2))
    int gqa_ratio    = 1;   // nh_q / nh_kv
};
static std::unordered_map<int, LayerTmaSet> g_cg_tma;

static void alloc_layer_tma(LayerTmaSet& s) {
    auto alloc = [](CUtensorMap** p) {
        if (!*p) {
            cudaError_t e = cudaMalloc(p, sizeof(CUtensorMap));
            TORCH_CHECK(e == cudaSuccess, "cudaMalloc tma: ", cudaGetErrorString(e));
        }
    };
    alloc(&s.tma_X);
    alloc(&s.tma_Wk);
    alloc(&s.tma_Wv);
    alloc(&s.tma_Q);
    alloc(&s.tma_K_cpu);
    alloc(&s.tma_V_cpu);
    if (!s.ptr_num_n_blocks_past) {
        TORCH_CHECK(cudaMalloc(&s.ptr_num_n_blocks_past, sizeof(int)) == cudaSuccess);
    }
    if (!s.ptr_num_n_blocks) {
        TORCH_CHECK(cudaMalloc(&s.ptr_num_n_blocks, sizeof(int)) == cudaSuccess);
    }
}

// --------------------------------------------------------------------------
// directkv_init_tma: pre-build all 6 TMA descriptors for one layer using
// max-shape tensors. Call once per layer during init_cuda_graph_state.
// Tensors must keep stable GPU/CPU addresses for the lifetime of the graph.
//
// X_max   : [max_bs, S_new_max, H]          GPU bf16  (S_new_max = 64 for decode)
// Wk, Wv  : [NH, D, H]                      GPU bf16  (layer weights, stable)
// Q_max   : [max_bs, S_new_max, NH, D]      GPU bf16
// K_max   : [max_bs, S_total_max, NH, D]    CPU-pinned bf16  (pool base slice)
// V_max   : [max_bs, S_total_max, NH, D]    CPU-pinned bf16
// --------------------------------------------------------------------------
void directkv_init_tma(
    int64_t layer_id,
    torch::Tensor X_max,
    torch::Tensor Wk,
    torch::Tensor Wv,
    torch::Tensor Q_max,
    torch::Tensor K_max,
    torch::Tensor V_max)
{
    SMPV2_CHECK_CUDA(X_max); SMPV2_CHECK_CUDA(Wk); SMPV2_CHECK_CUDA(Wv); SMPV2_CHECK_CUDA(Q_max);
    SMPV2_CHECK_CPU(K_max); SMPV2_CHECK_CPU(V_max);
    SMPV2_CHECK_CONTIG(X_max); SMPV2_CHECK_CONTIG(Wk); SMPV2_CHECK_CONTIG(Wv); SMPV2_CHECK_CONTIG(Q_max);
    SMPV2_CHECK_CONTIG(K_max); SMPV2_CHECK_CONTIG(V_max);
    SMPV2_CHECK_BF16(X_max); SMPV2_CHECK_BF16(Wk); SMPV2_CHECK_BF16(Wv); SMPV2_CHECK_BF16(Q_max);
    SMPV2_CHECK_BF16(K_max); SMPV2_CHECK_BF16(V_max);

    const int lid      = (int)layer_id;
    const int B        = (int)X_max.size(0);    // max_bs — used for X/Q TMA
    const int B_kv     = (int)K_max.size(0);    // n_pool — used for K/V TMA (pool rows)
    const int S_new    = (int)X_max.size(1);
    const int H        = (int)X_max.size(2);
    const int NH       = (int)Wk.size(0);       // KV heads
    const int NH_q     = (int)Q_max.size(2);    // Q heads (== NH for MHA)
    const int S_total  = (int)K_max.size(1);

    LayerTmaSet& s = g_cg_tma[lid];
    alloc_layer_tma(s);
    // Store GQA dims so directkv_fwd_graph can build params without Wk/Wv
    s.nh_kv     = NH;
    s.nh_q      = NH_q;
    s.gqa_ratio = NH_q / NH;

    auto cu_ok = [](CUresult r, const char* name) {
        TORCH_CHECK(r == CUDA_SUCCESS,
            "directkv_init_tma: cuTensorMapEncodeTiled failed for ", name, ": err=", (int)r);
    };

    CUtensorMap h_X, h_Wk, h_Wv, h_Q, h_K, h_V;
    cu_ok(make_tma_X    (&h_X,  X_max.data_ptr(),    B,    S_new,   H,   kHC, kBN), "X");
    cu_ok(make_tma_W    (&h_Wk, Wk.data_ptr(),       NH,   kD,      H,   kHC),      "Wk");
    cu_ok(make_tma_W    (&h_Wv, Wv.data_ptr(),       NH,   kD,      H,   kHC),      "Wv");
    cu_ok(make_tma_Q    (&h_Q,  Q_max.data_ptr(),    B,    S_new,   NH_q, kD),      "Q"); // NH_q for GQA
    cu_ok(make_tma_K_cpu(&h_K,  K_max.data_ptr(),    B_kv, S_total, NH,  kD, kBN), "K_cpu");
    cu_ok(make_tma_V_cpu(&h_V,  V_max.data_ptr(),    B_kv, S_total, NH,  kD),      "V_cpu");

    TORCH_CHECK(cudaMemcpy(s.tma_X,     &h_X,  sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(s.tma_Wk,    &h_Wk, sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(s.tma_Wv,    &h_Wv, sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(s.tma_Q,     &h_Q,  sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(s.tma_K_cpu, &h_K,  sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);
    TORCH_CHECK(cudaMemcpy(s.tma_V_cpu, &h_V,  sizeof(CUtensorMap), cudaMemcpyHostToDevice) == cudaSuccess);

    // Pre-allocate O_run and LSE_run with max sizes to avoid cudaMalloc during
    // CUDA graph capture (cudaMalloc is illegal inside a captured stream).
    const size_t n_O_max   = (size_t)B * S_new * NH_q * kD;
    const size_t n_row_max = (size_t)B * S_new * NH_q;
    cudaError_t ea = ensure_f32(&g_O_run,   &g_O_run_cap,   n_O_max);
    cudaError_t eb = ensure_f32(&g_LSE_run, &g_LSE_run_cap, n_row_max);
    TORCH_CHECK(ea == cudaSuccess, "directkv_init_tma: pre-alloc O_run failed: ", cudaGetErrorString(ea));
    TORCH_CHECK(eb == cudaSuccess, "directkv_init_tma: pre-alloc LSE_run failed: ", cudaGetErrorString(eb));
}

// --------------------------------------------------------------------------
// directkv_fwd_graph: graph-safe forward (no TMA rebuild, reads num_n_blocks
// from device memory). Requires directkv_init_tma to have been called first.
//
// X_pad   : [B, S_new, H]            GPU bf16  (zeroed outside slot, stable ptr)
// Q_pad   : [B, S_new, NH, D]        GPU bf16  (same)
// O_out   : [B, S_new, NH, D]        GPU bf16  (output, pre-allocated)
// n_past_dev: [1] int32 GPU — device tensor holding num_n_blocks_past
// n_blks_dev: [1] int32 GPU — device tensor holding num_n_blocks
// All shapes must match those used in directkv_init_tma for this layer.
// --------------------------------------------------------------------------
torch::Tensor directkv_fwd_graph(
    int64_t layer_id,
    torch::Tensor X_pad,
    torch::Tensor Q_pad,
    torch::Tensor O_out,
    torch::Tensor n_past_dev,
    torch::Tensor n_blks_dev,
    c10::optional<torch::Tensor> cos_sin,
    double softmax_scale,
    bool   is_causal,
    int64_t S_total_max,
    int64_t seqlen_past_max,
    c10::optional<torch::Tensor> req_pool_indices)
{
    SMPV2_CHECK_CUDA(X_pad); SMPV2_CHECK_CUDA(Q_pad); SMPV2_CHECK_CUDA(O_out);
    SMPV2_CHECK_CUDA(n_past_dev); SMPV2_CHECK_CUDA(n_blks_dev);
    SMPV2_CHECK_CONTIG(X_pad); SMPV2_CHECK_CONTIG(Q_pad); SMPV2_CHECK_CONTIG(O_out);
    SMPV2_CHECK_BF16(X_pad); SMPV2_CHECK_BF16(Q_pad); SMPV2_CHECK_BF16(O_out);
    TORCH_CHECK(n_past_dev.scalar_type() == at::kInt, "n_past_dev must be int32");
    TORCH_CHECK(n_blks_dev.scalar_type() == at::kInt, "n_blks_dev must be int32");

    const int lid   = (int)layer_id;
    TORCH_CHECK(g_cg_tma.count(lid) > 0,
        "directkv_fwd_graph: layer ", lid, " not initialized — call directkv_init_tma first");

    LayerTmaSet& s = g_cg_tma[lid];

    const int B     = (int)X_pad.size(0);
    const int S_new = (int)X_pad.size(1);
    const int H     = (int)X_pad.size(2);
    // Read NH_kv and NH_q from the TmaSet stored during directkv_init_tma.
    // Q_pad.size(2) == NH_q (backend allocates cg_Q_pad with NH_q heads).
    const int NH_kv = s.nh_kv;   // KV heads (grid dim)
    const int NH_q  = s.nh_q;    // Q heads (O/LSE layout)

    // Copy current step's num_n_blocks_past / num_n_blocks into the
    // device ints owned by this layer's TmaSet (captured as device-to-device copies).
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cudaMemcpyAsync(s.ptr_num_n_blocks_past, n_past_dev.data_ptr<int>(),
        sizeof(int), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    TORCH_CHECK(cudaMemcpyAsync(s.ptr_num_n_blocks, n_blks_dev.data_ptr<int>(),
        sizeof(int), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);

    // Ensure O/LSE buffers are large enough (sized by NH_q for GQA)
    const size_t n_O   = (size_t)B * S_new * NH_q * kD;
    const size_t n_row = (size_t)B * S_new * NH_q;
    {
        cudaError_t e;
        if ((e = ensure_f32(&g_O_run,   &g_O_run_cap,   n_O))   != cudaSuccess)
            TORCH_CHECK(false, "cudaMalloc O_run: ", cudaGetErrorString(e));
        if ((e = ensure_f32(&g_LSE_run, &g_LSE_run_cap, n_row)) != cudaSuccess)
            TORCH_CHECK(false, "cudaMalloc LSE_run: ", cudaGetErrorString(e));
    }
    TORCH_CHECK(cudaMemsetAsync(g_O_run, 0, n_O * sizeof(float), stream) == cudaSuccess);
    {
        int threads = 256;
        int blocks  = ((int)n_row + threads - 1) / threads;
        fill_float_kernel<<<blocks, threads, 0, stream>>>(
            g_LSE_run, -std::numeric_limits<float>::max(), (int)n_row);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fill_float_kernel failed");
    }

    // Use the max num_n_blocks captured in s for grid/loop bounds at capture time.
    // ptr_num_n_blocks_past and ptr_num_n_blocks will be read from device memory
    // at kernel execution time (updated above via async D2D copy).
    const int num_n_new    = S_new / kBN;
    const int num_n_blocks_max = (int)(seqlen_past_max / kBN) + num_n_new;
    const int num_m_blocks = S_new / kBM;

    sm_parallel_v2_cpu_kv::SmParallelV2CpuKVParams p{};
    p.ptr_X       = X_pad.data_ptr();
    p.ptr_Wk      = nullptr;   // not needed — projection uses TMA Wk
    p.ptr_Wv      = nullptr;
    p.ptr_Q       = Q_pad.data_ptr();
    p.ptr_O       = O_out.data_ptr();
    p.ptr_O_run   = g_O_run;
    p.ptr_LSE_run = g_LSE_run;
    p.ptr_K_cpu   = nullptr;   // not needed — TMA K_cpu has stable address
    p.ptr_V_cpu   = nullptr;

    p.batch             = B;
    p.seqlen_new        = S_new;
    p.seqlen_q          = S_new;
    p.num_heads         = NH_kv;         // KV heads (grid dim X)
    p.num_q_heads       = NH_q;          // Q heads (O/LSE layout)
    p.gqa_ratio         = s.gqa_ratio;   // Q-heads per KV-head
    p.head_dim          = kD;
    p.hidden_dim        = H;
    p.seqlen_past       = (int)seqlen_past_max;
    p.num_n_blocks_past = (int)(seqlen_past_max / kBN);
    p.num_n_blocks      = num_n_blocks_max;
    p.num_m_blocks      = num_m_blocks;
    p.softmax_scale     = (float)softmax_scale;
    p.is_causal         = is_causal ? 1 : 0;

    // Dynamic override via device pointers (kernel reads these at runtime)
    p.ptr_num_n_blocks_past = s.ptr_num_n_blocks_past;
    p.ptr_num_n_blocks      = s.ptr_num_n_blocks;

    if (cos_sin.has_value() && cos_sin.value().defined()) {
        p.ptr_cos_sin = cos_sin.value().data_ptr<float>();
        p.rope_mode   = 1;
        p.rope_dim    = kD;
        p.q_pos_start = -1;
    } else {
        p.ptr_cos_sin = nullptr;
        p.rope_mode   = 0;
        p.rope_dim    = 0;
        p.q_pos_start = -1;
    }

    p.tma_X     = s.tma_X;
    p.tma_Wk    = s.tma_Wk;
    p.tma_Wv    = s.tma_Wv;
    p.tma_Q     = s.tma_Q;
    p.tma_K_cpu = s.tma_K_cpu;
    p.tma_V_cpu = s.tma_V_cpu;

    if (req_pool_indices.has_value() && req_pool_indices.value().defined()) {
        SMPV2_CHECK_CUDA(req_pool_indices.value());
        TORCH_CHECK(req_pool_indices.value().scalar_type() == at::kInt,
            "req_pool_indices must be int32");
        p.ptr_req_pool_indices = req_pool_indices.value().data_ptr<int>();
    } else {
        p.ptr_req_pool_indices = nullptr;
    }

    cudaError_t err =
        sm_parallel_v2_cpu_kv::launch_sm_parallel_v2_cpu_kv<Traits>(p, stream);
    TORCH_CHECK(err == cudaSuccess,
        "directkv_fwd_graph: launch failed: ", cudaGetErrorString(err));

    return O_out;
}

// --------------------------------------------------------------------------
// Python-visible entry point
// --------------------------------------------------------------------------
torch::Tensor directkv_fwd(
    torch::Tensor X,
    torch::Tensor Wk,
    torch::Tensor Wv,
    torch::Tensor Q,
    torch::Tensor K_cpu,
    torch::Tensor V_cpu,
    c10::optional<torch::Tensor> cos_sin,
    double  softmax_scale,
    bool    is_causal,
    int64_t seqlen_past,
    int64_t q_pos_start)
{
    // Shape checks
    TORCH_CHECK(X.dim()     == 3, "X must be 3D [B, S_new, H], got ", X.dim(), "D");
    TORCH_CHECK(Wk.dim()    == 3, "Wk must be 3D [NH, D, H]");
    TORCH_CHECK(Wv.dim()    == 3, "Wv must be 3D [NH, D, H]");
    TORCH_CHECK(Q.dim()     == 4, "Q must be 4D [B, S_new, NH, D]");
    TORCH_CHECK(K_cpu.dim() == 4, "K_cpu must be 4D [B, S_total, NH, D]");
    TORCH_CHECK(V_cpu.dim() == 4, "V_cpu must be 4D [B, S_total, NH, D]");

    // Device checks
    SMPV2_CHECK_CUDA(X); SMPV2_CHECK_CUDA(Wk); SMPV2_CHECK_CUDA(Wv); SMPV2_CHECK_CUDA(Q);
    SMPV2_CHECK_CPU(K_cpu); SMPV2_CHECK_CPU(V_cpu);

    // Contiguity
    SMPV2_CHECK_CONTIG(X); SMPV2_CHECK_CONTIG(Wk); SMPV2_CHECK_CONTIG(Wv); SMPV2_CHECK_CONTIG(Q);
    SMPV2_CHECK_CONTIG(K_cpu); SMPV2_CHECK_CONTIG(V_cpu);

    // Dtype
    SMPV2_CHECK_BF16(X); SMPV2_CHECK_BF16(Wk); SMPV2_CHECK_BF16(Wv); SMPV2_CHECK_BF16(Q);
    SMPV2_CHECK_BF16(K_cpu); SMPV2_CHECK_BF16(V_cpu);

    // head_dim constraint
    TORCH_CHECK(Q.size(3) == kD,
        "head_dim must be ", kD, " (DefaultTraits_hdim128_bf16), got ", Q.size(3));

    // GQA constraint: NH_q must be a multiple of NH_kv
    TORCH_CHECK(Q.size(2) % Wk.size(0) == 0,
        "Q.size(2) (NH_q=", Q.size(2), ") must be a multiple of "
        "Wk.size(0) (NH_kv=", Wk.size(0), ")");

    // Alignment constraints
    TORCH_CHECK(seqlen_past % kBN == 0,
        "seqlen_past (", seqlen_past, ") must be a multiple of kBN=", kBN);
    TORCH_CHECK(X.size(1) % kBN == 0,
        "S_new (", X.size(1), ") must be a multiple of kBN=", kBN);

    // cos_sin validation
    if (cos_sin.has_value() && cos_sin.value().defined()) {
        SMPV2_CHECK_CUDA(cos_sin.value());
        SMPV2_CHECK_F32(cos_sin.value());
        TORCH_CHECK(cos_sin.value().dim() == 2,
            "cos_sin must be 2D [max_pos, head_dim]");
        TORCH_CHECK(cos_sin.value().size(1) == kD,
            "cos_sin.size(1) must equal head_dim=", kD,
            ", got ", cos_sin.value().size(1));
    }

    return directkv_fwd_impl(
        X, Wk, Wv, Q, K_cpu, V_cpu, cos_sin,
        (float)softmax_scale, is_causal,
        (int)seqlen_past, (int)q_pos_start);
}

// Attend directly to model-projected KV in one contiguous request row.
static torch::Tensor directkv_attend(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    double scale, int64_t seqlen_past)
{
    SMPV2_CHECK_CUDA(Q);
    SMPV2_CHECK_CPU(K); SMPV2_CHECK_CPU(V);
    SMPV2_CHECK_CONTIG(Q); SMPV2_CHECK_CONTIG(K); SMPV2_CHECK_CONTIG(V);
    SMPV2_CHECK_BF16(Q); SMPV2_CHECK_BF16(K); SMPV2_CHECK_BF16(V);
    TORCH_CHECK(K.is_pinned() && V.is_pinned(), "DirectKV requires pinned KV rows");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && K.sizes() == V.sizes(),
        "Expected Q and matching K/V in [B, S, H, D] layout");
    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(3) == kD && K.size(3) == kD
        && K.size(2) > 0 && Q.size(2) % K.size(2) == 0, "Invalid DirectKV attention shape");
    TORCH_CHECK(seqlen_past >= 0 && seqlen_past % kBN == 0
        && Q.size(1) > 0 && Q.size(1) % kBM == 0, "DirectKV requires aligned tiles");
    return directkv_fwd_impl({}, {}, {}, Q, K, V, c10::nullopt,
        (float)scale, true, (int)seqlen_past, -1, true);
}

// Host int64 lists -> one device int32 tensor, copied asynchronously.
static torch::Tensor device_ints(std::vector<std::vector<int64_t>> const& lists,
                                 torch::Device device)
{
    std::vector<int32_t> flat;
    for (auto const& list : lists)
        for (int64_t v : list) flat.push_back((int32_t)v);
    auto host = torch::empty({(int64_t)flat.size()},
        torch::dtype(torch::kInt32).pinned_memory(true));
    std::copy(flat.begin(), flat.end(), host.data_ptr<int32_t>());
    return host.to(device, at::kInt, /*non_blocking=*/true);
}

// One launch for several requests' 64-row query tiles. Q[b] attends to pool
// row rows[b] of K/V with its own 64-aligned past length pasts[b]; each row
// must hold valid KV in [0, past + S) with zeros after the real tokens.
static torch::Tensor directkv_attend_batched(
    torch::Tensor Q, torch::Tensor K_pool, torch::Tensor V_pool,
    std::vector<int64_t> rows, std::vector<int64_t> pasts, double scale)
{
    SMPV2_CHECK_CUDA(Q);
    SMPV2_CHECK_CPU(K_pool); SMPV2_CHECK_CPU(V_pool);
    SMPV2_CHECK_CONTIG(Q); SMPV2_CHECK_CONTIG(K_pool); SMPV2_CHECK_CONTIG(V_pool);
    SMPV2_CHECK_BF16(Q); SMPV2_CHECK_BF16(K_pool); SMPV2_CHECK_BF16(V_pool);
    TORCH_CHECK(K_pool.is_pinned() && V_pool.is_pinned(), "DirectKV requires pinned KV rows");
    TORCH_CHECK(Q.dim() == 4 && K_pool.dim() == 4 && K_pool.sizes() == V_pool.sizes(),
        "Expected Q [B, S, Hq, D] and K/V pools [rows, S_max, H, D]");
    const int64_t B = Q.size(0), S = Q.size(1);
    TORCH_CHECK(B > 0 && (int64_t)rows.size() == B && (int64_t)pasts.size() == B,
        "rows and pasts need one entry per batch position");
    TORCH_CHECK(Q.size(3) == kD && K_pool.size(3) == kD && K_pool.size(2) > 0
        && Q.size(2) % K_pool.size(2) == 0, "Invalid DirectKV attention shape");
    TORCH_CHECK(S % kBM == 0, "DirectKV requires whole 64-row query tiles");
    for (int64_t b = 0; b < B; ++b) {
        TORCH_CHECK(rows[b] >= 0 && rows[b] < K_pool.size(0), "pool row out of range");
        TORCH_CHECK(pasts[b] >= 0 && pasts[b] % kBN == 0 && pasts[b] + S <= K_pool.size(1),
            "past length must be 64-aligned and fit the pool row");
    }
    auto meta = device_ints({rows, pasts}, Q.device());
    auto out = directkv_fwd_impl({}, {}, {}, Q, K_pool, V_pool, c10::nullopt,
        (float)scale, true, 0, -1, true,
        meta.data_ptr<int32_t>(), meta.data_ptr<int32_t>() + B);
    // The caching allocator reuses meta only after this stream's work.
    return out;
}

// Write one new token's K and V per request into its pinned execution row
// (rows[b], positions[b]) and its retained slot (slots[b]) directly from the
// GPU, so neither a device-to-host copy nor a host-side publish is needed.
__global__ void write_kv_rows_kernel(
    __nv_bfloat16 const* __restrict__ k_new, __nv_bfloat16 const* __restrict__ v_new,
    __nv_bfloat16* k_pool, __nv_bfloat16* v_pool,
    __nv_bfloat16* k_ret, __nv_bfloat16* v_ret,
    int const* meta, int B, int64_t row_stride, int64_t token_elems)
{
    const int b = blockIdx.x;
    const bool is_v = blockIdx.y == 1;
    const int row = meta[b], pos = meta[B + b], slot = meta[2 * B + b];
    auto const* src = reinterpret_cast<uint4 const*>((is_v ? v_new : k_new) + b * token_elems);
    auto* pool = reinterpret_cast<uint4*>(
        (is_v ? v_pool : k_pool) + row * row_stride + (int64_t)pos * token_elems);
    auto* ret = reinterpret_cast<uint4*>((is_v ? v_ret : k_ret) + (int64_t)slot * token_elems);
    const int64_t n = token_elems / 8;   // 8 bf16 per uint4
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint4 x = src[i];
        pool[i] = x;
        ret[i] = x;
    }
}

static void directkv_write_kv_rows(
    torch::Tensor k_new, torch::Tensor v_new,
    torch::Tensor K_pool, torch::Tensor V_pool,
    torch::Tensor K_ret, torch::Tensor V_ret,
    std::vector<int64_t> rows, std::vector<int64_t> positions, std::vector<int64_t> slots)
{
    SMPV2_CHECK_CUDA(k_new); SMPV2_CHECK_CUDA(v_new);
    for (auto* t : {&K_pool, &V_pool, &K_ret, &V_ret}) {
        TORCH_CHECK(t->device().is_cpu() && t->is_pinned() && t->is_contiguous()
            && t->scalar_type() == at::kBFloat16, "KV pools must be contiguous pinned bf16");
    }
    SMPV2_CHECK_CONTIG(k_new); SMPV2_CHECK_CONTIG(v_new);
    SMPV2_CHECK_BF16(k_new); SMPV2_CHECK_BF16(v_new);
    for (auto* t : {&k_new, &v_new, &K_pool, &V_pool, &K_ret, &V_ret}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
            "KV tensors must be 16-byte aligned");
    }
    const int64_t B = k_new.size(0);
    const int64_t token_elems = K_pool.size(2) * K_pool.size(3);
    TORCH_CHECK(k_new.numel() == B * token_elems && v_new.sizes() == k_new.sizes(),
        "k_new/v_new must be [B, heads, dim] matching the pools");
    TORCH_CHECK(K_ret.size(1) * K_ret.size(2) == token_elems && V_ret.sizes() == K_ret.sizes(),
        "retained pools must have the same token layout");
    TORCH_CHECK(token_elems % 8 == 0, "token size must be a multiple of 8 elements");
    TORCH_CHECK((int64_t)rows.size() == B && (int64_t)positions.size() == B
        && (int64_t)slots.size() == B, "one row, position and slot per token");
    for (int64_t b = 0; b < B; ++b) {
        TORCH_CHECK(rows[b] >= 0 && rows[b] < K_pool.size(0)
            && positions[b] >= 0 && positions[b] < K_pool.size(1)
            && slots[b] >= 0 && slots[b] < K_ret.size(0), "row, position or slot out of range");
    }
    if (B == 0) return;
    auto meta = device_ints({rows, positions, slots}, k_new.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto bf = [](torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); };
    write_kv_rows_kernel<<<dim3((unsigned)B, 2), 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(k_new.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(v_new.data_ptr()),
        bf(K_pool), bf(V_pool), bf(K_ret), bf(V_ret),
        meta.data_ptr<int32_t>(), (int)B, K_pool.size(1) * token_elems, token_elems);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "write_kv_rows_kernel failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("directkv_attend", &directkv_attend);
    m.def("directkv_attend_batched", &directkv_attend_batched);
    m.def("directkv_write_kv_rows", &directkv_write_kv_rows);
    m.doc() = "DirectKV CPU-KV: fused X->KV projection + Neox RoPE + attention (SM90 bf16)";
    m.def("directkv_fwd", &directkv_fwd,
        py::arg("X"),
        py::arg("Wk"),
        py::arg("Wv"),
        py::arg("Q"),
        py::arg("K_cpu"),
        py::arg("V_cpu"),
        py::arg("cos_sin"),
        py::arg("softmax_scale"),
        py::arg("is_causal"),
        py::arg("seqlen_past"),
        py::arg("q_pos_start"),
        "DirectKV forward pass.\n\n"
        "Args:\n"
        "  X        (bf16 GPU [B,S_new,H]):       input activations\n"
        "  Wk       (bf16 GPU [NH,D,H]):           K projection weights\n"
        "  Wv       (bf16 GPU [NH,D,H]):           V projection weights\n"
        "  Q        (bf16 GPU [B,S_new,NH,D]):     query (pre-projected)\n"
        "  K_cpu    (bf16 CPU-pinned [B,S_tot,NH,D]): KV cache K\n"
        "  V_cpu    (bf16 CPU-pinned [B,S_tot,NH,D]): KV cache V\n"
        "  cos_sin  (fp32 GPU [max_pos,D] | None): RoPE cos/sin table\n"
        "  softmax_scale (float): 1/sqrt(D)\n"
        "  is_causal (bool): apply causal mask\n"
        "  seqlen_past (int): number of past KV tokens (multiple of 64)\n"
        "  q_pos_start (int): global position index of first Q token\n"
        "Returns:\n"
        "  O (bf16 GPU [B,S_new,NH,D]): attention output");

    m.def("directkv_init_tma", &directkv_init_tma,
        py::arg("layer_id"),
        py::arg("X_max"),
        py::arg("Wk"),
        py::arg("Wv"),
        py::arg("Q_max"),
        py::arg("K_max"),
        py::arg("V_max"),
        "Pre-build TMA descriptors for one layer (CUDA graph init).\n"
        "Must be called once per layer before directkv_fwd_graph.\n"
        "All tensor shapes must be the max shapes that will be used during graph replay.");

    m.def("directkv_fwd_graph", &directkv_fwd_graph,
        py::arg("layer_id"),
        py::arg("X_pad"),
        py::arg("Q_pad"),
        py::arg("O_out"),
        py::arg("n_past_dev"),
        py::arg("n_blks_dev"),
        py::arg("cos_sin"),
        py::arg("softmax_scale"),
        py::arg("is_causal"),
        py::arg("S_total_max"),
        py::arg("seqlen_past_max"),
        py::arg("req_pool_indices"),
        "Graph-safe DirectKV forward (no TMA rebuild).\n"
        "Reads num_n_blocks_past / num_n_blocks from device memory tensors.\n"
        "req_pool_indices: int32 GPU tensor [bs] mapping batch position to pool row.\n"
        "directkv_init_tma must have been called first for this layer_id.\n"
        "Returns O_out (same tensor, modified in-place and returned for chaining).");
}
