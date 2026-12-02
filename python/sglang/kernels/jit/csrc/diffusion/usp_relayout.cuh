// CUDA fast path for the Ulysses sequence-parallel output-head merge:
//   [W, S, B, H, D] -> [B, S, W, H, D]

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

namespace usp_relayout {

namespace {

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kMaxGrid = 65535;
constexpr uintptr_t kAlignment = 16;

// out[b, s, w, h, d] = x[w, s, b, h, d]
template <typename T, int kVec>
__global__ void usp_merge_heads_vec_kernel(
    T* __restrict__ out,
    const T* __restrict__ x,
    int64_t num_vectors,
    int64_t head_vectors,
    int64_t local_heads,
    int64_t batch,
    int64_t sequence_length,
    int64_t world_size) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < num_vectors;
       index += stride) {
    int64_t rest = index;
    const int64_t head_offset = rest % head_vectors;
    rest /= head_vectors;
    const int64_t head = rest % local_heads;
    rest /= local_heads;
    const int64_t rank = rest % world_size;
    rest /= world_size;
    const int64_t sequence = rest % sequence_length;
    const int64_t batch_index = rest / sequence_length;

    const int64_t source =
        ((((rank * sequence_length + sequence) * batch + batch_index) * local_heads) + head) * head_vectors +
        head_offset;
    device::AlignedVector<T, kVec> value;
    value.load(x, source);
    value.store(out, index);
  }
}

template <typename T>
__global__ void usp_merge_heads_scalar_kernel(
    T* __restrict__ out,
    const T* __restrict__ x,
    int64_t numel,
    int64_t head_dim,
    int64_t local_heads,
    int64_t batch,
    int64_t sequence_length,
    int64_t world_size) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < numel; index += stride) {
    int64_t rest = index;
    const int64_t head_offset = rest % head_dim;
    rest /= head_dim;
    const int64_t head = rest % local_heads;
    rest /= local_heads;
    const int64_t rank = rest % world_size;
    rest /= world_size;
    const int64_t sequence = rest % sequence_length;
    const int64_t batch_index = rest / sequence_length;

    out[index] =
        x[((((rank * sequence_length + sequence) * batch + batch_index) * local_heads) + head) * head_dim +
          head_offset];
  }
}

  #ifndef USE_ROCM
  // One CTA per (b, s) token row: gathers [W, S, B, H, D] -> [B, S, W, H, D]
  // and applies dynamic per-token FP8 E4M3 quantization in one kernel.
  // When kUseSmemCache is true, the gathered row is staged in dynamic shared
  // memory so x is read from HBM only once.
  template <typename T, int kVec, bool kUseSmemCache>
  __global__ void usp_merge_heads_fp8_vec_cta_kernel(
      fp8_e4m3_t* __restrict__ out_q,
      float* __restrict__ out_s,
      const T* __restrict__ x,
      int64_t num_tokens,
      int64_t local_row_vecs,
      int64_t batch,
      int64_t sequence_length,
      int64_t world_size) {
    using namespace device;
    using in_vec_t = AlignedVector<T, kVec>;
    using out_vec_t = AlignedVector<fp8_e4m3_t, kVec>;

    const int64_t token_id = static_cast<int64_t>(blockIdx.x);
    if (token_id >= num_tokens) {
      return;
    }

    const int64_t sequence = token_id % sequence_length;
    const int64_t batch_index = token_id / sequence_length;
    const int64_t row_vecs = world_size * local_row_vecs;
    const int64_t dst_row_base = token_id * row_vecs;

    extern __shared__ uint4 dynamic_smem[];
    T* smem_buf = reinterpret_cast<T*>(dynamic_smem);

    float max_value = 0.0f;
    for (int64_t vec_idx = threadIdx.x; vec_idx < row_vecs; vec_idx += blockDim.x) {
      const int64_t rank = vec_idx / local_row_vecs;
      const int64_t local_vec = vec_idx % local_row_vecs;
      const int64_t src_vec = ((rank * sequence_length + sequence) * batch + batch_index) * local_row_vecs + local_vec;
      in_vec_t value;
      value.load(x, src_vec);
  #pragma unroll
      for (int j = 0; j < kVec; ++j) {
        max_value = math::max(max_value, math::abs(cast<fp32_t>(value[j])));
      }
      if constexpr (kUseSmemCache) {
        value.store(smem_buf, vec_idx);
      }
    }

    __shared__ float reduction_smem[32];
    __shared__ float scale_inv_smem;
    cta::reduce_max(max_value, reduction_smem);
    __syncthreads();
    if (threadIdx.x == 0) {
      constexpr float kMinScale = 1.0e-12f;
      const float scale = math::max(reduction_smem[0] * (1.0f / math::FP8_E4M3_MAX), kMinScale);
      out_s[token_id] = scale;
      scale_inv_smem = 1.0f / scale;
    }
    __syncthreads();
    const float scale_inv = scale_inv_smem;

    for (int64_t vec_idx = threadIdx.x; vec_idx < row_vecs; vec_idx += blockDim.x) {
      in_vec_t value;
      if constexpr (kUseSmemCache) {
        value.load(smem_buf, vec_idx);
      } else {
        const int64_t rank = vec_idx / local_row_vecs;
        const int64_t local_vec = vec_idx % local_row_vecs;
        const int64_t src_vec = ((rank * sequence_length + sequence) * batch + batch_index) * local_row_vecs + local_vec;
        value.load(x, src_vec);
      }
      out_vec_t q_vec;
  #pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float scaled = cast<fp32_t>(value[j]) * scale_inv;
        q_vec[j] = static_cast<fp8_e4m3_t>(math::max(math::min(scaled, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
      }
      q_vec.store(out_q, dst_row_base + vec_idx);
    }
  }

  template <typename T>
  __global__ void usp_merge_heads_fp8_scalar_cta_kernel(
      fp8_e4m3_t* __restrict__ out_q,
      float* __restrict__ out_s,
      const T* __restrict__ x,
      int64_t num_tokens,
      int64_t local_row_elems,
      int64_t batch,
      int64_t sequence_length,
      int64_t world_size) {
    using namespace device;

    const int64_t token_id = static_cast<int64_t>(blockIdx.x);
    if (token_id >= num_tokens) {
      return;
    }

    const int64_t sequence = token_id % sequence_length;
    const int64_t batch_index = token_id / sequence_length;
    const int64_t row_elems = world_size * local_row_elems;
    const int64_t dst_row_base = token_id * row_elems;

    float max_value = 0.0f;
    for (int64_t elem_idx = threadIdx.x; elem_idx < row_elems; elem_idx += blockDim.x) {
      const int64_t rank = elem_idx / local_row_elems;
      const int64_t local_elem = elem_idx % local_row_elems;
      const int64_t src_idx = ((rank * sequence_length + sequence) * batch + batch_index) * local_row_elems + local_elem;
      max_value = math::max(max_value, math::abs(cast<fp32_t>(x[src_idx])));
    }

    __shared__ float reduction_smem[32];
    __shared__ float scale_inv_smem;
    cta::reduce_max(max_value, reduction_smem);
    __syncthreads();
    if (threadIdx.x == 0) {
      constexpr float kMinScale = 1.0e-12f;
      const float scale = math::max(reduction_smem[0] * (1.0f / math::FP8_E4M3_MAX), kMinScale);
      out_s[token_id] = scale;
      scale_inv_smem = 1.0f / scale;
    }
    __syncthreads();
    const float scale_inv = scale_inv_smem;

    for (int64_t elem_idx = threadIdx.x; elem_idx < row_elems; elem_idx += blockDim.x) {
      const int64_t rank = elem_idx / local_row_elems;
      const int64_t local_elem = elem_idx % local_row_elems;
      const int64_t src_idx = ((rank * sequence_length + sequence) * batch + batch_index) * local_row_elems + local_elem;
      const float scaled = cast<fp32_t>(x[src_idx]) * scale_inv;
      out_q[dst_row_base + elem_idx] =
          static_cast<fp8_e4m3_t>(math::max(math::min(scaled, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
    }
  }
  #endif

}  // namespace

/** \brief Merge Ulysses output heads with a bit-exact layout copy. */
template <typename T>
struct UspMergeHeadsKernel {
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t> || std::is_same_v<T, fp32_t>);

  static void run(tvm::ffi::TensorView out, tvm::ffi::TensorView x) {
    using namespace host;

    auto W = SymbolicSize{"world_size"};
    auto S = SymbolicSize{"sequence_length"};
    auto B = SymbolicSize{"batch"};
    auto H = SymbolicSize{"local_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({W, S, B, H, D}).with_dtype<T>().with_device(device).verify(x);
    TensorMatcher({B, S, W, H, D}).with_dtype<T>().with_device(device).verify(out);

    const int64_t world_size = W.unwrap();
    const int64_t sequence_length = S.unwrap();
    const int64_t batch = B.unwrap();
    const int64_t local_heads = H.unwrap();
    const int64_t head_dim = D.unwrap();
    const int64_t numel = world_size * sequence_length * batch * local_heads * head_dim;
    if (numel == 0) {
      return;
    }

    auto* out_ptr = static_cast<T*>(out.data_ptr());
    const auto* x_ptr = static_cast<const T*>(x.data_ptr());
    CHECK_HOST(out_ptr != x_ptr) << "output must not alias the input";
    const auto launch = [&](auto kernel, int64_t work_items, auto... args) {
      const auto blocks =
          static_cast<uint32_t>(std::min<int64_t>(div_ceil(work_items, static_cast<int64_t>(kBlockSize)), kMaxGrid));
      LaunchKernel(blocks, kBlockSize, device.unwrap())(kernel, out_ptr, x_ptr, work_items, args...);
    };

    constexpr int kVec = kAlignment / sizeof(T);
    const bool vectorized = head_dim % kVec == 0 && reinterpret_cast<uintptr_t>(out_ptr) % kAlignment == 0 &&
                            reinterpret_cast<uintptr_t>(x_ptr) % kAlignment == 0;
    if (vectorized) {
      launch(
          usp_merge_heads_vec_kernel<T, kVec>,
          numel / kVec,
          head_dim / kVec,
          local_heads,
          batch,
          sequence_length,
          world_size);
    } else {
      launch(usp_merge_heads_scalar_kernel<T>, numel, head_dim, local_heads, batch, sequence_length, world_size);
    }
  }
};

/** \brief Merge Ulysses output heads and quantize each token row to FP8 E4M3. */
template <typename T>
struct UspMergeHeadsFP8Kernel {
  static_assert(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t> || std::is_same_v<T, fp32_t>);

  static void run(tvm::ffi::TensorView out_q, tvm::ffi::TensorView out_s, tvm::ffi::TensorView x) {
    using namespace host;
#ifdef USE_ROCM
    (void)out_q;
    (void)out_s;
    (void)x;
    Panic("usp_merge_heads_fp8 is supported on CUDA only");
#else
    auto W = SymbolicSize{"world_size"};
    auto S = SymbolicSize{"sequence_length"};
    auto B = SymbolicSize{"batch"};
    auto H = SymbolicSize{"local_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({W, S, B, H, D}).with_dtype<T>().with_device(device).verify(x);
    TensorMatcher({B, S, W, H, D}).with_dtype<fp8_e4m3_t>().with_device(device).verify(out_q);
    TensorMatcher({B, S, 1}).with_dtype<fp32_t>().with_device(device).verify(out_s);

    const int64_t world_size = W.unwrap();
    const int64_t sequence_length = S.unwrap();
    const int64_t batch = B.unwrap();
    const int64_t local_heads = H.unwrap();
    const int64_t head_dim = D.unwrap();
    const int64_t num_tokens = batch * sequence_length;
    const int64_t row_elems = world_size * local_heads * head_dim;
    if (num_tokens == 0 || row_elems == 0) {
      return;
    }
    CHECK_HOST(num_tokens <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "usp_merge_heads_fp8: num_tokens exceeds CUDA grid x limit";

    auto* out_q_ptr = static_cast<fp8_e4m3_t*>(out_q.data_ptr());
    auto* out_s_ptr = static_cast<float*>(out_s.data_ptr());
    const auto* x_ptr = static_cast<const T*>(x.data_ptr());

    constexpr int kVec = kAlignment / sizeof(T);
    const bool vectorized = head_dim % kVec == 0 && reinterpret_cast<uintptr_t>(x_ptr) % kAlignment == 0 &&
                            reinterpret_cast<uintptr_t>(out_q_ptr) % static_cast<uintptr_t>(kVec) == 0;
    const uint32_t blocks = static_cast<uint32_t>(num_tokens);

    if (vectorized) {
      constexpr std::size_t kMaxSmemCacheBytes = 48 * 1024 - 256;
      const std::size_t smem_bytes = static_cast<std::size_t>(row_elems) * sizeof(T);
      const int64_t local_row_vecs = local_heads * (head_dim / kVec);
      if (smem_bytes <= kMaxSmemCacheBytes) {
        LaunchKernel(blocks, kBlockSize, device.unwrap(), smem_bytes)(
            usp_merge_heads_fp8_vec_cta_kernel<T, kVec, true>,
            out_q_ptr,
            out_s_ptr,
            x_ptr,
            num_tokens,
            local_row_vecs,
            batch,
            sequence_length,
            world_size);
      } else {
        LaunchKernel(blocks, kBlockSize, device.unwrap())(
            usp_merge_heads_fp8_vec_cta_kernel<T, kVec, false>,
            out_q_ptr,
            out_s_ptr,
            x_ptr,
            num_tokens,
            local_row_vecs,
            batch,
            sequence_length,
            world_size);
      }
    } else {
      const int64_t local_row_elems = local_heads * head_dim;
      LaunchKernel(blocks, kBlockSize, device.unwrap())(
          usp_merge_heads_fp8_scalar_cta_kernel<T>,
          out_q_ptr,
          out_s_ptr,
          x_ptr,
          num_tokens,
          local_row_elems,
          batch,
          sequence_length,
          world_size);
    }
#endif
  }
};

}  // namespace usp_relayout

}  // namespace sglang
