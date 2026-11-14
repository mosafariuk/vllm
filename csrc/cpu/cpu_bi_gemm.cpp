#include "cpu/cpu_types.hpp"
#include "cpu/utils.hpp"
#include "cpu/micro_gemm/cpu_micro_gemm_vec.hpp"

// Batch-invariant dense GEMM for VLLM_BATCH_INVARIANT=1:
//   output[m, n] = sum_k input[m, k] * weight[n, k] (+ bias[n])
// Every output element is accumulated over k in index order by the VEC micro
// kernel, so its bits do not depend on the row count, the thread count or
// the tiling.
namespace {
template <typename scalar_t>
void cpu_bi_gemm_impl(scalar_t* __restrict__ output,
                      scalar_t* __restrict__ input,
                      scalar_t* __restrict__ packed_weight,
                      scalar_t* __restrict__ bias, const int32_t m_size,
                      const int32_t n_size, const int32_t k_size,
                      const int64_t input_stride, const int64_t output_stride) {
  using gemm_t = cpu_micro_gemm::MicroGemm<cpu_utils::ISA::VEC, scalar_t>;
  constexpr int32_t n_tile = gemm_t::NSize;
  constexpr int32_t m_tile = gemm_t::MaxMSize;
  // packed layout is [n / 16, k, 16]
  const int64_t n_group_stride = 16 * static_cast<int64_t>(k_size);
  const int32_t n_tile_num = n_size / n_tile;

#pragma omp parallel for schedule(static)
  for (int32_t n_tile_idx = 0; n_tile_idx < n_tile_num; ++n_tile_idx) {
    alignas(64) float c_buffer[m_tile * n_tile];
    gemm_t gemm;
    const int32_t n_offset = n_tile_idx * n_tile;
    scalar_t* __restrict__ b_ptr =
        packed_weight + (n_offset / 16) * n_group_stride;
    for (int32_t m_offset = 0; m_offset < m_size; m_offset += m_tile) {
      const int32_t m = std::min(m_tile, m_size - m_offset);
      gemm.gemm(input + m_offset * input_stride, b_ptr, c_buffer, m, k_size,
                input_stride, n_group_stride, n_tile, false);
      scalar_t* __restrict__ d_ptr =
          output + m_offset * output_stride + n_offset;
      if (bias != nullptr) {
        cpu_micro_gemm::bias_epilogue<n_tile>(c_buffer, d_ptr, bias + n_offset,
                                              m, n_tile, output_stride);
      } else {
        cpu_micro_gemm::default_epilogue<n_tile>(c_buffer, d_ptr, m, n_tile,
                                                 output_stride);
      }
    }
  }
}
}  // namespace

void cpu_bi_gemm(
    torch::Tensor& output,                    // [M, N]
    const torch::Tensor& input,               // [M, K]
    const torch::Tensor& packed_weight,       // [N, K], from prepack_moe_weight
    const std::optional<torch::Tensor>& bias  // [N]
) {
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() &&
              packed_weight.is_contiguous());
  TORCH_CHECK_EQ(input.dim(), 2);
  TORCH_CHECK_EQ(packed_weight.dim(), 2);
  const int32_t m_size = input.size(0);
  const int32_t k_size = input.size(1);
  const int32_t n_size = packed_weight.size(0);
  TORCH_CHECK_EQ(n_size % 32, 0);
  TORCH_CHECK_EQ(packed_weight.size(1), k_size);
  TORCH_CHECK_EQ(output.size(0), m_size);
  TORCH_CHECK_EQ(output.size(1), n_size);
  TORCH_CHECK(input.scalar_type() == packed_weight.scalar_type() &&
              input.scalar_type() == output.scalar_type());
  if (bias.has_value()) {
    TORCH_CHECK_EQ(bias->numel(), n_size);
    TORCH_CHECK(bias->is_contiguous() &&
                bias->scalar_type() == input.scalar_type());
  }

  VLLM_DISPATCH_FLOATING_TYPES(input.scalar_type(), "cpu_bi_gemm", [&]() {
    cpu_bi_gemm_impl<scalar_t>(
        output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
        packed_weight.data_ptr<scalar_t>(),
        bias.has_value() ? bias->data_ptr<scalar_t>() : nullptr, m_size, n_size,
        k_size, input.stride(0), output.stride(0));
  });
}
