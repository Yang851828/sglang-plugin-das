#include <sgl_kernel/tensor.h>
#include <tvm/ffi/container/tuple.h>
#include <algorithm>
#include <cstdint>

namespace sglang::host::compress {
using PlanResult = tvm::ffi::Tuple<uint32_t, uint32_t>;
struct alignas(16) PrefillPlan {
  uint32_t ragged_id;
  uint32_t batch_id;
  uint32_t position;
  uint32_t window_len;
};
struct CompressParams {
  PrefillPlan* compress_plan;
  PrefillPlan* write_plan;
  const int64_t* seq_lens;
  const int64_t* extend_lens;
  uint32_t batch_size;
  uint32_t num_tokens;
  uint32_t compress_ratio;
  bool is_overlap;
};
inline PlanResult plan_prefill_host(const CompressParams& params, const bool use_cuda_graph) {
  const auto &[
    compress_ptr, write_ptr, seq_lens_ptr, extend_lens_ptr, // pointers
    batch_size, num_tokens, compress_ratio, is_overlap // values
  ] = params;

  uint32_t counter = 0;
  uint32_t compress_counter = 0;
  uint32_t write_counter = 0;
  const auto ratio = compress_ratio * (1 + is_overlap);
  for (const auto i : irange(batch_size)) {
    const uint32_t seq_len = seq_lens_ptr[i];
    const uint32_t extend_len = extend_lens_ptr[i];
    const uint32_t prefix_len = seq_len - extend_len;
    RuntimeCheck(0 < extend_len && extend_len <= seq_len);
    /// NOTE: `start_write_pos` must be a multiple of `compress_ratio`
    const uint32_t start_write_pos = [seq_len, compress_ratio, is_overlap] {
      const uint32_t pos = seq_len / compress_ratio * compress_ratio;
      if (!is_overlap) return pos;
      /// NOTE: to avoid unsigned integer underflow, don't use `pos - compress_ratio`
      return pos >= compress_ratio ? pos - compress_ratio : 0;
    }();
    /// NOTE: `position` is within [prefix_len, seq_len)
    for (const auto j : irange(extend_len)) {
      const uint32_t position = prefix_len + j;
      const auto plan = PrefillPlan{
          .ragged_id = counter + j,
          .batch_id = i,
          .position = position,
          .window_len = ratio - std::min(j + 1, ratio),
      };
      if ((position + 1) % compress_ratio == 0) {
        compress_ptr[compress_counter++] = plan;
      }
      if (position >= start_write_pos) {
        write_ptr[write_counter++] = plan;
      }
    }
    counter += extend_len;
  }
  RuntimeCheck(counter == num_tokens, "input size ", counter, " != num_q_tokens ", num_tokens);
  if (!use_cuda_graph) return PlanResult{compress_counter, write_counter};
  constexpr auto kInvalid = static_cast<uint32_t>(-1);
  constexpr auto kInvalidPlan = PrefillPlan{kInvalid, kInvalid, kInvalid, kInvalid};
  for (const auto i : irange(compress_counter, num_tokens)) {
    compress_ptr[i] = kInvalidPlan;
  }
  for (const auto i : irange(write_counter, num_tokens)) {
    write_ptr[i] = kInvalidPlan;
  }
  return PlanResult{num_tokens, num_tokens};
}


inline PlanResult plan_compress_prefill(
    const tvm::ffi::TensorView extend_lens,
    const tvm::ffi::TensorView seq_lens,
    const tvm::ffi::TensorView compress_plan,
    const tvm::ffi::TensorView write_plan,
    const uint32_t compress_ratio,
    const bool is_overlap,
    const bool use_cuda_graph) {
  RuntimeCheck(compress_ratio == 4 || compress_ratio == 128);
  auto N = SymbolicSize{"batch_size"};
  auto M = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCPU, kDLCUDAHost>();
  TensorMatcher({N}).with_dtype<int64_t>().with_device(device)
      .verify(extend_lens).verify(seq_lens);
  TensorMatcher({M, 16}).with_dtype<uint8_t>().with_device(device)
      .verify(compress_plan).verify(write_plan);
  const auto params = CompressParams{
      static_cast<PrefillPlan*>(compress_plan.data_ptr()),
      static_cast<PrefillPlan*>(write_plan.data_ptr()),
      static_cast<const int64_t*>(seq_lens.data_ptr()),
      static_cast<const int64_t*>(extend_lens.data_ptr()),
      static_cast<uint32_t>(N.unwrap()),
      static_cast<uint32_t>(M.unwrap()),
      compress_ratio, is_overlap};
  return plan_prefill_host(params, use_cuda_graph);
}
}
