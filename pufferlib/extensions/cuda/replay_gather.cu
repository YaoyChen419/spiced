/**
 *   Copyright (c) 2023, GT-TDAlab (Muhammed Fatih Balin & Umit V. Catalyurek)
 *   All rights reserved.
 *
 *   Licensed under the Apache License, Version 2.0 (the "License");
 *   you may not use this file except in compliance with the License.
 *   You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 *   Unless required by applicable law or agreed to in writing, software
 *   distributed under the License is distributed on an "AS IS" BASIS,
 *   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *   See the License for the specific language governing permissions and
 *   limitations under the License.
 *
 * @file cuda/index_select_impl.cu
 * @brief Index select operator implementation on CUDA.
 */
// Adapted from dmlc/dgl, revision 3d16000b4170fa741ed9e9667f22ba84d3493026.
// graphbolt/src/cuda/index_select_impl.cu and sort_impl.cu.
// Aligned kernel unchanged; Sort<true> specialized to int64 and shared by both fields.
// Modified launcher: pinned CPU input, caller-owned GPU output and shared sort.
// Apache-2.0 license: graphbolt_LICENSE in this directory.
#include <torch/all.h>
#include <torch/library.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cassert>
#include <cstdint>

namespace {
constexpr int GPU_CACHE_LINE_SIZE = 128;
template <typename DType, typename IdType>
__global__ void IndexSelectMultiKernelAligned(
    const DType* const input, const int64_t input_len,
    const int64_t feature_size, const IdType* const index,
    const int64_t output_len, DType* const output,
    const int64_t* permutation = nullptr) {
  int64_t out_row_index = blockIdx.x * blockDim.y + threadIdx.y;

  const int64_t stride = blockDim.y * gridDim.x;

  while (out_row_index < output_len) {
    int64_t col = threadIdx.x;
    const int64_t in_row = index[out_row_index];
    assert(in_row >= 0 && in_row < input_len);
    const int64_t idx_offset =
        ((uint64_t)(&input[in_row * feature_size]) % GPU_CACHE_LINE_SIZE) /
        sizeof(DType);
    col = col - idx_offset;
    const auto out_row =
        permutation ? permutation[out_row_index] : out_row_index;
    while (col < feature_size) {
      if (col >= 0)
        output[out_row * feature_size + col] =
            input[in_row * feature_size + col];
      col += blockDim.x;
    }
    out_row_index += stride;
  }
}


// GraphBolt Sort<true>: preserve positions and sort only valid index bits.
std::tuple<torch::Tensor, torch::Tensor> replay_sort(torch::Tensor indices, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && indices.dim() == 1 && indices.is_contiguous() &&
              indices.scalar_type() == torch::kInt64 && rows > 0, "Invalid replay sort input");
  const c10::cuda::CUDAGuard guard(indices.device());
  auto sorted = torch::empty_like(indices);
  auto positions = torch::arange(indices.numel(), indices.options());
  auto permutation = torch::empty_like(indices);
  if (indices.numel() == 0) return {sorted, permutation};
  int num_bits = 0;
  for (uint64_t range = rows - 1; range; range >>= 1) ++num_bits;
  if (num_bits == 0) {
    sorted.copy_(indices);
    return {sorted, positions};
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  size_t workspace_size = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr, workspace_size, indices.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(), permutation.data_ptr<int64_t>(),
      indices.numel(), 0, num_bits, stream));
  auto workspace = torch::empty(
      {static_cast<int64_t>(workspace_size)}, indices.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      workspace.data_ptr(), workspace_size, indices.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(), permutation.data_ptr<int64_t>(),
      indices.numel(), 0, num_bits, stream));
  return {sorted, permutation};
}

void replay_gather(torch::Tensor src, torch::Tensor indices,
                   torch::Tensor permutation, torch::Tensor dst, int64_t max_uva_threads) {
  TORCH_CHECK(indices.is_cuda() && dst.device() == indices.device() &&
              permutation.device() == indices.device(), "Indices, permutation and output must share a CUDA device");
  const c10::cuda::CUDAGuard guard(dst.device());
  TORCH_CHECK(src.device().is_cpu() && src.is_pinned(), "Replay source must be pinned CPU memory");
  TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && indices.dim() == 1 &&
              permutation.dim() == 1, "Invalid replay gather shapes");
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous() && indices.is_contiguous() &&
              permutation.is_contiguous(), "Replay gather requires contiguous tensors");
  TORCH_CHECK(src.scalar_type() == torch::kFloat32 && dst.scalar_type() == torch::kFloat32 &&
              indices.scalar_type() == torch::kInt64 && permutation.scalar_type() == torch::kInt64,
              "Replay gather requires float32 data and int64 indices/permutation");
  TORCH_CHECK(src.size(1) > 0 && src.size(1) == dst.size(1) && dst.size(0) >= indices.numel() &&
              permutation.numel() == indices.numel(), "Replay output shape mismatch");
  TORCH_CHECK(max_uva_threads >= 1024 && max_uva_threads % 1024 == 0,
              "Replay gather thread limit must be a positive multiple of 1024");
  if (indices.numel() == 0) return;
  void *src_ptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&src_ptr, src.data_ptr(), 0));
  // GraphBolt's configurable UVA thread limit controls the gather grid.
  constexpr int block_size = 1024;
  dim3 block(block_size, 1);
  while (static_cast<int64_t>(block.x) >= 2 * src.size(1)) {
    block.x >>= 1;
    block.y <<= 1;
  }
  const int grid_size = std::min<int64_t>(
      (indices.numel() + block.y - 1) / block.y, max_uva_threads / block_size);
  // Copy float32 bit patterns without arithmetic, as GraphBolt's type dispatch does.
  IndexSelectMultiKernelAligned<uint32_t, int64_t>
      <<<grid_size, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
          static_cast<const uint32_t *>(src_ptr), src.size(0), src.size(1),
          indices.data_ptr<int64_t>(), indices.numel(),
          reinterpret_cast<uint32_t *>(dst.data_ptr()), permutation.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // Retain pinned storage until asynchronous reads finish, including on unwinding.
  at::cuda::CachingHostAllocator_recordEvent(
      src.data_ptr(), src.storage().data_ptr().get_context(), c10::cuda::getCurrentCUDAStream());
}
} // namespace

TORCH_LIBRARY_FRAGMENT(pufferlib, m) {
  m.def("replay_sort(Tensor indices, int rows) -> (Tensor, Tensor)");
  m.def("replay_gather(Tensor src, Tensor indices, Tensor permutation, Tensor(a!) dst, int max_uva_threads=10240) -> ()");
}
TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
  m.impl("replay_sort", &replay_sort);
  m.impl("replay_gather", &replay_gather);
}
