// MFMA-only FP8 throughput of gfx942 under the power cap: every wave issues
// v_mfma_f32_32x32x16_fp8_fp8 back to back on 4 independent accumulators, operands
// re-scrambled each iteration (a few VALU ops) so the multipliers keep toggling.
// No memory traffic. FLOP per launch = grid * waves_per_block * iters * 4 * 32768.
//   hipcc -O3 -std=c++17 --offload-arch=gfx942 -shared -fPIC -o libmfma_fp8_peak.so mfma_fp8_peak.hip
#include <hip/hip_runtime.h>

typedef float f16v __attribute__((ext_vector_type(16)));

__global__ void __launch_bounds__(512) mfma_fp8(float* out, int iters, unsigned long long seed) {
  const unsigned long long mask = 0x7F7F7F7F7F7F7F7FULL;  // no 0x80 (FNUZ NaN) bytes
  unsigned long long a = (seed ^ (0x9E3779B97F4A7C15ULL * (threadIdx.x + 1))) & mask;
  unsigned long long b = (seed ^ (0xC2B2AE3D27D4EB4FULL * (threadIdx.x + 7))) & mask;
  f16v c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
  for (int i = 0; i < iters; ++i) {
    c0 = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8((long)a, (long)b, c0, 0, 0, 0);
    c1 = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8((long)b, (long)a, c1, 0, 0, 0);
    c2 = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8((long)a, (long)a, c2, 0, 0, 0);
    c3 = __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8((long)b, (long)b, c3, 0, 0, 0);
    a = ((a << 3) | (a >> 61)) & mask;
    b = ((b << 5) | (b >> 59)) & mask;
  }
  f16v s = c0 + c1 + c2 + c3;
  float t = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) t += s[j];
  if (t == 1234.5f) out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}

extern "C" int mfma_fp8_launch(float* out, int grid, int block, int iters, unsigned long long seed,
                               hipStream_t stream) {
  hipLaunchKernelGGL(mfma_fp8, dim3(grid), dim3(block), 0, stream, out, iters, seed);
  return (int)hipGetLastError();
}
