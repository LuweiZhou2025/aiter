// Reference HBM streaming read (decode_rates.hip's stream_read): the memory-bound time of a
// byte count. Built as a shared library and launched on the caller's stream. With stamps,
// workgroup b writes s_memrealtime (100 MHz) at its start and end to stamps[2b], stamps[2b+1].
//   hipcc -O3 -std=c++17 --offload-arch=gfx942 -shared -fPIC -o libref_read.so ref_read.hip (bench_decode.py builds it)
#include <hip/hip_runtime.h>

template <int U>
__global__ void __launch_bounds__(256) stream_read(const uint4* __restrict__ p, long n, uint* sink,
                                                   unsigned long long* stamps) {
  extern __shared__ uint lds[];
  const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  const long stride = (long)gridDim.x * blockDim.x;
  const long step = stride * U;
  long base = (long)blockIdx.x * blockDim.x + threadIdx.x;
  uint4 cur[U], nxt[U];
#pragma unroll
  for (int u = 0; u < U; ++u) cur[u] = p[min(base + u * stride, n - 1)];
  uint acc = 0;
  for (; base < n; base += step) {
#pragma unroll
    for (int u = 0; u < U; ++u) nxt[u] = p[min(base + step + u * stride, n - 1)];
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= cur[u].x ^ cur[u].y ^ cur[u].z ^ cur[u].w;
#pragma unroll
    for (int u = 0; u < U; ++u) cur[u] = nxt[u];
  }
  if (acc == 0x9e3779b9u) sink[0] = acc + lds[threadIdx.x];
  if (stamps) {
    __syncthreads();
    if (threadIdx.x == 0) {
      stamps[2 * blockIdx.x] = t0;
      stamps[2 * blockIdx.x + 1] = __builtin_amdgcn_s_memrealtime();
    }
  }
}

extern "C" int ref_read(const void* p, long bytes, int cus, int wg_per_cu, int u, void* sink,
                        void* stamps, hipStream_t stream) {
  const int grid = cus * wg_per_cu;
  const size_t lds = 65536 / wg_per_cu;
  const long n = bytes / 16;
  auto* st = (unsigned long long*)stamps;
  switch (u) {
    case 2:
      hipLaunchKernelGGL(stream_read<2>, dim3(grid), dim3(256), lds, stream, (const uint4*)p, n, (uint*)sink, st);
      break;
    case 8:
      hipLaunchKernelGGL(stream_read<8>, dim3(grid), dim3(256), lds, stream, (const uint4*)p, n, (uint*)sink, st);
      break;
    default:
      hipLaunchKernelGGL(stream_read<4>, dim3(grid), dim3(256), lds, stream, (const uint4*)p, n, (uint*)sink, st);
  }
  return (int)hipGetLastError();
}
